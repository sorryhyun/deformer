"""Transcribed notes -> MIDI and MusicXML, at any reading of the tempo (optional `transcribe` group).

`transcribe` saves the notes with the detected beats as score.json; the files are written from that whenever they are
asked for, without the GPU. `arrange` places the notes on the beats for both formats. MIDI goes through muscriptor's
writer (private parts of 0.4.0), MusicXML is written here: the library needs MuseScore installed for it.
"""
import dataclasses
import io
import math
from collections import Counter, defaultdict
from xml.sax.saxutils import escape


@dataclasses.dataclass
class Note:
    """muscriptor's Note (its functions take any object with these fields) with what it leaves out."""
    is_drum: bool
    program: int
    onset: float               # seconds, then beats from the start of the score
    offset: float
    pitch: int
    velocity: int
    stem: str
    instrument: str


# ---------- both formats ----------
def snap(notes: list[Note], sub: int | None, scale: float) -> list[Note]:
    """Notes (in beats) moved onto the grid. sub: how many parts the detected beat was heard to divide into, if any;
    scale: beats now per detected beat."""
    fine = 8 if sub and sub % 3 and sub / scale >= 8 else 4
    triplets = bool(sub) and sub % 3 == 0
    grids = {}
    if triplets:                                            # each beat of each stem on the grid that fits it better
        beats = defaultdict(list)
        for n in notes:
            beats[n.stem, math.floor(n.onset + 1 / 16)].append(n.onset)
        for key, xs in beats.items():
            miss = {g: sum(abs(x * g - round(x * g)) / g for x in xs) for g in (fine, 3)}
            if miss[3] < miss[fine]:
                grids[key] = 3

    def grid_at(stem, t):
        return grids.get((stem, math.floor(t + 1 / 16)), fine)

    def place(stem, t):
        g = grid_at(stem, t)
        return round(t * g) / g
    out = []
    for n in notes:
        on, off = place(n.stem, n.onset), place(n.stem, n.offset)
        if off <= on:                                       # shorter than the grid: its shortest note
            off = on + 1 / grid_at(n.stem, on)
        out.append(dataclasses.replace(n, onset=on, offset=off))
    return out


@dataclasses.dataclass
class Arranged:
    notes: list[Note]          # in beats
    bar: int | None            # beats per bar, None if not detected
    tempi: list[tuple[int, int]]   # (tick, microseconds per beat)
    offset: float              # seconds from the start of the score to the start of the recording


def arrange(data: dict, name: str, scale: float = 1, quantize: bool = False, bar: int | None = None) -> Arranged:
    """The notes of a stem, or "all", on beats `scale` times as fast as the detected ones. bar: used if none was detected."""
    from muscriptor.tokenizer.notes import trim_overlapping_notes, validate_notes
    from muscriptor.utils import midi as lib
    from muscriptor.utils.beats import BeatGrid
    import numpy as np
    stems = data["notes"] if name == "all" else {name: data["notes"][name]}
    notes = [Note(ins == "drums", data["programs"][ins], on, off, pitch, vel, stem, ins)
             for stem, rows in stems.items() for on, off, pitch, vel, ins in rows]
    notes = trim_overlapping_notes(validate_notes(notes))
    grid, sub = None, None
    if data["grid"]:
        grid = BeatGrid(**{**data["grid"], "beats": np.array(data["grid"]["beats"])})
        sub = grid.beat_subdivision
        if grid.beats_per_bar:
            bar = lib.scaled_meter(grid.beats_per_bar, scale)
            if bar > 7 and bar % 2 == 0:                    # 4/4 read twice as fast is 4/4, not 8/4
                bar //= 2
    grid = lib.resolve_grid(grid, lib.ExportOptions(beat_scale=scale, beats_per_bar=bar), [n.onset for n in notes])
    notes = lib.shifted_notes(notes, -grid.onset_delay)
    line = lib.timeline_for(grid, min([-grid.onset_delay] + [n.onset for n in notes]))
    notes = [dataclasses.replace(n, onset=line.beats_at(n.onset), offset=line.beats_at(n.offset)) for n in notes]
    if quantize:
        notes = trim_overlapping_notes(snap(notes, sub, scale))
    return Arranged(notes, grid.beats_per_bar, line.tempo_changes(lib.TICKS_PER_BEAT), -line.seconds_at(0.0))


# ---------- MIDI ----------
def with_velocities(out, notes: list[Note]):
    """The library writes every note at 100: put the notes' own velocities into its MidiFile."""
    want = defaultdict(list)
    for n in sorted(notes, key=lambda n: n.onset):
        want[n.instrument.replace("_", " "), n.pitch].append(n.velocity)
    for track in out.tracks:
        for m in track:
            if m.type == "note_on" and m.velocity:
                m.velocity = want[track.name, m.note].pop(0)   # the same notes in the same order


def with_levels(out, notes: list[Note], levels: dict[str, float]):
    """The stems' loudness as channel volumes: velocities only compare the notes of one stem. The loudest stem is at the
    usual 100. As with velocity, amplitude goes with the square of the volume."""
    from mido import Message
    stem = {n.instrument.replace("_", " "): n.stem for n in notes}
    loudest = max((levels[s] for s in stem.values()), default=0)
    for track in out.tracks:
        for i, m in enumerate(track):
            if m.type == "program_change":
                volume = max(1, round(100 * 10 ** ((levels[stem[track.name]] - loudest) / 40)))
                track.insert(i + 1, Message("control_change", control=7, value=volume, channel=m.channel, time=0))
                break


def to_midi(data: dict, name: str, scale: float = 1, quantize: bool = False) -> bytes:
    from muscriptor.tokenizer.notes import note2note_event, note_event2midi
    from muscriptor.utils import midi as lib
    a = arrange(data, name, scale, quantize)
    out = note_event2midi(note2note_event(a.notes), ticks_per_beat=lib.TICKS_PER_BEAT, beats_per_bar=a.bar, offset_s=a.offset,
                          program_names={n.program: n.instrument.replace("_", " ") for n in a.notes},
                          to_tick=lambda beats: round(beats * lib.TICKS_PER_BEAT), tempo_changes=a.tempi, drum_length=lib.DRUM_HIT_BEATS)
    with_velocities(out, a.notes)
    if name == "all" and data.get("levels"):                # older jobs have none
        with_levels(out, a.notes, data["levels"])
    buf = io.BytesIO()
    out.save(file=buf)
    return buf.getvalue()


# ---------- MusicXML ----------
DIV = 24   # divisions of a quarter note: 32nds and eighth triplets are whole numbers
# length -> (type, dots, in a triplet)
TYPES = {96: ("whole", 0, 0), 72: ("half", 1, 0), 48: ("half", 0, 0), 36: ("quarter", 1, 0), 24: ("quarter", 0, 0),
         18: ("eighth", 1, 0), 12: ("eighth", 0, 0), 6: ("16th", 0, 0), 3: ("32nd", 0, 0), 16: ("quarter", 0, 1), 8: ("eighth", 0, 1)}
# (sign, line, octave change); guitars and bass are written an octave above where they sound
CLEFS = {"bass": ("F", 4, -1), "ac_guitar": ("G", 2, -1), "e_guitar": ("G", 2, -1)}
# in the order of a score's staves -> how the lines after the first name them
PARTS = {"vocals": "Vo.", "wind": "Wind", "ac_guitar": "A.Gt.", "e_guitar": "E.Gt.", "piano": "Pno.", "keys": "Keys", "strings": "Str.",
         "bass": "Ba.", "pitched_perc": "Perc.", "drums": "Dr."}
GRAND = {"piano", "keys", "strings"}                        # two staves, split at middle C
VOICES = {"vocals": 1, "bass": 1}                           # per staff; others 2
# General MIDI drum -> (name, step, octave, cross notehead); 35 / 36 / 44 are the feet: the second voice
DRUMS = {35: ("Kick", "F", 4, 0), 36: ("Kick", "F", 4, 0), 37: ("Side Stick", "C", 5, 1), 38: ("Snare", "C", 5, 0),
         39: ("Clap", "C", 5, 1), 40: ("Snare", "C", 5, 0), 41: ("Low Floor Tom", "G", 4, 0), 42: ("Closed Hi-Hat", "G", 5, 1),
         43: ("High Floor Tom", "A", 4, 0), 44: ("Pedal Hi-Hat", "D", 4, 1), 45: ("Low Tom", "B", 4, 0), 46: ("Open Hi-Hat", "G", 5, 1),
         47: ("Low-Mid Tom", "D", 5, 0), 48: ("Hi-Mid Tom", "E", 5, 0), 49: ("Crash", "A", 5, 1), 50: ("High Tom", "F", 5, 0),
         51: ("Ride", "F", 5, 1), 53: ("Ride Bell", "F", 5, 1), 55: ("Splash", "A", 5, 1), 57: ("Crash 2", "A", 5, 1), 59: ("Ride 2", "F", 5, 1)}
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)   # Krumhansl-Kessler key profiles
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def find_key(notes: list[Note]) -> tuple[int, str]:
    """(fifths, mode) of the key whose profile the notes' pitch classes fit best. One for the whole song."""
    heard = [0.0] * 12
    for n in notes:
        if not n.is_drum:
            heard[n.pitch % 12] += min(n.offset - n.onset, 4)
    if not any(heard):
        return 0, "major"

    def fit(tonic, profile):
        a, b = [heard[(tonic + i) % 12] for i in range(12)], profile
        ma, mb = sum(a) / 12, sum(b) / 12
        return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b) + 1e-12)
    tonic, mode = max(((t, m) for t in range(12) for m in ("major", "minor")), key=lambda k: fit(k[0], MAJOR if k[1] == "major" else MINOR))
    return ((tonic + (3 if mode == "minor" else 0)) * 7 + 5) % 12 - 5, mode


def spell(pitch: int, fifths: int) -> tuple[str, int, int]:
    """(step, alter, octave) of a pitch in a key: of its names, the one nearest to the key on the circle of fifths."""
    at = next(p for p in range(fifths - 3, fifths + 9) if (7 * p - pitch) % 12 == 0)
    alter = (at + 1) // 7
    return "FCGDAEB"[(at + 1) % 7], alter, (pitch - alter) // 12 - 1


def pieces(start: int, length: int) -> list[int]:
    """A length starting at `start` in its bar, as lengths that have a note symbol; tied together they are the note."""
    out, p, end = [], start, start + length
    while p < end:
        at, left = p % DIV, end - p
        if at % 3 or (at == 0 and left < DIV and left % 3):  # inside a triplet beat
            d = min(left, DIV - at)
        elif left % 3 and left > DIV - at:                  # ends inside one: up to its beat first
            left -= end % DIV
            d = None
        else:
            d = None
        if d is None:
            d = next(x for x in (96, 72, 48, 36, 24, 18, 12, 6, 3) if x <= left and (
                at == 0 or (x == 24 and at == 12) or x <= DIV - at))
        out.append(d)
        p += d
    return out


def chords(notes: list[Note], voices: int, drums: bool) -> list[list[tuple[int, int, list[Note]]]]:
    """A staff's notes as `voices` lines of (start, end, notes), none of which overlaps itself."""
    groups = defaultdict(dict)
    for n in notes:
        if drums:
            groups[round(n.onset * DIV), n.pitch in (35, 36, 44)][DRUMS.get(n.pitch, ("",) * 4)[1:3] or n.pitch] = n
        else:
            groups[round(n.onset * DIV), False].setdefault(n.pitch, n)
    lines = [[] for _ in range(voices)]
    for (start, foot), ns in sorted(groups.items(), key=lambda g: g[0]):
        ns = sorted(ns.values(), key=lambda n: n.pitch)
        if drums:                                           # a hit lasts to the next one, up to a beat
            line, end = lines[foot], (start // DIV + 1) * DIV
        else:
            end = sorted(round(n.offset * DIV) for n in ns)[len(ns) // 2]
            # a voice that is free, or nearly: held at most an eighth into this one. If none is, the one that ends first
            late = [max(0, line[-1][1] - start) if line else 0 for line in lines]
            line = lines[next((i for i, x in enumerate(late) if x <= DIV // 2), late.index(min(late)))]
        if line and line[-1][1] > start:
            line[-1] = (line[-1][0], start, line[-1][2])
        line.append((start, end, ns))
    return lines


def beams(symbols: list[tuple]) -> dict[int, str]:
    """Position in the bar -> beam elements, for one voice's (position, length, notes, ...): notes with flags join within a beat."""
    flags = {"eighth": 1, "16th": 2, "32nd": 3}
    runs, out = [[]], {}
    for at, d, ns, *_ in symbols:
        n = flags.get(TYPES[d][0], 0) if ns else 0
        if runs[-1] and (not n or at // DIV != runs[-1][0][0] // DIV):
            runs.append([])
        if n:
            runs[-1].append((at, n))
    for run in runs:
        for i, (at, n) in enumerate(run if len(run) > 1 else []):
            text = ""
            for level in range(1, n + 1):
                left, right = i > 0 and run[i - 1][1] >= level, i + 1 < len(run) and run[i + 1][1] >= level
                kind = "continue" if left and right else "end" if left else "begin" if right else "backward hook" if i else "forward hook"
                text += f'<beam number="{level}">{kind}</beam>'
            out[at] = text
    return out


def note_xml(d: int, ns: list[Note], voice: int, staff: int | None, fifths: int, part: str, tie: tuple[bool, bool],
             tuplet: str, beam: str, hidden: bool) -> str:
    """One symbol: a rest (no notes), a note or a chord, `d` long."""
    kind, dots, triplet = TYPES[d]
    out = []
    for i, n in enumerate(ns or [None]):
        notehead = ""
        if n is None:
            what, sound = "<rest/>", ""
        elif n.is_drum:
            name, step, octave, cross = DRUMS.get(n.pitch, ("", "E", 5, 1))
            what = f"<unpitched><display-step>{step}</display-step><display-octave>{octave}</display-octave></unpitched>"
            sound, notehead = f'<instrument id="{part}-I{n.pitch}"/>', "<notehead>x</notehead>" if cross else ""
        else:
            step, alter, octave = spell(n.pitch, fifths)
            what = f"<pitch><step>{step}</step>{f'<alter>{alter}</alter>' if alter else ''}<octave>{octave}</octave></pitch>"
            sound = ""
        stop, start = tie if n else (False, False)
        ties = [t for t, on in (("stop", stop), ("start", start)) if on]
        marks = "".join(f'<tied type="{t}"/>' for t in ties) + (tuplet if i == 0 else "")
        attrs = f' dynamics="{100 * n.velocity / 90:.0f}"' if n else ' print-object="no"' if hidden else ""
        out.append(f"<note{attrs}>{'<chord/>' if i else ''}{what}<duration>{d}</duration>" + "".join(f'<tie type="{t}"/>' for t in ties)
                   + f"{sound}<voice>{voice}</voice><type>{kind}</type>{'<dot/>' * dots}"
                   + ("<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>" if triplet else "")
                   + notehead + (f"<staff>{staff}</staff>" if staff else "") + (beam if i == 0 else "") + (f"<notations>{marks}</notations>" if marks else "") + "</note>")
    return "".join(out)


def bars_xml(line: list, bars: int, size: int, voice: int, staff: int | None, fifths: int, part: str, second: bool) -> list[str]:
    """One voice of a staff, bar by bar. The second voice is left out of bars where it is silent, and its rests are hidden."""
    symbols = [[] for _ in range(bars)]                     # per bar: (position, length, notes, tie)

    def add(start, end, ns):
        while start < end:
            bar, at = divmod(start, size)
            d = min(end - start, size - at)
            symbols[bar] += [(at + sum(ps[:i]), p, ns) for ps in [pieces(at, d)] for i, p in enumerate(ps)]
            start += d
    end = 0
    for start, stop, ns in line:
        add(end, start, [])
        add(start, stop, ns)
        end = stop
    add(end, bars * size, [])
    out, before = [], None
    flat = [(b, *s) for b, ss in enumerate(symbols) for s in ss]
    text, joined = [""] * bars, [beams(ss) for ss in symbols]
    for i, (b, at, d, ns) in enumerate(flat):
        if not any(s[2] for s in symbols[b]):               # silent
            if not second and at == 0:
                text[b] = f'<note><rest measure="yes"/><duration>{size}</duration><voice>{voice}</voice>' + (f"<staff>{staff}</staff>" if staff else "") + "</note>"
            before = None
            continue
        after = flat[i + 1][3] if i + 1 < len(flat) else None
        tuplet = ""
        if TYPES[d][2]:                                     # a triplet beat always starts and ends on the beat
            tuplet = '<tuplet type="start" bracket="yes"/>' if at % DIV == 0 else '<tuplet type="stop"/>' if (at + d) % DIV == 0 else ""
        text[b] += note_xml(d, ns, voice, staff, fifths, part, (bool(ns) and ns is before, bool(ns) and ns is after), tuplet, joined[b].get(at, ""), second)
        before = ns
    return text


def to_musicxml(data: dict, name: str, title: str = "", scale: float = 1) -> str:
    """The notes of a stem, or a score of all of them, quantized. The bars before the first note are left out."""
    from muscriptor.utils.midi import TICKS_PER_BEAT, gaps_filled
    a = arrange(data, name, scale, quantize=True, bar=4)
    notes, beats = gaps_filled(a.notes, .5), a.bar or 4     # short silences are how the sound fades, not rests
    skip = int(min((n.onset for n in notes), default=0) // beats) * beats
    notes = [dataclasses.replace(n, onset=n.onset - skip, offset=n.offset - skip) for n in notes]
    size = beats * DIV
    bars = max(1, math.ceil(max((n.offset for n in notes), default=0) / beats - 1e-6))
    fifths, mode = find_key(notes)
    tempi = defaultdict(list)                               # bar -> (position in it, bpm)
    for tick, us in a.tempi:
        at = max(0, tick / TICKS_PER_BEAT - skip)
        if at < bars * beats:
            here = tempi[int(at // beats)]
            here[:] = [t for t in here if t[0] != at % beats] + [(at % beats, 6e7 / us)]
    listed, body = [], []
    for k, stem in enumerate(sorted({n.stem for n in notes}, key=list(PARTS).index), 1):
        part, mine = f"P{k}", [n for n in notes if n.stem == stem]
        drums = stem == "drums"
        main, _ = Counter((n.program, n.instrument) for n in mine).most_common(1)[0]
        channel = 10 if drums else k + (k > 9)
        if drums:
            kinds = sorted({n.pitch for n in mine})
            sounds = [(f"{part}-I{p}", DRUMS.get(p, (f"Percussion {p}",))[0], f"<midi-unpitched>{p + 1}</midi-unpitched>") for p in kinds]
        else:
            sounds = [(f"{part}-I1", main[1].replace("_", " "), f"<midi-program>{main[0] + 1}</midi-program>")]
        listed.append(f'<score-part id="{part}"><part-name>{escape(stem.replace("_", " "))}</part-name>'
                      f'<part-abbreviation>{PARTS[stem]}</part-abbreviation>'
                      + "".join(f'<score-instrument id="{i}"><instrument-name>{escape(n)}</instrument-name></score-instrument>' for i, n, _ in sounds)
                      + "".join(f'<midi-instrument id="{i}"><midi-channel>{min(channel, 16)}</midi-channel>{s}</midi-instrument>' for i, _, s in sounds)
                      + "</score-part>")
        grand = stem in GRAND
        staves = [[n for n in mine if n.pitch >= 60], [n for n in mine if n.pitch < 60]] if grand else [mine]
        if drums:
            clefs = [("percussion", None, 0)]
        elif grand:
            clefs = [("G", 2, 0), ("F", 4, 0)]
        else:
            middle = sorted(n.pitch for n in mine)[len(mine) // 2]
            clefs = [CLEFS.get(stem, ("G", 2, 0) if middle >= 57 else ("F", 4, 0))]
        lines = []
        for s, group in enumerate(staves):
            for v, line in enumerate(chords(group, VOICES.get(stem, 2), drums)):
                lines.append(bars_xml(line, bars, size, 4 * s + v + 1, s + 1 if grand else None, fifths, part, v > 0))
        body.append(f'<part id="{part}">')
        for b in range(bars):
            body.append(f'<measure number="{b + 1}">')
            if b == 0:
                body.append(f"<attributes><divisions>{DIV}</divisions><key><fifths>{0 if drums else fifths}</fifths>{'' if drums else f'<mode>{mode}</mode>'}</key>"
                            f"<time><beats>{beats}</beats><beat-type>4</beat-type></time>{'<staves>2</staves>' if grand else ''}"
                            + "".join(f'<clef{f""" number="{i}" """.rstrip() if grand else ""}><sign>{sign}</sign>{f"<line>{line}</line>" if line else ""}'
                                      f'{f"<clef-octave-change>{octave}</clef-octave-change>" if octave else ""}</clef>'
                                      for i, (sign, line, octave) in enumerate(clefs, 1)) + "</attributes>")
            if k == 1:
                for at, bpm in tempi.get(b, []):
                    offset = f"<offset>{round(at * DIV)}</offset>" if at else ""
                    if b == 0 and not at:
                        body.append('<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                                    f'<per-minute>{bpm:.0f}</per-minute></metronome></direction-type><sound tempo="{bpm:.2f}"/></direction>')
                    else:
                        body.append(f'<sound tempo="{bpm:.2f}">{offset}</sound>')
            body.append(f"<backup><duration>{size}</duration></backup>".join(t for t in (line[b] for line in lines) if t))
            body.append("</measure>")
        body.append("</part>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n<score-partwise version="4.0">'
            f"<work><work-title>{escape(title)}</work-title></work><part-list>{''.join(listed)}</part-list>" + "\n".join(body) + "</score-partwise>\n")
