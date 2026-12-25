import io
import json
import xml.etree.ElementTree as ET

import pytest
import score
from fastapi.testclient import TestClient


def data(notes, bpm=120.0, sub=4, meter=4, stem="piano", instrument="acoustic_piano", program=0):
    """Notes as (start beat, end beat, pitch, velocity), heard a little off the beat."""
    s = 60 / bpm
    rows = [[a * s + .01, b * s - .02, p, v, instrument] for a, b, p, v in notes]
    grid = {"bpm": bpm, "beats_per_bar": meter, "first_downbeat": 0.0, "beats": [i * s for i in range(64)], "onset_delay": 0.0,
            "beat_subdivision": sub, "steady": True}
    return {"grid": grid, "programs": {instrument: program}, "notes": {stem: rows}}


def test_pieces_fill_the_length_with_real_symbols():
    for start in range(0, 96, 3):
        for length in range(3, 97 - start, 3):
            got = score.pieces(start, length)
            assert sum(got) == length and set(got) <= set(score.TYPES)
    assert score.pieces(12, 24) == [24]                     # a syncopated quarter stays one note
    assert score.pieces(18, 12) == [6, 6]                   # but an eighth is split where the beat is
    assert score.pieces(8, 40) == [16, 24] and score.pieces(0, 40) == [24, 16]   # triplets


def test_spelling_and_key():
    assert score.spell(61, 2) == ("C", 1, 4) and score.spell(61, -4) == ("D", -1, 4)
    assert score.spell(60, 7) == ("B", 1, 3) and score.spell(59, -6) == ("C", -1, 4)
    scale = [score.Note(False, 0, i, i + (3 if i in (0, 4) else 1), 62 + p, 90, "piano", "x") for i, p in enumerate((0, 2, 4, 5, 7, 9, 11))]
    assert score.find_key(scale) == (2, "major")


def bars(xml):
    """Per bar and voice: (pitches, duration) of each symbol."""
    out = []
    for m in ET.fromstring(xml).iter("measure"):
        voices = {}
        for n in m.iter("note"):
            v = voices.setdefault(n.findtext("voice"), [])
            name = (n.findtext("pitch/step") or "") + (n.findtext("pitch/octave") or "")
            if n.find("chord") is not None:
                v[-1][0].append(name)
            else:
                v.append(([name] if name else [], int(n.findtext("duration"))))
        out.append(voices)
    return out


def test_musicxml():
    pytest.importorskip("muscriptor")
    xml = score.to_musicxml(data([(4, 5, 72, 90), (4, 5, 76, 90), (5, 5.5, 74, 90), (6, 6.25, 71, 90), (7, 9, 72, 90)]), "piano", "a <b>")
    first, second = bars(xml)                               # the empty bar before the first note is left out
    assert first["1"] == [(["C5", "E5"], 24), (["D5"], 24), (["B4"], 6), ([], 18), (["C5"], 24)]   # D5 fills a short silence
    assert second["1"] == [(["C5"], 24), ([], 72)]
    assert xml.count('<tie type="start"/>') == xml.count('<tie type="stop"/>') == 1 and "a &lt;b&gt;" in xml
    for bar in bars(score.to_musicxml(data([(i / 3, (i + 1) / 3, 60 + i, 90) for i in range(12)], sub=3), "piano")):
        assert [d for _, d in bar["1"]] == [8] * 12


def test_midi_tempo_quantize_and_velocities():
    mido = pytest.importorskip("mido")
    pytest.importorskip("muscriptor")
    d = data([(0, 1, 60, 30), (1, 2, 60, 110), (1.5, 2, 64, 70)], bpm=240)

    def read(**kw):
        t, on, tempo = 0, [], None
        for m in mido.MidiFile(file=io.BytesIO(score.to_midi(d, "all", **kw))).tracks[1]:
            t += m.time
            if m.type == "set_tempo":
                tempo = round(mido.tempo2bpm(m.tempo))
            elif m.type == "note_on" and m.velocity:
                on.append((t, m.note, m.velocity))
        return tempo, on
    tempo, on = read()
    assert tempo == 240 and [x[1:] for x in on] == [(60, 30), (60, 110), (64, 70)] and on[0][0] % 120
    assert read(scale=.5, quantize=True) == (120, [(0, 60, 30), (240, 60, 110), (360, 64, 70)])


def test_score_route(server, tmp_path, monkeypatch):
    client = TestClient(server.app)
    (tmp_path / "abc").mkdir()
    (tmp_path / "abc" / "result.json").write_text(json.dumps({"id": "abc", "status": "done", "filename": "Mr. X.mp3"}))
    assert client.get("/api/jobs/abc/score/all.mid").status_code == 404                   # transcribed before score.json
    (tmp_path / "abc" / "score.json").write_text(json.dumps({**data([(0, 1, 60, 90)]), "grid": None}))
    assert client.get("/api/jobs/abc/score/bass.mid").status_code == 404
    assert client.get("/api/jobs/abc/score/all.mid?scale=3").status_code == 400
    assert client.get("/api/jobs/abc/score/all.musicxml").status_code == 400               # no beat found
    pytest.importorskip("muscriptor")
    assert client.get("/api/jobs/abc/score/all.mid").content[:4] == b"MThd"
    (tmp_path / "abc" / "score.json").write_text(json.dumps(data([(0, 1, 60, 90)])))
    assert "<work-title>Mr. X</work-title>" in client.get("/api/jobs/abc/score/piano.musicxml").text
    monkeypatch.setattr(server.sheet, "installed", lambda: False)
    assert client.get("/api/jobs/abc/score/piano.pdf").status_code == 400


def test_pdf(monkeypatch):
    pytest.importorskip("muscriptor")
    pytest.importorskip("verovio")
    pytest.importorskip("typst")
    import sheet
    d = data([(i, i + 1, 60 + i % 12, 90) for i in range(60)])
    d["notes"]["bass"], d["programs"]["electric_bass"] = [[0, 1, 40, 90, "electric_bass"]], 33
    seen, engrave = [], sheet.engrave

    def spy(xml, scale):
        seen.append((xml, engrave(xml, scale)))
        return seen[-1][1]
    monkeypatch.setattr(sheet, "engrave", spy)
    for name in ("piano", "all"):       # a title is text, never Typst or XML markup
        title = '노래 #1 $x$ "[*]" <b> \\ ' + "long " * 40
        assert sheet.to_pdf(score.to_musicxml(d, name, title), title, name)[:5] == b"%PDF-"
    (solo, _), (full, pages) = seen
    assert "<metronome>" not in solo and "Pno." not in solo and "Pno." in full
    assert full.index("Pno.") < full.index("Ba.") and all(p.lstrip().startswith("<svg") for p in pages)


def test_engrave_on_any_thread():
    """Verovio's default font path is per thread: only the thread that imported it had one."""
    pytest.importorskip("muscriptor")
    pytest.importorskip("verovio")
    import threading

    import sheet
    xml, pages = score.to_musicxml(data([(0, 1, 60, 90)]), "piano"), []
    for _ in range(2):
        t = threading.Thread(target=lambda: pages.append(sheet.engrave(xml, 100)))
        t.start()
        t.join()
    assert [len(p) for p in pages] == [1, 1]
