"""Separation and transcription measured against known stems and scores: 60 s each of Slakh2100 tracks.

    P=.venv/bin/python
    $P scripts/slakh_eval.py download                      # 1.1 GB, 2 GB unpacked -> WORK (checkpoints/slakh, --work)
    $P scripts/slakh_eval.py run true --stems true         # transcribe the true stems: the best that separation could give
    $P scripts/slakh_eval.py run app                       # separate as the server does, then transcribe
    $P scripts/slakh_eval.py run new --int8 new.safetensors    # other int8 weights; `rtn`: round-to-nearest, `off`: fp16
    $P scripts/slakh_eval.py run app2 --stems app          # the stems of an earlier run, after a change to the transcription
    $P scripts/slakh_eval.py score app new true            # CPU only

`score` prints, per stem, the SDR of the separated stem (dB, at 16 kHz) and the F1 of its notes: the same pitch within 50 ms
of the onset, and with the end within 50 ms or 20% of the length too. Then each run's difference from the first, paired by
track. "all" counts the notes of stems the song does not have. Drums are left out: Slakh's kits number them otherwise.

Tracks 1-8 are the default; 9-20 are downloaded too, for calibrating (`int8_gptq.py collect s9=WORK/mix/Track00009.flac`).
The stems and scores are BabySlakh's (16 kHz, what MuScriptor hears), the mixes those of the same tracks at 44.1 kHz. Slakh's
scores come from Lakh MIDI, which MuScriptor was pre-trained on, and its sound is sampled instruments without a singer:
compare runs, do not read the numbers as the quality on real songs. Needs the `transcribe` group; `run` needs the GPU, so
close the web UI first. Slakh2100 is by Manilow et al., CC BY 4.0 (https://zenodo.org/records/4599666).
"""
import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import numpy as np
import soundfile as sf

BABY = "https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content"
BABY_MD5 = "311096dc2bde7d61c97e930edbfc7f78"
MIXES = "https://huggingface.co/datasets/DreamyWanderer/Slakh2100-FLAC-Redux-Reduced/resolve/368add9a2d203ba8a416c44dff8936e720f83704/data/train"
START, SECONDS, SR = 30, 60, 16000
# last General MIDI program of each range -> the stem it belongs in; None: no stem of ours
PROGRAMS = ((3, "piano"), (7, "keys"), (15, "pitched_perc"), (23, "keys"), (25, "ac_guitar"), (31, "e_guitar"), (39, "bass"), (46, "strings"),
            (47, "pitched_perc"), (51, "strings"), (54, "vocals"), (55, None), (79, "wind"), (95, "keys"), (127, None))


def track(i: int) -> str:
    return f"Track{i:05d}"


# ---------- data ----------
def download(work: Path):
    (work / "mix").mkdir(parents=True, exist_ok=True)

    def mix(i):
        p = work / "mix" / f"{track(i)}.flac"
        if not p.exists():
            with urllib.request.urlopen(f"{MIXES}/{track(i)}/mix.flac", timeout=60) as r:
                data = r.read()
            p.with_suffix(".part").write_bytes(data)
            p.with_suffix(".part").replace(p)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(mix, range(1, 21)))
    print("mixes: ok", flush=True)
    if (work / "babyslakh_16k").exists():
        return print("stems and scores: ok")
    archive, md5, done = work / "babyslakh.tar.gz", hashlib.md5(), 0
    with urllib.request.urlopen(BABY, timeout=60) as r, open(archive, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
            md5.update(block)
            done += len(block)
            print(f"\rstems and scores: {done >> 20} MB", end="", flush=True)
    if md5.hexdigest() != BABY_MD5:
        archive.unlink()
        sys.exit("\nbabyslakh_16k.tar.gz: wrong checksum")
    part = work / "unpacking"
    shutil.rmtree(part, ignore_errors=True)
    with tarfile.open(archive) as t:
        t.extractall(part, filter="data")
    (part / "babyslakh_16k").rename(work / "babyslakh_16k")
    shutil.rmtree(part)
    archive.unlink()
    print("\nstems and scores: ok")


def read_notes(path: Path) -> list[list]:
    """[start, end, pitch] of a MIDI file's notes, in seconds."""
    import mido
    t, on, out = 0, collections.defaultdict(list), []
    for m in mido.MidiFile(path):
        t += m.time
        if m.type == "note_on" and m.velocity:
            on[m.note].append(t)
        elif m.type in ("note_off", "note_on") and on[m.note]:
            out.append([on[m.note].pop(0), t, m.note])
    return out


def sounding_octave(wav: np.ndarray, notes: list[list]) -> int:
    """How far (semitones) the stem sounds from its score: some of Slakh's instruments, all basses among them, play an octave
    lower. By how far the harmonics of each octave stand out of what is between them, on notes that sound alone."""
    long = [n for n in notes if n[1] - n[0] > .15]
    alone = [n for n in long if sum(o[0] < n[1] and o[1] > n[0] for o in notes) == 1] or long
    fits, size = collections.defaultdict(list), 32768
    for a, b, pitch in alone[:60]:
        y = wav[int((a + .03) * SR):int(min(b, a + .5) * SR)]
        if len(y) < 1500:
            continue
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), size))
        if spec.max() < 1e-3:
            continue
        spec = np.log(spec + 1e-3 * spec.max())
        for shift in (-24, -12, 0, 12, 24):
            f0 = 440 * 2 ** ((pitch + shift - 69) / 12) * size / SR

            def at(multiples):
                got = [spec[int(m * f0 * .985):int(m * f0 * 1.015) + 2].max() for m in multiples if m * f0 * 1.02 < len(spec)]
                return np.mean(got) if got else -9.0
            fits[shift].append(at(range(1, 9)) - at([m + .5 for m in range(8)]))
    if not fits:
        return 0
    fit = {s: np.mean(x) for s, x in fits.items()}
    best = max(fit, key=fit.get)
    return best if fit[best] - fit[0] >= .3 else 0


def truth(work: Path, name: str) -> tuple[dict[str, np.ndarray], dict[str, list]]:
    """The excerpt's stems ({our name: mono at SR}) and notes ({our name: [[start, end, pitch], ...]}), cached."""
    d = work / "truth" / name
    if not (d / "notes.json").exists():
        import yaml
        src = work / "babyslakh_16k" / name
        wavs, notes = {}, collections.defaultdict(list)
        for s, info in yaml.safe_load((src / "metadata.yaml").read_text())["stems"].items():
            ours = "drums" if info["is_drum"] else next(n for last, n in PROGRAMS if info["program_num"] <= last)
            if not ours or not (src / "stems" / f"{s}.wav").exists():   # a few were never rendered
                continue
            wav, sr = sf.read(src / "stems" / f"{s}.wav", dtype="float32")
            assert sr == SR
            rows = read_notes(src / "MIDI" / f"{s}.mid")
            shift = 0 if ours == "drums" else sounding_octave(wav, rows)
            wav = wav[START * SR:(START + SECONDS) * SR]
            wavs[ours] = wavs.get(ours, 0) + np.pad(wav, (0, SECONDS * SR - len(wav)))
            notes[ours] += [[a - START, min(b - START, SECONDS), p + shift] for a, b, p in rows if START <= a < START + SECONDS - .1]
        d.mkdir(parents=True, exist_ok=True)
        for ours in wavs:
            if notes[ours]:
                sf.write(d / f"{ours}.wav", wavs[ours], SR, subtype="FLOAT")
        (d / "notes.json").write_text(json.dumps({n: sorted(x) for n, x in notes.items() if x}))
    notes = json.loads((d / "notes.json").read_text())
    return {n: sf.read(d / f"{n}.wav", dtype="float32")[0] for n in notes}, notes


# ---------- run ----------
def run(work: Path, name: str, stems: str | None, int8: str | None, overlap: float, tracks: list[str]):
    out = work / "runs" / name
    if int8 == "off":
        os.environ["DEFORMER_INT8"] = "0"                   # read when the model is built
    import torch
    import torchaudio
    import server
    import transcribe
    if transcribe.weights() is None:
        sys.exit("MuScriptor is missing: DEFORMER_TRANSCRIBE=1 make download")
    mixes = {}
    for t in tracks:
        x, sr = sf.read(work / "mix" / f"{t}.flac", dtype="float32", always_2d=True, start=START * 44100, stop=(START + SECONDS) * 44100)
        assert sr == 44100
        mixes[t] = torch.from_numpy(x.T.copy())
    if stems is None:
        if int8 not in (None, "off"):
            if int8 != "rtn" and not Path(int8).exists():
                sys.exit(f"{int8} does not exist")
            server.INT8_CKPT = None if int8 == "rtn" else Path(int8)
        model = server.get_model()
        for t, mix in mixes.items():
            t0 = time.time()
            wav = torchaudio.functional.resample(mix.expand(2, -1), 44100, model.cfg.sample_rate)
            got = server.separate(model, wav, overlap, lambda i, n: None)
            got /= max(1.0, float(got.abs().max()))         # one gain for all, as in the server
            (out / "stems" / t).mkdir(parents=True, exist_ok=True)
            for stem, x in zip(model.cfg.sources, got):     # stereo, as the server writes them: a rounding error can change the notes
                sf.write(out / "stems" / t / f"{stem}.flac", x.numpy().T, model.cfg.sample_rate, subtype="PCM_24")
            print(f"{t}: separated in {time.time() - t0:.0f}s", flush=True)
        server._model = model = None
        torch.cuda.empty_cache()
    source = work / "runs" / (stems or name) / "stems"
    model = transcribe.load(transcribe.weights(), server.DEVICE)
    (out / "notes").mkdir(parents=True, exist_ok=True)
    for t, mix in mixes.items():
        t0 = time.time()
        if stems == "true":
            wavs = {n: (torch.from_numpy(x), SR) for n, x in truth(work, t)[0].items()}
        else:
            read = {p.stem: sf.read(p, dtype="float32", always_2d=True) for p in sorted((source / t).glob("*.flac"))}
            level = [{"name": n, "rms_db": round(10 * np.log10((x ** 2).mean() + 1e-9), 1)} for n, (x, _) in read.items()]
            wavs = {n: (torch.from_numpy(read[n][0].T.copy()).mean(0), read[n][1]) for n in transcribe.pick_stems(level)}
        score = transcribe.transcribe(model, wavs, (mix.mean(0), 44100))["score"]
        (out / "notes" / f"{t}.json").write_text(json.dumps({"raw": score["raw"], "notes": score["notes"]}))
        print(f"{t}: transcribed in {time.time() - t0:.0f}s", flush=True)
    (out / "run.json").write_text(json.dumps({"stems": stems or name, "int8": int8, "overlap": overlap, "tracks": tracks}))


# ---------- score ----------
def matched(got: list, want: list, ends: bool = False) -> int:
    """How many notes have one of their own in the score: same pitch, onset within 50 ms (and the end)."""
    left, n = collections.defaultdict(list), 0
    for r in want:
        left[r[2]].append(r)
    for a, b, pitch, *_ in sorted(got):
        near = [r for r in left[pitch] if abs(r[0] - a) <= .05 and (not ends or abs(r[1] - b) <= max(.05, .2 * (r[1] - r[0])))]
        if near:
            left[pitch].remove(min(near, key=lambda r: abs(r[0] - a)))
            n += 1
    return n


def sdr(got: np.ndarray, want: np.ndarray) -> float:
    n = min(len(got), len(want))
    return 10 * np.log10((want[:n] ** 2).sum() / (((got[:n] - want[:n]) ** 2).sum() + 1e-9) + 1e-9)


def measure(work: Path, name: str, t: str) -> dict[str, dict]:
    """{stem: {"count": [in the score, found, right, right with ends, found before cleanup, right before], "sdr"}} of one track."""
    import soxr
    info = json.loads((work / "runs" / name / "run.json").read_text())
    wavs, want = truth(work, t)
    found = json.loads((work / "runs" / name / "notes" / f"{t}.json").read_text())
    out = {}
    for stem in sorted({*want, *found["notes"]} - {"drums"}):
        ref, got, raw = want.get(stem, []), found["notes"].get(stem, []), found["raw"].get(stem, [])
        out[stem] = {"count": np.array([len(ref), len(got), matched(got, ref), matched(got, ref, True), len(raw), matched(raw, ref)]), "real": stem in want}
    if info["stems"] != "true":
        mix = sum(wavs.values())
        read = {}
        for p in (work / "runs" / info["stems"] / "stems" / t).glob("*.flac"):
            x, sr = sf.read(p, dtype="float32", always_2d=True)
            read[p.stem] = soxr.resample(x.mean(1), sr, SR)
        total = sum(read.values())[:len(mix)]
        gain = float(total @ mix[:len(total)] / (mix @ mix))    # the server may have turned all stems down
        for stem in want:
            out.setdefault(stem, {"count": np.zeros(6), "real": True})["sdr"] = sdr(read[stem] / gain, wavs[stem])
    return out


def f1(found, right, want) -> float:
    return 2 * right / (found + want) if found + want else 0.0


def score(work: Path, names: list[str]):
    runs = {n: json.loads((work / "runs" / n / "run.json").read_text())["tracks"] for n in names}
    tracks = [t for t in runs[names[0]] if all(t in x for x in runs.values())]
    with ThreadPoolExecutor(4) as ex:
        got = dict(zip([(n, t) for n in names for t in tracks], ex.map(lambda k: measure(work, *k), [(n, t) for n in names for t in tracks])))
    stems = ["bass", "vocals", "piano", "ac_guitar", "e_guitar", "keys", "strings", "wind", "pitched_perc"]
    for n in names:
        print(f"\n{n}, {len(tracks)} tracks\n{'':14}{'SDR':>6}{'score':>7}{'found':>7}{'prec':>6}{'rec':>6}{'F1':>7}{'+ends':>7}{'F1 before cleanup':>19}")
        rows = {s: [got[n, t][s] for t in tracks if s in got[n, t] and got[n, t][s]["real"]] for s in stems}
        rows["not in song"] = [x for t in tracks for x in got[n, t].values() if not x["real"]]
        rows["all"] = [x for t in tracks for x in got[n, t].values()]
        for label, xs in rows.items():
            if xs:
                ref, found, right, ends, raw, raw_right = sum(x["count"] for x in xs)
                db = [x["sdr"] for x in xs if "sdr" in x]
                print(f"{label:14}{f'{np.mean(db):.1f}' if db else '-':>6}{ref:>7.0f}{found:>7.0f}{right / max(found, 1):>6.2f}{right / max(ref, 1):>6.2f}"
                      f"{f1(found, right, ref):>7.3f}{f1(found, ends, ref):>7.3f}{f1(raw, raw_right, ref):>19.3f}")
    values = {}
    for n in names:
        total = [sum(x["count"] for x in got[n, t].values()) for t in tracks]
        db = [[x["sdr"] for x in got[n, t].values() if "sdr" in x] for t in tracks]
        values[n] = {"F1": [f1(c[1], c[2], c[0]) for c in total], "F1 with ends": [f1(c[1], c[3], c[0]) for c in total],
                     **({"SDR": [np.mean(x) for x in db]} if all(db) else {})}
    for n in names[1:]:
        for what in values[n].keys() & values[names[0]].keys():
            d = np.subtract(values[n][what], values[names[0]][what])
            error = f" ± {d.std(ddof=1) / len(d) ** .5:.3f}" if len(d) > 1 else ""
            print(f"\n{n} - {names[0]}, {what}, mean of tracks: {d.mean():+.3f}{error} ({(d > 0).sum()} of {len(d)} better)", end="")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "checkpoints" / "slakh")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("--stems", help="`true`, or an earlier run whose stems to use instead of separating")
    p.add_argument("--int8", help="a safetensors file, `rtn` or `off`; default: as the server")
    p.add_argument("--overlap", type=float, default=.5)
    p.add_argument("--tracks", default="1-8", help="A-B of 1-20")
    sub.add_parser("score").add_argument("names", nargs="+")
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.work)
    elif a.cmd == "run":
        if a.stems and a.int8:
            ap.error("--int8 is for the separation, which --stems skips")
        first, _, last = a.tracks.partition("-")
        run(a.work, a.name, a.stems, a.int8, a.overlap, [track(i) for i in range(int(first), int(last or first) + 1)])
    else:
        score(a.work, a.names)


if __name__ == "__main__":
    main()
