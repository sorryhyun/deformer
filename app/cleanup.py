"""Corrections to the transcriber's notes that need no model: rows of [start, end, pitch, instrument] in, the same out.

MuScriptor writes some notes twice, as two instruments, and writes a held note as a run of short ones. The stems are
used at their own sample rate here, not at the transcriber's 16 kHz: half of what tells a new stroke is above it.
"""
import math
from collections import Counter, defaultdict

import torch

DOUBLE = .05                   # seconds between the starts of one note written as two instruments
ONE_INSTRUMENT = {"bass"}      # stems played by one instrument at a time, whatever the model calls it
HELD = {"ac_guitar", "e_guitar"}   # stems whose runs of one pitch are checked for strokes; the thresholds were set on these
TOUCHING = .015                # seconds between two notes of a run
RISE, ATTACK = 3, 2            # dB: under both, nothing was struck (see `join_held`)


def merge_doubles(stem: str, rows: list[list]) -> list[list]:
    """One note where the model wrote the same one for several of the stem's instruments; the stem's commonest one keeps it."""
    if stem == "drums":
        return sorted(rows)
    count = Counter(r[3] for r in rows)
    out, last = [], {}                                      # pitch -> its latest note
    for start, end, pitch, instrument in sorted(rows):
        if stem in ONE_INSTRUMENT:
            instrument = count.most_common(1)[0][0]
        prev = last.get(pitch)
        if prev and start - prev[0] < DOUBLE:
            prev[1] = max(prev[1], end)
            prev[3] = max(prev[3], instrument, key=lambda i: count[i])
            continue
        if prev and prev[3] == instrument:                  # now of one instrument: they cannot overlap
            prev[1] = min(prev[1], start)
        last[pitch] = [start, end, pitch, instrument]
        out.append(last[pitch])
    return out


def join_held(rows: list[list], wav: torch.Tensor, sr: int) -> list[list]:
    """Runs of one pitch without a gap, joined where the stem (mono) shows no new stroke.

    A stroke shows as a rise of the pitch's harmonics, or, on a string that still rings, as a short rise over the whole
    spectrum. On three guitar stems of two songs, 3-4% of the notes that start anew over ringing ones show neither, and
    45-58% of the moments inside a long note do: it leaves notes apart rather than join two strokes.
    """
    hop, long, short = sr // 100, 4096, 1024                # 10 ms; for the harmonics; for the attacks
    if len(wav) < sr:
        return rows

    def power(n):
        return torch.stft(wav, n, hop, window=torch.hann_window(n), return_complex=True).abs().square()
    spec, fine = power(long), power(short)
    f = torch.arange(len(fine)) * sr / short
    edges = [200 * 2 ** (k / 2) for k in range(14)]
    bands = torch.stack([10 * torch.log10(fine[(f >= a) & (f < b)].sum(0) + 1e-9) for a, b in zip(edges, edges[1:]) if a < sr / 2 - sr / short])
    bands = bands.clamp(min=bands.amax() - 70)
    rises = (bands[:, 3:] - bands[:, :-3]).mean(0)          # over 30 ms
    level = {}

    def struck(start, pitch):
        i = round(start * sr / hop)
        if not 12 <= i < spec.shape[1] - 14:
            return True
        if pitch not in level:
            f0 = 440 * 2 ** ((pitch - 69) / 12) * long / sr
            level[pitch] = 10 * torch.log10(sum(spec[int(f0 * h * .985):math.ceil(f0 * h * 1.015) + 1].amax(0) for h in range(1, 9)) + 1e-9)
        e = level[pitch]
        return bool(e[i - 1:i + 12].max() - e[i - 9:i - 3].min() >= RISE or rises[i - 6:i + 4].max() >= ATTACK)
    out, runs = [], defaultdict(list)
    for r in sorted(rows):
        run = runs[r[2], r[3]]
        if run and r[0] - run[-1][1] < TOUCHING and not struck(r[0], r[2]):
            run[-1][1] = max(run[-1][1], r[1])
        else:
            run.append(list(r))
            out.append(run[-1])
    return out


def clean(stem: str, rows: list[list], wav: torch.Tensor, sr: int) -> list[list]:
    rows = merge_doubles(stem, rows)
    return join_held(rows, wav, sr) if stem in HELD else rows


def level(wav: torch.Tensor, sr: int) -> float:
    """dB of a stem's loud parts (95th percentile of 100 ms): what its notes at `transcribe.LOUD` sound like."""
    w = sr // 10
    if len(wav) < w:
        return -90.0
    return round(10 * math.log10(wav[:len(wav) // w * w].view(-1, w).square().mean(1).quantile(.95).item() + 1e-9), 1)
