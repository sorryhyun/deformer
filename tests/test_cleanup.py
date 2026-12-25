"""app/cleanup.py, and what transcribe.finish makes of the model's notes."""
import io

import cleanup
import pytest
import torch
import transcribe

SR = 44100


def test_a_note_written_twice_is_one():
    rows = [[0, 1, 40, "electric_bass"], [.02, 1.2, 40, "acoustic_bass"], [2, 3, 40, "electric_bass"], [2.5, 3, 40, "acoustic_bass"]]
    assert cleanup.merge_doubles("bass", rows) == [[0, 1.2, 40, "electric_bass"], [2, 2.5, 40, "electric_bass"], [2.5, 3, 40, "electric_bass"]]
    # keys may be two instruments: only what is doubled goes, to the commoner one
    rows = [[0, 1, 60, "organ"], [0, 1, 60, "synth_pad"], [0, 1, 64, "synth_pad"], [2, 3, 60, "synth_pad"], [2.5, 3, 60, "organ"]]
    assert cleanup.merge_doubles("keys", rows) == [[0, 1, 60, "synth_pad"], [0, 1, 64, "synth_pad"], [2, 3, 60, "synth_pad"], [2.5, 3, 60, "organ"]]
    drums = [[0, .01, 36, "drums"], [.03, .04, 36, "drums"]]
    assert cleanup.merge_doubles("drums", drums) == drums


def plucks(starts, pitch=52, seconds=3):
    """A string struck at `starts`: harmonics that decay, and the pick's noise."""
    t, out = torch.arange(seconds * SR) / SR, torch.zeros(seconds * SR)
    noise = torch.randn(seconds * SR, generator=torch.Generator().manual_seed(0))
    for a, b in zip(starts, [*starts[1:], seconds]):
        s = t - a
        on = (s >= 0) & (t < b)
        f = 440 * 2 ** ((pitch - 69) / 12)
        out += on * torch.exp(-s.clamp(min=0) * 1.5) * sum(torch.sin(2 * torch.pi * f * h * s) / h for h in range(1, 9)) * .2
        out += on * torch.exp(-s.clamp(min=0) * 150) * noise * .1
    return out + noise * 1e-4


def test_only_a_held_note_is_joined():
    run = [[.5, 1, 52, "acoustic_guitar"], [1, 1.5, 52, "acoustic_guitar"], [1.5, 2, 52, "acoustic_guitar"]]
    assert cleanup.clean("ac_guitar", run, plucks([.5]), SR) == [[.5, 2, 52, "acoustic_guitar"]]
    assert cleanup.clean("ac_guitar", run, plucks([.5, 1, 1.5]), SR) == run
    assert cleanup.clean("ac_guitar", run, plucks([.5, 1.5]), SR) == [[.5, 1.5, 52, "acoustic_guitar"], run[2]]
    assert cleanup.clean("vocals", run, plucks([.5]), SR) == run     # a syllable is no stroke
    apart = [run[0], [1.1, 1.5, 52, "acoustic_guitar"]]
    assert cleanup.clean("ac_guitar", apart, plucks([.5]), SR) == apart
    assert cleanup.clean("ac_guitar", run, torch.zeros(100), SR) == run


def test_finish(monkeypatch):
    mido = pytest.importorskip("mido")
    beats = pytest.importorskip("muscriptor.utils.beats")
    seen = []

    def no_beat(wav, sr, device):
        seen.append((wav.shape, sr))
        raise beats.BeatDetectionError("none")
    monkeypatch.setattr(beats, "detect_grid", no_beat)
    raw = {"ac_guitar": [[.5, 1, 52, "acoustic_guitar"], [1, 2, 52, "acoustic_guitar"]], "bass": [[.5, 2, 40, "electric_bass"], [.5, 2, 40, "acoustic_bass"]]}
    loud, soft = plucks([.5], 40), plucks([.5]) * .1
    out = transcribe.finish(raw, {"acoustic_guitar": 24, "electric_bass": 33, "acoustic_bass": 32}, {"ac_guitar": (soft, SR), "bass": (loud, SR)},
                            (loud + soft, SR), "cpu")
    assert seen == [((1, 3 * SR), SR)]                      # the mix is not resampled
    assert [x[:3] for x in out["notes"]["ac_guitar"]] == [[.5, 2, 52]] and [x[:3] for x in out["notes"]["bass"]] == [[.5, 2, 40]]
    assert out["score"]["raw"] == raw
    volumes = lambda name: {t.name: m.value for t in mido.MidiFile(file=io.BytesIO(out["midi"][name])).tracks for m in t if m.type == "control_change"}
    assert volumes("ac_guitar") == {}
    assert volumes("all")["electric bass"] == 100 and 28 <= volumes("all")["acoustic guitar"] <= 35     # -20 dB
