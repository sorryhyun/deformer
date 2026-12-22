"""Decoding, overlap-add and envelopes."""
from types import SimpleNamespace

import av
import numpy as np
import pytest
import soundfile as sf
import torch

SEG = 1000


class FakeModel:
    """Two stems that sum to the input: 0.75 x and 0.25 x."""
    cfg = SimpleNamespace(segment_samples=SEG, sources=["a", "b"])

    def __call__(self, x):
        assert x.shape[-1] == SEG
        return torch.stack([0.75 * x, 0.25 * x], 1)


@pytest.mark.parametrize("overlap", [0, 0.25, 0.5, 0.9])
@pytest.mark.parametrize("n", [1, SEG - 1, SEG, SEG + 1, 3 * SEG, 3 * SEG + 123])
def test_overlap_add_reconstructs(server, overlap, n):
    wav, calls = torch.randn(2, n), []
    out = server.separate(FakeModel(), wav, overlap, lambda i, total: calls.append((i, total)))
    assert out.shape == (2, 2, n)
    torch.testing.assert_close(out[0], 0.75 * wav, atol=1e-5, rtol=0)
    torch.testing.assert_close(out[1], 0.25 * wav, atol=1e-5, rtol=0)
    total = calls[-1][1]
    assert calls == [(i, total) for i in range(1, total + 1)]


@pytest.mark.parametrize("ch", [1, 2])
def test_load_audio_wav(server, tmp_path, ch):
    x = np.random.default_rng(0).uniform(-0.5, 0.5, (4410, ch)).astype(np.float32)
    sf.write(tmp_path / "x.wav", x, 44100, subtype="FLOAT")
    wav, sr = server.load_audio(tmp_path / "x.wav")
    assert sr == 44100
    np.testing.assert_array_equal(wav.numpy(), x.T)


def test_load_audio_falls_back_to_pyav(server, tmp_path):
    """m4a, which libsndfile cannot read; left and right must not be swapped or mixed."""
    sr, n = 48000, 48000
    t = np.arange(n) / sr
    x = np.stack([0.5 * np.sin(2 * np.pi * 440 * t), np.zeros(n)]).astype(np.float32)
    with av.open(str(tmp_path / "x.m4a"), "w") as f:
        st = f.add_stream("aac", rate=sr, layout="stereo")
        for i in range(0, n, 1024):
            fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(x[:, i:i + 1024]), format="fltp", layout="stereo")
            fr.sample_rate, fr.pts = sr, i
            f.mux(st.encode(fr))
        f.mux(st.encode(None))
    wav, got_sr = server.load_audio(tmp_path / "x.m4a")
    assert got_sr == sr and wav.shape[0] == 2 and abs(wav.shape[1] - n) <= 4096
    left, right = wav.pow(2).mean(1).sqrt()
    assert left == pytest.approx(0.5 / 2 ** 0.5, rel=0.1) and right < 0.01


def test_envelope(server):
    x = np.zeros((2, 6000))
    x[1, 3000] = -0.8
    env = server.envelope(x, bins=600)
    assert len(env) == 600 and env[300] == 0.8 and sum(env) == 0.8
    assert len(server.envelope(np.ones((2, 7)), bins=600)) == 600      # shorter than the bins
