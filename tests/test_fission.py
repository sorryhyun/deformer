"""app/fission.py against the upstream forward it replaces, on a small random model (fp32, CPU)."""
import copy
import sys

import pytest
import torch

import fission

if not (fission.SOURCE / "stem_fission").exists():
    pytest.skip("Stem Fission is not installed", allow_module_level=True)
sys.path.append(str(fission.SOURCE))
from stem_fission import pipeline, separator  # noqa: E402


@pytest.mark.parametrize("extra", [{"refinement_passes": 3}, {"value_gain": True, "band_bias": True}], ids=["v1-Large", "dereverb"])
def test_same_output_as_upstream(monkeypatch, extra):
    monkeypatch.setattr(separator, "_rotary", separator._rotary)      # put back after the test: `patch` replaces it
    torch.manual_seed(0)
    cfg = separator.SeparatorConfig(stems=1, dim=64, heads=2, bands=16, spectral_dim=16, spectral_heads=2, feature_layers=2,
                                    feature_dim=32, strides=(1, 1), **extra)
    upstream = separator.Separator(cfg).eval()
    mix, features = torch.randn(1, 2, 22050) * .1, torch.randn(1, 51, 2, 32)
    with torch.no_grad():
        for p in upstream.parameters():       # some start at 0
            p.add_(torch.randn_like(p) * .02)
        ours = copy.deepcopy(upstream)
        want = upstream(mix, features, 3)
        fission.patch([ours], None)
        got = ours(mix, features, 3)
    assert type(ours.layers[0].time.attention) is not type(upstream.layers[0].time.attention)
    assert min((want - mix / 2).norm(), want.norm()) > .01 * mix.norm()       # the model did something
    assert (got - want).norm() / want.norm() < 1e-5


class FloatFused(torch.nn.Module):
    """What int8_linear.FusedInt8Linear computes, without the quantization (and without comfy-kitchen or a GPU)."""

    def __init__(self, lin, norm=None, codes=None):
        super().__init__()
        assert codes is None
        self.lin, self.norm = lin, norm

    def forward(self, x, residual=None):
        F = torch.nn.functional
        y = self.lin(F.gelu(x) if self.norm is None else F.rms_norm(x, x.shape[-1:], self.norm, 1e-24))
        return y if residual is None else y + residual


def test_int8_blocks_same_math_as_upstream(monkeypatch):
    monkeypatch.setattr(separator, "_rotary", separator._rotary)
    monkeypatch.setattr(fission, "FusedInt8Linear", FloatFused)
    torch.manual_seed(0)
    cfg = separator.SeparatorConfig(stems=1, dim=64, heads=2, bands=16, spectral_dim=16, spectral_heads=2, feature_layers=2,
                                    feature_dim=32, strides=(1, 1), refinement_passes=3)
    upstream = separator.Separator(cfg).eval()
    mix, features = torch.randn(1, 2, 22050) * .1, torch.randn(1, 51, 2, 32)
    with torch.no_grad():
        for p in upstream.parameters():
            p.add_(torch.randn_like(p) * .02)
        ours = copy.deepcopy(upstream)
        want = upstream(mix, features, 1)
        fission.patch([ours], None)
        fission.enable_int8({("vocals",): ours}, None)
        got = ours(mix, features, 1)
    blocks = [b for layer in ours.layers for b in (layer.time, layer.band)]
    assert len({type(b) for b in blocks}) == len({type(b.attention) for b in blocks}) == 1      # see enable_int8
    assert all(isinstance(m, FloatFused) for b in blocks for m in (b.fc1, b.fc2, b.attention.qkv))
    assert (got - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("quality, passes, seconds", [("medium", 1, 3), ("medium", 1, 30), ("high", 3, 9), ("highest", 3, 30), ("highest", 3, 12)])
def test_progress_counts_the_chunks(monkeypatch, quality, passes, seconds):
    class Fake(pipeline.StemSeparator):
        progress, device = None, torch.device("cpu")

        def _separate_chunk(self, chunk):
            assert self.passes == passes
            self.progress()
            return chunk[None] / 4
    model = Fake(torch.nn.Identity(), {("vocals",): torch.nn.Identity()}, ["vocals", "other"], residual="other")
    monkeypatch.setitem(fission._models, "v1-Large", model)
    monkeypatch.setattr(fission, "QUALITY", quality)
    wav, calls = torch.randn(2, seconds * fission.SAMPLE_RATE), []
    names, stems = fission.separate(wav, "cpu", lambda i, n: calls.append((i, n)))
    assert names == ["vocals", "other"]
    torch.testing.assert_close(stems.sum(0), wav)
    assert calls == [(i, len(calls)) for i in range(1, len(calls) + 1)]


@pytest.mark.parametrize("seconds", [3, 8, 9, 30])
def test_dereverb_progress(monkeypatch, seconds):
    class Fake(pipeline.StemSeparator):
        progress, device = None, torch.device("cpu")

        def _separate_chunk(self, chunk):
            self.progress()
            return chunk[None] / 4
    model = Fake(torch.nn.Identity(), {("vocals",): torch.nn.Identity()}, ["vocals", "reverb"], residual="reverb", extend_edges=False)
    monkeypatch.setitem(fission._models, "dereverb-v1-Large", model)
    wav, calls = torch.randn(2, seconds * fission.SAMPLE_RATE), []
    names, stems = fission.dereverb(wav, "cpu", lambda i, n: calls.append((i, n)))
    assert names == ["vocals", "reverb"]
    torch.testing.assert_close(stems.sum(0), wav)
    assert calls == [(i, len(calls)) for i in range(1, len(calls) + 1)]
