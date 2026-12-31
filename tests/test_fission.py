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


def test_same_output_as_upstream(monkeypatch):
    monkeypatch.setattr(separator, "_rotary", separator._rotary)      # put back after the test: `patch` replaces it
    torch.manual_seed(0)
    cfg = separator.SeparatorConfig(stems=1, dim=64, heads=2, bands=16, spectral_dim=16, spectral_heads=2, feature_layers=2,
                                    feature_dim=32, refinement_passes=3, strides=(1, 1))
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
    assert (want - mix / 2).norm() > .01 * mix.norm()       # the model did something
    assert (got - want).norm() / want.norm() < 1e-5


@pytest.mark.parametrize("overlap, passes, seconds", [(0, 1, 3), (0, 1, 30), (.25, 3, 9), (.5, 3, 30), (.5, 3, 12)])
def test_progress_counts_the_chunks(monkeypatch, overlap, passes, seconds):
    class Fake(pipeline.StemSeparator):
        progress, device = None, torch.device("cpu")

        def _separate_chunk(self, chunk):
            assert self.passes == passes
            self.progress()
            return chunk[None] / 4
    model = Fake(torch.nn.Identity(), {("vocals",): torch.nn.Identity()}, ["vocals", "other"], residual="other")
    monkeypatch.setattr(fission, "_model", model)
    wav, calls = torch.randn(2, seconds * fission.SAMPLE_RATE), []
    names, stems = fission.separate(wav, overlap, "cpu", lambda i, n: calls.append((i, n)))
    assert names == ["vocals", "other"]
    torch.testing.assert_close(stems.sum(0), wav)
    assert calls == [(i, len(calls)) for i in range(1, len(calls) + 1)]
