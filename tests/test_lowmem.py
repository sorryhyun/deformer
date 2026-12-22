"""app/lowmem.py against the upstream forward it replaces, on a small random model (fp32, CPU)."""
import copy

import pytest
import torch

import lowmem
from deformer.model import DeFormer, DeFormerConfig


@pytest.fixture(scope="module")
def reference():
    """(upstream model, mix, its stems)"""
    torch.manual_seed(0)
    cfg = DeFormerConfig(segment_samples=22050, nfft=1024, dims=[4, 16, 32], slot_width=64, n_demix_layers=2)
    model, mix = DeFormer(cfg).eval(), torch.randn(2, 2, 22050) * 0.1
    with torch.no_grad():
        for p in model.parameters():      # some start at 0 (affine_shift), which would hide a dropped term
            p.add_(torch.randn_like(p) * 0.02)
        return model, mix, model(mix)


@pytest.mark.parametrize("slot_group", [1, 4, 5, 12])      # 5: the last group is smaller
def test_same_output_as_upstream(reference, slot_group):
    upstream, mix, want = reference
    model = lowmem.make_lowmem(copy.deepcopy(upstream), slot_group=slot_group)
    assert isinstance(model.bottleneck, lowmem.LowMemBottleneck)
    with torch.no_grad():
        got = model(mix)
    assert got.shape == want.shape == (2, 12, 2, 22050)
    assert (got - want).norm() / want.norm() < 1e-5
