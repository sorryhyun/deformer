"""Low-VRAM inference for DeFormer: decode the K slot latents a few at a time.

The released forward decodes all 12 slots in one batch (sized for 80 GB GPUs).
Results are identical; only peak memory changes.
"""
import types

import torch
import torch.nn.functional as F

from deformer.model.blocks import AxialJointBlock, PerSlotReadout

CHUNKS = 4  # split the batch axes of every De-Mix layer into this many pieces


def _chunked(fn, x, n):
    """Apply fn to x split along dim 0 (rows are independent), writing into one output buffer."""
    out = torch.empty_like(x)
    for i in range(0, x.shape[0], n):
        out[i:i + n] = fn(x[i:i + n])
    return out


def _axial_forward_lowmem(self, x):
    """Same as AxialJointBlock.forward, with attention rows and MLP tokens processed in chunks."""
    B, K, Fr, T, C = x.shape
    h = x.permute(0, 2, 1, 3, 4).reshape(B * Fr, K * T, C)
    h = _chunked(self.time_attn, h, -(-h.shape[0] // CHUNKS))
    x = h.view(B, Fr, K, T, C).permute(0, 2, 1, 3, 4)
    h = x.permute(0, 3, 1, 2, 4).reshape(B * T, K * Fr, C)
    h = _chunked(self.freq_attn, h, -(-h.shape[0] // CHUNKS))
    x = h.view(B, T, K, Fr, C).permute(0, 2, 3, 1, 4)
    flat = x.reshape(-1, C)
    return _chunked(self.mlp, flat, -(-flat.shape[0] // CHUNKS)).view(x.shape)


def _decode_group(self, x, levels, k0):
    """Shared decoder on slots [k0, k0+g) of one item: x [g, C, Fr, T] -> [g, 2C, F, T]."""
    g = x.shape[0]
    for fusion, upsample, (skip, sizes, sizes_in) in zip(self.fusions, self.upsamplers, reversed(levels)):
        x = fusion(x, skip.expand(g, *skip.shape[1:]))
        if isinstance(upsample, PerSlotReadout):
            x = torch.cat([upsample.slots[k0 + j](x[j:j + 1], sizes, sizes_in) for j in range(g)], 0)
        else:
            x = upsample(x, sizes, sizes_in)
    return x


def _forward_lowmem(self, mix: torch.Tensor, additivity_mask=None):
    assert additivity_mask is None
    B, _, L = mix.shape
    assert L == self.cfg.segment_samples
    spec = self._stft(F.pad(mix, (0, self.cfg.stft_padding())))
    g = self._slot_group
    outs = []
    with self._body_autocast(spec):
        latent, levels = self._encode(spec)
        slots = self.bottleneck(latent)                       # [B, K, Fr, T, C]
        del latent
        for b in range(B):
            lv = [(s[b:b + 1], a, c) for s, a, c in levels]
            for k in range(0, self.n_slots, g):
                x = slots[b, k:k + g].permute(0, 3, 1, 2)       # [g, C, Fr, T]
                outs.append(_decode_group(self, x, lv, k))
    stems_spec = torch.cat(outs, 0)                            # [B*K, 2C, F, T]
    return self._istft(stems_spec, B)[..., :L]


def make_lowmem(model, slot_group: int = 3):
    model._slot_group = slot_group
    model.forward = types.MethodType(_forward_lowmem, model)
    for mod in model.modules():
        if isinstance(mod, AxialJointBlock):
            mod.forward = types.MethodType(_axial_forward_lowmem, mod)
    return model


def compile_modules(model):
    """torch.compile the hot submodules (De-Mix attention/MLP, fusions, encoder) with static shapes.

    Compiling whole forward() is avoided: the slot-group / chunk loops would be unrolled into one
    huge graph. Per-module graphs compile once per distinct chunk shape.
    """
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)
    for mod in model.modules():
        if isinstance(mod, AxialJointBlock):
            for sub in (mod.time_attn, mod.freq_attn, mod.mlp):
                sub.compile(dynamic=False)
    for f in model.fusions:
        f.compile(dynamic=False)
    for e in model.encoder:
        e.compile(dynamic=False)
    return model
