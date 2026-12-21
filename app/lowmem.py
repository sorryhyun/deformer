"""Low-VRAM inference for DeFormer: decode the K slot latents a few at a time.

The released forward decodes all 12 slots in one batch (sized for 80 GB GPUs).
Results are identical; only peak memory changes.
"""
import os
import types

import torch
import torch.nn.functional as F

from deformer.model.blocks import DeMixBottleneck, PerSlotReadout
from deformer.model.layers import JointAttention

CHUNKS = 4  # split the row axis of every De-Mix attention (and its MLP) into this many pieces


def _demix_step(mods, src, dst):
    """Rows src [n, B, K, L, C] through mods (residual, row-local) -> dst [L', B, K, n, C].

    dst is a slice of the other layout's buffer, so the residual add and the transposed
    store are one write (torch.compile fuses dst.copy_ into the last pointwise kernel).
    """
    n, B, K, L, C = src.shape
    h = src.view(n * B, K * L, C)
    for m in mods:
        h = m(h)
    dst.copy_(h.view(n, B, K, L, C).permute(3, 1, 2, 0, 4))


class LowMemBottleneck(DeMixBottleneck):
    """DeMixBottleneck with the same math, without materializing a relayout per attention.

    The slot streams live in two buffers: A [Fr, B, K, T, C] (time attention rows) and
    B [T, B, K, Fr, C] (frequency attention rows). Each layer reads A in Fr chunks and writes
    time attention into B, then reads B in T chunks and writes frequency attention + MLP (token-wise,
    so it can follow in the same chunk) back into A. Two full-size writes per layer instead of six copies.

    Installed by swapping the loaded instance's class (`make_lowmem`); `step` is replaced by its
    compiled version in `compile_modules`.
    """

    step = staticmethod(_demix_step)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, C, Fr, T] -> per-slot latents [B, K, Fr, T, C]."""
        Bn, _, Fr, T = x.shape
        K, W = self.n_slots, self.width
        h = self.expand(x.permute(0, 2, 3, 1)).view(Bn, Fr, T, K, W)
        a = torch.empty(Fr, Bn, K, T, W, device=x.device, dtype=torch.result_type(h, self.embed))
        torch.add(h.permute(1, 0, 3, 2, 4), self.embed.view(K, 1, W), out=a)
        del h
        b = torch.empty(T, Bn, K, Fr, W, device=x.device, dtype=a.dtype)
        step = self.step
        nf, nt = -(-Fr // CHUNKS), -(-T // CHUNKS)
        for blk in self.blocks:
            for i in range(0, Fr, nf):
                step((blk.time_attn,), a[i:i + nf], b[:, :, :, i:i + nf])
            for i in range(0, T, nt):
                step((blk.freq_attn, blk.mlp), b[i:i + nt], a[:, :, :, i:i + nt])
        del b
        return self.contract(a.permute(1, 2, 0, 3, 4)) * self.affine_scale + self.affine_shift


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


class FA2JointAttention(JointAttention):
    """JointAttention on flash-attention-fp16's fp16 forward (the optional `fa2-sm120` group).

    Same math as upstream with Q, K, V kept in FlashAttention's [B, L, H, D] layout, so the qkv
    view needs no permute. Q, K and V go in as fp16 (the cast of Q and K fuses into the norm + RoPE
    kernel under torch.compile), QK^T and PV are accumulated in fp16, O comes back in bf16.
    """

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        from flash_attn import flash_attn_f16in_func

        B, L, C = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).unbind(2)
        cos, sin = self.rope(ids)
        cos, sin = cos[:, None], sin[:, None]                  # [L, 1, head_dim]
        q = self.rope.rotate(self.q_norm(q), cos, sin)
        k = self.rope.rotate(self.k_norm(k), cos, sin)
        o = flash_attn_f16in_func(q, k, v, s_acc=1)            # [B, L, H, head_dim], bf16
        return self.out(o.reshape(B, L, C))


def enable_fa2(model) -> bool:
    """Put the head-dim-64 attentions on flash-attention-fp16 when its wheel is installed.

    The wheel is built for RTX 50-series cards (sm_120) only; anything else, or DEFORMER_FA2=0,
    keeps F.scaled_dot_product_attention. Returns whether the swap was made.
    """
    if os.environ.get("DEFORMER_FA2", "1") != "1" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] != 12:
        return False
    os.environ.setdefault("FLASH_ATTN_FP16ACC_FWD64", "1")     # the wheel reads it at import
    try:
        from flash_attn import flash_attn_f16in_takes
    except ImportError:
        return False
    probe = torch.empty(1, 1, 1, 64, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        if not flash_attn_f16in_takes(probe, probe, probe):    # a wheel older than 261221
            return False
    n = 0
    for m in model.modules():
        if type(m) is JointAttention and m.head_dim == 64:
            m.__class__ = FA2JointAttention
            n += 1
    print(f"flash-attention-fp16: {n} attention modules on the fp16 forward", flush=True)
    return n > 0


def make_lowmem(model, slot_group: int = 3):
    model._slot_group = slot_group
    model.forward = types.MethodType(_forward_lowmem, model)
    model.bottleneck.__class__ = LowMemBottleneck
    enable_fa2(model)
    return model


def compile_modules(model):
    """torch.compile the hot parts (De-Mix chunk steps, fusions, encoder) with static shapes.

    Compiling whole forward() is avoided: the slot-group / chunk loops would be unrolled into one
    huge graph. Each graph compiles once per distinct chunk shape.
    """
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)
    model.bottleneck.step = torch.compile(_demix_step, dynamic=False)
    for f in model.fusions:
        f.compile(dynamic=False)
    for e in model.encoder:
        e.compile(dynamic=False)
    return model
