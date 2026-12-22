"""Low-VRAM inference for DeFormer: decode the K slot latents a few at a time.

The released forward decodes all 12 slots in one batch (sized for 80 GB GPUs).
Results are identical; only peak memory changes.
"""
import inspect
import os
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from deformer.model.blocks import DeMixBottleneck, PerSlotReadout
from deformer.model.layers import JointAttention

CHUNKS = 4  # split the row axis of every De-Mix attention (and its MLP) into this many pieces

# Autocast dtype of the body (upstream: bf16) and the int8 linears' input/output dtype. fp16 has the same
# size and speed with 3 more mantissa bits: stems 60 dB SNR from an fp32 pass instead of 44 (int8 off).
# Its range is smaller (65504); full-scale noise, square waves, DC and a sine at 4x full scale all stay finite.
BODY_DTYPE = torch.float16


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


def _body_autocast(self, x: torch.Tensor):
    """Upstream's autocast between the STFT and the iSTFT, in BODY_DTYPE instead of bf16."""
    return torch.autocast(x.device.type, dtype=BODY_DTYPE, enabled=x.is_cuda)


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


# Keyword arguments of flash_attn_f16in_func beyond s_acc: enable_fa2 sets out_dtype on a wheel that takes it.
FA2_KW = {}


class FA2JointAttention(JointAttention):
    """JointAttention on flash-attention-fp16's fp16 forward (the optional `fa2-sm120` group).

    Same math as upstream with Q, K, V kept in FlashAttention's [B, L, H, D] layout, so the qkv
    view needs no permute. Q, K and V go in as fp16 (the cast of Q and K fuses into the norm + RoPE
    kernel under torch.compile), QK^T and PV are accumulated in fp16, O comes back in BODY_DTYPE (in
    bf16 from a wheel older than 261222).
    """

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        from flash_attn import flash_attn_f16in_func

        B, L, C = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).unbind(2)
        cos, sin = self.rope(ids)
        cos, sin = cos[:, None], sin[:, None]                  # [L, 1, head_dim]
        q = self.rope.rotate(self.q_norm(q), cos, sin)
        k = self.rope.rotate(self.k_norm(k), cos, sin)
        o = flash_attn_f16in_func(q, k, v, s_acc=1, **FA2_KW)  # [B, L, H, head_dim]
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
        from flash_attn import flash_attn_f16in_func, flash_attn_f16in_takes
    except ImportError:
        return False
    probe = torch.empty(1, 1, 1, 64, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        if not flash_attn_f16in_takes(probe, probe, probe):    # a wheel older than 261221
            return False
    if "out_dtype" in inspect.signature(flash_attn_f16in_func).parameters:
        FA2_KW["out_dtype"] = BODY_DTYPE
    n = 0
    for m in model.modules():
        if type(m) is JointAttention and m.head_dim == 64:
            m.__class__ = FA2JointAttention
            n += 1
    print(f"flash-attention-fp16: {n} attention modules on the fp16 forward", flush=True)
    return n > 0


@torch.library.custom_op("deformer::int8_linear", mutates_args=())
def _int8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                 group: int, gelu: bool) -> torch.Tensor:
    """comfy-kitchen's int8_linear as a torch.library op, so torch.compile keeps it in the graph.

    `gelu` applies a (tanh) GELU to x first, inside the quantizer kernel when group is 256.
    """
    from comfy_kitchen.backends import cuda as ck
    return ck.int8_linear(x, weight, scale, bias, out_dtype=BODY_DTYPE,
                          convrot=group > 0, convrot_groupsize=group or 256,
                          input_act="gelu_tanh" if gelu else None)


@_int8_linear.register_fake
def _(x, weight, scale, bias, group, gelu):
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=BODY_DTYPE)


class Int8Linear(torch.nn.Module):
    """W8A8 replacement for an nn.Linear (comfy-kitchen, the optional `int8` group).

    Weights are quantized per output channel at load; activations per token at run time. With
    `group` > 0 both sides are first rotated by a block-diagonal Hadamard of that size (ConvRot),
    which spreads outlier channels before quantization; the rotation cancels in the product.
    The input is cast to BODY_DTYPE first, as autocast would for the nn.Linear; so is the output.
    `gelu` folds the GELU in front of the linear into its quantizer.
    """

    def __init__(self, lin: torch.nn.Linear, group: int = 0, q: torch.Tensor = None, s: torch.Tensor = None,
                 gelu: bool = False):
        super().__init__()
        if q is None:                                          # round-to-nearest from the fp32 weight
            from comfy_kitchen.backends import cuda as ck
            w = lin.weight.detach().float()
            q, s = ck.quantize_int8_convrot_weight(w, group) if group else ck.quantize_int8_rowwise(w)
        else:                                                  # offline codes (already rotated when group > 0)
            assert q.shape == lin.weight.shape and q.dtype == torch.int8, (q.shape, lin.weight.shape)
            q, s = q.to(lin.weight.device), s.to(lin.weight.device)
        self.group, self.gelu = group, gelu
        self.register_buffer("weight", q.contiguous())
        self.register_buffer("scale", s.reshape(-1).float().contiguous())
        self.register_buffer("bias", lin.bias.detach().to(BODY_DTYPE).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.deformer.int8_linear(x.to(BODY_DTYPE), self.weight, self.scale, self.bias,
                                              self.group, self.gelu)

    def extra_repr(self) -> str:
        return f"in={self.weight.shape[1]}, out={self.weight.shape[0]}, convrot={self.group}, gelu={self.gelu}"


# ConvRot group per De-Mix linear (0: plain per-token int8). Only 256 has a kernel that rotates and quantizes
# in one pass; smaller groups run a separate rotation matmul first. It needs an input width divisible by 256,
# which DeFormer-M's 768 (qkv, fc1) and 3072 (fc2) are.
INT8_PLAN = {"qkv": 256, "out": 0, "fc1": 256, "fc2": 256}


def _load_int8_weights(path) -> dict:
    """{module path: (int8 codes, fp32 scale, ConvRot group)} from the offline GPTQ safetensors."""
    import json
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        groups = json.loads(f.metadata()["convrot_groups"])
        return {m: (f.get_tensor(f"{m}.weight"), f.get_tensor(f"{m}.weight_scale"), g) for m, g in groups.items()}


def enable_int8(model, plan: dict = None, weights=None) -> bool:
    """Put the De-Mix linears (qkv, out, fc1, fc2 of every block) on comfy-kitchen's int8 GEMM.

    `weights`: the offline GPTQ safetensors (sorryhyun/deformer-m-int8-gptq). When it exists, and
    DEFORMER_INT8_GPTQ is not `0`, its codes, scales and ConvRot groups are used as they are. Otherwise
    the weights are quantized at load by round-to-nearest with `plan`'s groups.

    On when the optional `int8` group is installed, unless DEFORMER_INT8=0. Unlike the other patches
    here it is not exact: on two songs the stems are 51-53 dB SNR from an fp32 pass (round-to-nearest
    48-49), where the fp16 path without int8 is 60-61 dB.
    Everything outside the De-Mix blocks stays in BODY_DTYPE. Returns whether the swap was made.
    """
    if os.environ.get("DEFORMER_INT8", "1") != "1" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] < 8:
        return False
    try:
        import comfy_kitchen.backends.cuda  # noqa: F401
    except ImportError:
        return False
    plan = {**INT8_PLAN, **(plan or {})}
    if isinstance(model.bottleneck.blocks[0].mlp.mlp[0], Int8Linear):
        return True                                            # already swapped (codes would be requantized)
    offline = None
    if weights is not None and Path(weights).exists() and os.environ.get("DEFORMER_INT8_GPTQ", "1") == "1":
        offline = _load_int8_weights(weights)

    def swap(path, lin, kind, gelu=False):
        q, s, g = offline[path] if offline else (None, None, plan[kind])
        return Int8Linear(lin, g, q, s, gelu=gelu)

    n = 0
    for i, blk in enumerate(model.bottleneck.blocks):
        b = f"bottleneck.blocks.{i}"
        for tag, ra in (("time_attn", blk.time_attn), ("freq_attn", blk.freq_attn)):
            ra.attn.qkv = swap(f"{b}.{tag}.attn.qkv", ra.attn.qkv, "qkv")
            ra.attn.out = swap(f"{b}.{tag}.attn.out", ra.attn.out, "out")
            n += 2
        ff = blk.mlp.mlp                                       # Linear -> GELU -> Linear
        ff[0] = swap(f"{b}.mlp.mlp.0", ff[0], "fc1")
        ff[2] = swap(f"{b}.mlp.mlp.2", ff[2], "fc2", gelu=True)
        ff[1] = torch.nn.Identity()                            # fc2's quantizer applies the GELU
        n += 2
    torch.cuda.empty_cache()
    src = f"GPTQ weights from {Path(weights).name}" if offline else f"quantized at load, {plan}"
    print(f"comfy-kitchen int8: {n} De-Mix linears ({src})", flush=True)
    return True


def make_lowmem(model, slot_group: int = 3, int8_weights=None):
    model._slot_group = slot_group
    model.forward = types.MethodType(_forward_lowmem, model)
    model._body_autocast = types.MethodType(_body_autocast, model)
    model.bottleneck.__class__ = LowMemBottleneck
    enable_fa2(model)
    enable_int8(model, weights=int8_weights)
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
