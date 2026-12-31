"""Optional W8A8 linears for the De-Mix blocks and Stem Fission (`FusedInt8Linear`), on comfy-kitchen's int8 GEMM (the `int8` group)."""
import os
from pathlib import Path
from typing import Optional

import torch


@torch.library.custom_op("deformer::int8_linear", mutates_args=())
def _int8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                 group: int, gelu: bool) -> torch.Tensor:
    """comfy-kitchen's int8_linear as a torch.library op, so torch.compile keeps it in the graph.

    `gelu` applies a (tanh) GELU to x first, inside the quantizer kernel when group is 256.
    The output has the bias's dtype.
    """
    from comfy_kitchen.backends import cuda as ck
    return ck.int8_linear(x, weight, scale, bias, out_dtype=bias.dtype,
                          convrot=group > 0, convrot_groupsize=group or 256,
                          input_act="gelu_tanh" if gelu else None)


@_int8_linear.register_fake
def _(x, weight, scale, bias, group, gelu):
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=bias.dtype)


@torch.library.custom_op("deformer::int8_fused", mutates_args=())
def _int8_fused(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bias: Optional[torch.Tensor], act: str,
                norm: Optional[torch.Tensor], residual: Optional[torch.Tensor], ones: Optional[torch.Tensor]) -> torch.Tensor:
    """ConvRot-256 int8_linear with its neighbours in the same kernels: `act` before it ("gelu_tanh", or "rms_norm" with the
    weight `norm` and Stem Fission's eps) and `residual` added to its output (`ones`: comfy-kitchen's scale for it)."""
    from comfy_kitchen.backends import cuda as ck
    return ck.int8_linear(x, weight, scale, bias, out_dtype=x.dtype, convrot=True, convrot_groupsize=256, input_act=act,
                          input_act_weight=norm, input_act_eps=1e-24 if act == "rms_norm" else 0.0,
                          residual=residual, residual_scale=ones)


@_int8_fused.register_fake
def _(x, weight, scale, bias, act, norm, residual, ones):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


class FusedInt8Linear(torch.nn.Module):
    """W8A8 ConvRot-256 replacement for "RMSNorm, nn.Linear" (`norm`: its weight) or "GELU, nn.Linear, + residual"."""

    def __init__(self, lin: torch.nn.Linear, norm: torch.Tensor = None, codes: tuple[torch.Tensor, torch.Tensor] = None):
        super().__init__()
        w = lin.weight.detach()
        if codes is None:
            from comfy_kitchen.backends import cuda as ck
            codes = ck.quantize_int8_convrot_weight(w.float(), 256)
        q, s = (c.to(w.device) for c in codes)
        assert q.shape == w.shape and q.dtype == torch.int8, (q.shape, w.shape)
        self.act = "gelu_tanh" if norm is None else "rms_norm"
        self.register_buffer("weight", q.contiguous())
        self.register_buffer("scale", s.reshape(-1).float().contiguous())
        self.register_buffer("bias", None if lin.bias is None else lin.bias.detach().contiguous())
        self.register_buffer("norm", None if norm is None else norm.detach().contiguous())
        self.register_buffer("ones", torch.ones(w.shape[0], dtype=w.dtype, device=w.device) if norm is None else None)

    def forward(self, x: torch.Tensor, residual: torch.Tensor = None) -> torch.Tensor:
        return torch.ops.deformer.int8_fused(x, self.weight, self.scale, self.bias, self.act, self.norm, residual,
                                             None if residual is None else self.ones)


class Int8Linear(torch.nn.Module):
    """W8A8 replacement for an nn.Linear (comfy-kitchen, the optional `int8` group).

    Weights are quantized per output channel at load; activations per token at run time. With
    `group` > 0 both sides are first rotated by a block-diagonal Hadamard of that size (ConvRot),
    which spreads outlier channels before quantization; the rotation cancels in the product.
    The input is cast to `dtype` first, as autocast would for the nn.Linear; so is the output.
    `gelu` folds the GELU in front of the linear into its quantizer.
    """

    def __init__(self, lin: torch.nn.Linear, dtype: torch.dtype, group: int = 0, q: torch.Tensor = None,
                 s: torch.Tensor = None, gelu: bool = False):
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
        self.register_buffer("bias", lin.bias.detach().to(dtype).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.deformer.int8_linear(x.to(self.bias.dtype), self.weight, self.scale, self.bias,
                                              self.group, self.gelu)

    def extra_repr(self) -> str:
        return f"in={self.weight.shape[1]}, out={self.weight.shape[0]}, convrot={self.group}, gelu={self.gelu}"


# ConvRot group per De-Mix linear (0: plain per-token int8). Only 256 has a kernel that rotates and quantizes
# in one pass; smaller groups run a separate rotation matmul first. It needs an input width divisible by 256,
# which DeFormer-M's 768 (qkv, fc1) and 3072 (fc2) are.
INT8_PLAN = {"qkv": 256, "out": 0, "fc1": 256, "fc2": 256}

# Blocks whose MLP (fc1, GELU, fc2) stays in the body's dtype. The late MLPs lose the most to int8: leaving these
# four out gains 0.9 dB SNR (31 segments of four songs) for 6% more time per segment.
FLOAT_MLP_BLOCKS = frozenset({8, 9, 10, 11})

# Attention linears that stay in the body's dtype in every block. int8 saves little time on `out`: without it the
# stems are 1.1 dB SNR closer to the fp16 path (22 segments) for 2% more time.
FLOAT_ATTN = frozenset({"out"})


def _load_int8_weights(path) -> dict:
    """{module path: (int8 codes, fp32 scale, ConvRot group)} from the offline GPTQ safetensors."""
    import json
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        groups = json.loads(f.metadata()["convrot_groups"])
        return {m: (f.get_tensor(f"{m}.weight"), f.get_tensor(f"{m}.weight_scale"), g) for m, g in groups.items()}


def int8_available() -> bool:
    if os.environ.get("DEFORMER_INT8", "1") != "1" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] < 8:
        return False
    try:
        from comfy_kitchen.backends import cuda as ck
    except ImportError:
        return False
    if not ck._EXT_AVAILABLE:   # it imports even when its native library does not load
        print("comfy-kitchen's CUDA library did not load; the linears stay in fp16", flush=True)
        return False
    return True


def enable_int8(model, dtype: torch.dtype, plan: dict = None, weights=None) -> bool:
    """Put the De-Mix linears (qkv, out, fc1, fc2) on comfy-kitchen's int8 GEMM, except what
    FLOAT_ATTN and FLOAT_MLP_BLOCKS keep in the body's dtype.

    `weights`: the offline GPTQ safetensors (sorryhyun/deformer-m-int8-gptq). When it exists, and
    DEFORMER_INT8_GPTQ is not `0`, its codes, scales and ConvRot groups are used as they are. Otherwise
    the weights are quantized at load by round-to-nearest with `plan`'s groups.

    On when the optional `int8` group is installed, unless DEFORMER_INT8=0. Unlike the other patches
    here it is not exact: on four songs the stems are 47-54 dB SNR from an fp32 pass, where the fp16 path
    without int8 is 58-61 dB (measured with `out` in int8 too). Everything else stays in `dtype`, the body's
    autocast dtype. Returns whether the swap was made.
    """
    if not int8_available():
        return False
    plan = {**INT8_PLAN, **(plan or {})}
    if isinstance(model.bottleneck.blocks[0].mlp.mlp[0], Int8Linear):
        return True                                            # already swapped (codes would be requantized)
    offline = None
    if weights is not None and Path(weights).exists() and os.environ.get("DEFORMER_INT8_GPTQ", "1") == "1":
        offline = _load_int8_weights(weights)

    def swap(path, lin, kind, gelu=False):
        q, s, g = offline[path] if offline else (None, None, plan[kind])
        return Int8Linear(lin, dtype, g, q, s, gelu=gelu)

    n = 0
    for i, blk in enumerate(model.bottleneck.blocks):
        b = f"bottleneck.blocks.{i}"
        for tag, ra in (("time_attn", blk.time_attn), ("freq_attn", blk.freq_attn)):
            for kind in ("qkv", "out"):
                if kind not in FLOAT_ATTN:
                    setattr(ra.attn, kind, swap(f"{b}.{tag}.attn.{kind}", getattr(ra.attn, kind), kind))
                    n += 1
        if i in FLOAT_MLP_BLOCKS:
            continue
        ff = blk.mlp.mlp                                       # Linear -> GELU -> Linear
        ff[0] = swap(f"{b}.mlp.mlp.0", ff[0], "fc1")
        ff[2] = swap(f"{b}.mlp.mlp.2", ff[2], "fc2", gelu=True)
        ff[1] = torch.nn.Identity()                            # fc2's quantizer applies the GELU
        n += 2
    torch.cuda.empty_cache()
    src = f"GPTQ weights from {Path(weights).name}" if offline else f"quantized at load, {plan}"
    print(f"comfy-kitchen int8: {n} De-Mix linears ({src})", flush=True)
    return True
