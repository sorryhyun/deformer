"""Optional FlashAttention with fp16 accumulation for the head-dim-64 attentions (the `fa2-*` groups)."""
import inspect
import os
from importlib.metadata import PackageNotFoundError, version

import torch

from deformer.model.layers import JointAttention


class FA2JointAttention(JointAttention):
    """JointAttention on flash-attention-fp16's fp16 forward (the optional `fa2-*` groups).

    Same math as upstream with Q, K, V kept in FlashAttention's [B, L, H, D] layout, so the qkv
    view needs no permute. Q, K and V go in as fp16 (the cast of Q and K fuses into the norm + RoPE
    kernel under torch.compile), QK^T and PV are accumulated in fp16, O comes back in the
    body's dtype (in bf16 from a wheel older than 261222).
    """

    fa2_kw = {}    # flash_attn_f16in_func keywords beyond s_acc; fa2_kwargs gives out_dtype on a wheel that takes it

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        from flash_attn import flash_attn_f16in_func

        B, L, C = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).unbind(2)
        cos, sin = self.rope(ids)
        cos, sin = cos[:, None], sin[:, None]                  # [L, 1, head_dim]
        q = self.rope.rotate(self.q_norm(q), cos, sin)
        k = self.rope.rotate(self.k_norm(k), cos, sin)
        o = flash_attn_f16in_func(q, k, v, s_acc=1, **self.fa2_kw)  # [B, L, H, head_dim]
        return self.out(o.reshape(B, L, C))


def fa2_kwargs(dtype: torch.dtype) -> dict | None:
    """flash_attn_f16in_func's keywords beyond s_acc for a body in `dtype`; None when no wheel for this card is installed.

    A wheel has the kernels of one GPU generation, named in its version (2.8.3+sm120.261222): sm120 for
    RTX 50-series, sm80 for RTX 30 / 40. Without a match, or with DEFORMER_FA2=0, the attentions keep
    F.scaled_dot_product_attention.
    """
    if os.environ.get("DEFORMER_FA2", "1") != "1" or not torch.cuda.is_available():
        return None
    major = torch.cuda.get_device_capability()[0]
    try:
        wheel = version("flash-attn")
    except PackageNotFoundError:
        return None
    if f"+sm{major}0." not in wheel:
        print(f"flash-attention-fp16: {wheel} has no kernels for this card (sm_{major}x), keeping SDPA", flush=True)
        return None
    os.environ.setdefault("FLASH_ATTN_FP16ACC_FWD64", "1")     # the wheel reads it at import
    try:
        from flash_attn import flash_attn_f16in_func, flash_attn_f16in_takes
    except ImportError:
        return None
    probe = torch.empty(1, 1, 1, 64, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        if not flash_attn_f16in_takes(probe, probe, probe):    # a wheel older than 261221
            return None
    return {"out_dtype": dtype} if "out_dtype" in inspect.signature(flash_attn_f16in_func).parameters else {}


def enable_fa2(model, dtype: torch.dtype) -> bool:
    """Put the head-dim-64 attentions on flash-attention-fp16 if `fa2_kwargs` allows it. `dtype` is the body's autocast
    dtype. Returns whether the swap was made."""
    kw = fa2_kwargs(dtype)
    if kw is None:
        return False
    n = 0
    for m in model.modules():
        if type(m) is JointAttention and m.head_dim == 64:
            m.__class__ = FA2JointAttention
            m.fa2_kw = kw
            n += 1
    print(f"flash-attention-fp16: {n} attention modules on the fp16 forward", flush=True)
    return n > 0
