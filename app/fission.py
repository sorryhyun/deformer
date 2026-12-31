"""Stem Fission v1-Large (facebook/stem-fission): song -> vocals, drums, bass, other. Optional: DEFORMER_FISSION=1 make download.

Upstream's pipeline and weights as they are, but in fp16 instead of bf16 (same speed, about 20 dB closer to an fp32 pass), with
the separators' time and band attention on FlashAttention where a wheel fits the card, and their blocks compiled. It relies on
upstream's `separator` module: Attention (norm, qkv, gate, out), `_rotary`, TransformerBlock, SpectralEncoder /
Decoder, and on StemSeparator._separate_chunk. Check them when bumping FISSION_REV in tasks.py. Numbers: reports/fission.md.
"""
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from fa2_attention import fa2_kwargs

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "StemFission"
WEIGHTS = ROOT / "checkpoints" / "stem-fission"
FILES = ("encoder-8045edcd", "vocals-9b7b98a7", "drums-d6cba0a7", "bass-ebeedc44")
SAMPLE_RATE = 44100

_model = None


def available() -> bool:
    return (SOURCE / "stem_fission" / "__init__.py").exists() and all((WEIGHTS / f"stem-fission-v1-Large-{f}.pt").exists() for f in FILES)


def quality(overlap: float) -> str:
    """Upstream's name for the page's speed / quality choice, which is DeFormer's overlap."""
    return "medium" if overlap < .125 else "high" if overlap < .375 else "highest"


def rotary(length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's `_rotary` as cos and sin [length, 1, 32]: torch.compile has no kernels for its complex numbers."""
    angles = torch.outer(torch.arange(length, device=device), 10000 ** (-torch.arange(0, 64, 2, device=device) / 64))[:, None]
    return angles.cos(), angles.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).type_as(x)


def attention(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Upstream's Attention.forward with q, k, v kept as FlashAttention's [B, L, H, D]. `self.fa2`: its keywords, or None for SDPA."""
    x = self.norm(x)
    q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, 64)).unbind(2)
    q, k = rotate(q, *rotary), rotate(k, *rotary)
    if self.fa2 is not None:
        from flash_attn import flash_attn_f16in_func
        o = flash_attn_f16in_func(q, k, v, s_acc=1, **self.fa2)
    else:
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return self.out((o * self.gate(x).sigmoid().unsqueeze(-1)).flatten(-2))


def patch(separators, fa2: dict | None):
    """Put the separators' attentions on `attention`. All separators of the process: `_rotary` is replaced in upstream's module."""
    from stem_fission import separator as upstream
    fast = type("FastAttention", (upstream.Attention,), {"forward": attention, "fa2": fa2})
    for s in separators:
        for m in s.modules():
            if type(m) is upstream.Attention:
                assert m.bias is None and m.value_gain is None      # the other released models have them; v1-Large does not
                m.__class__ = fast
    upstream._rotary = rotary


def _load(device: str, compiled: bool):
    if str(SOURCE) not in sys.path:
        sys.path.append(str(SOURCE))
    from stem_fission import StemSeparator
    from stem_fission import separator as upstream

    class Separator(StemSeparator):
        progress = None

        def _separate_chunk(self, chunk):
            out = super()._separate_chunk(chunk)
            if self.progress:
                self.progress()
            return out

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Separator.from_pretrained("v1-Large", device=device, dtype=dtype, weights_dir=WEIGHTS)
    patch(model.separators.values(), fa2_kwargs(dtype))
    if compiled:
        for s in model.separators.values():
            for m in s.modules():
                if isinstance(m, (upstream.TransformerBlock, upstream.SpectralEncoder, upstream.SpectralDecoder)):
                    m.compile(dynamic=False)
        with torch.inference_mode():       # compile here, not inside the first song's ETA
            model._separate_chunk(torch.zeros(2, 8 * SAMPLE_RATE, device=device))
    return model


def _move(model, device: str):
    model.encoder.to(device)
    for s in model.separators.values():
        s.to(device)


def loaded() -> bool:
    return _model is not None


def separate(wav: torch.Tensor, overlap: float, device: str, progress, started=lambda: None) -> tuple[list[str], torch.Tensor]:
    """[2, N] at SAMPLE_RATE -> (names, [4, 2, N]). `started` is called once the model is ready. Between songs its 2 GB wait in
    RAM, so that DeFormer and the transcriber have the card to themselves; coming back does not compile again."""
    global _model
    if _model is None:
        t = time.time()
        compiled = device == "cuda" and os.environ.get("DEFORMER_COMPILE", "1") == "1"
        try:
            _model = _load(device, compiled)
        except Exception:  # noqa: BLE001 - as in server.get_model: without a working Triton, run eager
            if not compiled:
                raise
            traceback.print_exc()
            print("torch.compile failed; Stem Fission runs in eager mode", flush=True)
            torch.cuda.empty_cache()
            _model = _load(device, False)
        print(f"Stem Fission ready on {device} ({time.time() - t:.0f}s)", flush=True)
    model = _model
    try:
        _move(model, device)
        from stem_fission.pipeline import CHUNK_LENGTH, QUALITY
        model.passes, model.overlap = QUALITY[quality(overlap)]
        hop = CHUNK_LENGTH // model.overlap
        margin = CHUNK_LENGTH - hop
        total = len(range(0, wav.shape[-1] + (margin if wav.shape[-1] > 2 * margin else 0), hop))    # as in _separate_song
        done = 0

        def step():
            nonlocal done
            done += 1
            progress(min(done, total), total)

        started()
        model.progress = step
        out = model.separate(wav, SAMPLE_RATE)
        return list(out), torch.stack(list(out.values()))
    finally:
        model.progress = None
        _move(model, "cpu")
