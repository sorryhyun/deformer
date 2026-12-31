"""Stem Fission (facebook/stem-fission). v1-Large: song -> vocals, drums, bass, other. dereverb-v1-Large: vocals -> vocals, reverb.
Optional: DEFORMER_FISSION=1 make download.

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
FILES = {"v1-Large": ("encoder-8045edcd", "vocals-9b7b98a7", "drums-d6cba0a7", "bass-ebeedc44"),
         "dereverb-v1-Large": ("encoder-1b0c2502", "separator-c089cc9b")}
SAMPLE_RATE = 44100
QUALITY = "medium"      # upstream's name; the page's quality choice is DeFormer's only. high is 3x and highest 6x the work

_models = {}     # by upstream's name


def available(name: str = "v1-Large") -> bool:
    return (SOURCE / "stem_fission" / "__init__.py").exists() and all((WEIGHTS / f"stem-fission-{name}-{f}.pt").exists() for f in FILES[name])


def rotary(length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's `_rotary` as cos and sin [length, 1, 32]: torch.compile has no kernels for its complex numbers."""
    angles = torch.outer(torch.arange(length, device=device), 10000 ** (-torch.arange(0, 64, 2, device=device) / 64))[:, None]
    return angles.cos(), angles.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).type_as(x)


def attention(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Upstream's Attention.forward with q, k, v kept as FlashAttention's [B, L, H, D]. `self.fa2`: its keywords, or None for SDPA,
    which the dereverb model's band attentions always use: they have a learned bias."""
    x = self.norm(x)
    q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, 64)).unbind(2)
    q, k = rotate(q, *rotary), rotate(k, *rotary)
    if self.fa2 is not None and self.bias is None:
        from flash_attn import flash_attn_f16in_func
        o = flash_attn_f16in_func(q, k, v, s_acc=1, **self.fa2)
    else:
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=self.bias).transpose(1, 2)
    if self.value_gain is not None:
        o = o + self.value_gain.transpose(0, 1) * v
    return self.out((o * self.gate(x).sigmoid().unsqueeze(-1)).flatten(-2))


def patch(separators, fa2: dict | None):
    """Put the separators' attentions on `attention`. All separators of the process: `_rotary` is replaced in upstream's module."""
    from stem_fission import separator as upstream
    fast = type("FastAttention", (upstream.Attention,), {"forward": attention, "fa2": fa2})
    for s in separators:
        for m in s.modules():
            if type(m) is upstream.Attention:
                m.__class__ = fast
    upstream._rotary = rotary


def _load(name: str, device: str, compiled: bool):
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
    model = Separator.from_pretrained(name, device=device, dtype=dtype, weights_dir=WEIGHTS)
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


def loaded(name: str = "v1-Large") -> bool:
    return name in _models


def _run(name: str, wav: torch.Tensor, device: str, progress, started) -> tuple[list[str], torch.Tensor]:
    """[2, N] at SAMPLE_RATE -> (names, [stems, 2, N]). `started` is called once the model is ready. Between songs its 2 GB wait in
    RAM, so that DeFormer and the transcriber have the card to themselves; coming back does not compile again."""
    if name not in _models:
        t = time.time()
        compiled = device == "cuda" and os.environ.get("DEFORMER_COMPILE", "1") == "1"
        try:
            _models[name] = _load(name, device, compiled)
        except Exception:  # noqa: BLE001 - as in server.get_model: without a working Triton, run eager
            if not compiled:
                raise
            traceback.print_exc()
            print("torch.compile failed; Stem Fission runs in eager mode", flush=True)
            torch.cuda.empty_cache()
            _models[name] = _load(name, device, False)
        print(f"Stem Fission {name} ready on {device} ({time.time() - t:.0f}s)", flush=True)
    model = _models[name]
    try:
        _move(model, device)
        from stem_fission.pipeline import CHUNK_LENGTH
        from stem_fission.pipeline import QUALITY as SETTINGS
        model.passes, model.overlap = SETTINGS[QUALITY]
        hop, n = CHUNK_LENGTH // model.overlap, wav.shape[-1]
        margin = CHUNK_LENGTH - hop
        if model.extend_edges:       # the chunks of upstream's _separate_song
            total = len(range(0, n + (margin if n > 2 * margin else 0), hop))
        else:
            total = len(range(0, max(0, n - CHUNK_LENGTH), hop)) + 1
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
        torch.cuda.empty_cache()


def separate(wav: torch.Tensor, device: str, progress, started=lambda: None) -> tuple[list[str], torch.Tensor]:
    """A song -> vocals, drums, bass, other. The four add up to the song."""
    return _run("v1-Large", wav, device, progress, started)


def dereverb(vocals: torch.Tensor, device: str, progress, started=lambda: None) -> tuple[list[str], torch.Tensor]:
    """A vocals stem -> vocals without their reverb, reverb. The two add up to the stem."""
    return _run("dereverb-v1-Large", vocals, device, progress, started)
