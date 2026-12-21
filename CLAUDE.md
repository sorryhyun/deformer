# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A minimal web UI around upstream [facebook/DeFormer](https://github.com/facebookresearch/DeFormer) (12-stem music source separation), tuned to run DeFormer-M on a 16 GB GPU. This repo holds `app/`, `tasks.py` and the installers; the model code is the upstream repo, downloaded into `DeFormer/` at a pinned commit and installed editable into `.venv`. `DeFormer/`, `.venv/`, `checkpoints/` and `jobs/` are all gitignored.

## Commands

```bash
make download                        # fetch DeFormer @ UPSTREAM_REV (zip), uv sync .venv from uv.lock (py3.12), fetch + sha256-verify checkpoints/deformer_m.pt
make start                           # http://127.0.0.1:8000, opens the browser when up; HOST=0.0.0.0 PORT=9000 / OPEN=0 to override
DEFORMER_COMPILE=0 make start        # skip torch.compile (faster startup, slower + more VRAM)
DEFORMER_FA2=1 make download         # also the optional fa2-sm120 group (flash-attention-fp16, RTX 50-series on Linux)
```

The Makefile is a thin dispatcher: `make X` runs `python tasks.py X` (stdlib-only, cross-platform, the source of truth: `UPSTREAM_REV`, `CKPT_SHA`). Deps are in `pyproject.toml` (not a package, `tool.uv.package = false`) and locked in `uv.lock`; `download` runs `uv sync --locked`, then upgrades yt-dlp past the lock. Upstream is an editable path source (`DeFormer/`), torch comes from the explicit PyTorch cu135 index (torch 2.16 + CUDA 13.5, Triton 3.9 / triton-windows 3.9, the stack `lowmem.py`'s compile path was measured on). After changing deps or bumping `UPSTREAM_REV`, run `uv lock` and commit `uv.lock`. `install.sh` / `install.ps1` (attached to GitHub releases, `releases/latest/download/install.*`) install uv, download the latest release tarball/zip and run `uv run --no-project --python 3.12 python tasks.py download`; keep the two in sync. Windows starts with `start.bat`.

Everything runs via `.venv/bin/python` directly; no venv activation needed. There are no tests, linter, or build step. Verifying a change means starting the server (model loads + compiles at startup, ~30-60 s) and running a separation through the UI or `POST /api/separate`.

## Architecture

**`app/server.py`** — FastAPI app, single process:
- One daemon worker thread owns the GPU. It loads/compiles/warms up the model at startup (if compile or warm-up throws, e.g. no working Triton on Windows, it reloads the model uncompiled), then pulls job ids from a `queue.Queue` and runs them one at a time. Only this thread may call `get_model()`.
- `separate()` reimplements upstream `deformer.Separator`'s Hann-window overlap-add so it can report per-segment progress/ETA.
- Job state lives in the in-memory `jobs` dict while the server runs; on completion it is also written to `jobs/<id>/result.json`, which `GET /api/jobs/{id}` falls back to after a restart. Stems are written as 24-bit FLAC in parallel, all scaled by one shared gain when any stem peaks above 1.0 (`gain_db` in the job; integer PCM clips at ±1) (thread pool; libsndfile releases the GIL) and include an amplitude envelope normalized to the mix peak for waveform drawing.
- `POST /api/separate_url` (form `url`, `overlap`) downloads the link's best audio with yt-dlp on its own thread (status `downloading`), then queues the job like an upload. yt-dlp gets the venv's `deno` path explicitly since `.venv/bin` is not on PATH. `load_audio` tries libsndfile, then PyAV (m4a, webm/opus).
- API: `POST /api/separate` (multipart `file`, `overlap` in [0, 0.95)), `GET /api/jobs/{id}` (polled), `GET /jobs/{id}/{file}` (path-traversal checked). `/` serves `app/static/index.html`, a single self-contained page; `/#<id>` reopens a job.

**`app/lowmem.py`** — monkey-patches the upstream model instance for low VRAM, keeping the same math:
- `make_lowmem` replaces `model.forward` to decode slots `slot_group` at a time (server uses 4) instead of all 12, and swaps `model.bottleneck`'s class to `LowMemBottleneck` (a `DeMixBottleneck` subclass overriding `forward`; upstream files are never edited). The slot streams live in two fp32 buffers, `[Fr, B, K, T, C]` for time attention and `[T, B, K, Fr, C]` for freq attention; each layer reads one in `CHUNKS` row chunks and writes the residual output transposed into the other (time attn A→B, then freq attn + MLP B→A), so no per-attention relayout copies are made.
- `enable_fa2` (called from `make_lowmem`) swaps the class of every head-dim-64 `JointAttention` to `FA2JointAttention` when the optional `flash_attn` wheel imports, the card is sm_120 and `DEFORMER_FA2` is not `0`: the same math in FlashAttention's `[B, L, H, D]` layout through `flash_attn_f16in_func(q, k, v, s_acc=1)` (fp16 Q, K, V, QK^T and PV accumulated in fp16, bf16 O). It sets `FLASH_ATTN_FP16ACC_FWD64=1` before importing the wheel, which reads it at import; a wheel older than `261221` refuses head dim 64 and SDPA stays. The group is `fa2-sm120` in `pyproject.toml`; `tasks.py` adds it to `uv sync` under `DEFORMER_FA2=1` and keeps it on later downloads while `flash_attn` is in `.venv`.
- `compile_modules` applies `torch.compile(dynamic=False)` per hot piece (the De-Mix chunk step `_demix_step`, fusions, encoder), deliberately not whole `forward()`, so the chunk/slot loops are not unrolled into one huge graph. Inside `_demix_step`, Inductor fuses `dst.copy_` into the last pointwise kernel, so the residual add and the transposed store are a single write. Dynamo cache/recompile limits are raised because each distinct chunk shape compiles once.
- These patches depend on upstream private internals (`_stft`, `_encode`, `_istft`, `_body_autocast`, `bottleneck`, `fusions`, `upsamplers`, `PerSlotReadout.slots`, `DeMixBottleneck.expand/embed/blocks/contract/affine_*`, `AxialJointBlock.time_attn/freq_attn/mlp`). If `UPSTREAM_REV` in `tasks.py` is bumped, check them against the new upstream `deformer/model/` code. Outputs should match upstream inference up to bf16 rounding.

Only DeFormer-M (`checkpoints/deformer_m.pt`) is supported; the checkpoint's SHA-256 is pinned in `tasks.py`. Model weights are CC-BY-NC 4.0.
