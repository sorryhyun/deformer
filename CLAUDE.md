# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A minimal web UI around upstream [facebook/DeFormer](https://github.com/facebookresearch/DeFormer) (12-stem music source separation), tuned to run DeFormer-M on a 16 GB GPU. This repo holds only `app/` (+ Makefile); the model code is the upstream repo, cloned into `DeFormer/` at a pinned commit and installed editable into `.venv`. `DeFormer/`, `.venv/`, `checkpoints/` and `jobs/` are all gitignored.

## Commands

```bash
make download                        # clone DeFormer @ UPSTREAM_REV, create .venv (uv, py3.12), fetch + sha256-verify checkpoints/deformer_m.pt
make start                           # http://127.0.0.1:8000, opens the browser when up; HOST=0.0.0.0 PORT=9000 / OPEN=0 to override
DEFORMER_COMPILE=0 make start        # skip torch.compile (faster startup, slower + more VRAM)
```

Everything runs via `.venv/bin/python` directly; no venv activation needed. There are no tests, linter, or build step. Verifying a change means starting the server (model loads + compiles at startup, ~30-60 s) and running a separation through the UI or `POST /api/separate`.

## Architecture

**`app/server.py`** — FastAPI app, single process:
- One daemon worker thread owns the GPU. It loads/compiles/warms up the model at startup, then pulls job ids from a `queue.Queue` and runs them one at a time. Only this thread may call `get_model()`.
- `separate()` reimplements upstream `deformer.Separator`'s Hann-window overlap-add so it can report per-segment progress/ETA.
- Job state lives in the in-memory `jobs` dict while the server runs; on completion it is also written to `jobs/<id>/result.json`, which `GET /api/jobs/{id}` falls back to after a restart. Stems are written as 16-bit FLAC in parallel (thread pool; libsndfile releases the GIL) and include an amplitude envelope normalized to the mix peak for waveform drawing.
- API: `POST /api/separate` (multipart `file`, `overlap` in [0, 0.95)), `GET /api/jobs/{id}` (polled), `GET /jobs/{id}/{file}` (path-traversal checked). `/` serves `app/static/index.html`, a single self-contained page; `/#<id>` reopens a job.

**`app/lowmem.py`** — monkey-patches the upstream model instance for low VRAM, keeping the same math:
- `make_lowmem` replaces `model.forward` to decode slots `slot_group` at a time (server uses 4) instead of all 12, and replaces every `AxialJointBlock.forward` to run time/freq attention and the MLP in `CHUNKS` pieces along independent batch axes.
- `compile_modules` applies `torch.compile(dynamic=False)` per hot submodule (De-Mix attn/MLP, fusions, encoder), deliberately not whole `forward()`, so the chunk/slot loops are not unrolled into one huge graph. Dynamo cache/recompile limits are raised because each distinct chunk shape compiles once.
- These patches depend on upstream private internals (`_stft`, `_encode`, `_istft`, `_body_autocast`, `bottleneck`, `fusions`, `upsamplers`, `PerSlotReadout.slots`, `AxialJointBlock.time_attn/freq_attn/mlp`). If `UPSTREAM_REV` in the Makefile is bumped, check them against the new upstream `deformer/model/` code. Outputs should match upstream inference up to bf16 rounding.

Only DeFormer-M (`checkpoints/deformer_m.pt`) is supported; the checkpoint's SHA-256 is pinned in the Makefile. Model weights are CC-BY-NC 4.0.
