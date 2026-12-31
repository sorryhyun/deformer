# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A minimal web UI around upstream [facebook/DeFormer](https://github.com/facebookresearch/DeFormer) (12-stem music source separation), tuned to run DeFormer-M (the only supported checkpoint) on a 16 GB GPU. The model code is the upstream repo, downloaded into `DeFormer/` at a pinned commit and installed editable; never edit it. `DeFormer/`, `StemFission/`, `.venv/`, `checkpoints/`, `jobs/`, `cookies.txt` and `hf_token` are gitignored.

`README.md` is the short user guide, `detail.md` the full one (options, YouTube login, transcription). Measurements and rejected variants are in `reports/`: read the matching one before changing precision, kernels or transcription, and put new results there, not here.

## Do not obsess over bit-exactness

Rounding differences between kernels, precisions or compiled and eager code are fine. fp32 is only for quantization, fp16 precision
corrections and GPTQ; do not run it for anything else. Do not run SNR checks or benchmarks (Slakh included) unless the user asks for
them. When asked to try something on a song, run just that and let the user listen.

## Commands

```bash
make download                        # upstream @ UPSTREAM_REV, uv sync, sha256-verified checkpoint
DEFORMER_TRANSCRIBE=1 make download  # adds MuScriptor (stems -> MIDI, 5.5 GB gated weights); kept until =0
DEFORMER_FISSION=1 make download     # adds Stem Fission v1-Large and its dereverb model (7.8 GB); kept until =0
make start                           # http://127.0.0.1:8417 (next free port if busy); HOST= PORT= OPEN=0
DEFORMER_COMPILE=0 make start        # skip torch.compile: faster startup, slower, more VRAM
make test ARGS='-k url'              # pytest, a few seconds: CPU only, offline, no checkpoint
```

- `make X` runs `python tasks.py X`; `tasks.py` (stdlib-only, cross-platform) is the source of truth, pins and hashes included. Run Python as `.venv/bin/python`. No linter or build step.
- The tests do not cover the GPU paths (fp16, compile, FlashAttention, int8). After changing those, start the server (~30-60 s to load and compile) and run a separation through the page or `POST /api/separate`.

## Dependencies and releases

- After changing deps in `pyproject.toml` or bumping `UPSTREAM_REV`, run `uv lock` and commit `uv.lock` (`download` syncs with `--locked`).
- `fa2-sm120` (RTX 50) and `fa2-sm80` (RTX 30 / 40) conflict; `tasks.py` picks one by the card. A plain `uv sync` cannot, and installs `fa2-sm120` and `int8`.
- `muscriptor` is pinned exactly because `transcribe.py` and `score.py` use its private parts.
- `install.sh` and `install.ps1` must stay in sync. An update replaces every top-level entry of the release, so user data must never share a top-level name with a tracked file.
- The page's update button (`app/release.py`, `update` in `tasks.py`) replaces files as the installers do: keep it in sync with
  them too. The server exits with `release.EXIT_CODE` and its parent, `tasks.py start`, updates and restarts it.
- The version is the git tag: GitHub writes it into `app/version.txt` (`export-subst`) when it packs an archive. Tags must be
  `vX.Y.Z`; there is no number to bump.
- The model weights and the GPTQ weights made from them (HF `sorryhyun/deformer-m-int8-gptq`) are CC BY-NC 4.0 and must not be relicensed.

## Architecture

**`app/server.py`** — FastAPI, one process; `app/static/index.html` is the whole page.
- One worker thread owns the GPU and runs queued separations and transcriptions one at a time. Only it may call `get_model()`. It starts in the app's lifespan, not on import, so tests can import the module.
- `TORCHINDUCTOR_CACHE_DIR` and `PYTORCH_CUDA_ALLOC_CONF` must be set before torch is imported.
- Jobs live in the `jobs` dict and, when done, in `jobs/<id>/result.json`; files from older versions lack newer fields. The page gets updates over SSE, which compares with what it last sent: replace `job["transcription"]` with a new dict, never mutate it.
- Endpoints that reach the machine (log, local folders, YouTube login, HF token / weights) or delete jobs use `local_only`, whatever `HOST` is. The browser login and `cookies.txt` go to YouTube links only. The HF token is never sent to the page.

**`app/lowmem.py`** — patches the upstream model instance: slots decoded in groups, De-Mix in chunks, body in fp16 (`BODY_DTYPE`) instead of bf16. Same math up to rounding, int8 excepted.
- It relies on upstream private internals (`_stft`, `_encode`, `_istft`, `_body_autocast`, `bottleneck`, `fusions`, `upsamplers`, `PerSlotReadout.slots`, `DeMixBottleneck.expand/embed/blocks/contract/affine_*`, `AxialJointBlock.time_attn/freq_attn/mlp`). Check them when bumping `UPSTREAM_REV`.
- `compile_modules` compiles the hot pieces, not `forward()`, which would unroll the chunk and slot loops into one huge graph.
- `fa2_attention.py` (exact) and `int8_linear.py` (W8A8, not exact) are optional kernels: installed by default, off with `DEFORMER_FA2=0` / `DEFORMER_INT8=0`, and the model must still run without either wheel. `FLASH_ATTN_FP16ACC_FWD64=1` has to be set before `flash_attn` is imported.
- The GPTQ file's codes are already rotated and carry their own ConvRot groups; `INT8_PLAN` only applies when quantizing at load. Changing the groups therefore needs a new GPTQ run (`scripts/int8_gptq.py`).
- In that fp32 work (quantization, fp16 corrections, GPTQ), compare against the fp32 pass, not bf16, on 30+ segments: single ones move by ±2 dB with any change.

**`app/fission.py`** — optional Stem Fission v1-Large and dereverb-v1-Large (`StemFission/`, pinned at `FISSION_REV`; never edit it).
- Patches upstream's attention and `_rotary`, and relies on more of its internals (listed in the file): check them when bumping.
- "분리 시작" is the chain (`separate_job` in `server.py`): Fission, DeFormer on its `other`, then dereverb if ticked. DeFormer alone without Fission.
- Always `medium`; the page's quality choice is DeFormer's only.
- Loaded at the first job that needs them, moved to RAM after each. Numbers in `reports/fission.md`.
- v1-Large's `qkv`, `fc1`, `fc2` are int8 (`enable_int8`; GPTQ weights from `scripts/fission_gptq.py`, HF
  `sorryhyun/stem-fission-v1-large-int8-gptq`, MIT). The dereverb model stays in fp16. Patch all blocks with one shared class:
  a class per block runs torch.compile into its recompile limit and the rest falls back to eager.

**`app/transcribe.py`** — optional stems -> MIDI with MuScriptor (group `transcribe`), loaded per job and freed after it.
- `decode` batches sections of all stems. Prompt a chunk only with notes left sounding; do not restore the library's forcing of "nothing sounding".
- Stems and mix come in at their own sample rate. Only MuScriptor's input and `velocities` are resampled to 16 kHz; the beat tracker must get the mix as it is.
- `finish` and `cleanup.py` need no model or GPU. `score.json` keeps the model's own notes as `raw`, so corrections can be tried on old jobs.
- `score.py` writes MIDI / MusicXML from `score.json` on request; `sheet.py` turns the MusicXML into a PDF (Verovio + Typst).
- Measure changes with `scripts/slakh_eval.py`; compare conditions, not levels.
