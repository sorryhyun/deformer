# DeFormer web UI

Minimal web front end for [facebook/DeFormer](https://huggingface.co/facebook/DeFormer)
(12-stem music source separation), tuned to run on a 16 GB GPU.

## Install

Installs [uv](https://astral.sh/uv) if missing, downloads the latest release into `./deformer`, and
runs `python tasks.py download` (upstream code at a pinned commit, `.venv`, checksum-verified checkpoint).
No git or make needed.

```bash
# Linux / macOS
curl -LsSf https://github.com/sorryhyun/deformer/releases/latest/download/install.sh | sh
cd deformer && make start          # or: .venv/bin/python tasks.py start
```
```powershell
# Windows (PowerShell)
irm https://github.com/sorryhyun/deformer/releases/latest/download/install.ps1 | iex
# then double-click deformer\start.bat
```

Needs an NVIDIA GPU with 16 GB. `DEFORMER_DIR` / `DEFORMER_VERSION` pick the target directory and
release tag (or branch). Dependencies are locked in `uv.lock`; torch is 2.16 + CUDA 13.5 (the NVIDIA driver must
support CUDA 13.5). On Windows `triton-windows` is installed for torch.compile; if compiling fails the server runs uncompiled (slower, more VRAM).

RTX 50-series on Linux: `DEFORMER_FA2=1 make download` also installs
[flash-attention-fp16](https://github.com/sorryhyun/flash-attention-fp16) (FlashAttention with fp16
accumulation, built for sm_120). The attention then runs on it and a 4 s segment takes about 10%
less time (2.23 s to 2.00 s on an RTX 5070 Ti), with stems as close to an fp32 pass as before.
Other cards keep PyTorch's attention; `DEFORMER_FA2=0 make start` turns it off, `DEFORMER_FA2=0 make download` removes it.

## Usage

From a clone (`make X` just runs `python tasks.py X`):

```bash
make download   # upstream code (pinned), .venv with uv, fetch + verify deformer_m.pt
make start      # http://127.0.0.1:8000, opened in the browser  (make start HOST=0.0.0.0 PORT=9000, OPEN=0 to skip)
```

Only DeFormer-M is used. The model loads and compiles when the server starts (about 30-60 s).
`DEFORMER_COMPILE=0 make start` skips torch.compile. Results go to `jobs/<id>/` as 24-bit FLAC (if any stem peaks above 1.0, all stems share one gain that brings it under, reported as `gain_db`);
`http://localhost:8000/#<id>` reopens one.

Besides file upload, the page takes a YouTube link (anything yt-dlp supports): the best audio stream
is downloaded with yt-dlp, then separated. yt-dlp, deno (its JS runtime for YouTube) and PyAV (decodes
m4a / webm without a system ffmpeg) are installed into `.venv` (yt-dlp is upgraded on every `make download`).

## What differs from upstream inference

- `app/lowmem.py`: the released forward decodes all 12 slots at once and runs each De-Mix layer
  over the whole latent (sized for 80 GB GPUs). Here slots are decoded 4 at a time and De-Mix
  attention / MLP run in chunks. Same math; outputs differ only by bf16 rounding.
- Hot submodules are `torch.compile`d per module (about 2x faster, about half the VRAM).

Speed on an RTX 5070 Ti (16 GB), 3:01 song, overlap 0.25: about 154 s.

Model weights are CC-BY-NC 4.0 (non-commercial).
