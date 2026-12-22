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
# then double-click the DeFormer shortcut it puts on the desktop and in the current folder (or deformer\start.bat)
```

Needs an NVIDIA GPU with 16 GB. `DEFORMER_DIR` / `DEFORMER_VERSION` pick the target directory and
release tag (or branch). Dependencies are locked in `uv.lock`; torch is 2.16 + CUDA 13.5 (the NVIDIA driver must
support CUDA 13.5). On Windows `triton-windows` is installed for torch.compile; if compiling fails the server runs uncompiled (slower, more VRAM).

RTX 50-series on Linux: `DEFORMER_FA2=1 make download` also installs
[flash-attention-fp16](https://github.com/sorryhyun/flash-attention-fp16) (FlashAttention with fp16
accumulation, built for sm_120). The attention then runs on it and a 4 s segment takes about 10%
less time (2.23 s to 2.00 s on an RTX 5070 Ti), with stems as close to an fp32 pass as before.
Other cards keep PyTorch's attention; `DEFORMER_FA2=0 make start` turns it off, `DEFORMER_FA2=0 make download` removes it.

Linux or Windows, RTX 20-series and newer: `make download` also installs
[comfy-kitchen](https://github.com/sorryhyun/comfy-kitchen) (0.2.43+anima.3; Linux needs libstdc++ from GCC 13+, else the model stays in fp16).
The De-Mix linears then run as int8 GEMMs, with ConvRot (block Hadamard) rotation before the activations
are quantized; the MLPs of the last four De-Mix blocks, which lose the most to int8, stay in fp16. A 4 s segment
takes about 20% less time (2.07 s to 1.65 s on an RTX 5070 Ti, with FA2 on).
Against an fp32 pass the stems average 47 to 54 dB SNR on four songs with the GPTQ weights below, where the path
without int8 is 58 to 61 dB.
With the int8 group, `make download` also fetches offline GPTQ int8 weights for those linears from
[sorryhyun/deformer-m-int8-gptq](https://huggingface.co/sorryhyun/deformer-m-int8-gptq); if the fetch fails, the
weights are quantized at load instead (round-to-nearest, about 2.5 dB lower). Three of the four songs were in the
GPTQ calibration set; the held-out one is the 47 dB.
`DEFORMER_INT8_GPTQ=0 make start` uses round-to-nearest instead.
The weights are CC BY-NC 4.0, as an adaptation of Meta's DeFormer-M.
`DEFORMER_INT8=0 make start` turns it off, `DEFORMER_INT8=0 make download` removes it
(set it on every download, or the next one installs it again).

## Usage

From a clone (`make X` just runs `python tasks.py X`):

```bash
make download   # upstream code (pinned), .venv with uv, fetch + verify deformer_m.pt
make start      # http://127.0.0.1:8417 (next free port if busy), opened in the browser  (make start HOST=0.0.0.0 PORT=9000, OPEN=0 to skip)
```

Only DeFormer-M is used. The model loads and compiles when the server starts (about 30-60 s).
`DEFORMER_COMPILE=0 make start` skips torch.compile. Results go to `jobs/<id>/` as 24-bit FLAC (if any stem peaks above 1.0, all stems share one gain that brings it under, reported as `gain_db`);
the page lists them, and `http://localhost:8417/#<id>` reopens one.

Besides file upload, the page takes a YouTube link (anything yt-dlp supports): the best audio stream
is downloaded with yt-dlp, then separated. yt-dlp, deno (its JS runtime for YouTube) and PyAV (decodes
m4a / webm without a system ffmpeg) are installed into `.venv` (yt-dlp is upgraded on every `make download`).

YouTube gives signed-out clients about 128 kbps at most and Premium accounts ~256 kbps where the video has it, so
YouTube links are downloaded with the YouTube login of your default browser (its cookies are read locally and
used for YouTube links only; the server prints which browser at startup). If that fails, the download runs signed
out. The page shows the codec and bitrate it got. `DEFORMER_COOKIES_BROWSER=0 make start` turns this off, and
`DEFORMER_COOKIES_BROWSER="chrome:Profile 1"` (or `firefox`, ...) picks another browser or profile. With
`HOST=0.0.0.0` it is off unless you set a browser, since everyone who can reach the server would use your login.
The badge next to the link field shows whether that login works and gets 256k. Chrome and Edge cookies usually
cannot be read on Windows; export a `cookies.txt` and add it from the badge instead (it takes precedence).
yt-dlp warns that using an account carries some risk of YouTube restricting it.

On the machine running the server, the page can also pick files from a local folder (the list updates as files
appear) and show the server log (top right).

`make test` runs the tests in `tests/` (a few seconds, CPU only, no checkpoint needed).

## What differs from upstream inference

- `app/lowmem.py`: the released forward decodes all 12 slots at once and runs each De-Mix layer
  over the whole latent (sized for 80 GB GPUs). Here slots are decoded 4 at a time and De-Mix
  attention / MLP run in chunks. Same math; outputs differ only by rounding.
- The model body runs in fp16 instead of bf16: same speed, and the stems are about 60 dB SNR from an fp32 pass
  instead of 44 dB (without the int8 group).
- Hot submodules are `torch.compile`d per module (about 2x faster, about half the VRAM).

Speed on an RTX 5070 Ti (16 GB), 3:01 song, overlap 0.25: about 154 s.

Model weights are CC-BY-NC 4.0 (non-commercial).
