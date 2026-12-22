# Details

The short version is in [README.md](README.md).

## Install

The installers install [uv](https://astral.sh/uv) if missing, download the latest release into `./deformer`, and run
`python tasks.py download`: upstream code at a pinned commit, `.venv`, checksum-verified checkpoint. No git or make
needed. `DEFORMER_DIR` / `DEFORMER_VERSION` pick the target directory and release tag (or branch).

Dependencies are locked in `uv.lock`; torch is 2.16 + CUDA 13.5. On Windows `triton-windows` is installed for
torch.compile; if compiling fails the server runs uncompiled (slower, more VRAM).

`make X` just runs `python tasks.py X`. Without make: `.venv/bin/python tasks.py start` (Windows:
`.venv\Scripts\python.exe tasks.py start`, or `start.bat`).

## Options

| set before the command | effect |
|---|---|
| `HOST=0.0.0.0 PORT=9000 make start` | other address or port (a busy port moves to the next free one) |
| `OPEN=0 make start` | do not open the browser |
| `DEFORMER_COMPILE=0 make start` | skip torch.compile: starts faster, runs slower, uses more VRAM |
| `DEFORMER_FA2=0 make start` | PyTorch's attention instead of FlashAttention |
| `DEFORMER_INT8=0 make start` | fp16 instead of the int8 linears |
| `DEFORMER_INT8_GPTQ=0 make start` | quantize to int8 at load instead of using the GPTQ weights |
| `DEFORMER_COOKIES_BROWSER=... make start` | browser whose YouTube login is used, `0` for none (see below) |

`DEFORMER_FA2=0` and `DEFORMER_INT8=0` also work with `make download`, which then removes that kernel. Set them on
every download, or the next one installs it again.

## The page

- `http://localhost:8417/#<id>` reopens a job; the page lists them all.
- If any stem peaks above 1.0, all stems share one gain that brings it under, reported as `gain_db`.
- On the machine running the server, the page can also pick files from a local folder (the list updates as files
  appear) and show the server log (top right).

## YouTube links

Links go through yt-dlp, so anything it supports works. yt-dlp, deno (its JS runtime for YouTube) and PyAV (decodes
m4a / webm without a system ffmpeg) are installed into `.venv`; yt-dlp is upgraded on every `make download`.

YouTube gives signed-out clients about 128 kbps at most and Premium accounts ~256 kbps where the video has it, so
YouTube links are downloaded with the YouTube login of your default browser. Its cookies are read locally and used
for YouTube links only; the server prints which browser at startup. If that fails, the download runs signed out. The
page shows the codec and bitrate it got.

- `DEFORMER_COOKIES_BROWSER=0` turns this off, `"chrome:Profile 1"` (or `firefox`, ...) picks a browser or profile.
- With `HOST=0.0.0.0` it is off unless you set a browser, since everyone who can reach the server would use your login.
- The badge next to the link field shows whether the login works and gets 256k.
- Chrome and Edge cookies usually cannot be read on Windows. Export a `cookies.txt` and add it from the badge instead
  (it takes precedence).
- yt-dlp warns that using an account carries some risk of YouTube restricting it.

## Faster kernels

`make download` installs both when the card supports them.

### FlashAttention (RTX 30-series and newer)

[flash-attention-fp16](https://github.com/sorryhyun/flash-attention-fp16) `261222`, FlashAttention with fp16
accumulation, on Linux and Windows. `make download` looks at the card and installs the wheel for it: `sm120` for RTX
50-series, `sm80` for RTX 30 / 40. A plain `uv sync` cannot see the card and installs `sm120`; with a wheel for
another generation the model keeps PyTorch's attention.

On an RTX 5070 Ti (Linux) a 4 s segment takes about 10% less time (2.23 s to 2.00 s, without int8, on the earlier
`261221` wheel), with stems as close to an fp32 pass as before. It has not been timed on RTX 30 / 40 cards or on
Windows.

### int8 linears (RTX 20-series and newer)

[comfy-kitchen](https://github.com/sorryhyun/comfy-kitchen) 0.2.43+anima.3, on Linux and Windows. Linux needs
libstdc++ from GCC 13+, else the model stays in fp16. The De-Mix linears run as int8 GEMMs, with ConvRot (block
Hadamard) rotation before the activations are quantized; the MLPs of the last four De-Mix blocks, which lose the most
to int8, stay in fp16.

A 4 s segment takes about 20% less time (2.07 s to 1.65 s on an RTX 5070 Ti, with FlashAttention on). Against an fp32
pass the stems average 47 to 54 dB SNR on four songs, where the path without int8 is 58 to 61 dB.

`make download` also fetches offline GPTQ int8 weights from
[sorryhyun/deformer-m-int8-gptq](https://huggingface.co/sorryhyun/deformer-m-int8-gptq). If the fetch fails, the
weights are quantized at load instead (round-to-nearest, about 2.5 dB lower). Three of the four songs were in the GPTQ
calibration set; the held-out one is the 47 dB. The weights are CC BY-NC 4.0, as an adaptation of Meta's DeFormer-M.

## What differs from upstream inference

- Only DeFormer-M is used.
- `app/lowmem.py`: the released forward decodes all 12 slots at once and runs each De-Mix layer over the whole latent
  (sized for 80 GB GPUs). Here slots are decoded 4 at a time and De-Mix attention / MLP run in chunks. Same math;
  outputs differ only by rounding.
- The model body runs in fp16 instead of bf16: same speed, and the stems are about 60 dB SNR from an fp32 pass instead
  of 44 dB (without int8).
- Hot submodules are `torch.compile`d per module (about 2x faster, about half the VRAM).

## Tests

`make test` runs `tests/` (a few seconds, CPU only, no checkpoint needed).
