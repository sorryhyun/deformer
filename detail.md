# Details

The short version is in [README.md](README.md).

## Install

The installers install [uv](https://astral.sh/uv) if missing, download the latest release into `./deformer`, and run
`python tasks.py download`: upstream code at a pinned commit, `.venv`, checksum-verified checkpoint. No git or make
needed. `DEFORMER_DIR` / `DEFORMER_VERSION` pick the target directory and release tag (or branch).

Run again, next to the `deformer` folder or in it, they update it: the files that come with the release are replaced, and
`jobs/`, `checkpoints/`, `hf_token`, `cookies.txt` and `.venv` stay (`.venv` is then synced to the new `uv.lock`). The
replaced files, with any edits of yours, are in `.previous/` until the next update. Transcription stays installed;
`DEFORMER_FA2=0` / `DEFORMER_INT8=0` have to be given again. A git clone, a folder that is not a DeFormer install, or
one whose server is running is refused.

The version button at the top right of the page does the same without the installer. It asks GitHub for the latest release
when the page opens (once an hour at most; `DEFORMER_UPDATE_CHECK=0` turns that off) and shows its notes. "지금 업데이트"
stops the server, and `tasks.py start`, still running in its terminal window, replaces the files, runs `tasks.py download`
and starts the server again on the same port. If a step fails, the old version is put back and the page says why. It refuses
while a job is running, works only on the machine running the server, and in a git clone only shows the commands.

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
- 🗑 in the list deletes a job and its files for good; it asks once more. Running jobs cannot be deleted, and it is only
  there on the machine running the server.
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

## MIDI transcription (optional)

[MuScriptor-large](https://huggingface.co/MuScriptor/muscriptor-large) turns the separated stems into MIDI. It is not
installed by default: the download is 5.5 GB and its weights are gated.

1. `DEFORMER_TRANSCRIBE=1 make download`. Later downloads keep it; `DEFORMER_TRANSCRIBE=0` removes the package (the
   weights stay in the Hugging Face cache). If you are not logged in to Hugging Face yet, it goes on without the weights.
2. Start the server and open "채보 모델" (top right). It shows whether the package, the token, the access to the model and
   the weights are there, and links to the pages for the terms and for a new token.
3. Accept the terms on the model page, add a Read token, and press "받기".

The token is saved as `hf_token` in the project folder (gitignored), is sent to Hugging Face only, and comes before the
machine's own login (`HF_TOKEN` or `uvx hf auth login`), which stays as it is and is used when no token was added. Like
the log, "채보 모델" is only there on the machine running the server.

"채보도 같이" next to "분리 시작" transcribes right after the separation. A finished job, old ones included, also has a "채보 (MIDI)" button. It writes `<stem>.mid` for each stem and `all.mid`
with every stem, on one detected tempo, into `jobs/<id>/`, and draws the notes over the waveforms.

The 🎹 button on a stem, or "모두 MIDI로 듣기" for all of them, then plays its notes in place of the stem, at the same
position and about the same loudness. The sound is a simple synth in the page, for checking the notes, not the
instruments. Stems without notes keep their own sound.

Each stem (♪, 𝄞, XML) and the whole song can be downloaded as MIDI, as PDF sheet music, and as MusicXML, which MuseScore,
Sibelius and Finale open for editing. The PDF is made on the spot, about 4 s for a full score of 24 pages. If the PDF
buttons are missing, run `make download` again: transcribers installed before they existed lack two packages.

- ½ and 2× change how the beats are counted (tempo and bar lines), not how fast the music plays: use them when the tempo
  was detected at half or double speed. "MIDI 박자 맞춤" moves the MIDI notes onto the grid; the sheet music always is.
- The sheet music is a first draft: one key for the whole song, 4/4 when no meter was found, at most two voices per
  staff, and no lyrics, chord names or articulations.
- Jobs transcribed before this existed keep their plain MIDI files; transcribe them again for the rest.
- A 3:57 song with 8 stems took 69 s on an RTX 5070 Ti, with 9.4 GB of VRAM at the peak. The model is loaded for the
  job and freed after it.
- Each stem may only produce its own instruments. On a 20 s excerpt of a dense song, transcribing the mix directly gave
  no vocal and no piano notes; the stems gave 52 and 245. Accuracy has not been measured against a score.
- Left out: `sitar` (MuScriptor has no such instrument), `sfx`, stems more than 20 dB below the loudest one, and 5 s
  chunks where the model does not stop writing notes.
- Drums, bass, vocals and piano come out steadier than sustained `keys`, `strings` and `wind`. A part that the
  separation spreads over two stems shows up in both. MuScriptor does not
  predict velocity, so it is measured from the stem: the spectrogram is split over the transcribed notes, and a note's
  level at its onset becomes its velocity, relative to the loud notes of the stem (of that drum, for drums).
- `all.mid` sets each track's volume (CC7) from its stem's loudness; the files of single stems do not.
- The model's notes are corrected before they are written: a note it wrote for two instruments of a stem is kept once,
  the bass is one instrument, and a guitar note written as a run of short ones is joined where the stem shows no new
  stroke. `score.json` keeps the model's own notes under `raw`.
- The weights are CC BY-NC 4.0, and their terms forbid transcribing music you do not have the rights to.

## Stem Fission (optional)

[Stem Fission](https://github.com/facebookresearch/stem-fission) v1-Large splits a song into 4 stems: vocals, drums, bass and
other. `DEFORMER_FISSION=1 make download` adds it with its dereverb model (7.8 GB); later downloads keep them,
`DEFORMER_FISSION=0` removes them (the weights stay in `checkpoints/stem-fission/`). The page then has:

- "분리 시작": Fission first, then DeFormer on Fission's `other`, for the same 12 stems. The vocals, drums and bass that DeFormer
  still finds there are added to Fission's. Without Fission, DeFormer separates the song alone.
- "Fission 분리": only Fission's 4 stems. Only vocals, drums and bass can be transcribed.
- "잔향 제거": splits the vocals into `vocals` without reverb and `reverb`.

Fission always runs at upstream's `medium`; the quality choice is DeFormer's only. A 3:01 song took 45 s for Fission, 149 s for
DeFormer at 고품질 and 21 s for the reverb on an RTX 5070 Ti. Each Fission model loads and compiles at the first job that needs it
and then waits in RAM (2 GB) between jobs. Code and weights are MIT.

v1-Large's transformer linears run in int8 as DeFormer's do (see below; `DEFORMER_INT8=0` turns both off), about 25% faster, with
the stems 45 to 52 dB SNR from an fp32 pass on average. `make download` fetches their GPTQ weights from
[sorryhyun/stem-fission-v1-large-int8-gptq](https://huggingface.co/sorryhyun/stem-fission-v1-large-int8-gptq) (140 MB, MIT); without
them they are quantized at load, about 3 dB lower. The dereverb model stays in fp16.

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

[comfy-kitchen](https://github.com/sorryhyun/comfy-kitchen) 0.2.43, `anima.5` on Linux and `anima.6` on Windows. Linux
needs glibc 2.28+. The De-Mix linears run as int8 GEMMs, with ConvRot (block
Hadamard) rotation before the activations are quantized; the attentions' output linears, where int8 saves little time,
and the MLPs of the last four De-Mix blocks, which lose the most to int8, stay in fp16.

A 4 s segment takes about 18% less time (1.97 s to 1.62 s on an RTX 5070 Ti, with FlashAttention on). Against an fp32
pass the stems average 47 to 54 dB SNR on four songs, where the path without int8 is 58 to 61 dB
(measured before the output linears went back to fp16, which gained about 1 dB).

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
