# DeFormer web UI

Splits a song into 12 stems (vocals, drums, bass, guitars, piano, ...) in the browser, with
[facebook/DeFormer](https://huggingface.co/facebook/DeFormer) tuned to run on a 16 GB GPU.
It can also transcribe the stems to MIDI and sheet music (optional).

## Install

Needs an NVIDIA GPU with 16 GB and a driver that supports CUDA 13.5. The installer brings everything else.

```bash
# Linux
curl -LsSf https://github.com/sorryhyun/deformer/releases/latest/download/install.sh | sh
```
```powershell
# Windows (PowerShell)
irm https://github.com/sorryhyun/deformer/releases/latest/download/install.ps1 | iex
```

When there is a new release, the button at the top right of the page says so and installs it. Or close DeFormer and run
the same command again. Your results, models and tokens stay either way.

From a git clone, run `make download` instead. Run it again after a `git pull`.

## Use

1. Start it: `make start` in the `deformer` folder, or the DeFormer shortcut on Windows.
   The page opens at http://127.0.0.1:8417.
2. Drop an audio file, or paste a YouTube link.
3. Pick a quality and wait. The 12 stems play on the page and are saved in `jobs/<id>/` as 24-bit FLAC.

## Transcription (optional)

[MuScriptor](https://huggingface.co/MuScriptor/muscriptor-large) writes down the notes of each stem. You can listen to
them on the page and download them as MIDI, as PDF sheet music, or as MusicXML to edit in MuseScore and the like. The sheet
music is a first draft, not a finished score.

It is a 5.5 GB download whose terms you have to accept on Hugging Face first. To add it, run this in the `deformer` folder:

```bash
DEFORMER_TRANSCRIBE=1 uv run --no-project --python 3.12 python tasks.py download      # Linux
$env:DEFORMER_TRANSCRIBE=1; uv run --no-project --python 3.12 python tasks.py download   # Windows (PowerShell)
```

"채보 모델" at the top right of the page then shows what is still missing, and takes your Hugging Face token.
More in [detail.md](detail.md#midi-transcription-optional).

## Better vocals, drums and bass (optional)

`DEFORMER_FISSION=1 make download` adds [Stem Fission](https://github.com/facebookresearch/stem-fission) (7.8 GB). "분리 시작" then
takes vocals, drums and bass from it and lets DeFormer separate only the rest, and "잔향 제거" removes the vocals' reverb. More in [detail.md](detail.md#stem-fission-optional).

## How long it takes

A 2:16 song on an RTX 5070 Ti (Linux):

| quality | time |
|---|---|
| 고품질 (high, the default) | about 2 min |
| 균형 (balanced) | about 1 min 20 s |
| 고속 (fast) | about 1 min |

High is measured, the other two are worked out from it. Time grows with the length of the song.
Starting the server takes up to a minute more, while the model loads and compiles.

## More

Options, the YouTube login, the faster kernels and what differs from upstream: [detail.md](detail.md).

Model weights, the transcriber's included, are CC-BY-NC 4.0 (non-commercial); Stem Fission's are MIT.
