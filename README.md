# DeFormer web UI

Minimal web front end for [facebook/DeFormer](https://huggingface.co/facebook/DeFormer)
(12-stem music source separation), tuned to run on a 16 GB GPU.

## Setup

```bash
git clone https://github.com/facebookresearch/DeFormer.git   # tested at 5adac7a
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ./DeFormer fastapi uvicorn python-multipart
hf download facebook/DeFormer deformer_s.pt deformer_m.pt --local-dir checkpoints
```

## Run

```bash
.venv/bin/python app/server.py        # http://localhost:8000
```

`HOST` / `PORT` set the address; `DEFORMER_COMPILE=0` turns off torch.compile.
Results are written to `jobs/<id>/` as 16-bit FLAC; `http://localhost:8000/#<id>` reopens one.

## What differs from upstream inference

- `app/lowmem.py`: the released forward decodes all 12 slots at once and runs each De-Mix layer
  over the whole latent (sized for 80 GB GPUs). Here slots are decoded 4 at a time and De-Mix
  attention / MLP run in chunks. Same math; outputs differ only by bf16 rounding.
- Hot submodules are `torch.compile`d per module (about 2x faster, about half the VRAM).

Speed on an RTX 5070 Ti (16 GB), 3:01 song, overlap 0.25: DeFormer-S about 52 s, DeFormer-M about 154 s.

Model weights are CC-BY-NC 4.0 (non-commercial).
