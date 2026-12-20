# DeFormer web UI

Minimal web front end for [facebook/DeFormer](https://huggingface.co/facebook/DeFormer)
(12-stem music source separation), tuned to run on a 16 GB GPU.

## Usage

```bash
make download   # clone upstream code (pinned), create .venv with uv, fetch + verify deformer_m.pt
make start      # http://127.0.0.1:8000, opened in the browser  (make start HOST=0.0.0.0 PORT=9000, OPEN=0 to skip)
```

Only DeFormer-M is used. The model loads and compiles when the server starts (about 30-60 s).
`DEFORMER_COMPILE=0 make start` skips torch.compile. Results go to `jobs/<id>/` as 16-bit FLAC;
`http://localhost:8000/#<id>` reopens one. Needs `git`, `uv` and a CUDA GPU with 16 GB.

## What differs from upstream inference

- `app/lowmem.py`: the released forward decodes all 12 slots at once and runs each De-Mix layer
  over the whole latent (sized for 80 GB GPUs). Here slots are decoded 4 at a time and De-Mix
  attention / MLP run in chunks. Same math; outputs differ only by bf16 rounding.
- Hot submodules are `torch.compile`d per module (about 2x faster, about half the VRAM).

Speed on an RTX 5070 Ti (16 GB), 3:01 song, overlap 0.25: about 154 s.

Model weights are CC-BY-NC 4.0 (non-commercial).
