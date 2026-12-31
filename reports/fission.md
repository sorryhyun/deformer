# Stem Fission v1-Large

Measurements behind `app/fission.py`. RTX 5070 Ti, 2026-12-31, one song (DECO*27 - モニタリング, 3:01), quality `medium` (one
pass, two overlapping chunks). Its separation has not been scored against DeFormer's.

| | whole song | peak VRAM, allocated / reserved |
|---|---|---|
| upstream as it is (bf16, SDPA, eager) | 76.8 s | 5.2 / 7.6 GiB |
| fp16, FlashAttention, compiled | 61.0 s | 4.3 / 4.9 GiB |

Compiling takes about 10 s more, once per server run. `high` is 3x and `highest` 6x the work of `medium` (upstream's table, not
timed here).

SNR against an fp32 pass, 40 s of the song, eager, same speed:

| | vocals | drums | bass | other |
|---|---|---|---|---|
| bf16 | 43.6 | 43.8 | 45.7 | 36.0 |
| fp16 | 63.0 | 64.2 | 66.7 | 56.0 |

Where a compiled chunk's 1344 ms go: time blocks 43%, band blocks 40%, spectral encoder and decoder 12%, audio encoder and the
rest 6%. By kernel: linears about 56%, RMSNorm 9%, GELU 8%, FlashAttention 7%, the spectral attention (learned bias, so SDPA) 4%.
So int8 linears are the next thing to try, not attention.
