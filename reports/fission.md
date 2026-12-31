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
Hence int8 linears (below), not attention.

## int8 linears

2026-12-31. `qkv`, `fc1` and `fc2` of the 48 transformer blocks in W8A8 with ConvRot 256 (`enable_int8`). The widths, 512 and 2048,
fit the kernel that rotates and quantizes in one pass, and it also takes in the RMSNorm before `qkv` / `fc1`, the GELU before `fc2`
and the residual after it. An 8 s chunk takes 928 ms instead of 1240-1260. GPU time of one chunk, ms:

| | fp16 | int8 |
|---|---|---|
| the three linears | 594 | 218 |
| RMSNorm + GELU | 216 | 31 |
| rotating and quantizing activations | | 165 |
| the rest | 430 | 508 |
| all | 1240 | 922 |

- The linears are only 48% of the time, which is why 2.7x faster ones give 25%.
- `out` in int8 as well saved nothing (975 against 977 ms, before the copies below were removed) and cost 0.8 dB: it stays in fp16.
- The time blocks get a transposed view. Without the `clone` in `int8_block`, each int8 linear copies it (77 ms per chunk).
- Peak VRAM hardly changes: 4.3 -> 4.2 GiB.

SNR against fp32, mean (worst) of 34 segments of 8 s from 7 songs, off the calibrated sections (`scripts/fission_gptq.py eval`):

| | vocals | drums | bass | other |
|---|---|---|---|---|
| fp16 | 64.1 (54.0) | 64.6 (50.5) | 62.0 (29.8) | 57.7 (37.6) |
| int8, round-to-nearest | 46.4 (41.7) | 49.2 (34.6) | 47.4 (33.1) | 42.2 (24.5) |
| int8, GPTQ | 50.6 (47.2) | 52.0 (39.8) | 49.9 (24.5) | 45.3 (27.6) |

GPTQ gains 3.08 ± 0.26 dB (32 of 34 segments). It was calibrated on 30 segments of five of the songs. The two others gain 2.90 ± 0.28
(強風オールバック) and 1.43 ± 1.66 dB (光よ, whose worst bass segment gets worse; fp16 is 30 dB there). Most of the round-to-nearest
error comes from the weights: with int8 weights and fp16 activations it is only 1.1-1.8 dB lower (35 other segments). The dereverb
model stays in fp16.
