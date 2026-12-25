# Precision and speed of the separation path

Measurements behind `app/lowmem.py`, `app/int8_linear.py` and `app/fa2_attention.py`. RTX 5070 Ti, 4 s segments, SNR of
the stems against an fp32 pass.

How to compare variants: against an fp32 pass, not against bf16, and on 30 or more segments, since any change moves a
single segment by about ±2 dB. `scripts/int8_gptq.py eval` does this.

## Body dtype: fp16 instead of upstream's bf16

Two songs, four segments each:

| | bf16 body | fp16 body |
|---|---|---|
| without int8 | 44.2 / 44.5 dB | 60.3 / 60.8 dB |
| int8, GPTQ weights | 43.5 / 43.9 dB | 50.8 / 52.7 dB |
| int8, round-to-nearest weights | | 47.6 / 49.3 dB |

Same speed (1555 vs 1558 ms per segment). bf16 hurt mostly in `fusions.1` and the encoder.

## int8: which linears

- The table above is from before `FLOAT_MLP_BLOCKS`. The MLPs of blocks 8-11 lose the most to int8; keeping them in fp16
  gains 0.90 ± 0.22 dB over 31 segments of four songs (per-song means 46.9-53.6 dB, without int8 58.0-60.5) for 6% more
  time (1561 -> 1653 ms per segment). The GPTQ file still holds their codes, unused.
- ConvRot: only group 256 has a kernel that rotates and quantizes in one pass; smaller groups add a separate rotation
  matmul. The input widths, 768 (`qkv`, `fc1`) and 3072 (`fc2`), divide by 256. `out` stays unrotated: rotation costs
  more than it gains there.
- int8 on `fusions.1` drops the stems to 32 dB. On `fusions.0` it would save another ~4%; its ~0.6 dB cost was measured
  under the old bf16 body, so re-measure before using it.

## Where the int8 error comes from

2026-12-25, against the fp16 path without int8 (compiled), 22 segments outside the calibration: Slakh tracks 1-10 and
three each of four songs. Two fp16 runs whose input differs by a gain of 1.001 are already 56.5 dB apart: that floor is
in every number here (24% of the app's error), so compare a change of one layer with it, not with infinity.

Only one kind in int8, floor taken off, share of the app's error (median; 5-95% bootstrap): `fc2` 24% (20-28),
`freq.qkv` 20% (16-28), `fc1` 12% (6-17), `time.qkv` 12% (8-21), `freq.out` 6% (4-8), `time.out` 2% (1-3). By block (the
MLPs of 8-11 in fp16), 7, 11 and 10 make 7-9% each, the others 4% or less, most of them at the floor. The shares of the blocks add
up to 37% only: errors of several blocks reinforce each other.

Back to fp16 from the app's setup:

| | SNR | minus app | ms per segment |
|---|---|---|---|
| app | 48.9 dB | | 1590 |
| `out` (all 24) | 50.0 | +1.09 ± 0.37 | 1623 |
| `fc2` of blocks 0-7 | 50.0 | +1.06 ± 0.61 | 1713 |
| `freq.qkv` | 49.4 | +0.43 ± 0.38 | 1682 |
| MLP of block 7 | 49.2 | +0.29 ± 0.29 | 1618 |

`out` gains the most for its time and is adopted (`FLOAT_ATTN`). It was the best of four on these 22 segments and has not
been measured on others, so the real gain may be smaller. On きくおはな - 光よ the stems are 44.8 dB from the fp16 path with
it; the whole song (4:33) took 227 s, and 272 s without int8. The GPTQ file still holds the codes of `out`, unused. "App"
in this section is the setup before that change.

## GPTQ weights

- Calibrated on 21 segments of three songs, through the bf16 body; both songs in the table above are among them.
- One held-out song (きくおはな - 光よ) loses more to int8: 43 dB over ten segments (35-63 dB each), where the fp16 path
  without int8 is 59 dB. A 254 kbps source instead of a 130 kbps one does not change that.
- More songs do not help. A new run on 109 segments of seven YouTube songs (~250 kbps, the three above among them; fp16
  path, 2026-12-25) equals the published weights on Slakh2100, which neither run was calibrated on: 45.8 dB both over 40
  segments of 20 tracks, difference -0.02 ± 0.43 dB (15 of 40 better). `scripts/slakh_eval.py` on tracks 1-8: SDR 5.2 dB
  both (-0.002 ± 0.006), onset F1 0.466 -> 0.459 (mean of tracks -0.002 ± 0.005). Not adopted.

## FlashAttention

Only the Linux `sm120` wheel has been run with this app; the timing is in `detail.md`.
