# Quality of the transcription

Measurements behind `app/transcribe.py` and `app/cleanup.py`.

## Sections and prompts (`transcribe.decode`)

28 stems of five songs, first 150 s. There is no reference score, so by fit to the stem's spectrum, loud chunks left
without a note, and seconds of notes held through silence:

| | fit | empty loud chunks | notes in silence |
|---|---|---|---|
| even cuts, the library's forcing | 0.556 | 14 | 582 s |
| cuts where quiet, prompts only with held notes (adopted) | 0.563 | 8 | 475 s |
| no cuts at all (about twice the time) | 0.557 | 14 | 605 s |

- The gain in fit is mostly one `keys` stem. Decoding two whole songs took 57.3 -> 63.6 s and 34.5 -> 36.0 s.
- The library also forces "nothing sounding", after which the model sometimes ends a loud chunk at once, and the empty
  chunk leads to the next one. Forcing it at the quiet cuts only is worse too: it lost 55 s of that `keys` stem.
- F1 against the uncut result is no measure of quality: the uncut result has the same faults.
- Without sections and with the library's forcing, the notes equalled the library's (10 s of 8 stems, before this change).

## Beat tracking

It must get the mix at its own sample rate: from the 16 kHz one it read 137 BPM 4/4 (ロストアンブレラ) as 274 without a
meter.

## Velocities (`transcribe.velocities`)

One song's notes rendered with random velocities through a soundfont, rank correlation per stem: 0.50-0.79 (`keys` and
`strings` lowest). Taking the energy at a note's own frequencies instead gave 0.38 for drums and 0.47 for `e_guitar`,
against 0.79 and 0.66, but 0.88 for `bass` (one note at a time) against 0.77.

## Corrections (`cleanup.py`)

- `merge_doubles`: 28-29% of two songs' bass notes and 12-24% of `keys` are one note written for several instruments.
  `bass` becomes one instrument; other stems keep theirs, since clean / distorted guitar is a real change of sound.
- `join_held` joins a run where neither the pitch's harmonics rise by `RISE` nor the whole spectrum by `ATTACK`. On three
  guitar stems, of the notes that start anew over ringing ones, 3-4% show neither (harmonics alone: 12-14%), and 45-58%
  of moments inside a long note do. Most runs are real strokes: 13-17% of the notes go, not the 58-87% that are in runs.
- Guitars only: on bass and vocals the harmonics alone separate worse.

## Against a score: Slakh2100

`scripts/slakh_eval.py`, seconds 30-90 of tracks 1-8 (stems and MIDI from BabySlakh, separated from the 44.1 kHz mixes).
The scores are from Lakh MIDI, which MuScriptor was pre-trained on, so compare conditions, not levels. All eight bass
parts and some others sound an octave below their MIDI.

Onset F1 over all pitched stems, counting the notes of stems the song does not have:

| | raw notes | corrected |
|---|---|---|
| original stems | 0.743 | 0.767 |
| separated stems | 0.440 | 0.466 |

- `merge_doubles` is most of the gain: `bass` 0.646 -> 0.823, `keys` 0.468 -> 0.495.
- `join_held` on separated guitars: 267 of the 330 notes it joined were no stroke. `ac_guitar` 0.682 -> 0.697 (with
  offsets 0.356 -> 0.378); `e_guitar` stays at 0.390 (0.203 -> 0.193).
- A fifth of the notes come from stems the song does not have, 3-17 dB below the loudest, so `QUIET_DB` cannot tell them.
- Notes are not cut short: on the original stems the median length is 1.0-1.4 times the score's.
- Not adopted: dropping a note that another stem has 12 dB louder. 1879 wrong notes and 341 right ones go, about +0.02
  overall, but `ac_guitar` 0.697 -> 0.664.
- A rounding error in the audio (-110 dB) changed one weak stem from 261 to 371 notes, so do not read much into one stem
  of one track.
