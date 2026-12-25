"""The scoring of scripts/slakh_eval.py; its data and runs are not tested."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import slakh_eval


def test_a_note_of_the_score_is_found_once():
    score = [[1, 2, 60], [3, 3.1, 62]]
    assert slakh_eval.matched([[1.04, 2.1, 60, 90], [1.0, 1.2, 60, 90], [3, 3.14, 62, 90], [3, 3.1, 63, 90]], score) == 2
    assert slakh_eval.matched([[1.04, 2.1, 60, 90], [3, 3.2, 62, 90]], score, ends=True) == 1   # 0.1 s late on a 0.1 s note
    assert slakh_eval.matched([[1.06, 2, 60, 90]], score) == 0


def test_the_octave_a_stem_sounds_in():
    t = np.arange(4 * slakh_eval.SR) / slakh_eval.SR
    wav = np.zeros(len(t), dtype=np.float32)
    played = [(0, 1, 40), (1, 2, 43), (2, 3, 45), (3, 3.9, 47)]
    for a, b, pitch in played:
        f = 440 * 2 ** ((pitch - 69) / 12)
        wav += ((t >= a) & (t < b)) * sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 9)).astype(np.float32) * .1
    for written in (0, 12):
        assert slakh_eval.sounding_octave(wav, [[a, b, p + written] for a, b, p in played]) == -written
