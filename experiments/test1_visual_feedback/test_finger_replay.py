import json
from pathlib import Path
import unittest

import numpy as np

from approach_geometry import visible_fingers
from replay_fingers import predict


class FingerReplay(unittest.TestCase):
    def test_trial_exclusion(self):
        rows = np.array([[1, 45, 370, 124, 4, 0], [1, 44, 380, 124, 3, 2],
                         [2, 320, 300, 90, 5, 8], [3, 220, 250, 90, 3, 4]], float)
        expected = predict(rows)[:2]
        rows[:2, 4:] += 80
        np.testing.assert_allclose(predict(rows)[:2], expected)
        with self.assertRaises(ValueError):
            predict(rows[:2])

    def test_left_arm_blocks_one_tip_even_with_black_image(self):
        case = json.loads(Path(__file__).with_name('evidence').joinpath('geometry/left.json').read_text())
        ref = np.full((480, 640), 255, np.uint8)
        for frame in case['frames']:
            tips = visible_fingers(ref, 255-ref, case['camera'], frame['q'])
            self.assertLess(tips[1]['visible'], .01)
            self.assertFalse(tips[1]['ok'])
        q = [54, 85, 19, 26, 89, 40]
        self.assertFalse(any(t['ok'] for t in visible_fingers(ref, ref, case['camera'], q)))

    def test_outline_shift_and_ambiguity(self):
        from approach_geometry import tip_shift
        mask = np.zeros((120, 120), np.uint8)
        mask[50:64, 54:65] = 1
        dark = np.roll(mask, (23, -19), axis=(0, 1))
        self.assertEqual(tip_shift(mask, mask, dark), [-19, 23])
        self.assertIsNone(tip_shift(mask, mask, dark | mask))
        self.assertIsNone(tip_shift(mask, mask, np.ones_like(mask)))
