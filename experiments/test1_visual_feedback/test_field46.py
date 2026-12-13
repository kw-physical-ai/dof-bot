"""Regression checks for the supervised host pipeline. No hardware access."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from scene_pickups import review
from rule_sort import transit_duration
from learning.neck_fit import contact
import numpy as np


class FieldTests(TestCase):
    def test_preserve_precision_and_retry(self):
        self.assertEqual(transit_duration(315, "paper_turn_above_board", 88), 252)
        for tag in ["plastic_place", "vinyl_release", "wrist_adjust", "hover1"]:
            self.assertEqual(transit_duration(270, tag, 80), 270)
        self.assertEqual(transit_duration(400, "observation_yaw", 90), 400)
        self.assertEqual(transit_duration(270, "observation_yaw", 59), 270)

    def test_opposed_contacts(self):
        spans = [slice(0, 1), slice(1, 2)]
        self.assertIsNone(contact(np.array([[14, 0, -4], [14, 1, -3]]), spans))
        _, angle = contact(np.array([[14, 0, -4], [-14, 0, -3]]), spans)
        self.assertAlmostEqual(angle, 180)

    def test_distinct_candidates(self):
        with TemporaryDirectory() as tmp, patch("scene_pickups.features"), patch("scene_pickups.locate") as locate:
            first, second = Path(tmp)/"a", Path(tmp)/"b"
            first.write_bytes(b"a")
            second.write_bytes(b"b")
            for score, status in ((.5, "candidate"), (.9, "unconfirmed")):
                locate.side_effect = [dict(paper=dict(pixel=[410, 296], score=.7, margin=.15),
                                           vinyl=dict(pixel=[410, 260], score=score, margin=.15))
                                      for _ in range(2)]
                self.assertEqual(review(first, second, {})["paper"]["status"], status)
