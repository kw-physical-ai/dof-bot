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
    def test_left_observation_only_at_reviewed_knot(self):
        from unittest.mock import Mock
        from rule_sort import RuleRunner, Stop
        q = [145, 59, 47, 20, 112, 40]
        runner = Mock(active_grasp="vinyl", active_pickup=[115, 390])
        runner.goto.side_effect = lambda pose, **kwargs: pose
        RuleRunner.locate_fingers(runner, q, "other")
        runner.goto.assert_not_called()
        runner.active_pickup = [116, 390]
        runner.finger_gap.return_value = 34
        with self.assertRaises(Stop):
            RuleRunner.locate_fingers(runner, q, "blocked")
        runner.goto.assert_not_called()
        runner.finger_gap.return_value = 65
        RuleRunner.locate_fingers(runner, q, "checked")
        self.assertEqual([call.args[0][4] for call in runner.goto.call_args_list], [145, 112])
        runner.measure_finger_change.assert_called_with([*q[:4], 145, 40], "checked")

    def test_only_paper_uses_free_pitch_for_observation(self):
        from rule_sort import RuleRunner, Runner
        runner = object.__new__(RuleRunner)
        with patch.object(Runner, "choose_pitch", return_value=150) as choose:
            runner.active_grasp = "paper"
            self.assertIsNone(runner.choose_pitch([], [], 40))
            choose.assert_not_called()
            for material in ("vinyl", "plastic"):
                runner.active_grasp = material
                self.assertEqual(runner.choose_pitch([], [], 40), 150)
            self.assertEqual(choose.call_count, 2)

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

    def test_reviewed_neck_path(self):
        from rule_sort import REVIEWED_NECK_ROUTES, reviewed_neck_route
        for pixel, route in REVIEWED_NECK_ROUTES.items():
            fit = dict(pickup=list(pixel), route=route, model={"view": [.6, .6]})
            self.assertTrue(reviewed_neck_route(list(pixel), fit))
            self.assertFalse(reviewed_neck_route([300, 300], fit))
            self.assertFalse(reviewed_neck_route(list(pixel), dict(fit, route=route[:-1])))
            self.assertFalse(reviewed_neck_route(list(pixel), dict(fit, model={"view": [.1, .6]})))

    def test_last_pose_before_lift_review(self):
        from learning.lift_crops import last_lift_pose
        move = dict(event="moved", tag="plastic_lift")
        events = [dict(move, step=1), dict(move, step=2), dict(event="visual_review", phase="lift"), move]
        self.assertEqual(last_lift_pose(events, "plastic")["step"], 2)
        with self.assertRaises(ValueError):
            last_lift_pose([dict(event="grip"), move], "plastic")

    def test_stationary_body_veto(self):
        from rule_sort import stationary_right_bottle, Stop
        image = np.random.default_rng(1).integers(0, 255, (480, 640), dtype=np.uint8)
        self.assertTrue(stationary_right_bottle(image, image))
        self.assertFalse(stationary_right_bottle(image, np.roll(image, 6, axis=1)))
        self.assertFalse(stationary_right_bottle(image*0, image*0))
        with self.assertRaises(Stop):
            stationary_right_bottle(image, None)

    def test_wrist_motion_relative_to_board(self):
        from learning.wrist_push import relative_shift
        image = np.random.default_rng(3).integers(0, 255, (480, 640), dtype=np.uint8)
        shifted = np.roll(image, 2, axis=1)
        self.assertEqual(relative_shift(image, shifted), [0, 0])
        shifted[280:420] = np.roll(shifted[280:420], -9, axis=1)
        self.assertEqual(relative_shift(image, shifted), [-9, 0])
        self.assertIsNone(relative_shift(image*0, shifted))

    def test_centered_neck(self):
        from rule_sort import centered_neck
        self.assertTrue(centered_neck([13.5, 14.1]))
        for bad in (None, [13], [12, 14.5], [10, 10], [17, 17], [float("nan"), 14]):
            self.assertFalse(centered_neck(bad))

    def test_stop_on_first_missed_open_command(self):
        from rule_sort import check_jaw_opening, Stop
        with self.assertRaises(Stop):
            check_jaw_opening(126, 134)
        check_jaw_opening(126, 127)


class MotionEvidenceTests(TestCase):
    def test_coherence(self):
        from pet_motion import summarize
        self.assertEqual(summarize([[1, 0]]*12)['status'], 'stationary')
        self.assertEqual(summarize([[20, 15]]*9 + [[1, 0]])['status'], 'coherent_motion')
        for data in ([], [[22, 14]]*7, [[20, 15]]*5 + [[0, 0]]*5, [[5, 0]]*10):
            self.assertEqual(summarize(data)['status'], 'inconclusive')


class DropTests(TestCase):
    def test_fixed_destinations_keep_grip_until_opening(self):
        from rule_sort import placement_poses, COLORS
        expected = {
            'plastic': ('green', [[151, 58, 30, 64, 91], [151, 56, 30, 64, 91]], 60),
            'paper': ('blue', [[86, 21, 64, 70, 90]], 40),
            'vinyl': ('red', [[32, 63, 24, 58, 90]], 30),
        }
        for material, (pad, poses, opening) in expected.items():
            self.assertEqual(COLORS[material], pad)
            for grip in (124, 138, 160):
                targets = placement_poses(material, grip)
                self.assertEqual(targets[:-1], [q+[grip] for q in poses])
                self.assertEqual(targets[-1], poses[-1]+[opening])

    def test_right_blue_is_explicit_and_isolated(self):
        from rule_sort import placement_poses
        self.assertEqual(placement_poses('paper', 137, blue_right=True)[0][0], 83)
        self.assertEqual(placement_poses('paper', 137)[0][0], 86)
        for material in ('plastic', 'vinyl'):
            self.assertEqual(placement_poses(material, 138, blue_right=True),
                             placement_poses(material, 138))
