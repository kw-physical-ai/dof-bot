"""Replay measured pickup poses without accessing hardware."""
from unittest import TestCase
from unittest.mock import Mock, patch

from rule_sort import HOME, RuleRunner, Runner, Stop, auto, placement_poses


class FixedMoveTests(TestCase):
    def replay(self, name, start, grip, fast):
        runner = object.__new__(RuleRunner)
        runner.arm = auto.JawClampedArm(auto.HERE / "vendor_hulls.json")
        runner.plane = [14.35, 0, 0]
        runner.log = Mock()
        runner.stream = runner.wrist = Mock(error=None, last_frame_at=float("inf"))
        q = start.copy()
        runner.rig = Mock(read=q.copy)
        commands = []

        def write(_, target, ms):
            commands.append((target, ms))
            q[:5] = target[:5]  # Loaded jaw stays short of its commanded position.
            return q.copy()

        poses = placement_poses(name, grip)
        move = runner.fixed_move if fast else runner.goto
        with patch.object(Runner, "write", write):
            move([q[0], *HOME[1:5], grip], min_gap=27, tag=name+"_raise_for_transfer")
            move([poses[0][0], *HOME[1:5], grip], min_gap=27, tag=name+"_turn_above_board")
            for pose in poses[:-1]:
                move(pose, min_gap=12, tag=name+"_place")
        self.assertEqual(q[:5], poses[-1][:5])
        self.assertIsNone(runner.fixed_hold)
        return commands

    def test_fast_path_holds_jaw_and_shortens_transit(self):
        for name, start, grip in [
            ("paper", [98,89,7,36,90,142], 147),
            ("vinyl", [39,70,45,10,124,173], 175),
            ("plastic", [90,150,0,0,90,122], 124),  # synthetic raised start
        ]:
            with self.subTest(name=name):
                old = self.replay(name, start, grip, False)
                new = self.replay(name, start, grip, True)
                self.assertEqual({q[5] for q, _ in new}, {grip})
                self.assertLess(len(new), len(old))
                self.assertLess(sum(ms+175 for _, ms in new), sum(ms+175 for _, ms in old))
                if name == "vinyl":
                    self.assertEqual([q[1] for q, _ in new[-4:]], [72,69,66,63])

    def test_between_command_clearance_and_fault_reset(self):
        runner = object.__new__(RuleRunner)
        runner.rig = Mock(read=lambda: [90,150,0,0,90,140])
        runner.finger_gap = lambda q: 5 if q[0] == 93 else 90
        runner.goto = Mock(side_effect=Stop("stale stream"))
        with self.assertRaisesRegex(Stop, "clearance"):
            runner.fixed_move([106,150,0,0,90,147], min_gap=27, tag="paper_turn_above_board")
        runner.goto.assert_not_called()
        with self.assertRaisesRegex(Stop, "stale stream"):
            runner.fixed_move([82,150,0,0,90,147], min_gap=27, tag="paper_turn_above_board")
        self.assertIsNone(runner.fixed_hold)
