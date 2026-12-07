import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from school_pdf import place_paper as placement


class PlacementTests(unittest.TestCase):
    def run_placement(self, start, *, stop_after_first=False, stall=False, direct=False,
                      recording=None):
        angles = dict(enumerate(start, 1))
        writes = []
        clock = 100.0

        def wait(seconds):
            nonlocal clock
            clock += seconds
            return False

        def poll_input(*_):
            collector.frames.update({0: (clock, None), 1: (clock, None)})
            return stop_after_first and bool(writes)

        def write(joint, target, duration):
            writes.append((joint, target, angles.copy()))
            delta = abs(angles[joint] - target)
            if direct and joint != 6:
                self.assertLessEqual(delta, placement.DIRECT_STEP)
                self.assertEqual(duration, max(placement.DIRECT_MIN_MOVE_MS,
                                               delta * placement.DIRECT_MS_PER_DEGREE))
            else:
                self.assertEqual(duration, placement.MOVE_MS)
                self.assertLessEqual(delta, placement.STEP)
            if not stall:
                angles[joint] = target

        collector = SimpleNamespace(
            quit=SimpleNamespace(is_set=lambda: False, wait=wait),
            lock=nullcontext(), practicing=recording is None, active=recording is not None,
            episode=SimpleNamespace(meta=recording) if recording is not None else None,
            count=9, frames={}, command=None, status={},
            poll_input=poll_input, require_input=lambda: None,
            checked_angles=lambda *args, **kwargs: angles.copy(),
            following=SimpleNamespace(reset=lambda: None),
            finish=lambda reason: recording.update(finished=reason),
        )
        if recording is not None:
            recording['steps'] = 12
        pad = SimpleNamespace(stopped=False, ready=True, wanted=lambda: {})
        with patch.object(placement.time, 'monotonic', side_effect=lambda: clock):
            try:
                placement.run_placement_command(
                    collector, SimpleNamespace(Arm_serial_servo_write=write), pad, None, direct=direct)
            except RuntimeError as error:
                return writes, error
        return writes, None

    def test_approaches_directly_from_multiple_base_angles(self):
        for start in ((50, 59, 0, 79, 90, 99),
                      (90, 60, 8, 76, 90, 99),
                      (129, 60, 12, 76, 90, 99),
                      (105, 44, 0, 107, 90, 112)):
            with self.subTest(start=start):
                writes, error = self.run_placement(start)
                self.assertIsNone(error)
                first_release = next(i for i, write in enumerate(writes) if write[0] == 6)
                self.assertTrue(all(write[0] == 6 for write in writes[first_release:]))
                self.assertLessEqual(abs(writes[-1][1] - placement.RELEASE_ANGLE), 1)
                release_pose = writes[first_release][2]
                for joint, target in enumerate((86, 34, 60, 67, 90), 1):
                    self.assertLessEqual(abs(release_pose[joint] - target), 3)
                first_turn = next(before for joint, _, before in writes if joint == 1)
                self.assertGreaterEqual(first_turn[2], 58)
                self.assertGreaterEqual(first_turn[3], 18)
                self.assertLessEqual(first_turn[4], 78)
                if start[0] == 50:
                    self.assertLessEqual(max(target for joint, target, _ in writes if joint == 1), 90)

    def test_outside_start_range_does_not_move(self):
        writes, error = self.run_placement((50, 59, 0, 125, 90, 99))
        self.assertIsNone(error)
        self.assertEqual(writes, [])

    def test_does_not_close_an_already_open_gripper(self):
        writes, error = self.run_placement((50, 59, 0, 79, 90, 77))
        self.assertIsNone(error)
        self.assertTrue(all(write[0] != 6 for write in writes))

    def test_direct_path_uses_fewer_waypoints_and_same_release_pose(self):
        start = (105, 44, 0, 107, 90, 112)
        legacy, legacy_error = self.run_placement(start)
        direct, direct_error = self.run_placement(start, direct=True)
        self.assertIsNone(legacy_error)
        self.assertIsNone(direct_error)
        self.assertLess(len(direct), len(legacy))
        self.assertLess(len(placement.direct_placement_waypoints(dict(enumerate(start, 1)))),
                        len(placement.placement_waypoints(dict(enumerate(start, 1)))))
        self.assertTrue(all(target <= 112 for joint, target, _ in direct if joint == 6))
        for writes in (legacy, direct):
            release = next(before for joint, _, before in writes if joint == 6)
            for joint, target in enumerate(placement.RELEASE_POSE, 1):
                self.assertLessEqual(abs(release[joint] - target), 3)
            self.assertLessEqual(abs(writes[-1][1] - placement.RELEASE_ANGLE), 1)

    def test_direct_stall_stops_before_release(self):
        writes, error = self.run_placement((105, 44, 0, 107, 90, 112),
                                          direct=True, stall=True)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(len(writes), 1)
        self.assertNotEqual(writes[0][0], 6)

    def test_recording_keeps_the_manual_boundary_and_stops_after_direct_placement(self):
        start = (105, 44, 0, 107, 90, 112)
        metadata = {}
        writes, error = self.run_placement(start, direct=True, recording=metadata)
        self.assertIsNone(error)
        self.assertTrue(writes)
        transfer = metadata['automatic_placement']
        self.assertEqual(transfer['after_manual_step_count'], 12)
        self.assertEqual(transfer['after_manual_frame_count'], 9)
        self.assertEqual(transfer['state'], 'completed')
        self.assertLessEqual(abs(transfer['final_angles'][6] - placement.RELEASE_ANGLE), 1)
        self.assertIn('finished', metadata)

    def test_stopped_recording_placement_marks_interruption_without_releasing(self):
        metadata = {}
        writes, error = self.run_placement((105, 44, 0, 107, 90, 112),
                                          direct=True, recording=metadata, stop_after_first=True)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(metadata['automatic_placement']['state'], 'interrupted')
        self.assertTrue(all(joint != 6 for joint, _, _ in writes))
        self.assertNotIn('finished', metadata)

    def test_button_11_cannot_move_during_recording(self):
        metadata = {}
        writes, error = self.run_placement((105, 44, 0, 107, 90, 112), recording=metadata)
        self.assertEqual(writes, [])
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(metadata, {'steps': 12})

    def test_interruption_or_stall_never_releases(self):
        start = (50, 59, 0, 79, 90, 99)
        for conditions, expected in (({'stop_after_first': True}, 1), ({'stall': True}, 2)):
            with self.subTest(conditions=conditions):
                writes, error = self.run_placement(start, **conditions)
                self.assertIsInstance(error, RuntimeError)
                self.assertEqual(len(writes), expected)
                self.assertTrue(all(write[0] != 6 for write in writes))
