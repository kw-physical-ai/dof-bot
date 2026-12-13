from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

import cv2
import numpy as np

import lift_motion
from sim.field_timing import segments
from sim.sort_sim import episode, train
from sort3 import fetch_lift_view


class MotionTests(TestCase):
    def test_stationary_and_moving(self):
        rng = np.random.default_rng(7)
        base = np.full((480,640),205,np.uint8)
        base[200:260,300:360] = rng.integers(120,230,(60,60))
        for delta in (0,2):
            data = lift_motion.track((np.roll(base,k*delta,axis=1) for k in range(10)),[330,230])
            self.assertGreater(data["tracks"],8)
            self.assertAlmostEqual(data["displacement"],9*delta,delta=1)
            self.assertEqual(data["frames"],10)

    def test_corrupt_video_rejected(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"frames.mjpeg").write_bytes(b'bad')
            (d/"frames.jsonl").write_text(json.dumps(dict(frame=1,bytes=3,offset=0)))
            with self.assertRaises(ValueError):
                list(lift_motion.read_clip(d,1,2))

    def test_ranges_and_index(self):
        with TemporaryDirectory() as tmp, patch("sort3.remote") as remote:
            for bounds in [(1,1),(1,302),(0,1)]:
                with self.assertRaises(ValueError):
                    fetch_lift_view("dir",Path(tmp),"",*bounds)
            remote.assert_not_called()
            remote.return_value=b'{"frame":1,"offset":0,"bytes":12}\n'
            with self.assertRaises(ValueError):
                fetch_lift_view("dir",Path(tmp),"",1,2)
            self.assertEqual(remote.call_count,1)

    def test_seed_and_floor(self):
        model=train(0,123)
        args=dict(field_rules=True,min_clearance=6,measurements=3,trace=True)
        self.assertEqual(episode(model,12,**args),episode(model,12,**args))
        with self.assertRaises(ValueError):
            episode(model,12,min_clearance=0)

    def test_review_time_clipped_at_first_contact(self):
        events=[dict(event="visual_review",t=2),dict(event="visual_review",t=5),
                dict(event="visual_decision",t=7),dict(event="visual_review",t=12),
                dict(event="visual_decision",t=15),
                dict(event="transfer_complete",t=20,material="paper",contact_seconds=10),
                dict(event="transfer_complete",t=40,material="plastic",contact_seconds=35)]
        first,second=segments(events)
        self.assertEqual(first["total"],[20,12])
        self.assertEqual(first["contact"],[10,5])
        self.assertEqual(second["contact"],[15,15])


class AlignmentTests(TestCase):
    def test_red_trim_does_not_mask_moved_target(self):
        from board_alignment import compare
        from rule_sort import HOME
        def photo(delta):
            board = np.full((480,640,3),215,np.uint8)
            cv2.rectangle(board,(560,0),(639,300),(12,8,64),-1)
            cv2.rectangle(board,(542,240+delta),(639,325+delta),(0,0,190),-1)
            cv2.rectangle(board,(44,290),(108,359),(0,145,0),-1)
            return board
        ref = photo(0)
        stable = compare(ref,[ref,ref],HOME)
        self.assertTrue(stable["home"] and stable["board_matches"])
        shifted = compare(ref,[photo(-8),photo(-8)],[48,90,17,18,124,173])
        self.assertFalse(shifted["home"] or shifted["motion_enabled"] or shifted["board_matches"])
        self.assertEqual(shifted["offsets_px"][0]["red"],[0.,-8.])

    def test_projection_does_not_renormalize_clipped_finger(self):
        from sim.camera_layout import fractions, view_at
        eye=np.zeros(3)
        r=view_at(np.eye(3),eye,np.array([0.,0.,1.]))
        np.testing.assert_allclose(r,np.eye(3))
        square=np.array([[-10,30,1],[10,30,1],[10,50,1],[-10,50,1]],float)
        parts={"Rlink2_Link":square,"Llink2_Link":square+[100,0,0]}
        right,left=fractions(parts,(eye,r,np.eye(3)))
        self.assertEqual(right['unobstructed'],1.)
        self.assertAlmostEqual(right['visible'],11/21,places=3)
        self.assertEqual(left['visible'],1.)
