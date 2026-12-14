import json
import sys
import time
import tempfile
import subprocess
import unittest
from pathlib import Path

import cv2
import numpy as np

from approach_geometry import estimate, pose_at
from live_view import TAIL, metadata


class GeometryTests(unittest.TestCase):
    def test_reproject_left(self):
        case=json.loads(Path(__file__).with_name('evidence').joinpath('geometry/left.json').read_text())
        for item in case['frames']:
            actual=estimate(case['camera'],item['q'],item['target_px'],'paper')
            for k in ('grip_plane_px','target_mm','delta_mm','height_effect_mm','lateral_mm'):
                np.testing.assert_allclose(actual[k],item[k],atol=.02)
            self.assertFalse(actual['inside_calibration'])

    def test_visible_gap_is_not_lateral_error(self):
        case=json.loads(Path(__file__).with_name('evidence').joinpath('geometry/left.json').read_text())
        item=case['frames'][2]
        actual=estimate(case['camera'],item['q'],item['target_px'],'paper')
        self.assertGreater(np.linalg.norm(np.subtract(actual['grip_px'],actual['target_px'])),75)
        self.assertAlmostEqual(actual['lateral_mm'],6.3,places=1)

    def test_preview_transport(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            raw=cv2.imencode('.jpg',np.zeros((480,640,3),np.uint8))[1].tobytes()
            (p/'frames.mjpeg').write_bytes(raw)
            row=dict(frame=7,monotonic_ns=time.monotonic_ns(),bytes=len(raw),offset=0,
                     motion=dict(q=[90,150,0,0,90,30]))
            (p/'frames.jsonl').write_text(json.dumps(row)+'\n')
            payload=subprocess.check_output([sys.executable,'-c',TAIL.replace('while True:', 'for _ in range(1):'),root],timeout=3)
            self.assertEqual(metadata(payload)['frame'],7)
            self.assertEqual(metadata(raw),{})
            self.assertEqual((p/'frames.mjpeg').read_bytes(),raw)
            self.assertEqual(cv2.imdecode(np.frombuffer(payload,np.uint8),0).shape,(480,640))

    def test_motion_time(self):
        q,label=pose_at(dict(motion=dict(q=[90]*6,goal=[100]*6,ms=400,ns=0),monotonic_ns=200000000))
        self.assertEqual(label,'이동 추정')
        np.testing.assert_equal(q,[95]*6)
        self.assertEqual(pose_at(dict(motion=dict(q=[90]*6,goal=[100]*6,ms=400,ns=0),
                                      monotonic_ns=1000000000)),(None,None))
