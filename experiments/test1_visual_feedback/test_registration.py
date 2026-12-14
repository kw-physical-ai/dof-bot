import unittest
import numpy as np
from live_registration import registered_scene, registered_image
from rule_sort import camera_point
from preview73 import pads
import cv2


class Registration(unittest.TestCase):
    def test_fixed_offset_applies_once(self):
        camera=dict(camera_matrix=[[650,0,319.5],[0,650,239.5],[0,0,1]],
                    distortion=[0.]*5,camera_rvec=[0.,0.,0.],camera_tvec_mm=[0.,0.,500.])
        base=dict(camera_override=camera,known_pad_pixels={'red':[580,280]},
                  workspace_polygon_px=[[120,180],[320,440],[460,200]])
        amended=registered_scene(base,-2)
        self.assertEqual(camera['camera_matrix'][0][2],319.5)
        self.assertEqual(amended['known_pad_pixels']['red'],[578,280])
        self.assertEqual(amended['workspace_polygon_px'][0],[118,180])
        for z in [14.35,94.35]:
            np.testing.assert_allclose(camera_point([240,300],z,camera),
                        camera_point([238,300],z,amended['camera_override']))

    def test_shift_sign(self):
        img=np.zeros((480,640,3),np.uint8)
        cv2.rectangle(img,(210,120),(270,180),(255,0,0),-1)
        self.assertEqual(pads(registered_image(img,-2))['blue'],[238,150])

class LiveView(unittest.TestCase):
    def test_stream_rejects_stale_tail(self):
        import json, tempfile, time, subprocess,sys
        from pathlib import Path
        from live_view import TAIL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'frames.mjpeg').write_bytes(b'oldnew')
            now=time.monotonic_ns()
            with (root/'frames.jsonl').open('w') as f:
                for i,age in enumerate([2_000_000_000,0,0]):
                    print(json.dumps(dict(frame=i+1,monotonic_ns=now-age,offset=i*3,bytes=3)),file=f)
            with subprocess.Popen([sys.executable,'-c',TAIL,tmp],stdout=subprocess.PIPE) as proc:
                try:
                    import select
                    self.assertTrue(select.select([proc.stdout],[],[],2)[0])
                    self.assertEqual(proc.stdout.read(3),b'new')
                finally:
                    proc.terminate()

class Hover(unittest.TestCase):
    def test_left_paper_uses_verified_observation_only(self):
        from rule_sort import RuleRunner, Stop
        from unittest.mock import Mock
        r=Mock(active_grasp='paper',active_pickup=[126,358])
        r.finger_gap.return_value=72
        start=[136,78,14,47,90,39]
        turned=[136,78,14,47,125,39]
        r.goto.side_effect=[turned,start]
        r.measure_finger_change.return_value=[2,-1]
        self.assertEqual(RuleRunner.locate_fingers(r,start,'hover'),[2,-1])
        self.assertEqual([call.args[0] for call in r.goto.call_args_list],[turned,start])
        r.goto.reset_mock()
        r.finger_gap.return_value=30
        with self.assertRaises(Stop):
            RuleRunner.locate_fingers(r,start,'hover')
        r.goto.assert_not_called()
