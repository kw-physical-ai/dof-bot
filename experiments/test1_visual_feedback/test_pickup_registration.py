import unittest
from copy import deepcopy
from pickup_memory import registration_delta
from live_registration import registered_scene


class PickupRegistration(unittest.TestCase):
    def test_only_known_session_shift(self):
        a=dict(camera_matrix=[[650,0,319.5],[0,650,239.5],[0,0,1]],
               camera_rvec=[1,2,3], camera_tvec_mm=[0,0,500],
               distortion=[0]*5,radial_origin_xy_mm=[0,0])
        b=registered_scene(dict(camera_override=a,known_pad_pixels={}),-2)['camera_override']
        self.assertEqual(registration_delta(a,b,-2),-2)
        self.assertEqual(registration_delta(b,b,-2),0)
        for shift in (0,2,4):
            self.assertIsNone(registration_delta(a,b,shift))
        for key in ('camera_rvec','distortion','camera_tvec_mm'):
            c=deepcopy(b)
            c[key][0]+=.1
            self.assertIsNone(registration_delta(a,c,-2))
        self.assertEqual(a['camera_matrix'][0][2],319.5)

    def test_registered_pet_round_trip(self):
        from argparse import Namespace
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from watch_scene import full_scene_plan
        from rule_sort import project
        cam=json.loads((Path(__file__).parent/'evidence/geometry/left.json').read_text())['camera']
        base=registered_scene(dict(camera_override=cam,known_pad_pixels={}),-2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            np.savez(path/'test.npz',x=[0])
            args=Namespace(pickup_bank=path/'test.npz',rim_height_mm=80,camera='a',canvas_map='b')
            runner=Namespace(canvas=lambda xy:14.35,cam=cam)
            hits=dict(plastic=dict(status='candidate',pixel=[96,298]))
            with patch('scene_pickups.review',return_value=hits), patch('scene_pickups.rim_center',return_value=[95,297]), \
                    patch('rule_sort.make_runner',return_value=runner), patch('watch_scene.cv2.imread'), \
                    patch('watch_scene.plan',side_effect=lambda args:json.loads(args.annotations.read_text())):
                p=full_scene_plan(args,'a','b',path,base,[90]*6,{'green':[22,390]})['proposal']
            xy=p['reviewed_pickup_xy']['plastic']
            np.testing.assert_allclose(project([*xy,94.35],base['camera_override']),[95,297],atol=.1)
            np.testing.assert_allclose(project([*xy,14.35],base['camera_override']),
                                       p['workspace_footprint_pixels']['plastic'],atol=.1)
