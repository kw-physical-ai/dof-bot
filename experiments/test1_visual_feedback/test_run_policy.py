from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np
from run_policy import evaluate, flanks


class CycleTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        (self.d/'wrist').mkdir()
        self.im=np.random.default_rng(0).integers(140,220,(480,640),dtype=np.uint8)
        for root in (self.d,self.d/'wrist'):
            cv2.imwrite(str(root/'photo.jpg'),self.im)
        self.event=dict(event='visual_review',material='paper',frame='photo.jpg')
        self.ac=dict(event='acquire',pixel=[300,200],material='paper')

    def test_order_and_camera(self):
        e=dict(self.event,phase='prestart',ordered=['paper','vinyl'])
        p=dict(routes=[dict(order=e['ordered'])],objects=dict(paper=[60,70],vinyl=[120,240]))
        self.assertTrue(evaluate([e],self.d,p,None)['work_area_clear'])
        self.assertIsNone(evaluate([dict(e,ordered=['plastic'])],self.d,p,None))
        cv2.imwrite(str(self.d/'wrist/photo.jpg'),self.im*0)
        self.assertIsNone(evaluate([e],self.d,p,None))

    def test_hold(self):
        e=dict(self.event,phase='lift',jaw_resistance=True)
        pred=dict(self.event,advisory='lift',wrist_used=True,flow_tracks=25,flow_score=.5)
        self.assertEqual(evaluate([self.ac,e],self.d,{},pred)['action'],'proceed')
        for change in (dict(flow_tracks=0),dict(flow_score=-.5),dict(advisory='review'),
                       dict(frame='old.jpg'),dict(material='vinyl'),dict(wrist_used=False)):
            self.assertIsNone(evaluate([self.ac,e],self.d,{},dict(pred,**change)))
        self.assertIsNone(evaluate([self.ac,dict(e,jaw_resistance=False)],self.d,{},pred))

    def test_no_blind_close(self):
        self.assertFalse(flanks(self.im,[300,200]))
        for material in ('paper','vinyl','plastic'):
            e=dict(self.event,material=material,phase='preclose',measured=[90]*5+[40],full_close_gap_mm=11)
            self.assertIsNone(evaluate([dict(self.ac,material=material),e],self.d,{},None))

    def test_after_return_is_not_first_contact(self):
        e=dict(self.event,phase='placement',final_image=dict(verified=True,covered_fraction=.52))
        decision=evaluate([self.ac,e],self.d,{},None)
        self.assertTrue(decision['final_coverage'])
        self.assertNotIn('first_contact_frame',decision)

    def test_return_only_from_expected_open_pose(self):
        q=[138,53,49,26,90,39]
        plan=dict(routes=[dict(order=['home'])],start_joints=q)
        e=dict(self.event,phase='home',measured=q)
        self.assertTrue(evaluate([e],self.d,plan,None)['empty_and_clear'])
        for jaw in [40,119]:
            self.assertIsNone(evaluate([dict(e,measured=q[:5]+[jaw])],self.d,plan,None))

    def test_pet_evidence(self):
        from unittest.mock import patch
        from run_policy import exterior_neck
        tips=[dict(ok=True,observed_px=[x,200],shift_px=[0,1]) for x in (270,330)]
        image=self.im.copy()
        image[195:205,265:275]=image[195:205,325:335]=0
        with patch('scene_pickups.rim_center',return_value=[300,200]):
            def check(data):
                return exterior_neck(self.im,image,[300,200],data)
            self.assertTrue(check(tips))
            self.assertFalse(check(tips[:1]))
            self.assertFalse(check(tips[:1]*2))
            for change in (dict(shift_px=None),dict(ok=False),dict(observed_px=[302,200])):
                self.assertFalse(check([tips[0],dict(tips[1],**change)]))
        with patch('scene_pickups.rim_center',side_effect=[[300,200],[305,200]]):
            self.assertFalse(check(tips))

    def test_full_cycle_policy_without_input(self):
        from unittest.mock import patch
        order=['paper','vinyl','plastic']
        plan=dict(routes=[dict(order=order)],objects={k:[300,200] for k in order},camera_override={})
        history=[]
        q=[90,150,0,0,90,39]
        def gate(phase, prediction=None, **kwargs):
            history.append(dict(self.event,phase=phase,**kwargs))
            reply=evaluate(history,self.d,plan,prediction)
            self.assertEqual(reply['action'],'proceed')
            return reply
        gate('prestart',ordered=order)
        for name in order:
            self.event['material']=name
            history.append(dict(self.ac,material=name,frame='photo.jpg'))
            with patch('approach_geometry.check_alignment',return_value=dict(aligned=True,tips=[])), \
                 patch('run_policy.exterior_neck',return_value=True), patch('run_policy.flanks',return_value=True):
                gate('descent',measured=q,proposed=q)
                reply=gate('preclose',measured=q,full_close_gap_mm=10,requires_exterior_sides=name=='plastic')
                if name=='plastic':
                    self.assertTrue(reply['exterior_sides_confirmed'])
            history.append(dict(event='grip',commanded=130))
            pred=dict(self.event,advisory='lift',wrist_used=True,flow_tracks=18,flow_score=.4)
            gate('lift',pred,jaw_resistance=True)
            history.extend([dict(event='grasp_verdict',confirmed=True),
                            dict(event='feedback',measured=q[:5]+[122])])
            gate('carry')
            history.extend([dict(event='carry_verdict',retained_after_motion=True),
                            dict(event='fixed_placement',holding_targets=[q[:5]+[130]])])
            gate('before_release',measured=q[:5]+[122])
            gate('placement',final_image=dict(verified=True,covered_fraction=.5))
