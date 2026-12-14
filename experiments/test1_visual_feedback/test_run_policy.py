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
