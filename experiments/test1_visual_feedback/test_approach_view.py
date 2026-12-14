import unittest
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path
import cv2
import numpy as np
from approach_view import match, seed, Monitor
from rule_sort import RuleRunner, Runner, Stop


class ApproachTests(unittest.TestCase):
    def test_texture(self):
        ref = np.random.default_rng(1).integers(0,255,(160,160),dtype=np.uint8)
        self.assertEqual(match(ref,np.roll(ref,(5,-7),(0,1)),[80,80]),[-7,5])
        self.assertIsNone(match(ref,np.zeros_like(ref),[80,80]))
        self.assertIsNone(match(ref,ref,[6,80]))

    def test_trial_binding(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp)
            img = np.zeros((160,160,3),np.uint8)
            seed(f,'one',dict(pixel=[80,80],material='paper'),cv2.imencode('.jpg',img)[1])
            self.assertEqual(Monitor(f,'two').update(img),'')
            self.assertIn('불확실',Monitor(f,'one').update(img))

    def test_no_repeated_frame(self):
        for pair in [(1222,1158),(1223,1158),(1222,1159)]:
            runner = object.__new__(RuleRunner)
            runner.stream,runner.wrist = [Mock(index=i,error=None,last_frame_at=float('inf')) for i in pair]
            runner._command_pair = (1222,1158)
            with patch.object(Runner,'write') as send:
                with self.assertRaisesRegex(Stop,'No new'):
                    runner.write([137,59,46,25,90,39],330)
                send.assert_not_called()
