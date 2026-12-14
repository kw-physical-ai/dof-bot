import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import cv2
import numpy as np

from learning.add_knot import extend
from rule_sort import Stop
from watch_scene import placed_materials


class ContinuationTests(TestCase):
    def test_receipt_requires_matching_bytes_and_result(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            image=folder/'paper_first_contact.jpg'
            image.write_bytes(b'trial frame')
            receipt=dict(pad_color='blue',frame_file=image.name,
                         frame_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            log=folder/'log.jsonl'
            entry=json.dumps(dict(event='result',count=1,receipt=receipt))
            log.write_text(entry)
            self.assertEqual(placed_materials([folder]),{'paper'})
            with self.assertRaises(Stop):
                placed_materials([folder,folder])
            log.write_text(json.dumps(dict(event='verify',placement_confirmed=True,
                                           first_contact=receipt)))
            with self.assertRaises(Stop):
                placed_materials([folder])
            with log.open('a') as f:
                print('',file=f)
                print(json.dumps(dict(event='result',placed=['paper'],count=1)),file=f)
            self.assertEqual(placed_materials([folder]),{'paper'})
            image.write_bytes(b'other trial frame')
            with self.assertRaises(Stop):
                placed_materials([folder])

    def test_template_extension_does_not_modify_original(self):
        with TemporaryDirectory() as tmp:
            image=Path(tmp)/'scene.jpg'
            cv2.imwrite(str(image),np.random.default_rng(4).integers(120,240,(480,640),np.uint8))
            bank={'vinyl':np.zeros((1,65,65),np.float32),'paper':np.ones(2)}
            new=extend(bank,image,[240,285])
            self.assertEqual(new['vinyl'].shape,(25,65,65))
            self.assertEqual(bank['vinyl'].shape,(1,65,65))
            np.testing.assert_array_equal(bank['paper'],new['paper'])
            with self.assertRaises(ValueError):
                extend(bank,image,[40,40])
