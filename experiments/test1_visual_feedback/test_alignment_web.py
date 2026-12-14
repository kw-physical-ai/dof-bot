import os
import unittest

from alignment_web import COLORS, jpegs, measure


class WebAlignment(unittest.TestCase):
    def setUp(self):
        self.target = dict(red=[590,275],green=[26,390],blue=[257,157])
        self.corners = {k:[0,0] for k in COLORS}

    def test_direction_is_display_movement(self):
        current = dict(self.target,blue=[224,169])
        row = measure(self.target,current,self.corners)['blue']
        self.assertEqual(row['delta'],[33,-12])
        self.assertFalse(row['precise'])
        self.assertFalse(row['ok'])

    def test_no_confirmation_from_center_alone(self):
        self.assertFalse(any(r['ok'] for r in measure(self.target,self.target,{}).values()))
        self.assertTrue(all(r['ok'] for r in measure(self.target,self.target,self.corners).values()))
        missing = dict(self.target)
        del missing['green']
        self.assertFalse(measure(self.target,missing,self.corners)['green']['ok'])

    def test_four_pixel_boundary(self):
        self.corners['red']=[0,-4]
        r=measure(self.target,self.target,self.corners)['red']
        self.assertEqual(r['delta'],[0,4])
        self.assertFalse(r['ok'])

    def test_camera_stream(self):
        r,w=os.pipe()
        frame=b'\xff\xd8test\xff\xd9'
        os.write(w,b'noise'+frame*2+b'\xff\xd8')
        os.close(w)
        with os.fdopen(r,'rb') as pipe:
            self.assertEqual(list(jpegs(pipe,lambda:True)),[frame,frame])
