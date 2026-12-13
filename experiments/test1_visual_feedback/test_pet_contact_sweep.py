import unittest
from unittest.mock import patch

import numpy as np

from sim.pet_contact_sweep import evaluate, grid, paired


class ContactSweepTests(unittest.TestCase):
    def test_crossed_grid(self):
        cases = grid()
        self.assertEqual(len(set(cases)), 135)
        self.assertIn(((0,0,0,0,0),(0,0,0)), cases)

    def test_paired_interventions(self):
        trials = dict(paired(50,6701))
        for i,(q,xy) in enumerate(trials['all']):
            yaw,pos = trials['perfect_joint_1'][i]
            np.testing.assert_array_equal(yaw,[0,*q[1:]])
            np.testing.assert_array_equal(pos,xy)
            np.testing.assert_allclose(trials['residual_0.1'][i][0], q*.1)
            np.testing.assert_allclose(trials['forward_bias_5.5mm'][i][1]-xy,[5.5,0,0])

    @patch('sim.pet_contact_sweep.visible',side_effect=[True,False])
    @patch('sim.pet_contact_sweep.opposed',side_effect=[False,True])
    @patch('sim.pet_contact_sweep.finger_points')
    @patch('sim.pet_contact_sweep.links',return_value=[])
    def test_contact_and_visibility_must_coincide(self, links, fingers, opposed, visible):
        cases = grid()[:2]
        counts = evaluate(None,None,None,np.zeros(3),[138,82,25,22,130,142],cases)
        self.assertEqual(counts,dict(samples=2,visible=1,contact=1,both=0))
        fingers.assert_called_once()
        self.assertEqual(links.call_args.args[1][-1],30)
        np.testing.assert_array_equal(opposed.call_args.args[2],[2,0,0])
