import unittest
from rule_sort import home_steps, HOME, Stop
from sort3 import decision

class HomeTests(unittest.TestCase):
    def test_fold_before_yaw(self):
        start = [137,59,45,26,90,39]
        steps = home_steps(start,lambda q: 80)
        self.assertEqual(steps[-1],HOME)
        for prev,q in zip([start]+steps,steps):
            self.assertLessEqual(max(abs(a-b) for a,b in zip(prev,q)),5)
            if q[0]!=start[0]:
                self.assertEqual(q[1:],HOME[1:])

    def test_closed_or_low(self):
        with self.assertRaises(Stop):
            home_steps([137,59,45,26,90,117],lambda q: 80)
        with self.assertRaises(Stop):
            home_steps([137,59,45,26,90,39],lambda q: 59 if q[1]==100 else 80)

    def test_explicit_empty_check(self):
        self.assertTrue(decision(dict(phase='home'),121,[],None)['empty_and_clear'])
        self.assertIsNone(decision(dict(phase='home'),114,[],None))
        self.assertEqual(decision(dict(phase='home'),27,[],None)['action'],'stop')
