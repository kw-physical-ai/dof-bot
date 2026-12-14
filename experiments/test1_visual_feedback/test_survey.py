from unittest import TestCase
from folded_survey import verify, Stop
from survey_review import consensus


class SurveyTests(TestCase):
    def test_folded_and_open_only(self):
        q=[89,150,0,1,90,30]
        verify(q,q)
        for bad in ([89,150,0,1,90,50],[89,139,0,0,90,30],[89,150,10,1,90,30]):
            with self.assertRaises(Stop):
                verify(bad,bad)

    def test_two_pose_agreement(self):
        a=dict(status='candidate',pixel=[69,305])
        self.assertEqual(consensus(a,dict(a,pixel=[70,304])),[69.5,304.5])
        self.assertIsNone(consensus(a,dict(a,pixel=[69,320])))
        self.assertIsNone(consensus(a,dict(a,status='unconfirmed')))
