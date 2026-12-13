import unittest

from learning.extend_trials import verified_transfers


def attempt(name):
    return [dict(material=name, event=kind, **extra) for kind, extra in [
        ("acquire", {}),
        ("grip", {"frame": "grip.jpg"}),
        ("visual_review", {"phase": "lift", "frame": "lift.jpg"}),
        ("verify", {"lift": "lift.jpg", "first_contact": {"overhead_frame": 2784},
                    "placement_confirmed": True}),
        ("transfer_complete", {}),
    ]]


class BatchLearning(unittest.TestCase):
    def test_interruption_is_not_a_negative(self):
        events = attempt("vinyl") + attempt("paper")[:3] + [
            dict(event="grasp_verdict", material="paper", confirmed=False),
            dict(event="stopped")]
        self.assertEqual(list(verified_transfers(events)), [(events[1], events[2], True)])

    def test_requires_matching_evidence(self):
        for patch in (dict(lift="other.jpg"), dict(first_contact=None),
                      dict(material="paper"), dict(grasp_evidence_uncertain=True)):
            events = attempt("plastic")
            events[3].update(patch)
            self.assertEqual(list(verified_transfers(events)), [])

    def test_no_pairing_across_retries(self):
        events = attempt("paper")
        for restart in events[:2]:
            self.assertEqual(list(verified_transfers(events[:4] + [restart] + events[4:])), [])

    def test_two_verified_transfers(self):
        events = attempt("vinyl") + attempt("paper")
        self.assertEqual([g["material"] for g, _, _ in verified_transfers(events)], ["vinyl", "paper"])

    def test_stopping_at_lift_is_not_a_failed_grasp(self):
        from pathlib import Path
        import json
        from tempfile import TemporaryDirectory
        from learning.learn_worker import append_reviewed_trials
        with TemporaryDirectory() as root:
            base = Path(root)
            log = base / "rule-sort.sample/results/log.jsonl"
            log.parent.mkdir(parents=True)
            events = attempt("vinyl")[:3] + [
                dict(event="visual_decision", phase="lift", frame="lift.jpg", action="stop"),
                dict(event="stopped")]
            log.write_text("".join(json.dumps(e)+"\n" for e in events))
            records = []
            append_reviewed_trials(base, base/"dataset", records)
            self.assertEqual(records, [])
