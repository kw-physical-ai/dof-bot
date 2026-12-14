"""Offline checks. No hardware or network access."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from archive_trials import RETIRE
from host_capture import remote_pair
from scene_pickups import rim_center
from stage_host_plan import stage
from wrist_center import observation_step


class HostTests(unittest.TestCase):
    def test_rim(self):
        gray = np.full((480, 640), 170, np.uint8)
        self.assertIsNone(rim_center(gray, [80, 370]))
        cv2.ellipse(gray, (75, 375), (12, 15), 15, 0, 360, 114, 2)
        center = rim_center(gray, [80, 372])
        self.assertLessEqual(np.linalg.norm(np.subtract(center, [75, 375])), 2)
        self.assertIsNone(rim_center(gray, [10, 10]))

    def test_contrast_fallback_requires_two_agreeing_fits(self):
        from unittest.mock import patch
        gray = np.full((480,640), 170, np.uint8)
        for second in (None, [234,228], [228,228]):
            with patch("scene_pickups._fit_rim", side_effect=[None, [228,228], second]):
                self.assertEqual(rim_center(gray,[224,228]), [228,228] if second == [228,228] else None)

    def test_stale_or_missing_camera(self):
        args = SimpleNamespace(pi_bundle="0"*16, host_key_alias=None, pi_host="fake")
        q = [90]*6
        image = np.tile(np.arange(640, dtype=np.uint8), (480, 1))
        jpg = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
        with tempfile.TemporaryDirectory() as root, patch("host_capture.subprocess.run") as run:
            for pairs in ([], [[[jpg, 1], [jpg, 1.5]]]*2,
                          [[[jpg, t], [jpg, t]] for t in (1, 1.3)]):
                run.return_value = SimpleNamespace(returncode=0, stdout=json.dumps([pairs, q, 1]))
                with self.assertRaises(ValueError):
                    remote_pair(args, Path(root), q)

    def test_stale_plan(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)
            (source/"latest.json").write_text(json.dumps(
                dict(status="requires_visual_review", observed_unix_s=time.time()-100)))
            with self.assertRaises(ValueError):
                stage(source, source/"rejected")

    def test_wrist_tracking(self):
        def lip(x, y):
            image = np.full((480, 640), 152, np.uint8)
            cv2.ellipse(image, (x, y), (63, 47), 0, 0, 360, 205, 7)
            return image
        center = lip(320, 240)
        pair = [center, lip(321, 239)]
        self.assertEqual(observation_step(pair)["status"], "centered")
        self.assertEqual(observation_step(pair+[lip(319,241)])["status"], "centered")
        self.assertEqual(observation_step(pair+[center])["status"], "missing_rim")
        self.assertEqual(observation_step(pair+[lip(287,239)])["status"], "unstable_rim")
        self.assertNotEqual(observation_step([center, center])["status"], "centered")
        self.assertEqual(observation_step([center, lip(286, 238)])["status"], "unstable_rim")
        left = observation_step([lip(280, 240), lip(281, 239)])
        self.assertEqual(left["status"], "off_center")
        self.assertGreater(left["observation_delta_deg"][0], 0)

    def test_archive(self):
        import hashlib
        import os
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)/"rule-sort.example/results"
            folder.mkdir(parents=True)
            log = folder/"log.jsonl"
            video = folder/"frames.mjpeg"
            video.write_bytes(b"verified")
            key = str(video.relative_to(root))
            digest = hashlib.sha256(video.read_bytes()).hexdigest()
            for event, sha, age, kept in [("result", digest, 0, True), ("grip", digest, 900, True),
                                          ("stopped", "wrong", 900, True), ("result", digest, 900, False)]:
                log.write_text(json.dumps(dict(event=event)))
                for path in (video, log):
                    os.utime(path, (time.time()-age,)*2)
                subprocess.run([sys.executable, "-c", RETIRE], input=json.dumps({key: sha}),
                               text=True, cwd=root, capture_output=True, check=True)
                self.assertEqual(video.exists(), kept)
            self.assertIn(digest, video.with_suffix(".mjpeg.sha256").read_text())


class PartialBatchTests(unittest.TestCase):
    def test_only_known_pet_blind_spot_can_stage_partial_batch(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            pair = {"skew_ms":[22,24], "pi_time":time.time()}
            for name in ("first.jpg","wrist-first.jpg","wrist-second.jpg","latest.jpg"):
                (source/name).write_bytes(name.encode())
                pair[name] = hashlib.sha256(name.encode()).hexdigest()
            spec = {"routes":[{"order":["paper","vinyl"]}], "skipped":{"plastic":"unconfirmed"}}
            scene = dict(status="requires_visual_review", camera_pair=pair, observed_unix_s=time.time(),
                         proposal=spec, camera_frame_sha256=pair["latest.jpg"])
            manifest = source/"latest.json"
            manifest.write_text(json.dumps(scene))
            with self.assertRaises(ValueError):
                stage(source, source/"blocked")
            stage(source,source/"pair",material="pair")
            self.assertEqual(json.loads((source/"pair"/"plan.json").read_text())["routes"][0]["order"],
                             ["paper","vinyl"])
            spec["skipped"]["plastic"] = "left_rim_hidden_fingertip"
            manifest.write_text(json.dumps(scene))
            stage(source,source/"partial")
            saved = json.loads((source/"partial"/"plan.json").read_text())
            self.assertEqual(saved["routes"][0]["order"],["paper","vinyl"])


if __name__ == "__main__":
    unittest.main()
