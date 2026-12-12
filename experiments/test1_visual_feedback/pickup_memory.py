"""Reuse a measured successful pickup only at a matching, nearby observation."""
import hashlib
import json
import math
from pathlib import Path

from rule_sort import valid_scene_pixel
from test1_auto import JawClampedArm
from test1_metric_plan import camera_point
from track_scene import image_features, locate


CAMERA_KEYS = ("camera_matrix", "camera_rvec", "camera_tvec_mm", "distortion", "radial_origin_xy_mm")


def successful_pickups(runtime, camera):
    recovered = []
    for log in runtime.glob("rule-sort.*/results/log.jsonl"):
        trial = log.parent.parent
        try:
            events = [json.loads(line) for line in log.read_text().splitlines()]
            if not events or events[-1]["event"] != "result":
                continue
            if any(row.get("grasp_evidence_uncertain") for row in events):
                continue
            pickup = next(e for e in events if e["event"] == "acquire")
            material = pickup["material"]
            finished = events[-1].get("placed", []) + events[-1].get("relocated", [])
            if material not in finished or not valid_scene_pixel(pickup["pixel"]):
                continue
            if not any(e.get("material") == material and (
                (e["event"] == "verify" and e.get("placement_confirmed") is True)
                or (e["event"] == "relocation_result" and e.get("confirmed") is True)
            ) for e in events):
                continue
            if not any(e["event"] == "visual_target" and e.get("material") == material for e in events):
                continue
            if not any(e["event"] == "visual_decision" and e.get("phase") == "lift"
                       and e.get("action") == "proceed" for e in events):
                continue
            grip = next(e for e in reversed(events) if e["event"] == "grip" and e.get("material") == material)
            plan = json.loads((trial / "plan.json").read_text())
            used_camera = plan.get("camera_override") or {}
            if any(used_camera.get(key) != camera[key] for key in CAMERA_KEYS):
                continue
            original = trial / "before.jpg"
            if plan.get("queue_photo_sha256") and hashlib.sha256(original.read_bytes()).hexdigest() != plan["queue_photo_sha256"]:
                continue
            saved = pickup["frame"]
            if Path(saved).name != saved or not (log.parent / saved).is_file():
                continue
        except (OSError, KeyError, StopIteration, ValueError):
            continue
        recovered.append({"material": material, "pixel": [round(v) for v in pickup["pixel"]],
                          "photo": log.parent / saved, "joints": grip["measured"],
                          "trial": trial.name, "finished": log.stat().st_mtime})
    return sorted(recovered, key=lambda row: row["finished"], reverse=True)


def reuse_pickup(memory, material, point, scenes, camera):
    for previous in memory:
        pixel = previous["pixel"]
        if previous["material"] != material or math.dist(pixel, point) > 8:
            continue
        try:
            reference = image_features(previous["photo"])
        except (OSError, ValueError):
            continue
        if any(scene.shape != reference.shape for scene in scenes):
            continue
        found = [locate(reference, scene, pixel, point, 16, 8) for scene in scenes]
        if any(hit["status"] != "tracked" or hit["correlation"] < .78
               or math.dist(hit["pixel"], point) > 3 for hit in found):
            continue
        measured = JawClampedArm().measure(previous["joints"])["gripping_point_mm"]
        delta = camera_point(point, measured[2], camera) - camera_point(pixel, measured[2], camera)
        if math.hypot(*delta[:2]) > 12:
            continue
        xy = [round(coord + change, 1) for coord, change in zip(measured[:2], delta)]
        return {"xy": xy, "trial": previous["trial"]}
    return None
