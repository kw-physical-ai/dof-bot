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


def retained_grasps(events):
    """Never pair an acquisition with another object's lift or an earlier failed grip."""
    starts = [i for i, event in enumerate(events) if event["event"] == "acquire"]
    for start, end in zip(starts, starts[1:] + [len(events)]):
        pickup = events[start]
        material = pickup["material"]
        segment = events[start:end]
        if any(e.get("grasp_evidence_uncertain") for e in segment):
            continue
        same = [e for e in segment if e.get("material") == material]
        grips = [i for i, e in enumerate(same) if e["event"] == "grip"]
        if not grips or not valid_scene_pixel(pickup.get("pixel")):
            continue
        last = grips[-1]
        if not any(e["event"] == "visual_target" for e in same[:last]):
            continue
        verdicts = [e for e in same[last+1:] if e["event"] in ("grasp_verdict", "carry_verdict")]
        if len(verdicts) != 2:
            continue
        lift, carry = verdicts
        if (lift["event"] == "grasp_verdict" and lift.get("confirmed") is True
                and carry["event"] == "carry_verdict" and carry.get("retained_after_motion") is True
                and lift.get("frame") and carry.get("lift") == lift["frame"]):
            yield pickup, same[last]


def registration_delta(source, camera, shift):
    """Allow only the explicit horizontal registration for this session."""
    if any(key not in source or key not in camera for key in CAMERA_KEYS):
        return None
    if all(source[key] == camera[key] for key in CAMERA_KEYS):
        return 0
    if type(shift) is not int or not 0 < abs(shift) <= 3:
        return None
    from copy import deepcopy
    adjusted = deepcopy(source)
    adjusted["camera_matrix"][0][2] += shift
    if all(adjusted[key] == camera[key] for key in CAMERA_KEYS):
        return shift
    return None


def successful_pickups(runtime, camera):
    from live_registration import session_shift
    shift = session_shift()
    recovered = []
    for log in runtime.glob("rule-sort.*/results/log.jsonl"):
        trial = log.parent.parent
        try:
            events = [json.loads(line) for line in log.read_text().splitlines()]
            if not events or events[-1]["event"] not in ("result", "stopped"):
                continue
            plan = json.loads((trial / "plan.json").read_text())
            used_camera = plan.get("camera_override") or {}
            dx = registration_delta(used_camera,camera,shift)
            if dx is None:
                continue
            original = trial / "before.jpg"
            digest = plan.get("queue_photo_sha256")
            if digest and hashlib.sha256(original.read_bytes()).hexdigest() != digest:
                continue
            for pickup, grip in retained_grasps(events):
                saved = pickup["frame"]
                if Path(saved).name != saved or not (log.parent / saved).is_file():
                    continue
                raw = [round(v) for v in pickup["pixel"]]
                recovered.append({"material": pickup["material"], "pixel": [raw[0]+dx,raw[1]],
                                  "source_pixel":raw,
                                  "photo": log.parent / saved, "joints": grip["measured"],
                                  "trial": trial.name, "finished": log.stat().st_mtime})
        except (OSError, KeyError, ValueError):
            continue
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
        found = [locate(reference, scene, previous.get("source_pixel",pixel), point, 16, 8) for scene in scenes]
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
