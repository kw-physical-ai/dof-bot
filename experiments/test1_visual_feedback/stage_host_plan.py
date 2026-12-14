"""Freeze one reviewed dual-camera proposal for the existing supervised Pi launcher."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time


def stage(source, dest, material=None, wrist_only=False, neck_fit=False, allow_partial=False):
    result = json.loads((source / "latest.json").read_text())
    if result["status"] != "requires_visual_review" or not 0 <= time.time()-result["observed_unix_s"] <= 90:
        raise ValueError("A fresh, reviewable observation is required")
    pair = result["camera_pair"]
    if len(pair["skew_ms"]) != 2 or not all(0 <= t <= 120 for t in pair["skew_ms"]):
        raise ValueError("Unpaired wrist frames")
    plan = result["proposal"]
    routes = plan["routes"]
    if not routes:
        raise ValueError("No eligible route")
    if material == "pair":
        if not {"paper","vinyl"}.issubset(routes[0]["order"]):
            raise ValueError("Paper and vinyl both required")
        plan["routes"] = [{"order":["paper","vinyl"]}]
    elif material:
        if material not in routes[0]["order"]:
            raise ValueError("Requested material unavailable")
        plan["routes"] = [{"order": [material]}]
    elif allow_partial and 0<len(routes[0]["order"])<3:
        if "paper" in routes[0]["order"] and "plastic" not in plan["objects"]:
            pet=result["tracks"].get("plastic",{})
            if pet.get("status")=="needs_rim_review":
                plan["pet_obstacle"]=pet["pixel"]
        print("부분 경로",routes[0]["order"])
    elif set(routes[0]["order"]) != {"plastic", "paper", "vinyl"}:
        reason = plan.get("skipped", {}).get("plastic")
        permitted = reason == "left_rim_hidden_fingertip" or (
            allow_partial and reason == "pickup is outside the annotated workspace")
        if not permitted or set(routes[0]["order"]) != {"paper", "vinyl"}:
            raise ValueError("Incomplete batch. Review one available material explicitly.")
        print(f"PET skipped: {reason}. Two transfers only.")
    if "plastic" in plan["routes"][0]["order"]:
        x, y = plan["reviewed_pickup_xy"]["plastic"]
        yaw = 90 + math.degrees(math.atan2(y, x))
        radius_limit = 211 if wrist_only else 210
        supported = 119 <= round(yaw-13) <= 132 and 195 <= math.hypot(x, y) <= radius_limit
        if wrist_only and not supported:
            raise ValueError("Bottle outside calibrated wrist observation region")
        if supported:
            plan["review_wrist_center"] = True
    if wrist_only:
        if material != "plastic":
            raise ValueError("Wrist-only staging requires --material plastic")
        plan.update(review_wrist_center=True, wrist_only=True)
    if neck_fit:
        if (wrist_only or material != "plastic" or not plan.get("review_wrist_center")
                or math.dist(plan["objects"]["plastic"], [74, 376]) > 2
                or math.dist(plan["reviewed_pickup_xy"]["plastic"], [134.17,151.32]) > 2):
            raise ValueError("Bottle is outside this trial calibration")
        plan["neck_fit_trial"] = True
    frames = {}
    for name in ("first.jpg", "wrist-first.jpg", "wrist-second.jpg", "latest.jpg"):
        data = (source / name).read_bytes()
        expected = result["camera_frame_sha256"] if name == "latest.jpg" else pair[name]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Camera observation changed during staging")
        frames["before.jpg" if name == "latest.jpg" else name] = data
    plan["host_capture"] = {"pi_time": pair["pi_time"], "sha256": result["camera_frame_sha256"]}
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in frames.items():
        (dest / name).write_bytes(data)
    shutil.copyfile(Path(__file__).with_name("rule_sort.py"), dest / "rule_sort.py")
    (dest / "plan.json").write_text(json.dumps(plan, indent=2))
    print(dest, plan["routes"][0]["order"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--material", choices=("pair","plastic", "paper", "vinyl"))
    parser.add_argument("--wrist-only", action="store_true")
    parser.add_argument("--neck-fit", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    stage(args.source, args.dest, args.material, args.wrist_only, args.neck_fit, args.allow_partial)
