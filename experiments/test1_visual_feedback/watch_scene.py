"""Refresh a reviewed sorting scene while the arm is idle, without motor commands."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

import cv2

from rule_sort import Rig, STOP, Stop, load, plan, verify_pad
from track_scene import image_features, locate


def observe(args, first, second, joints, scratch):
    base = load(args.annotations)
    reference = cv2.imread(str(args.reference))
    images = [cv2.imread(str(path)) for path in (first, second)]
    if reference is None or any(image is None or image.shape != reference.shape for image in images):
        raise Stop("Scene images must match the reviewed camera mode")
    pads = {}
    for color, pixel in base["known_pad_pixels"].items():
        try:
            matched = [verify_pad(reference, image, color, pixel).tolist() for image in images]
        except (Stop, ValueError):
            continue
        if math.dist(*matched) <= 3:
            pads[color] = matched[-1]
    if len(pads) < 2:
        raise Stop("Fewer than two fixed pad references matched the reviewed scene")

    reference_features = image_features(args.reference)
    scenes = [image_features(first), image_features(second)]
    registered = base.get("workspace_footprint_pixels", {})
    overrides = base.get("reviewed_pickup_xy", {})
    annotations = {key: base[key] for key in ("workspace_polygon_px", "workspace_radius_mm", "camera_override")
                   if key in base}
    annotations.update(objects={}, workspace_footprint_pixels={}, reviewed_pickup_xy={},
                       known_pad_pixels=pads, start_joints=joints)
    tracks = {}
    for name, pickup in base["objects"].items():
        patch = 12 if name == "plastic" else 16
        hits = [locate(reference_features, scene, pickup, pickup, patch, 45) for scene in scenes]
        tracks[name] = hits[-1].copy()
        if any(hit["status"] != "tracked" for hit in hits) or math.dist(*(h["pixel"] for h in hits)) > 3:
            tracks[name]["status"] = "unconfirmed"
            continue
        pixel = hits[-1]["pixel"]
        shift = math.dist(pixel, pickup)
        if (name in overrides and shift > 3) or (name in registered and shift > 12):
            tracks[name]["status"] = "pickup_calibration_requires_review"
            continue
        if name in overrides:
            annotations["reviewed_pickup_xy"][name] = overrides[name]
        if name in registered:
            annotations["workspace_footprint_pixels"][name] = [foot + now - old for foot, now, old in
                                                               zip(registered[name], pixel, pickup)]
        annotations["objects"][name] = pixel

    objects = annotations["objects"]
    conflicting = set()
    for a, b in itertools.combinations(objects, 2):
        if math.dist(objects[a], objects[b]) < 24:
            conflicting.update((a, b))
    for name in conflicting:
        tracks[name]["status"] = "ambiguous_material"
        for key in ("objects", "workspace_footprint_pixels", "reviewed_pickup_xy"):
            annotations[key].pop(name, None)
    temporary = scratch / "tracked-annotations.json"
    temporary.write_text(json.dumps(annotations))
    planned = plan(argparse.Namespace(annotations=temporary, before=second, out=scratch,
                                     camera=args.camera, canvas_map=args.canvas_map))
    for name, track in tracks.items():
        if track["status"] != "tracked":
            planned["skipped"][name] = track["status"]
    return {"status": "route_available" if planned["routes"] else "no_eligible_pickup",
            "tracks": tracks, "plan": planned}


def capture_pair(scratch, expected):
    frames = [scratch / "first.jpg", scratch / "second.jpg"]
    with Rig() as rig:
        if not STOP.is_file():
            raise Stop("Waiting for the trial to release the arm")
        joints = rig.read()
        if max(abs(actual - initial) for actual, initial in zip(joints, expected)) > 3:
            raise Stop("Waiting for the reviewed observation pose")
        for frame in frames:
            subprocess.run(["rpicam-still", "-n", "-t", "550", "--width", "640", "--height", "480",
                            "-o", str(frame)], capture_output=True, check=True, timeout=6)
    return *frames, joints


def publish(result, frame, out):
    result["observed_unix_s"] = time.time()
    if frame is not None:
        jpeg = frame.read_bytes()
        result["camera_frame_sha256"] = hashlib.sha256(jpeg).hexdigest()
        image = out / "latest.next.jpg"
        image.write_bytes(jpeg)
        image.replace(out / "latest.jpg")
    temporary = out / "latest.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(out / "latest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "annotations", "camera", "canvas-map", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--frames", nargs=2, type=Path)
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--interval", type=int, default=20)
    args = parser.parse_args()
    if args.seconds < 0 or args.interval < 5 or (args.frames and args.seconds):
        parser.error("Replay uses one frame pair. Live observation requires a nonnegative duration and an interval of at least five seconds.")
    args.out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.seconds
    previous = None
    while True:
        with tempfile.TemporaryDirectory(dir=args.out) as folder:
            scratch = Path(folder)
            frame = None
            try:
                expected = load(args.annotations)["start_joints"]
                first, second, joints = (*args.frames, expected) if args.frames else capture_pair(scratch, expected)
                result = observe(args, first, second, joints, scratch)
                frame = second
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                result = {"status": "scene_unavailable", "reason": str(error)}
            publish(result, frame, args.out)
        summary = {"status": result["status"], "skipped": result.get("plan", {}).get("skipped", {}),
                   "reason": result.get("reason")}
        if summary != previous:
            print(json.dumps(summary), flush=True)
            previous = summary
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(args.interval, remaining))


if __name__ == "__main__":
    main()
