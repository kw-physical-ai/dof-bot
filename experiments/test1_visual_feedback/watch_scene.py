"""Refresh a reviewed sorting scene while the arm is idle, without motor commands."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import numpy as np

from rule_sort import COLORS, Rig, STOP, Stop, load, plan, valid_scene_pixel, verify_pad
from track_scene import image_features, locate, reacquire_vinyl


def last_pickups(folders, recent=None):
    updates = {}
    for folder in folders:
        try:
            events = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
        except (OSError, ValueError):
            continue
        if not events or events[-1]["event"] != "result":
            continue
        finished = events[-1].get("relocated", ())
        placed = events[-1].get("placed", ())
        for event in events:
            if event["event"] == "relocation_result" and event.get("confirmed") is True and event.get("material") in finished:
                updates[event["material"]] = (folder, dict(event, pickup_origin="relocated"))
                if recent is not None:
                    point = event.get("next_pickup_px") or event.get("expected_px")
                    if valid_scene_pixel(point):
                        recent.append(point)
            if event["event"] == "verify" and event.get("placement_confirmed") is True and event.get("material") in placed:
                resting = event.get("resting_pickup") or {}
                updates[event["material"]] = (folder, dict(resting, pickup_origin="placed"))
    return updates


def empty_landing_check(reference, images, bounds, workspace):
    left, top, right, bottom = bounds
    height, width = reference.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise Stop("The reviewed relocation rectangle is outside the camera image")
    reference_patch = cv2.GaussianBlur(reference[top:bottom, left:right], (5, 5), 0).astype(np.float32)
    blocked = np.zeros(reference_patch.shape[:2], np.uint8)
    for current in images:
        patch = cv2.GaussianBlur(current[top:bottom, left:right], (5, 5), 0)
        difference = patch - reference_patch
        # Ignore exposure shifts across the reviewed empty rectangle.
        difference -= np.median(difference, axis=(0, 1))
        changed = np.uint8(np.abs(difference).max(axis=2) > 22)
        blocked |= cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    margin = 25
    blocked = cv2.dilate(blocked, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
    polygon = np.asarray(workspace, np.float32)

    def can_land(pixel):
        x, y = (round(v) for v in pixel)
        return (left + margin <= x < right - margin and top + margin <= y < bottom - margin
                and not blocked[y-top, x-left]
                and cv2.pointPolygonTest(polygon, (float(x), float(y)), True) >= margin)

    return can_land


def placed_materials(folders):
    """Accept only explicit current-session receipts with their original JPEG."""
    finished = set()
    for folder in folders:
        events = [json.loads(line) for line in (folder/"log.jsonl").read_text().splitlines()]
        if not events or events[-1].get("event") != "result":
            raise Stop("Unfinished transfer log")
        result = events[-1]
        receipts = [e["first_contact"] for e in events if e.get("event") == "verify"
                    and e.get("placement_confirmed") is True]
        if result.get("receipt") and not receipts:
            receipts = [result["receipt"]]
        if not receipts or result.get("count") != len(receipts):
            raise Stop("Missing contact evidence")
        for receipt in receipts:
            color = receipt["pad_color"]
            name = next((k for k,v in COLORS.items() if v == color), None)
            if not name or name in finished or name not in result.get("placed", [name]):
                raise Stop("Inconsistent material receipts")
            image = folder / (name+"_first_contact.jpg")
            if (receipt["frame_file"] != image.name or
                    hashlib.sha256(image.read_bytes()).hexdigest() != receipt["frame_sha256"]):
                raise Stop("Contact frame does not match receipt")
            finished.add(name)
    return finished


def full_scene_plan(args, first, second, scratch, base, joints, pads):
    from rule_sort import COLORS, camera_point, make_runner, project
    from scene_pickups import review, rim_center

    with np.load(args.pickup_bank, allow_pickle=False) as bank:
        hits = review(first, second, bank, excluded=tuple({**base.get("known_pad_pixels", {}), **pads}.values()))
    fresh = {key: base[key] for key in ("workspace_polygon_px", "workspace_radius_mm", "camera_override")
             if key in base}
    if not fresh.get("camera_override"):
        fresh["camera_override"] = load(args.camera)
    fresh.update(sort3_model=os.environ.get("SORT3_MODEL","73"),
                 objects={}, known_pad_pixels=pads, start_joints=joints,
                 workspace_footprint_pixels={}, reviewed_pickup_xy={})
    memory = []
    if getattr(args, "learn_pickups", False):
        from pickup_memory import reuse_pickup, successful_pickups
        camera = base.get("camera_override") or load(args.camera)
        memory = successful_pickups(args.relocation_root, camera)
        scenes = [image_features(first), image_features(second)]
    done = placed_materials(getattr(args, "completed_trial", []))
    for name, hit in hits.items():
        if name in done:
            hits[name] = {"status": "placed", "destination": COLORS[name]}
            continue
        if hit["status"] != "candidate" or COLORS[name] not in pads:
            continue
        pixel = hit["pixel"]
        if not valid_scene_pixel(pixel) or any(math.dist(pixel, pad) < 50 for pad in pads.values()):
            hit["status"] = "edge_or_pad"
            continue
        if name == "plastic":
            if args.rim_height_mm is None:
                hit["status"] = "needs_rim_height"
                continue
            centers = [rim_center(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), pixel)
                       for path in (first, second)]
            hit["rim_centers"] = centers
            if None in centers or math.dist(*centers) > 3:
                hit["status"] = "needs_rim_review"
                continue
            hit["template_pixel"] = pixel
            pixel = hit["pixel"] = np.mean(centers, axis=0).round(1).tolist()
            runner = make_runner(args)
            # The original annotations predate the session's camera registration.
            # Use the exact calibration passed on to the motion planner.
            camera = fresh["camera_override"]
            xy = [0, 0]
            for _ in range(4):
                z = runner.canvas(xy) + args.rim_height_mm
                xy = camera_point(pixel, z, camera)[:2]
            footprint = project([*xy, runner.canvas(xy)], camera)
            fresh["workspace_footprint_pixels"][name] = footprint.tolist()
            fresh["reviewed_pickup_xy"][name] = xy.tolist()
        elif memory:
            learned = reuse_pickup(memory, name, pixel, scenes, camera)
            if learned is not None:
                fresh["reviewed_pickup_xy"][name] = learned["xy"]
                hit["pickup_memory_trial"] = learned["trial"]
        fresh["objects"][name] = pixel
    path = scratch / "candidate-annotations.json"
    path.write_text(json.dumps(fresh))
    inputs = argparse.Namespace(annotations=path, before=second, out=scratch,
                                camera=args.camera, canvas_map=args.canvas_map)
    return {"tracks": hits, "proposal": plan(inputs), "status": "requires_visual_review"}


def observe(args, first, second, joints, scratch, updates=None, recent=()):
    base = load(args.annotations)
    reference = cv2.imread(str(args.reference))
    images = [cv2.imread(str(path)) for path in (first, second)]
    if reference is None or any(image is None or image.shape != reference.shape for image in images):
        raise Stop("Scene images must match the reviewed camera mode")
    pad_reference_path = getattr(args, "pad_reference", None)
    pad_reference = cv2.imread(str(pad_reference_path)) if pad_reference_path else reference
    if pad_reference_path and getattr(args, "pi_host", None):
        from live_registration import session_shift, registered_scene, registered_image
        x=session_shift()
        if x:
            if not getattr(args,"pickup_bank",None):
                raise Stop("Session calibration requires pickup bank")
            base=registered_scene(base,x)
            pad_reference=registered_image(pad_reference,x)
    if pad_reference is None or pad_reference.shape != reference.shape:
        raise Stop("The pad reference must match the reviewed camera mode")
    pads = {}
    pad_issues = {}
    for color, pixel in base["known_pad_pixels"].items():
        try:
            matched = [verify_pad(pad_reference, image, color, pixel).tolist() for image in images]
        except (Stop, ValueError) as exc:
            pad_issues[color] = str(exc).split(": ",1)[-1]
            continue
        if math.dist(*matched) <= 3:
            pads[color] = matched[-1]
        else:
            pad_issues[color] = "두 영상의 위치 차이가 3px 초과"
    if getattr(args, "completed_trial", []):
        from rule_sort import board_offsets, check_board_offsets
        if not pad_reference_path or not getattr(args, "pickup_bank", None):
            raise Stop("Continuation requires the session reference and model")
        # Finished sheets may be covered. Use visible corners for registration,
        # and require an independently verified clear sheet for each new target.
        for image in images:
            check_board_offsets(board_offsets(pad_reference, image))
        if pads:
            return full_scene_plan(args, first, second, scratch, base, joints, pads)
        raise Stop("No visible destination")
    if len(pads) < 2 and getattr(args, "pickup_bank", None):
        # Permit camera diagnostics without manufacturing a movable plan.
        from scene_pickups import review, rim_center
        with np.load(args.pickup_bank, allow_pickle=False) as bank:
            tracks = review(first, second, bank, excluded=tuple(base["known_pad_pixels"].values()))
        matched = {}
        for name, hit in tracks.items():
            if hit["status"] != "candidate" or COLORS[name] not in pads:
                continue
            if name == "plastic":
                rims = [rim_center(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), hit["pixel"]) for im in images]
                if None in rims or math.dist(*rims) > 3:
                    continue
                hit["pixel"] = np.mean(rims, axis=0).tolist()
            matched[name] = dict(hit, status="observation_only")
        return dict(status="observation_only", tracks=matched, visible_pads=list(pads), pad_issues=pad_issues,
                    reason="Fewer than two fixed pad references, no motion plan")
    if len(pads) < 2:
        raise Stop("Fewer than two fixed pad references matched the reviewed scene")

    if getattr(args, "pickup_bank", None):
        result = full_scene_plan(args, first, second, scratch, base, joints, pads)
        result["pad_issues"] = pad_issues
        return result

    reference_features = image_features(args.reference)
    scenes = [image_features(first), image_features(second)]
    registered = base.get("workspace_footprint_pixels", {})
    overrides = base.get("reviewed_pickup_xy", {})
    memory = []
    if getattr(args, "learn_pickups", False):
        from pickup_memory import successful_pickups
        camera = base.get("camera_override") or load(args.camera)
        memory = successful_pickups(args.relocation_root, camera)
    annotations = {key: base[key] for key in ("workspace_polygon_px", "workspace_radius_mm", "camera_override")
                   if key in base}
    annotations.update(objects={}, workspace_footprint_pixels={}, reviewed_pickup_xy={},
                       known_pad_pixels=pads, start_joints=joints)
    tracks = {}
    for name, pickup in base["objects"].items():
        patch = 12 if name == "plastic" else 16
        features = reference_features
        footprint = registered.get(name)
        override = overrides.get(name)
        origin = None
        reacquired = False
        if updates and name in updates:
            folder, event = updates[name]
            origin = event["pickup_origin"]
            pickup, footprint, override = event.get("next_pickup_px"), event.get("next_footprint_px"), None
            after = event.get("after", "")
            destination = event.get("expected_px")
            if not after or Path(after).name != after:
                tracks[name] = {"status": f"{origin}_pickup_requires_review"}
                continue
            path = folder / after
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != event.get("frame_sha256"):
                tracks[name] = {"status": f"{origin}_frame_unavailable"}
                continue
            if (name == "plastic" or name in registered) and not valid_scene_pixel(footprint):
                tracks[name] = {"status": f"{origin}_footprint_requires_review"}
                continue
            if not valid_scene_pixel(footprint):
                footprint = None
            features = image_features(path)
            if features.shape != reference_features.shape:
                tracks[name] = {"status": f"{origin}_frame_unavailable"}
                continue
            if name == "vinyl" and origin == "relocated" and pickup is None and valid_scene_pixel(destination):
                old_photo = folder.parent / "before.jpg"
                try:
                    old_plan = load(folder.parent / "plan.json")
                    initial = old_plan["objects"].get("vinyl")
                    digest = old_plan.get("queue_photo_sha256")
                    if (valid_scene_pixel(initial) and old_photo.is_file()
                            and (digest is None or hashlib.sha256(old_photo.read_bytes()).hexdigest() == digest)):
                        older = image_features(old_photo)
                        if older.shape == features.shape:
                            start = [round(v) for v in initial]
                            end = [round(v) for v in destination]
                            pickup = reacquire_vinyl(older, features, start, end)
                except (OSError, KeyError, ValueError):
                    pickup = None
                reacquired = pickup is not None
            if (not valid_scene_pixel(pickup)
                    or (origin == "relocated" and (not valid_scene_pixel(destination)
                                                   or math.dist(pickup, destination) > 40))):
                tracks[name] = {"status": f"{origin}_pickup_requires_review"}
                continue
        pickup = [round(v) for v in pickup]
        hits = [locate(features, scene, pickup, pickup, patch, 45) for scene in scenes]
        tracks[name] = hits[-1].copy()
        if origin is not None:
            tracks[name]["pickup_origin"] = origin
        if reacquired:
            tracks[name]["pickup_evidence"] = "matched_relocation_template"
        if any(hit["status"] != "tracked" for hit in hits) or math.dist(*(h["pixel"] for h in hits)) > 3:
            tracks[name]["status"] = "unconfirmed"
            continue
        pixel = hits[-1]["pixel"]
        shift = math.dist(pixel, pickup)
        if (override is not None and shift > 3) or (footprint is not None and shift > 12):
            tracks[name]["status"] = "pickup_calibration_requires_review"
            continue
        if override is not None:
            annotations["reviewed_pickup_xy"][name] = override
        elif memory:
            from pickup_memory import reuse_pickup
            learned = reuse_pickup(memory, name, pixel, scenes, camera)
            if learned is not None:
                annotations["reviewed_pickup_xy"][name] = learned["xy"]
                tracks[name]["pickup_memory_trial"] = learned["trial"]
        if footprint is not None:
            annotations["workspace_footprint_pixels"][name] = [foot + now - old for foot, now, old in
                                                               zip(footprint, pixel, pickup)]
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
    planning_args = argparse.Namespace(annotations=temporary, before=second, out=scratch,
                                       camera=args.camera, canvas_map=args.canvas_map)
    planned = plan(planning_args)
    for name, track in tracks.items():
        if track["status"] != "tracked":
            planned["skipped"][name] = track["status"]
    result = {"status": "route_available" if planned["routes"] else "no_eligible_pickup",
              "tracks": tracks, "plan": planned}
    if getattr(args, "plan_relocation", False) and objects:
        bounds = base.get("empty_relocation_bounds")
        seed = base.get("relocation_seed")
        if (not isinstance(bounds, list) or len(bounds) != 4 or any(type(v) is not int for v in bounds)
                or type(seed) is not int or seed < 0 or "workspace_polygon_px" not in base):
            result["relocation_unavailable"] = "A reviewed empty rectangle, workspace polygon and seed are required"
            return result
        if recent:
            seed ^= int(hashlib.sha256(json.dumps(recent).encode()).hexdigest()[:8], 16)
        relocation = dict(annotations, empty_relocation_bounds=bounds, relocation_seed=seed,
                          avoid_relocation_pixels=[*(base.get("avoid_relocation_pixels") or ()),
                                                   *objects.values(), *recent])
        temporary.write_text(json.dumps(relocation))
        try:
            can_land = empty_landing_check(reference, images, bounds, base["workspace_polygon_px"])
        except Stop as error:
            result["relocation_unavailable"] = str(error)
            return result
        result["relocation_plan"] = plan(planning_args, can_land=can_land)
        if result["relocation_plan"]["routes"]:
            result["status"] = "route_available"
    return result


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
    parser.add_argument("--completed-trial", type=Path, action="append", default=[],
                        help="Current-session results folder with verified contact evidence")
    parser.add_argument("--pad-reference", type=Path, help="Parked reference showing the destination sheets")
    parser.add_argument("--pickup-bank", type=Path, help="Full-frame proposals for visual review only")
    parser.add_argument("--rim-height-mm", type=float, help="Measured upright rim height above the board")
    parser.add_argument("--frames", nargs=2, type=Path)
    parser.add_argument("--relocation", action="append", type=Path, default=[])
    parser.add_argument("--relocation-root", type=Path)
    parser.add_argument("--plan-relocation", action="store_true")
    parser.add_argument("--learn-pickups", action="store_true")
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--folded-high", action="store_true", help="Capture at the stopped, open high side pose")
    parser.add_argument("--pi-host", help="Use a stopped Pi for capture and compute on this host")
    parser.add_argument("--pi-bundle")
    parser.add_argument("--host-key-alias")
    args = parser.parse_args()
    if args.pi_host and (not args.pi_bundle or args.frames):
        parser.error("Remote capture requires --pi-bundle and cannot use --frames")
    if args.rim_height_mm is not None and not (0 < args.rim_height_mm < 250):
        parser.error("Invalid upright rim height")
    if args.pickup_bank and args.plan_relocation:
        parser.error("Full-frame proposals cannot request relocation")
    if args.seconds < 0 or args.interval < 5 or (args.frames and args.seconds):
        parser.error("Replay uses one frame pair. Live observation requires a nonnegative duration and an interval of at least five seconds.")
    if args.learn_pickups and args.relocation_root is None:
        parser.error("Pickup memory requires the trial runtime (--relocation-root).")
    args.out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.seconds
    previous = None
    while True:
        with tempfile.TemporaryDirectory(dir=args.out) as folder:
            scratch = Path(folder)
            frame = None
            try:
                expected = [150,150,1,1,90,30] if args.folded_high else load(args.annotations)["start_joints"]
                if args.pi_host:
                    from host_capture import remote_pair
                    first, second, joints = remote_pair(args, scratch, expected)
                else:
                    first, second, joints = (*args.frames, expected) if args.frames else capture_pair(scratch, expected)
                folders = args.relocation[:]
                if args.relocation_root:
                    registered_at = max(args.reference.stat().st_mtime, args.annotations.stat().st_mtime)
                    logs = [(path.stat().st_mtime, path.parent)
                            for path in args.relocation_root.glob("rule-sort.*/results/log.jsonl")]
                    folders.extend(folder for modified, folder in sorted(logs) if modified >= registered_at)
                recent = []
                updates = last_pickups(folders, recent)
                # Keep fresh paired images for diagnosis even if planning is refused.
                frame = second
                if args.pi_host:
                    for name in ("wrist-first.jpg", "wrist-second.jpg", "first.jpg"):
                        data = (scratch / name).read_bytes()
                        args.pair_metrics[name] = hashlib.sha256(data).hexdigest()
                        tmp = args.out / (name+".tmp")
                        tmp.write_bytes(data)
                        tmp.replace(args.out / name)
                result = observe(args, first, second, joints, scratch, updates, recent[-8:])
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                result = {"status": "scene_unavailable", "reason": str(error)}
            if args.pi_host and frame is not None:
                result["camera_pair"] = args.pair_metrics
            publish(result, frame, args.out)
        summary = {"status": result["status"], "skipped": result.get("proposal", {}).get("skipped", {}),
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
