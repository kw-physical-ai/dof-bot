"""Compare overhead fingertip motion with FK through an archived wide jaw stroke."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rule_sort import bottle_rim_shift
from test1_auto import FINGER_LINKS, JawClampedArm, finger_points, project


def tracked_motion(before, after, point):
    x, y = point
    margin = 14
    matches = []
    for radius in (8, 10):
        extent = radius + margin
        template = before[y-radius:y+radius+1, x-radius:x+radius+1]
        search = after[y-extent:y+extent+1, x-extent:x+extent+1]
        if template.shape != (2*radius+1,)*2 or search.shape != (2*extent+1,)*2 or template.std() < 8:
            return None
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        scores[max(0, v-4):v+5, max(0, u-4):u+5] = -1
        if peak < .8 or peak - scores.max() < .06 or max(abs(u-margin), abs(v-margin)) == margin:
            return None
        matches.append([u-margin, v-margin])
    return np.mean(matches, axis=0) if np.linalg.norm(np.subtract(*matches)) <= 2 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recording", "camera", "hulls", "anchors", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    root = args.recording
    camera = json.loads(args.camera.read_text())
    anchors = json.loads(args.anchors.read_text())
    arm = JawClampedArm(args.hulls)
    events = list(map(json.loads, (root / "log.jsonl").read_text().splitlines()))
    watch = [next(e for e in events if e["event"] == "visual_review" and e.get("phase") == phase)
             for phase in ("preclose", "wide_close")]
    strike = next(e for e in events[events.index(watch[0]):events.index(watch[1])]
                  if e["event"] == "command")
    index = {r["frame"]: r for r in map(json.loads, (root / "frames.jsonl").read_text().splitlines())}
    slices = {}
    offset = 0
    for name, *_, mesh in arm.joints:
        if name in FINGER_LINKS:
            slices[name] = slice(offset, offset + mesh.shape[1])
            offset += mesh.shape[1]

    with (root / "frames.mjpeg").open("rb") as video:
        def read(number):
            row = index[number]
            video.seek(row["offset"])
            image = cv2.imdecode(np.frombuffer(video.read(row["bytes"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Unreadable frame {number}")
            return image

        first, final = [read(e["overhead_image_index"]) for e in watch]
        meshes = [finger_points(arm, e["measured"]) for e in watch]
        tips = {}
        for name in ("Llink2_Link", "Rlink2_Link"):
            actual = tracked_motion(first, final, anchors[name])
            centers = [np.mean([project(world, camera) for world in mesh[slices[name]]], axis=0)
                       for mesh in meshes]
            predicted = centers[1] - centers[0]
            row = {"modeled_link_center_shift_px": predicted.round(1).tolist()}
            if actual is not None:
                row.update(image_patch_shift_px=actual.round(1).tolist(),
                           shift_difference_px=(actual - predicted).round(1).tolist())
            tips[name] = row

        rim = []
        run = 0
        detection = None
        for number in range(strike["camera_frame"], watch[1]["overhead_image_index"] + 1):
            shift = bottle_rim_shift(first, read(number), anchors["rim"])
            rim.append({"frame": number, "shift_px": [] if shift is None else shift.tolist()})
            run = run + 1 if shift is not None and np.linalg.norm(shift) >= 5 else 0
            if run == 3 and detection is None:
                detection = number
    result = {"wide_command_jaw_deg": strike["target"][5], "first_command_frame": strike["camera_frame"],
              "persistent_drift_frame": detection, "wide_review_frame": watch[1]["overhead_image_index"],
              "tip_motion": tips, "rim_motion": rim}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("wide_command_jaw_deg", "persistent_drift_frame", "tip_motion")}))


if __name__ == "__main__":
    main()
