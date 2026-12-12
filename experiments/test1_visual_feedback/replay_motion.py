"""Rank motion frames around recorded grasp and release events for review."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def motion_frames(folder, start, end, size=6):
    indexes = folder / "frames.jsonl"
    video = folder / "frames.mjpeg"
    if not indexes.is_file() or not video.is_file():
        return None
    scores = []
    previous = None
    with indexes.open() as rows, video.open("rb") as stream:
        for line in rows:
            frame = json.loads(line)
            index = frame["frame"]
            if index < start:
                continue
            if index > end:
                break
            stream.seek(frame["offset"])
            buffer = stream.read(frame["bytes"])
            image = cv2.imdecode(np.frombuffer(buffer, np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Unreadable frame {index} in {folder.name}")
            image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
            if previous is not None:
                diff = np.float32(image) - previous
                changed = np.abs(diff - np.median(diff)) > 16
                scores.append({"frame": index, "t": frame["t"], "changed_fraction": round(float(changed.mean()), 4)})
            previous = np.float32(image)
    return {"comparisons": len(scores),
            "largest_changes": sorted(scores, key=lambda row: row["changed_fraction"], reverse=True)[:size]}


def review_trial(folder):
    log = folder / "log.jsonl"
    if not log.is_file() or not (folder / "wrist" / "frames.jsonl").is_file():
        return
    start = None
    with log.open() as handle:
        for line in handle:
            event = json.loads(line)
            if start is None or event["event"] in ("visual_decision", "release_start"):
                start = event
            phase = event.get("phase")
            if event["event"] != "visual_review" or phase not in ("preclose", "lift", "placement"):
                continue
            report = {"trial": folder.parent.name, "material": event.get("material"), "phase": phase}
            for label, key, path in (("overhead", "camera_frame", folder),
                                     ("wrist", "wrist_frame", folder / "wrist")):
                report[label] = motion_frames(path, max(1, start[key] - 2), event[key])
            yield report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for folder in sorted(args.root.glob("rule-sort.*/results")):
        try:
            for report in review_trial(folder):
                print(json.dumps(report), flush=True)
        except (OSError, ValueError, KeyError) as exc:
            print(json.dumps({"trial": folder.parent.name, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
