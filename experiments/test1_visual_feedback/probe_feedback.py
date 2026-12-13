"""Measure pre-pinch motion and recording gaps from supervised field trials."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def body_shift(reference, image, footprint):
    """Two views of the far edge, relative to the projected upright base."""
    x, y = map(round, footprint)
    offsets = []
    for cx, cy, w, h in ((x+7, y-6, 15, 20), (x+10, y+12, 11, 15)):
        margin = 14
        if not (w+margin <= cx < image.shape[1]-w-margin and
                h+margin <= cy < image.shape[0]-h-margin):
            return None
        patch = reference[cy-h:cy+h+1, cx-w:cx+w+1]
        search = image[cy-h-margin:cy+h+margin+1, cx-w-margin:cx+w+margin+1]
        if patch.std() < 2:
            return None
        _, score, _, peak = cv2.minMaxLoc(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
        delta = np.asarray(peak) - margin
        if not np.isfinite(score) or score < .88 or max(abs(delta)) == margin:
            return None
        offsets.append(delta)
    if np.linalg.norm(offsets[0] - offsets[1]) > 2:
        return None
    return np.mean(offsets, axis=0).tolist()


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def max_gap(folder):
    index = rows(folder / "frames.jsonl")
    return round(max(b["t"]-a["t"] for a, b in zip(index, index[1:])), 4)


def summarize(folder, footprint):
    events = rows(folder / "log.jsonl")
    strokes = [e for e in events if e["event"] == "tracked_probe"]
    if not strokes:
        raise ValueError("No tracked closing stroke")
    reference = next(e for e in events if e.get("phase") == "preclose"
                     and e.get("stage") == "tracked_probe" and e["event"] == "visual_review")
    index = {row["frame"]: row for row in rows(folder / "frames.jsonl")}
    samples = []
    with (folder / "frames.mjpeg").open("rb") as stream:
        def read(number):
            row = index[number]
            stream.seek(row["offset"])
            data = stream.read(row["bytes"])
            if len(data) != row["bytes"]:
                raise ValueError("Truncated frame")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Undecodable frame")
            return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        base = read(reference["overhead_image_index"])
        for event in strokes:
            last = event["camera_frame"]
            shifts = [body_shift(base, read(i), footprint) for i in range(last-6, last+1)]
            valid = [s for s in shifts if s is not None]
            drift = np.median(valid, axis=0) if len(valid) >= 4 else None
            samples.append({"jaw": event["commanded"], "last_frame": last,
                            "valid": len(valid), "median_px": drift.tolist() if drift is not None else None,
                            "displaced": bool(np.linalg.norm(drift) >= 3) if drift is not None else None})
    return {"trial": folder.parent.name, "footprint": footprint, "overhead_gap_s": max_gap(folder),
            "wrist_gap_s": max_gap(folder / "wrist"), "strokes": samples,
            "first_displacement_deg": next((s["jaw"] for s in samples if s["displaced"]), None)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--footprint", type=float, nargs=2, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.footprint), indent=2))
