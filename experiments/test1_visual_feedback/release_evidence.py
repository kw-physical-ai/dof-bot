"""Locate candidate review frames from new bright coverage of the destination pad."""
from pathlib import Path
import json

import cv2
import numpy as np

from rule_sort import COLORS, Stop, pad_component


def release_candidates(recording: Path, images: Path, frames, material, start, end):
    color = COLORS[material]
    plan = json.loads((recording.parent / "plan.json").read_text())
    reference = cv2.imread(str(recording.parent / "before.jpg"))
    if reference is None or color not in plan["pads"]:
        return {"status": "pad_reference_unavailable", "windows": []}
    try:
        pad, (x, y), _ = pad_component(reference, color, plan["pads"][color])
    except Stop:
        return {"status": "pad_reference_unavailable", "windows": []}
    core = cv2.erode(pad.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if not np.any(core):
        return {"status": "pad_reference_unavailable", "windows": []}
    height, width = core.shape
    previous = None
    active = []
    windows = []
    for row in frames:
        number = row["frame"]
        if not start - 1 <= number <= end:
            continue
        picture = cv2.imread(str(images / row["image"]))
        if picture is None:
            raise ValueError(f"Unreadable review frame {number}")
        crop = picture[y:y+height, x:x+width]
        hue, sat, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if color == "red":
            band = (hue <= 10) | (hue >= 168)
        elif color == "blue":
            band = (hue >= 95) & (hue <= 135)
        else:
            band = (hue >= 35) & (hue <= 85)
        colored = band & (sat > 85) & (value > 40)
        if previous is not None:
            prior_frame, prior_color, prior_gray = previous
            added = prior_color & ~colored & core & (gray > 80) & (cv2.absdiff(gray, prior_gray) > 16)
            fraction = float(added.sum() / core.sum())
            if number == prior_frame + 1 and fraction >= .045:
                ys, xs = np.nonzero(added)
                active.append({"frame": number, "new_coverage_fraction": round(fraction, 3),
                               "coverage_center_px": [x + int(np.median(xs)), y + int(np.median(ys))]})
            else:
                if len(active) >= 2:
                    windows.append(active)
                active = []
        previous = number, colored, gray
    if len(active) >= 2:
        windows.append(active)
    return {"status": "review_candidates" if windows else "no_consistent_pad_motion", "windows": windows}
