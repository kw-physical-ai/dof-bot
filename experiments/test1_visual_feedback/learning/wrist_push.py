"""Replay wrist motion for the right-hand PET trial at [57,74,43,4,93]."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def offset(ref, image, x, y):
    patch = ref[y-45:y+45, x-80:x+80]
    area = image[y-75:y+75, x-110:x+110]
    if patch.std() < 1:
        return None
    _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
    if score < .7 or u in (0, 60) or v in (0, 60):
        return None
    return np.array([u-30, v-30])


def relative_shift(ref, image):
    if any(frame is None or frame.shape != (480, 640) for frame in (ref, image)):
        return None
    rim = offset(ref, image, 410, 350)
    board = offset(ref, image, 315, 174)
    if rim is None or board is None:
        return None
    return (rim-board).tolist()


def replay(root):
    reference = None
    for line in (root / "log.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("phase") != "wide_close" or e["event"] != "visual_review":
            continue
        if e["measured"][:5] != [57, 74, 43, 4, 93]:
            raise ValueError("Wrist landmarks require the calibrated trial pose")
        image = cv2.imread(str(root / "wrist" / e["frame"]), 0)
        if e["commanded"] == 140 and reference is None:
            reference = image
        if reference is not None:
            yield dict(frame=e["frame"], jaw=e["commanded"],
                       wrist_relative_px=relative_shift(reference, image),
                       overhead_px=e["shifts"], resistance=e["resistance"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(json.dumps(list(replay(parser.parse_args().results))))
