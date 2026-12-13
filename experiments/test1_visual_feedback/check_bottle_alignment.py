"""Replay an upright bottle approach against the unobstructed overhead frame."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def shift(reference, image, x, y, width, height):
    margin = 12
    radius_x = width + margin
    radius_y = height + margin
    if not (radius_x <= x < image.shape[1] - radius_x and radius_y <= y < image.shape[0] - radius_y):
        return None
    patch = reference[y-height:y+height+1, x-width:x+width+1]
    search = image[y-radius_y:y+radius_y+1, x-radius_x:x+radius_x+1]
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    if patch.std() < 2 or score < .88 or max(abs(u-margin), abs(v-margin)) == margin:
        return None
    return [u-margin, v-margin]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--body", type=int, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    args = parser.parse_args()
    root = args.recording
    events = [json.loads(line) for line in (root / "log.jsonl").read_text().splitlines()]
    acquire = next(event for event in events if event["event"] == "acquire")
    x, y = acquire["pixel"]
    u, v, p, q = args.body
    windows = [(x, y, 19, 18), (u, v, 14, 22), (p, q, 16, 14)]
    reference = cv2.imread(str(root / acquire["frame"]), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        raise ValueError("Missing acquisition frame")
    reference = cv2.GaussianBlur(reference, (5, 5), 0)
    index = {row["frame"]: row for row in map(json.loads, (root / "frames.jsonl").read_text().splitlines())}
    with (root / "frames.mjpeg").open("rb") as video:
        for event in events:
            if event["event"] not in {"tracked_probe", "bottle_descent_guard", "open_return_complete"}:
                continue
            row = index[event["camera_frame"]]
            video.seek(row["offset"])
            data = np.frombuffer(video.read(row["bytes"]), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != reference.shape:
                raise ValueError(f"Invalid frame {row['frame']}")
            image = cv2.GaussianBlur(image, (5, 5), 0)
            rim, first, second = [shift(reference, image, *window) for window in windows]
            body = None
            if first is not None and second is not None and np.linalg.norm(np.subtract(first, second)) <= 2:
                body = np.mean([first, second], axis=0).tolist()
            print(json.dumps(dict(event=event["event"], frame=row["frame"], jaw=event["measured"][5],
                                  rim_shift_px=rim, body_shift_px=body)))


if __name__ == "__main__":
    main()
