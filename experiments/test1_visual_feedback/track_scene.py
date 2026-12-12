"""Track separately identified materials in a calibrated fixed-camera view."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def image_features(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot read scene {path}")
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.2)
    return cv2.merge((cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1)))


def locate(reference, scene, original, expected, patch, window):
    height, width = reference.shape[:2]
    x, y = original
    if not (patch <= x < width - patch and patch <= y < height - patch):
        return {"status": "reference_clipped"}
    template = reference[y-patch:y+patch+1, x-patch:x+patch+1]
    if float(template.std()) < 1:
        return {"status": "reference_low_texture"}
    u, v = expected
    x0, x1 = max(0, u-window-patch), min(width, u+window+patch+1)
    y0, y1 = max(0, v-window-patch), min(height, v+window+patch+1)
    region = scene[y0:y1, x0:x1]
    if any(a < b for a, b in zip(region.shape[:2], template.shape[:2])):
        return {"status": "search_clipped"}
    correlation = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (dx, dy) = cv2.minMaxLoc(correlation)
    lower = correlation.copy()
    radius = max(7, patch // 2)
    lower[max(0, dy-radius):dy+radius+1, max(0, dx-radius):dx+radius+1] = -1
    alternative = float(lower.max())
    point = [x0 + dx + patch, y0 + dy + patch]
    observed = {"pixel": point, "correlation": round(peak, 3), "margin": round(peak-alternative, 3)}
    if peak < .65 or peak - alternative < .10:
        return {"status": "unconfirmed", **observed}
    return {"status": "tracked", **observed}


def reacquire_vinyl(reference, scene, original, expected):
    """Find a relocated vinyl patch near the reviewed landing using two scales."""
    estimates = [locate(reference, scene, original, expected, size, 42) for size in (16, 20)]
    if any(result["status"] != "tracked" or result["margin"] < .12 for result in estimates):
        return None
    points = np.array([result["pixel"] for result in estimates])
    if np.linalg.norm(points[0] - points[1]) > 4:
        return None
    return np.rint(points.mean(axis=0)).astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference, scene = image_features(args.reference), image_features(args.scene)
    if reference.shape != scene.shape:
        parser.error("reference and scene must come from the same camera mode")
    tracks = json.loads(args.tracks.read_text())
    result = {}
    for name, track in tracks.items():
        start = track["reference"]
        expected = track.get("expected", start)
        result[name] = locate(reference, scene, start, expected, track.get("patch", 16),
                              track.get("window", 45))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
