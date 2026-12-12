"""Estimate bottle rim height from a paired frame and a planar color pad."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from test1_metric_plan import camera_point


def pad_corners(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Unreadable frame {path}")
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    positive = cv2.inRange(hsv, (95, 145, 15), (138, 255, 255))
    blue, green, red = bgr.transpose(2, 0, 1).astype(np.int16)
    positive[((blue - green) < 35) | ((blue - red) < 35)] = 0
    positive = cv2.morphologyEx(positive, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(positive, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(f"Blue reference pad missing in {path.name}")
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    corners = cv2.approxPolyDP(contour, .021 * perimeter, True).reshape(-1, 2)
    if len(corners) != 4 or corners.min() <= 2:
        raise ValueError(f"Four unobstructed pad corners required in {path.name}")
    top, bottom = np.array_split(corners[corners[:, 1].argsort()], 2)
    return np.vstack((top[top[:, 0].argsort()], bottom[bottom[:, 0].argsort()])).astype(float)


def camera_ray(pixel, matrix, rotation, translation, distortion):
    direction = cv2.undistortPoints(np.float64(pixel).reshape(1, 1, 2), matrix, distortion).ravel()
    world_rotation = cv2.Rodrigues(rotation)[0].T
    return -world_rotation @ translation.ravel(), world_rotation @ np.r_[direction, 1.0]


def intersect_rays(first, second):
    a, u = first
    b, v = second
    along, *_ = np.linalg.lstsq(np.column_stack((u, -v)), b - a, rcond=None)
    if min(along) <= 0:
        return None
    one, two = a + u * along[0], b + v * along[1]
    return (one + two) / 2, np.linalg.norm(one - two)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overhead", type=Path)
    parser.add_argument("wrist", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("map", type=Path)
    parser.add_argument("--overhead-rim", required=True, nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--wrist-rim-range", required=True, nargs=4, type=int,
                        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"))
    parser.add_argument("--upright-footprint-range", nargs=4, type=int,
                        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
                        help="Visible wrist-camera base center range for an upright bottle")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    cal = json.loads(args.calibration.read_text())
    plane = np.asarray(json.loads(args.map.read_text())["plane"])
    def board(xy):
        return plane @ np.r_[1.0, xy]

    overhead_pixels = pad_corners(args.overhead)
    wrist_pixels = pad_corners(args.wrist)
    world = []
    for pixel in overhead_pixels:
        point = camera_point(pixel, plane[0], cal)
        for _ in range(3):
            point = camera_point(pixel, board(point[:2]), cal)
        world.append(point)
    world = np.array(world)
    overhead_ray = camera_ray(args.overhead_rim, np.array(cal["camera_matrix"]), np.array(cal["camera_rvec"]),
                              np.array(cal["camera_tvec_mm"]), np.array(cal["distortion"]))
    estimates = []
    x_min, y_min, x_max, y_max = args.wrist_rim_range
    if x_min > x_max or y_min > y_max:
        parser.error("wrist rim range must be ordered from minimum to maximum")
    base = args.upright_footprint_range
    if base and not (0 <= base[0] <= base[2] < 640 and 0 <= base[1] <= base[3] < 480):
        parser.error("The wrist footprint range must be ordered and inside the image")
    for focal in range(350, 901, 5):
        k = np.float64([[focal, 0, 319.5], [0, focal, 239.5], [0, 0, 1]])
        ok, rotation, translation = cv2.solvePnP(world, wrist_pixels, k, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        predicted = cv2.projectPoints(world, rotation, translation, k, None)[0].reshape(-1, 2)
        residual = float(np.sqrt(np.mean((predicted - wrist_pixels) ** 2)))
        if not np.isfinite(residual) or residual > 2:
            continue
        footprint = []
        if base:
            for x in range(base[0], base[2] + 1, 5):
                for y in range(base[1], base[3] + 1, 5):
                    eye, direction = camera_ray([x, y], k, rotation, translation, None)
                    divisor = direction[2] - plane[1:] @ direction[:2]
                    if abs(divisor) < 1e-8:
                        continue
                    distance = (board(eye[:2]) - eye[2]) / divisor
                    if distance > 0:
                        footprint.append((eye + direction * distance)[:2])
            if not footprint:
                continue
        for x in range(x_min, x_max + 1, 10):
            for y in range(y_min, y_max + 1, 5):
                wrist_ray = camera_ray([x, y], k, rotation, translation, None)
                if wrist_ray[0][2] <= board(wrist_ray[0][:2]):
                    continue
                estimate = intersect_rays(overhead_ray, wrist_ray)
                if estimate is None:
                    continue
                point, distance = estimate
                gap = point[2] - board(point[:2])
                upright_gap = min((float(np.linalg.norm(xy - point[:2])) for xy in footprint), default=None)
                if upright_gap is not None and upright_gap > 12:
                    continue
                if distance <= 10 and 0 <= gap <= 180:
                    row = {"focal": focal, "wrist_rim_px": [x, y],
                           "pad_reprojection_rms_px": round(residual, 2),
                           "ray_gap_mm": round(float(distance), 2),
                           "point_mm": point.round(1).tolist(),
                           "rim_above_board_mm": round(float(gap), 1)}
                    if upright_gap is not None:
                        row["upright_axis_gap_mm"] = round(upright_gap, 1)
                    estimates.append(row)
    estimates.sort(key=lambda row: row["ray_gap_mm"] + row["pad_reprojection_rms_px"])
    args.output.write_text(json.dumps(estimates, indent=2) + "\n")
    if not estimates:
        if args.summary:
            args.summary.write_text(json.dumps({"candidate_count": 0}, indent=2) + "\n")
        print("The views do not establish a consistent rim position")
        return
    heights = np.array([row["rim_above_board_mm"] for row in estimates])
    percentiles = np.percentile(heights, [10, 50, 90]).round(1).tolist()
    if args.summary:
        summary = {"candidate_count": len(estimates), "height_sample_percentiles_mm": percentiles}
        if "radial_origin_xy_mm" in cal:
            origin = np.asarray(cal["radial_origin_xy_mm"], dtype=float)
            radii = [float(np.linalg.norm(np.asarray(row["point_mm"][:2]) - origin)) for row in estimates]
            summary["radial_sample_percentiles_mm"] = np.percentile(radii, [10, 50, 90]).round(1).tolist()
        args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(len(estimates), "plausible solutions; 10/50/90 percentiles (mm):", percentiles)
    print(estimates[:3])


if __name__ == "__main__":
    main()
