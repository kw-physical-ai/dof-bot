"""Use the parked pad reference to replay wrist framing across recorded arm poses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from estimate_bottle_height import pad_corners
from test1_metric_plan import camera_point, transform
from test1_vendor_fk import VendorArm


def camera_link(arm, pose):
    angles = np.deg2rad((np.asarray(pose) - [90, 90, 90, 90, 90, 30]) * [1, -1, -1, -1, 1, .6])
    frames = {"base_link": np.eye(4)}
    for index, (name, parent, origin, axis, multiplier, _) in enumerate(arm.joints):
        rotation = cv2.Rodrigues(axis * angles[min(index, 5)] * multiplier)[0]
        frames[name] = frames[parent] @ origin @ transform([0, 0, 0], rotation)
    return frames["Camera_Link"]


def project(points, camera_from_world, intrinsics):
    camera = points @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    if np.any(camera[:, 2] <= 0):
        return None
    return (camera @ intrinsics.T)[:, :2] / camera[:, 2:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("overhead", "wrist", "capture", "estimate", "camera", "canvas-map", "hulls",
                 "candidates", "observations", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    camera = json.loads(args.camera.read_text())
    plane = np.asarray(json.loads(args.canvas_map.read_text())["plane"])
    arm = VendorArm(args.hulls)
    parked = json.loads(args.capture.read_text())["after_joints"]
    geometry = camera_link(arm, parked)
    estimates = json.loads(args.estimate.read_text())
    if not estimates:
        parser.error("The parked pair must supply at least one plausible depth estimate")
    rim = np.median([row["point_mm"] for row in estimates], axis=0, keepdims=True)
    board = []
    for pixel in pad_corners(args.overhead):
        point = camera_point(pixel, plane[0], camera)
        for _ in range(3):
            point = camera_point(pixel, float(plane @ np.r_[1.0, point[:2]]), camera)
        board.append(point)
    board = np.asarray(board)
    parked_corners = pad_corners(args.wrist)
    image = cv2.imread(str(args.wrist))
    height, width = image.shape[:2]
    models = []
    for focal in sorted({row["focal"] for row in estimates}):
        matrix = np.float64([[focal, 0, (width - 1)/2], [0, focal, (height - 1)/2], [0, 0, 1]])
        ok, rotation, translation = cv2.solvePnP(board, parked_corners, matrix, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            models.append((matrix, transform(translation.ravel(), cv2.Rodrigues(rotation)[0]) @ geometry))
    if not models:
        parser.error("No wrist pose could be fitted to the blue pad")

    def compare(joints, actual_pad=None):
        world_from_mount = np.linalg.inv(camera_link(arm, joints))
        inside, near, errors, coords = 0, 0, [], []
        for matrix, mount in models:
            view = mount @ world_from_mount
            bottle = project(rim, view, matrix)
            if bottle is not None:
                x, y = bottle[0]
                coords.append((float(x), float(y)))
                inside += int(0 <= x < width and 0 <= y < height)
                near += int(-40 <= x < width + 40 and -40 <= y < height + 40)
            if actual_pad is not None:
                pad = project(board, view, matrix)
                if pad is not None:
                    errors.append(float(np.sqrt(np.mean((pad-actual_pad)**2))))
        return {"inside_models": inside, "within_40_px_models": near,
                "median_rim_px": np.median(coords, axis=0).round(1).tolist() if coords else None,
                "median_pad_error_px": round(float(np.median(errors)), 1) if errors else None}

    observations = {}
    for number, joints in json.loads(args.observations.read_text()).items():
        try:
            apparent = pad_corners(args.observations.with_name(f"{number}.jpg"))
        except ValueError:
            apparent = None
        observations[number] = compare(joints, apparent)
    candidates = json.loads(args.candidates.read_text())
    results = [[compare(joints) for joints in candidate["route"]] for candidate in candidates]
    report = {"wrist_models": len(models), "observations": observations, "candidate_routes": results,
              "routes_seen_by_any_model": sum(any(row["inside_models"] for row in route) for route in results),
              "routes_near_frame": sum(any(row["within_40_px_models"] for row in route) for route in results)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['routes_seen_by_any_model']}/{len(results)} routes have a visible waypoint in the sampled camera models")


if __name__ == "__main__":
    main()
