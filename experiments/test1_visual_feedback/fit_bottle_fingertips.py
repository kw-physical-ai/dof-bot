"""Fit paired jaw tips around a measured bottle rim and check the open approach."""
import argparse
import sys
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=Path)
    parser.add_argument("--canvas-map", required=True, type=Path)
    parser.add_argument("--rim", required=True, nargs=2, type=float)
    parser.add_argument("--rim-height", type=float, default=62.)
    parser.add_argument("--neck-depth", type=float, default=4.)
    parser.add_argument("--neck-radius", type=float, help="Measured outside radius at the pinch height, in mm")
    parser.add_argument("--pitch", type=float, help="Target gripper pitch in degrees for a camera-view trial")
    parser.add_argument("--open-jaw", type=int, choices=range(30, 41), default=40,
                        help="Jaw angle during the modeled open approach (30–40 degrees)")
    parser.add_argument("--tip-offset", type=float, default=0.,
                        help="Raise the fingertip link centers while checking the original neck band (mm)")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.tip_offset) or not 0 <= args.tip_offset <= 25:
        parser.error("Tip offset must be in [0, 25] mm")
    if args.neck_radius is not None and (not math.isfinite(args.neck_radius) or args.neck_radius <= 0):
        parser.error("--neck-radius requires a finite positive value")
    if args.pitch is not None and (not math.isfinite(args.pitch) or not 90 <= args.pitch <= 180):
        parser.error("--pitch must be between 90 and 180 degrees")
    modules = args.bundle / "school_pdf" if (args.bundle / "school_pdf").is_dir() else args.bundle
    sys.path[:0] = [str(modules.resolve()), str(args.bundle.resolve())]
    from test1_auto import FINGER_LINKS, Runner, finger_points
    from test1_metric_plan import camera_point, reject_contact_pose, transform

    camera = json.loads(args.camera.read_text())
    runner = Runner(None, None, camera, None, None, False)
    runner.plane = json.loads(args.canvas_map.read_text())["plane"]
    slices = {}
    offset = 0
    for name, *_, points in runner.arm.joints:
        if name in FINGER_LINKS:
            slices[name] = slice(offset, offset + points.shape[1])
            offset += points.shape[1]

    axis = camera_point(args.rim, runner.canvas([0, 0]) + args.rim_height, camera)
    for _ in range(3):
        axis = camera_point(args.rim, runner.canvas(axis[:2]) + args.rim_height, camera)
    neck = np.r_[axis[:2], axis[2] - args.neck_depth]
    target = neck + [0, 0, args.tip_offset]
    joint_low = [25, 5, 0, 0, 20]
    joint_high = [160, 130, 100, 130, 165]


    def fingertips(q, jaw):
        mesh = finger_points(runner.arm, [*q, jaw])
        return np.stack([mesh[slices[name]].mean(0) for name in ("Rlink2_Link", "Llink2_Link")])


    def fit(target, initial, jaw, pitch=None):
        def residual(q):
            r, l = fingertips(q, jaw)
            error = np.r_[(r + l) / 2 - target, (r[2] - l[2]) * .8, (q - initial) * .04]
            if pitch is not None:
                return np.r_[error, (270 - sum(q[1:4]) - pitch) * 2.]
            return error

        result = least_squares(residual, initial, bounds=(joint_low, joint_high), max_nfev=65)
        pose = np.rint(result.x).astype(int).tolist()
        tips = fingertips(pose, jaw)
        err = float(np.linalg.norm(tips.mean(0) - target))
        if err > 4 or abs(tips[0, 2] - tips[1, 2]) > 7:
            raise ValueError("Fingertip centers did not converge")
        if pitch is not None and abs(270 - sum(pose[1:4]) - pitch) > 4:
            raise ValueError("The target camera pitch was not reached")
        reject_contact_pose(pose)
        return pose, err


    def clearance(start, end):
        steps = max(1, math.ceil(max(abs(a-b) for a,b in zip(start, end))/3))
        route = [np.rint(q).astype(int).tolist() for q in np.linspace(start, end, steps + 1)]
        for pose in route:
            reject_contact_pose(pose)
        return min(runner.finger_gap(pose) for pose in route)


    def bottle_gap(pose):
        angles = np.deg2rad((np.asarray(pose) - [90, 90, 90, 90, 90, 30]) * [1, -1, -1, -1, 1, .6])
        frames = {"base_link": np.eye(4)}
        gap = float("inf")
        for i, (name, parent, origin, direction, multiplier, mesh) in enumerate(runner.arm.joints):
            frame = frames[parent] @ origin @ transform([0,0,0], cv2.Rodrigues(direction * angles[min(i, 5)] * multiplier)[0])
            frames[name] = frame
            if name in ("arm1_Link", "Gripping_point_Link"):
                continue
            points = (frame @ mesh)[:3].T
            active = (points[:, 2] >= runner.canvas(axis[:2])) & (points[:, 2] <= axis[2] + 3)
            if np.any(active):
                near = points[active]
                radii = np.where(near[:, 2] > axis[2] - 15, 18., 26.)
                gap = min(gap, float(np.min(np.linalg.norm(near[:, :2] - axis[:2], axis=1) - radii)))
        return gap


    def descent_envelope(route):
        samples = []
        for first, second in zip(route, route[1:]):
            count = max(1, math.ceil(max(abs(a-b) for a,b in zip(first,second))))
            samples.extend(np.linspace(first, second, count + 1))
        return min(bottle_gap(pose) for pose in samples)

    def neck_contacts(open_pose):
        # A centered pair of fingertip links can still touch one side much earlier.
        contacts = {}
        shoulder_gap = float("inf")
        for jaw in range(open_pose[5], 176):
            mesh = finger_points(runner.arm, [*open_pose[:5], jaw])
            below = mesh[mesh[:, 2] <= axis[2] - 15]
            if len(below):
                shoulder_gap = min(shoulder_gap, float(np.min(np.linalg.norm(below[:, :2]-axis[:2], axis=1))) - 26.)
            for name in ("Rlink2_Link", "Llink2_Link"):
                if name in contacts:
                    continue
                points = mesh[slices[name]]
                band = points[(points[:, 2] >= neck[2] - 8) & (points[:, 2] <= axis[2] - 1)]
                if not len(band):
                    continue
                radial = band[:, :2] - axis[:2]
                distance = np.linalg.norm(radial, axis=1)
                index = distance.argmin()
                if 0 < distance[index] <= args.neck_radius:
                    contacts[name] = jaw, radial[index] / distance[index]
            if len(contacts) == 2:
                right_jaw, right_side = contacts["Rlink2_Link"]
                left_jaw, left_side = contacts["Llink2_Link"]
                return {"shoulder_gap_mm": round(shoulder_gap, 2) if math.isfinite(shoulder_gap) else None,
                        "right_jaw_deg": right_jaw, "left_jaw_deg": left_jaw,
                        "separation_deg": round(math.degrees(math.acos(float(np.clip(
                            right_side @ left_side, -1, 1)))), 1)}
        return None


    results = []
    unfiltered = []
    yaw = float(90 + np.degrees(np.arctan2(axis[1], axis[0])))
    for jaw in (120, 130, 140):
        for angle in (28, 42, 60, 80, 100, 122, 145):
            for shoulder, elbow, wrist in ((65, 23, 42), (85, 12, 30), (42, 52, 40)):
                try:
                    pose, err = fit(target, [yaw,shoulder,elbow,wrist,angle], jaw, pitch=args.pitch)
                    route = [pose]
                    for elevation in (8,16,24,32,40,48,56,64):
                        q, _ = fit(target + [0,0,elevation], route[-1], jaw)
                        if max(abs(a-b) for a,b in zip(q,route[-1])) > 12:
                            raise ValueError("Descent is discontinuous")
                        route.append(q)
                    route = [[*q, args.open_jaw] for q in reversed(route)]
                    hover = route[0]
                    transit = clearance([hover[0],150,0,0,90,30],hover)
                    if transit < 72:
                        continue
                    descent = min(clearance(a,b) for a,b in zip(route,route[1:]))
                    pinch = clearance(route[-1],[*pose,175])
                    if min(descent,pinch) < 12:
                        continue
                    bottle_clearance = descent_envelope(route)
                    unfiltered.append(bottle_clearance)
                    if not math.isfinite(bottle_clearance):
                        # No link entered the height band. Avoid nonstandard Infinity in JSON.
                        bottle_clearance = min(runner.finger_gap(q) - args.rim_height - 3 for q in route)
                    if bottle_clearance < 3:
                        continue
                    tips = fingertips(pose, jaw)
                    candidate = {"target_mm": target.round(1).tolist(), "model_jaw_deg":jaw,
                                 "center_error_mm": round(err,2), "tip_height_difference_mm": round(float(abs(tips[0,2]-tips[1,2])),2),
                                 "transit_clearance_mm":round(transit,1), "descent_clearance_mm":round(descent,1),"bottle_clearance_mm":round(bottle_clearance,1),
                                 "route":route}
                    if args.neck_radius is not None:
                        contact = neck_contacts(route[-1])
                        if contact is None or contact["separation_deg"] < 120:
                            continue
                        candidate["modeled_neck_contact"] = contact
                    results.append(candidate)
                except ValueError:
                    continue
    results.sort(key=lambda r:(r["center_error_mm"]+r["tip_height_difference_mm"],-r["transit_clearance_mm"]))
    if args.neck_radius is not None:
        results.sort(key=lambda r: abs(r["modeled_neck_contact"]["right_jaw_deg"]
                                       - r["modeled_neck_contact"]["left_jaw_deg"]))
    args.output.write_text(json.dumps(results,indent=2)+"\n")
    print("axis",axis.round(1),"candidates",len(results),"tested",len(unfiltered), "best gap",max(unfiltered, default=None))
    for result in results[:3]:
        print(result)


if __name__ == "__main__":
    main()
