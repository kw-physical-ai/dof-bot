"""Compare bottle approaches and paper release heights with offline forward kinematics."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np


HOME = [90, 150, 0, 0, 90, 30]


def path_clearance(runner, start, end, step=3):
    count = max(1, math.ceil(max(abs(a - b) for a, b in zip(start, end)) / step))
    return min(runner.finger_gap(np.rint(q).astype(int).tolist())
               for q in np.linspace(start, end, count + 1))


def fit_pose(runner, xyz, seed, pitch, jaw, target_gap):
    point = np.array(xyz, dtype=float)
    for _ in range(4):
        pose = runner.ik_pitch(point, seed, jaw, pitch)
        point[2] += target_gap - runner.finger_gap(pose)
        seed = pose
    return point, runner.ik_pitch(point, seed, jaw, pitch)


def bottle_candidates(runner, pixel, camera_point):
    candidates, rejected = [], 0
    for height, wrist, pitch, approach in itertools.product(
        (46, 52, 58), (50, 55, 65, 75, 85), range(130, 176, 5), (40, 55, 70)
    ):
        try:
            xy = camera_point(pixel, height + runner.canvas([0, 0]), runner.cam)[:2]
            board = runner.canvas(xy)
            xy = camera_point(pixel, height + board, runner.cam)[:2]
            yaw = round(90 + math.degrees(math.atan2(xy[1], xy[0])))
            seed = [yaw, 55, 25, 190 - pitch, wrist, 124]
            xyz, closed = fit_pose(runner, [*xy, board + height + 36], seed, pitch, 124, height)
            opened = [*closed[:5], 40]
            hover = runner.ik_pitch(xyz + [0, 0, approach], opened, 40, pitch)
            transit_gap = path_clearance(runner, [yaw, *HOME[1:]], hover)
            if transit_gap < 72:
                raise ValueError("approach clearance")
            route = [hover]
            for z in np.linspace(xyz[2] + approach, xyz[2], math.ceil(approach / 8) + 1)[1:]:
                pose = runner.ik_pitch([*xyz[:2], z], route[-1], 40, pitch)
                if max(abs(a - b) for a, b in zip(pose[:5], route[-1][:5])) > 14:
                    raise ValueError("joint discontinuity")
                route.append(pose)
            floor = min(path_clearance(runner, a, b) for a, b in zip(route, route[1:]))
            closure_gap = path_clearance(runner, route[-1], [*route[-1][:5], 175])
            if min(floor, closure_gap) < 3:
                raise ValueError("floor clearance")
        except ValueError:
            rejected += 1
            continue
        candidates.append({"pixel": pixel, "closed_height_mm": height, "wrist_deg": wrist,
                           "pitch_deg": pitch, "hover_height_mm": approach, "hover": hover,
                           "closing_pose": route[-1], "transit_clearance_mm": round(transit_gap, 1),
                           "descent_clearance_mm": round(floor, 1),
                           "closure_clearance_mm": round(closure_gap, 1)})
    candidates.sort(key=lambda row: (-row["transit_clearance_mm"], row["hover_height_mm"],
                                     abs(row["closed_height_mm"] - 52)))
    return {"pixel": pixel, "accepted": len(candidates), "rejected": rejected, "candidates": candidates}


def paper_release(runner, start):
    point = np.array(runner.arm.measure(start)["gripping_point_mm"])
    results = []
    for lower in (0, 4, 8, 12, 16, 20):
        try:
            pose = runner.ik(point - [0, 0, lower], start, start[5])
        except ValueError:
            continue
        travel = path_clearance(runner, start, pose)
        opening = path_clearance(runner, pose, [*pose[:5], 40])
        results.append({"lower_mm": lower, "approach_clearance_mm": round(travel, 1),
                        "opening_clearance_mm": round(opening, 1),
                        "passes_modeled_clearance": min(travel, opening) >= 12})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=Path)
    parser.add_argument("--canvas-map", required=True, type=Path)
    parser.add_argument("--pickup", required=True, action="append", nargs=2, type=int)
    parser.add_argument("--paper-pose", action="append", nargs=6, type=int, default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    modules = args.bundle / "school_pdf" if (args.bundle / "school_pdf").is_dir() else args.bundle
    sys.path[:0] = [str(modules.resolve()), str(args.bundle.resolve())]
    from test1_auto import Runner
    from test1_metric_plan import camera_point

    runner = Runner(None, None, json.loads(args.camera.read_text()), None, None, False)
    runner.plane = json.loads(args.canvas_map.read_text())["plane"]
    report = {"scope": "modeled robot geometry only", "bottle": [], "paper_release": []}
    for pixel in args.pickup:
        result = bottle_candidates(runner, pixel, camera_point)
        print(json.dumps({k: v for k, v in result.items() if k != "candidates"}), flush=True)
        report["bottle"].append(result)
    report["paper_release"] = [{"pose": pose, "checks": paper_release(runner, pose)}
                               for pose in args.paper_pose]
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
