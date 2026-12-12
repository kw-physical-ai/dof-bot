"""Extract the placement window with optional time-matched wrist frames."""
import argparse
from bisect import bisect_left
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path


def extract(video, row, output, prefix=""):
    video.seek(row["offset"])
    picture = video.read(row["bytes"])
    if len(picture) != row["bytes"] or not picture.startswith(b"\xff\xd8") or not picture.endswith(b"\xff\xd9"):
        raise ValueError(f"Corrupt JPEG for frame {row['frame']}")
    name = f"{prefix}{row['frame']:06d}.jpg"
    (output / name).write_bytes(picture)
    return {"image": name, "sha256": hashlib.sha256(picture).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--before", type=int, default=5)
    parser.add_argument("--after", type=int, default=20)
    parser.add_argument("--wrist", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.before, args.after) < 0:
        parser.error("--before and --after must be nonnegative")
    root = args.trial
    events = [json.loads(line) for line in (root / "log.jsonl").read_text().splitlines()]
    start = next(e["camera_frame"] for e in events if e["event"] == "release_start")
    stop = next(e["camera_frame"] for e in events if e["event"] == "release_end")
    start = next((e["recorded_frame"] for e in events if e["event"] == "placement_window_start"), start)
    stop = next((e["recorded_frame"] for e in events if e["event"] == "placement_window_end"), stop)
    frames = [json.loads(line) for line in (root / "frames.jsonl").read_text().splitlines()]
    selected = [f for f in frames if start-args.before <= f["frame"] <= stop+args.after]
    output = args.output or root / "review-release"
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        video = files.enter_context((root / "frames.mjpeg").open("rb"))
        if args.wrist:
            wrist = root / "wrist"
            wrist_rows = sorted(map(json.loads, (wrist / "frames.jsonl").read_text().splitlines()),
                                key=lambda row: row["monotonic_ns"])
            wrist_times = [row["monotonic_ns"] for row in wrist_rows]
            wrist_video = files.enter_context((wrist / "frames.mjpeg").open("rb"))
        for row in selected:
            row.update(extract(video, row, output))
            if args.wrist and wrist_times:
                t = row["monotonic_ns"]
                j = bisect_left(wrist_times, t)
                nearest = min(range(max(0, j-1), min(len(wrist_times), j+1)),
                              key=lambda i: abs(wrist_times[i] - t))
                delta_ns = wrist_times[nearest] - t
                if abs(delta_ns) <= 150_000_000:
                    paired = wrist_rows[nearest]
                    row["wrist"] = {"frame": paired["frame"], "offset_ms": round(delta_ns / 1_000_000, 1),
                                    **extract(wrist_video, paired, output, "wrist-")}
    (output / "index.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(f"Extracted {len(selected)} release frames to {output}")


if __name__ == "__main__":
    main()
