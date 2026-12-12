"""Extract the placement window with optional time-matched wrist frames."""
import argparse
from bisect import bisect_left
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time


def read_rows(path):
    """A live recording can end in the middle of writing the next index row."""
    data = path.read_bytes()
    return [json.loads(line) for line in data.split(b"\n")[:-1] if line]


def extract(video, row, output, prefix=""):
    video.seek(row["offset"])
    picture = video.read(row["bytes"])
    if len(picture) != row["bytes"] or not picture.startswith(b"\xff\xd8") or not picture.endswith(b"\xff\xd9"):
        raise ValueError(f"Corrupt JPEG for frame {row['frame']}")
    name = f"{prefix}{row['frame']:06d}.jpg"
    (output / name).write_bytes(picture)
    return {"image": name, "sha256": hashlib.sha256(picture).hexdigest()}


def release_window(events):
    start = next(e["camera_frame"] for e in events if e["event"] == "release_start")
    stop = next(e["camera_frame"] for e in events if e["event"] == "release_end")
    return (next((e["recorded_frame"] for e in events if e["event"] == "placement_window_start"), start),
            next((e["recorded_frame"] for e in events if e["event"] == "placement_window_end"), stop))


def extract_window(root, output, start, stop, wrist=False):
    selected = [f for f in read_rows(root / "frames.jsonl") if start <= f["frame"] <= stop]
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        video = files.enter_context((root / "frames.mjpeg").open("rb"))
        if wrist:
            wrist_path = root / "wrist"
            wrist_rows = sorted(read_rows(wrist_path / "frames.jsonl"), key=lambda row: row["monotonic_ns"])
            wrist_times = [row["monotonic_ns"] for row in wrist_rows]
            wrist_video = files.enter_context((wrist_path / "frames.mjpeg").open("rb"))
        for row in selected:
            row.update(extract(video, row, output))
            if wrist and wrist_times:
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
    return selected


def gate_packet(root, output, events, gate, before, after, rank_release=False):
    frame = gate.get("overhead_image_index", gate.get("camera_frame"))
    wrist_frame = gate.get("wrist_image_index", gate.get("wrist_frame"))
    if frame is None or wrist_frame is None:
        raise ValueError("The review is missing camera frame indices")
    if gate["phase"] == "placement":
        window = gate.get("contact_window") or release_window(events)
        start, stop = window
    else:
        start = stop = frame
    selected = extract_window(root, output, start-before, stop+after, wrist=True)
    if not selected:
        raise ValueError("The review has no recorded frames yet")
    saved_views = {}
    for view, folder in (("overhead", root), ("wrist", root / "wrist")):
        source = folder / Path(gate["frame"]).name
        picture = source.read_bytes()
        name = f"gate-{view}.jpg"
        (output / name).write_bytes(picture)
        saved_views[view] = {"image": name, "sha256": hashlib.sha256(picture).hexdigest()}
    measured = gate.get("measured")
    if measured is None:
        measured = next((e["measured"] for e in reversed(events[:events.index(gate)])
                         if e["event"] == "feedback"), None)
    packet = {"trial": root.parent.name, "phase": gate["phase"], "material": gate.get("material"),
              "review_file": gate["response"], "gate_frame": gate["frame"], "measured_joints": measured,
              "overhead_index": frame, "wrist_index": wrist_frame,
              "gate_index_source": "saved_photos" if "overhead_image_index" in gate and "wrist_image_index" in gate
              else "event_counters",
              "evidence_window": [start, stop], "views": saved_views, "frames": len(selected)}
    if rank_release and gate["phase"] == "placement":
        from release_evidence import release_candidates
        try:
            packet["pad_motion"] = release_candidates(root, output, selected, gate["material"], start, stop)
        except (OSError, KeyError, ValueError):
            packet["pad_motion"] = {"status": "motion_evidence_unavailable", "windows": []}
    temporary = output / "packet.tmp"
    temporary.write_text(json.dumps(packet, indent=2) + "\n")
    temporary.replace(output / "packet.json")
    return packet


def watch_reviews(runtime, output, seconds, before, after, rank_release=False):
    deadline = time.monotonic() + seconds
    previous = None
    output.mkdir(parents=True, exist_ok=True)
    while True:
        status = {"status": "waiting_for_review"}
        for log in runtime.glob("rule-sort.*/results/log.jsonl"):
            try:
                if time.time() - log.stat().st_mtime > 75:
                    continue
                events = read_rows(log)
            except (OSError, ValueError):
                continue
            if not events or events[-1]["event"] != "visual_review":
                continue
            gate = events[-1]
            root = log.parent
            folder = output / root.parent.name / Path(gate["frame"]).stem
            try:
                packet_path = folder / "packet.json"
                packet = (json.loads(packet_path.read_text()) if packet_path.is_file() else
                          gate_packet(root, folder, events, gate, before, after, rank_release))
            except (OSError, StopIteration, ValueError):
                continue
            status = {"status": "review_pending", **packet, "packet": str(packet_path.relative_to(output))}
            break
        if status != previous:
            temporary = output / "latest.tmp"
            temporary.write_text(json.dumps(status, indent=2) + "\n")
            temporary.replace(output / "latest.json")
            print(json.dumps(status), flush=True)
            previous = status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(1., remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, nargs="?")
    parser.add_argument("--before", type=int, default=5)
    parser.add_argument("--after", type=int, default=20)
    parser.add_argument("--wrist", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gate-frame")
    parser.add_argument("--watch-runtime", type=Path)
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--rank-release", action="store_true")
    args = parser.parse_args()
    if min(args.before, args.after, args.seconds) < 0:
        parser.error("Frame counts and duration must be nonnegative")
    if args.watch_runtime:
        if args.trial or args.gate_frame or not args.output:
            parser.error("Watching requires an output directory and no individual trial or gate")
        watch_reviews(args.watch_runtime, args.output, args.seconds, args.before, args.after, args.rank_release)
        return
    if not args.trial:
        parser.error("A trial is required for replay")
    root = args.trial
    events = read_rows(root / "log.jsonl")
    if args.gate_frame:
        gate = next(e for e in events if e["event"] == "visual_review" and e.get("frame") == args.gate_frame)
        output = args.output or root / f"review-{Path(args.gate_frame).stem}"
        print(json.dumps(gate_packet(root, output, events, gate, args.before, args.after, args.rank_release)))
        return
    start, stop = release_window(events)
    output = args.output or root / "review-release"
    selected = extract_window(root, output, start-args.before, stop+args.after, wrist=args.wrist)
    print(f"Extracted {len(selected)} release frames to {output}")


if __name__ == "__main__":
    main()
