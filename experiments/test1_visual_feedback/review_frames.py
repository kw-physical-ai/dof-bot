"""Read exact captured frames between release command and jaw-open feedback."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--before", type=int, default=5)
    parser.add_argument("--after", type=int, default=20)
    args = parser.parse_args()
    root = args.trial
    events = [json.loads(line) for line in (root / "log.jsonl").read_text().splitlines()]
    start = next(e["camera_frame"] for e in events if e["event"] == "release_start")
    stop = next(e["camera_frame"] for e in events if e["event"] == "release_end")
    frames = [json.loads(line) for line in (root / "frames.jsonl").read_text().splitlines()]
    selected = [f for f in frames if start-args.before <= f["frame"] <= stop+args.after]
    output = root / "review-release"
    output.mkdir(exist_ok=True)
    with (root / "frames.mjpeg").open("rb") as video:
        for row in selected:
            video.seek(row["offset"])
            picture = video.read(row["bytes"])
            if len(picture) != row["bytes"] or not picture.startswith(b"\xff\xd8") or not picture.endswith(b"\xff\xd9"):
                raise ValueError(f"Corrupt JPEG for frame {row['frame']}")
            filename = f"{row['frame']:06d}.jpg"
            (output / filename).write_bytes(picture)
            row.update(image=filename, sha256=hashlib.sha256(picture).hexdigest())
    (output / "index.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(f"Extracted {len(selected)} release frames to {output}")


if __name__ == "__main__":
    main()
