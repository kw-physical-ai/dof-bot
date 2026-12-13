"""Measure delayed image selection on stored video. Never issues a review decision."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from rule_sort import review_scene_delta


def compare(folder, delays):
    events = [json.loads(line) for line in (folder/"log.jsonl").read_text().splitlines()]
    samples = []
    for i, e in enumerate(events):
        if e["event"] != "visual_review" or e["phase"] not in ("lift","before_release"):
            continue
        if "_approval_check" in e["frame"]:
            continue
        check = next((a for a in events[i+1:] if a["event"]=="visual_scene_check"
                     and a["frame"]==e["frame"]),None)
        if check is None:
            continue
        comparisons = {}
        for view, field in (("","overhead_image_index"),("wrist","wrist_image_index")):
            root = folder/view
            reference = cv2.imread(str(root/check["recheck"]))
            rows = [json.loads(line) for line in (root/"frames.jsonl").read_text().splitlines()]
            start = next(r["t"] for r in rows if r["frame"]==e[field])
            with (root/"frames.mjpeg").open("rb") as stream:
                for delay in delays:
                    row = next(r for r in rows if r["t"]>=start+delay)
                    if row["t"] >= check["t"]:
                        raise ValueError("Delay must precede the original review check")
                    stream.seek(row["offset"])
                    image = cv2.imdecode(np.frombuffer(stream.read(row["bytes"]),np.uint8),1)
                    if delay==0:
                        image = cv2.imread(str(root/e["frame"]))
                    comparisons.setdefault(delay,[]).append(review_scene_delta(image,reference)["changed"])
        samples.append(dict(material=e["material"],phase=e["phase"],
                            changed={d:any(values) for d,values in comparisons.items()}))
    return samples


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    args=parser.parse_args()
    delays=[0,.25,.5,.75,1.]
    samples=[s for f in args.folders for s in compare(f,delays)]
    print(json.dumps(dict(samples=samples,changed={d:sum(row["changed"][d] for row in samples)
                                                 for d in delays})))
