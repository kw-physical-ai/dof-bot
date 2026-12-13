"""Replay one recorded grip/lift pair with a saved model. No network or motion."""
import argparse
import json
from pathlib import Path

import torch
from torchvision import models
from finetune_lift import Lift, pair, transform


@torch.inference_mode()
def predict(checkpoint, trial, attempt=1):
    events = list(map(json.loads, (trial/"log.jsonl").read_text().splitlines()))
    indices = [i for i, e in enumerate(events) if e["event"] == "grip"]
    if not 1 <= attempt <= len(indices):
        raise ValueError("No such grip attempt")
    start = indices[attempt-1]
    stop = indices[attempt] if attempt < len(indices) else len(events)
    grip = events[start]
    lifts = [e for e in events[start+1:stop] if e["event"] == "visual_review"
             and e.get("phase") == "lift" and e.get("material") == grip["material"]]
    if not lifts:
        raise ValueError("No matching lift review before the next grip")
    paths = [trial/e["frame"] for e in (grip, lifts[0])]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    backbone = models.mobilenet_v3_small(weights=None).features
    frozen = backbone[:-1].eval()
    frozen.load_state_dict(payload["backbone"])
    model = Lift(backbone[-1]).eval()
    model.load_state_dict(payload["lift"])
    if payload.get("crop", False):  # Full-frame v1 predates crop metadata.
        from lift_crops import crops
        camera = json.loads((trial.parent/"plan.json").read_text())["camera_override"]
        batch = torch.stack([transform(im) for im in crops(paths, trial, camera)])
    else:
        batch = pair(paths)
    score = model(frozen(batch).unsqueeze(0)).sigmoid().item()
    return dict(material=grip["material"], score=score, predicted_lift=score >= .5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(predict(args.checkpoint, args.trial, args.attempt)))
