"""Train an ImageNet MobileNetV3-Small binary lift classifier on paired field frames."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

SEED = 2026
EPOCHS = 12
BATCH = 8
transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                transforms.Normalize([.485, .456, .406], [.229, .224, .225])])


def pair(paths):
    return torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])


class Lift(nn.Module):
    def __init__(self, last):
        super().__init__()
        self.last = copy.deepcopy(last)
        self.head = nn.Linear(1152, 1)

    def forward(self, x):
        both = self.last(x.flatten(0, 1)).mean((-2, -1)).reshape(len(x), 2, 576)
        return self.head(torch.cat((both[:, 1], both[:, 1]-both[:, 0]), 1)).flatten()


def train(last, x, y, tune):
    torch.manual_seed(SEED)
    model = Lift(last).eval()  # Keep pretrained batch normalization statistics fixed.
    model.last.requires_grad_(tune)
    opt = torch.optim.AdamW([dict(params=model.last.parameters(), lr=.0001),
                             dict(params=model.head.parameters(), lr=.001)], weight_decay=.01)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(x)).split(BATCH):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[i]), y[i])
            loss.backward()
            opt.step()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--test-trial", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rows = list(map(json.loads, (args.dataset/"grasp-index.jsonl").read_text().splitlines()))
    paths = [[args.dataset/r[key]["path"] for key in ("grip_frame","lift_frame")] for r in rows]
    if args.test_trial:
        if any((args.dataset.parent/r["trial"]).resolve()==args.test_trial.resolve() for r in rows):
            raise ValueError("Test trial overlaps development set")
        events = list(map(json.loads, (args.test_trial/"log.jsonl").read_text().splitlines()))
        paths.append([args.test_trial/next(e["frame"] for e in events if e["event"]==kind and
                      (kind=="grip" or e.get("phase")=="lift")) for kind in ("grip","visual_review")])
    backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.eval()
    frozen = backbone[:-1].requires_grad_(False)
    with torch.no_grad():
        if args.crop:
            if __package__:
                from .lift_crops import crops
            else:
                from lift_crops import crops
            views = []
            for i, frames in enumerate(paths):
                if i < len(rows):
                    ref = rows[i].get("camera_calibration")
                    camera = json.loads((args.dataset/(ref["path"] if ref else "fallback-camera.json")).read_text())
                else:
                    camera = json.loads((args.test_trial.parent/"plan.json").read_text())["camera_override"]
                images = crops(frames, frames[0].parent, camera)
                views.append(frozen(torch.stack([transform(im) for im in images])))
            x = torch.stack(views)
        else:
            x = torch.stack([frozen(pair(p)) for p in paths])
    y = torch.tensor([r["visually_lifted"] for r in rows], dtype=torch.float32)
    groups = sorted(set(r["trial"] for r in rows))
    fold = torch.tensor([groups.index(r["trial"])%5 for r in rows])
    report = dict(groups=len(groups), samples=len(y), fold=fold.tolist(), trials=[r["trial"] for r in rows])
    for tune in (False, True):
        scores = torch.zeros_like(y)
        for k in range(5):
            idx = fold != k
            model = train(backbone[-1], x[:len(y)][idx], y[idx], tune)
            with torch.no_grad():
                scores[~idx] = model(x[:len(y)][~idx]).sigmoid()
        pred = scores >= .5
        correct = pred == y.bool()
        result = dict(correct=int(correct.sum()), false_lifts=int((pred & ~y.bool()).sum()),
                      missed=int((~pred & y.bool()).sum()), by_material={
                          m: int(correct[[r['material']==m for r in rows]].sum())
                          for m in ('paper','vinyl','plastic')})
        model = train(backbone[-1], x[:len(y)], y, tune)
        result["updated_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if args.test_trial:
            result["new_trial_score"] = float(model(x[-1:]).detach().sigmoid().item())
        print(tune, result, flush=True)
        report["tuned" if tune else "frozen"] = dict(result, scores=scores.tolist())
    torch.save({"backbone": frozen.state_dict(), "lift": model.state_dict(),
                "crop": args.crop, "seed": SEED, "epochs": EPOCHS, "batch": BATCH}, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
