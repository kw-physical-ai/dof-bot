"""Publish de-identified per-grip labels and held-out predictions, never images or paths."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def export(dataset, models, out):
    rows = [json.loads(line) for line in (dataset/"grasp-index.jsonl").read_text().splitlines()]
    groups = sorted(set(r["trial"] for r in rows))
    ids = {k:i for i,k in enumerate(groups)}
    report = json.loads((models/"fusion49.json").read_text())
    ft = json.loads((models/f"finetune{len(rows)}.json").read_text())
    fold = [ids[r["trial"]] % 5 for r in rows]
    if (report["groups"] != len(groups) or fold != report["fold"] or fold != ft["fold"]
            or ft["trials"] != [r["trial"] for r in rows]):
        raise ValueError("Reports must use the same trials, row order and folds")
    public = []
    for i,r in enumerate(rows):
        for key in ("log","grip_frame","lift_frame"):
            if hashlib.sha256((dataset/r[key]["path"]).read_bytes()).hexdigest()!=r[key]["sha256"]:
                raise ValueError(f"Changed {key} at row {i}")
        row = dict(sample=i+1, group=ids[r["trial"]]+1, fold=fold[i], material=r["material"],
                   dual=int(report["paired"][i]), lifted=int(r["visually_lifted"]),
                   placed="unknown" if r["verified_placement"] is None else int(r["verified_placement"]))
        for key in ("fusion","without_wrist","hybrid"):
            row[key] = int(report[key]["scores"][i]>0)
        for key in ("frozen","tuned"):
            row[key] = int(ft[key]["scores"][i]>=.5)
        public.append(row)
    for key in ("fusion","without_wrist","hybrid","frozen","tuned"):
        correct = sum(r[key]==r["lifted"] for r in public)
        expected = ft[key]["correct"] if key in ft else report[key]["all"]["correct"]
        if correct != expected:
            raise ValueError(f"Mismatch for {key}")
    with out.open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(public[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(public)


def verify(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    folds = {}
    for r in rows:
        if (int(r["group"])-1)%5!=int(r["fold"]):
            raise ValueError("Invalid group fold")
        folds[r["group"]] = r["fold"]
    print(len(rows), "grips", len(folds), "groups", Counter(r["placed"] for r in rows))
    for material in ["all","paper","vinyl","plastic"]:
        sample = [r for r in rows if material in ("all",r["material"])]
        for model in ("hybrid","fusion","without_wrist","frozen","tuned"):
            cm = Counter((r["lifted"],r[model]) for r in sample)
            print(material, model, cm["1","1"]+cm["0","0"], "/",len(sample),
                  "FP",cm["0","1"], "FN",cm["1","0"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--source", nargs=2, type=Path, metavar=("DATASET","MODELS"))
    args = p.parse_args()
    if args.source:
        export(*args.source,args.csv)
    verify(args.csv)
