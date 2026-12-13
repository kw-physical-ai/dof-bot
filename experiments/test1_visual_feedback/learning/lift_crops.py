"""Prepare grip/lift RGB crops for the independent MobileNet experiment."""
import json
from pathlib import Path

from PIL import Image
from test1_auto import JawClampedArm, project


def crops(paths, folder, camera):
    events = list(map(json.loads, (folder/"log.jsonl").read_text().splitlines()))
    i, = [k for k,e in enumerate(events) if e["event"]=="grip" and e.get("frame")==paths[0].name]
    grasp = events[i]
    lift = next(e for e in events[i+1:] if e.get("tag")==grasp["material"]+"_lift" and e["event"]=="moved")
    arm = JawClampedArm()
    result = []
    for frame, event in zip(paths, (grasp, lift)):
        xyz = arm.measure(event["measured"])["gripping_point_mm"]
        x,y = map(round, project(xyz, camera))
        result.append(Image.open(frame).convert("RGB").crop((x-72,y-72,x+72,y+72)))
    return result
