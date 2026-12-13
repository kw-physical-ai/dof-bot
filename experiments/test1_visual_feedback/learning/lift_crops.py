"""Prepare grip/lift RGB crops for the independent MobileNet experiment."""
import json
from pathlib import Path

from test1_auto import JawClampedArm, project


def crops(paths, folder, camera):
    from PIL import Image
    events = list(map(json.loads, (folder/"log.jsonl").read_text().splitlines()))
    i, = [k for k,e in enumerate(events) if e["event"]=="grip" and e.get("frame")==paths[0].name]
    grasp = events[i]
    lift = last_lift_pose(events[i+1:], grasp["material"])
    arm = JawClampedArm()
    result = []
    for frame, event in zip(paths, (grasp, lift)):
        xyz = arm.measure(event["measured"])["gripping_point_mm"]
        x,y = map(round, project(xyz, camera))
        result.append(Image.open(frame).convert("RGB").crop((x-72,y-72,x+72,y+72)))
    return result

def last_lift_pose(events, material):
    pose = None
    for event in events:
        if event["event"] == "grip" or (event["event"] == "visual_review" and event.get("phase") == "lift"):
            break
        if event["event"] == "moved" and event.get("tag") == material + "_lift":
            pose = event
    if pose is None:
        raise ValueError("Missing lift pose for this grip")
    return pose
