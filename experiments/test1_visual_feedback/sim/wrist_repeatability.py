"""Estimate repeatability against a later median, without claiming absolute accuracy."""
import json
import sys
from pathlib import Path

import numpy as np

from lift_motion import read_clip
from wrist_center import locate


def collect(archive):
    for path in sorted(archive.glob("rule-sort.*/results/log.jsonl")):
        root=path.parent/'wrist'
        if not (root/'frames.mjpeg').is_file():
            continue
        for e in map(json.loads,path.read_text().splitlines()):
            if e['event']!='visual_review' or e.get('phase')!='wrist_center':
                continue
            start=e['wrist_image_index']
            frames=read_clip(root,start,start+11)
            hits=[locate(frame) for frame in frames]
            yield [root.parent.parent.name,start,[p['center'] if p else None for p in hits]]


def summarize(samples):
    m=np.array([item[2] for item in samples if None not in item[2]])
    if not len(m):
        raise ValueError("No complete wrist intervals")
    result=dict(all_intervals=len(samples),complete=len(m),trials=len(set(r[0] for r in samples)))
    for k in (1,2,3):
        error=m[:,:k].mean(1)-np.median(m[:,6:],axis=1)
        norm=np.linalg.norm(error,axis=1)
        result[k]=dict(mean_px=round(float(norm.mean()),4),median_px=round(float(np.median(norm)),4))
    return result


if __name__=='__main__':
    print(json.dumps(summarize(list(collect(Path(sys.argv[1])))),indent=2))
