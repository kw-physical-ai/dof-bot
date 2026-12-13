"""Per-frame two-camera displacement audit for right-side exterior probes."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np


def track(reference, frame, x, y, w, h, margin):
    patch = reference[y-h:y+h,x-w:x+w]
    search = frame[y-h-margin:y+h+margin,x-w-margin:x+w+margin]
    _, score, _, (u,v) = cv2.minMaxLoc(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED))
    if score < .75 or min(u,v) == 0 or max(u,v) == 2*margin:
        return None
    return [u-margin,v-margin]


def analyze(trial, wrist):
    root = trial / 'results'
    events = list(map(json.loads,(root/'log.jsonl').read_text().splitlines()))
    start = next(e for e in events if e['event']=='command' and e['target'][5]==34)
    end = next(e for e in reversed(events) if e['event']=='tracked_probe')
    key = 'wrist_frame' if wrist else 'camera_frame'
    commands = {e[key]:e['target'][5] for e in events if e['event']=='command'}
    if wrist:
        root = root / 'wrist'
    reference = None
    jaw = 30
    rows = []
    with (root/'frames.mjpeg').open('rb') as f:
        for row in map(json.loads,(root/'frames.jsonl').read_text().splitlines()):
            idx = row['frame']
            if not start[key] <= idx <= end[key]:
                continue
            jaw = commands.get(idx,jaw)
            f.seek(row['offset'])
            im = cv2.imdecode(np.frombuffer(f.read(row['bytes']),np.uint8),0)
            if reference is None:
                reference = im
            if wrist:
                shift = track(reference,im,410,370 if start['target'][1]==74 else 406,80,39,32)
            else:
                a,b = (track(reference,im,x,y,12,12,14) for x,y in [(405,290),(420,312)])
                shift = np.mean([a,b],axis=0).tolist() if a and b and np.linalg.norm(np.subtract(a,b))<=2 else None
            rows.append(dict(frame=idx,jaw=jaw,shift=shift))
    return rows


if __name__ == '__main__':
    for path in map(Path,sys.argv[1:]):
        for wrist in (False,True):
            rows = analyze(path,wrist)
            dest = path.parent / (path.name+('.wrist' if wrist else '.overhead')+'.drift.json')
            dest.write_text(json.dumps(rows))
            good = [r for r in rows if r['shift']]
            print(path.name,wrist,len(rows),len(good),good[-1],flush=True)
