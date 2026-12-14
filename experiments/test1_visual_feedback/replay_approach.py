"""Replay recorded overhead frames with the most recent measured joint angles."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from approach_geometry import visible_fingers, estimate
from approach_view import match


def replay(folder, camera):
    events = [json.loads(line) for line in (folder/'log.jsonl').read_text().splitlines()]
    start = next(i for i, e in enumerate(events) if e['event']=='acquire')
    ac = events[start]
    poses = {}
    end = float('inf')
    for e in events[start+1:]:
        if e['event'] in ('grip','acquire'):
            end = e['camera_frame']
            break
        if e['event']=='feedback':
            poses[e['camera_frame']] = e['measured']
    q = None
    ref = None
    with (folder/'frames.mjpeg').open('rb') as f:
        for line in (folder/'frames.jsonl').read_text().splitlines():
            r = json.loads(line)
            n = r['frame']
            if n < ac['camera_frame'] or n >= end:
                continue
            f.seek(r['offset'])
            im = cv2.imdecode(np.frombuffer(f.read(r['bytes']),np.uint8),0)
            if n == ac['camera_frame']:
                ref = im
            if ref is None:
                raise ValueError('Acquisition frame missing')
            if n in poses:
                q, last = poses[n], n
            if q is None:
                continue
            tips = visible_fingers(ref, im, camera, q)
            delta = match(ref, im, ac['pixel'])
            distance = None
            if delta is not None:
                distance = estimate(camera,q,np.add(ac['pixel'],delta),ac['material'])['lateral_mm']
            yield dict(frame=n,age_frames=n-last,roll=q[4],tips=tips,shift=delta,lateral_mm=distance)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('calibration',type=Path)
    args=parser.parse_args()
    doc=json.loads(args.calibration.read_text())
    for row in replay(args.folder,doc.get('camera_override') or doc['camera']):
        print(json.dumps(row))
