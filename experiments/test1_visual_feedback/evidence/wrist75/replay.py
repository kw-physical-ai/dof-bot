"""Reconstruct the last left-paper approach, pairing by nearest Pi receive time."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from approach_view import match
from .export import table, OUT


def decode(f,r):
    f.seek(r['offset'])
    return cv2.imdecode(np.frombuffer(f.read(r['bytes']),np.uint8),0)


def replay(root):
    top, wrist = [list(map(json.loads,(p/'frames.jsonl').read_text().splitlines()))
                  for p in (root,root/'wrist')]
    times = np.array([r['monotonic_ns'] for r in wrist],dtype=np.int64)
    assert len(top)==1250 and len(wrist)==1193
    selection = []
    with (root/'frames.mjpeg').open('rb') as f, (root/'wrist/frames.mjpeg').open('rb') as w:
        ref = decode(f,top[150])
        for r in top[150:]:
            t = r['monotonic_ns']
            j = int(np.argmin(np.abs(times-t)))
            im = decode(f,r)
            delta = match(ref,im,(124,358))
            if r['frame'] in (151,255,664,901,988,1222):
                tile = np.hstack([cv2.resize(q,(260,195)) for q in (im,decode(w,wrist[j]))])
                for x,num in ((5,r['frame']),(265,j+1)):
                    cv2.rectangle(tile,(x,4),(x+65,25),0,-1)
                    cv2.putText(tile,str(num),(x+4,20),0,.55,255,1)
                selection.append(tile)
            yield [r['frame'],wrist[j]['frame'],round((times[j]-t)/1e6,2),r['t'],*(delta or ['',''])]
    cv2.imwrite(str(OUT/'pairs.jpg'),np.vstack([np.hstack(selection[i:i+2]) for i in (0,2,4)]))


if __name__ == '__main__':
    table('trace.csv','top wrist wrist_minus_top_ms top_t dx dy',replay(Path(sys.argv[1])))
