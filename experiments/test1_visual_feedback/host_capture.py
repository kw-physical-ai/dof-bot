"""Run the stopped-arm capture on the Pi. Return two frames in memory over SSH."""
import base64
import json
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np

CAPTURE = """
import base64, json, sys, tempfile
from pathlib import Path
import numpy as np, time
expected, module = json.load(sys.stdin)
with tempfile.TemporaryDirectory(dir='/dev/shm') as code:
    (Path(code)/"rule_sort.py").write_text(module)
    sys.path.insert(0,code)
    from rule_sort import Rig, STOP, FrameStream
with tempfile.TemporaryDirectory(dir='/dev/shm') as folder, Rig() as rig:
    q = rig.read()
    if not STOP.is_file() or len(q)!=6 or max(abs(x-y) for x,y in zip(q,expected))>3:
        raise RuntimeError("Arm not stopped in observation pose")
    root = Path(folder)
    (root/'wrist').mkdir()
    ref = np.zeros((480,640,3), np.uint8)
    pair = []
    with FrameStream(root,ref,(320,240),(320,240)) as top, FrameStream(root/'wrist',ref,(320,240),(320,240),True) as wrist:
        top.fresh()
        wrist.fresh()
        for delay in (.65,.28):
            time.sleep(delay)
            top.fresh()
            wrist.fresh()
            with top.condition, wrist.condition:
                pair.append([[base64.b64encode(cam.latest[1]).decode(),cam.last_frame_at] for cam in (top,wrist)])
    if not STOP.is_file() or max(abs(x-y) for x,y in zip(rig.read(),q))>2:
        raise RuntimeError("Observation pose changed")
    print(json.dumps([pair,q,time.time()]))
"""


def remote_pair(args, scratch, expected):
    import shlex
    if not re.fullmatch(r"[a-f0-9]{16}", args.pi_bundle):
        raise ValueError("Invalid Pi bundle")
    cmd = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=5"]
    if args.host_key_alias:
        cmd.append("-oHostKeyAlias=" + args.host_key_alias)
    bundle = args.pi_bundle
    remote = (f"cd ~/test1-work-runtime/{bundle} && sha256sum -c --quiet MANIFEST.sha256 && PYTHONPATH=.:school_pdf "
              f"~/dof-bot/.venv/bin/python -c {shlex.quote(CAPTURE)}")
    start = time.monotonic()
    reply = subprocess.run([*cmd, "--", args.pi_host, remote], input=json.dumps([expected, Path(__file__).with_name("rule_sort.py").read_text()]),
                           capture_output=True, text=True, timeout=18)
    if reply.returncode:
        raise RuntimeError(reply.stderr[-300:] or "Capture failed")
    pairs, joints, captured = json.loads(reply.stdout)
    if len(joints) != 6 or len(expected) != 6 or not all(abs(x-y) <= 3 for x,y in zip(joints, expected)):
        raise ValueError("Unexpected observation pose")
    paths = [scratch / "first.jpg", scratch / "second.jpg"]
    if len(pairs) != 2:
        raise ValueError("Missing dual camera observation")
    wrists = []
    for path, (top, wrist) in zip(paths, pairs):
        if not abs(top[1]-wrist[1]) <= .12:
            raise ValueError("Unpaired camera frames")
        path.write_bytes(base64.b64decode(top[0], validate=True))
        raw = base64.b64decode(wrist[0], validate=True)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (480,640) or image.std() < 6:
            raise ValueError("Unusable wrist frame")
        wrists.append(image)
        (scratch / ("wrist-"+path.name)).write_bytes(raw)
    if any(not .15 <= end[1]-begin[1] <= .8 for begin,end in zip(*pairs)):
        raise ValueError("Stale camera pair")
    delta = float(cv2.absdiff(*wrists).mean())
    if not 0 < delta <= 12:
        raise ValueError("Frozen or moving wrist view")
    args.pair_metrics = {"pi_time": captured, "wrist_mean_change": round(delta, 3),
                         "skew_ms": [round(abs(x[1]-y[1])*1000, 1) for x,y in pairs]}
    if time.monotonic() - start > 12:
        raise RuntimeError("Delayed camera pair")
    return *paths, joints
