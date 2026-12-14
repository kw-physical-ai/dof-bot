"""Read existing trial video on the Pi, never open the camera twice."""
import base64
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time

TAIL = """
import os,sys,time,json
from pathlib import Path
root=Path(sys.argv[1])
with (root/'frames.jsonl').open('rb') as index,(root/'frames.mjpeg').open('rb') as video:
    prev=0
    while True:
        time.sleep(.09)
        index.seek(max(0,index.seek(0,2)-4096))
        lines=index.read().split(b'\\n')[:-1]
        if not lines:continue
        size=os.fstat(video.fileno()).st_size
        for line in reversed(lines[-6:]):
            meta=json.loads(line)
            if meta['frame']<=prev:break
            if time.monotonic_ns()-meta['monotonic_ns']>1000000000:break
            if meta['offset']+meta['bytes']>size:continue
            video.seek(meta['offset'])
            data=video.read(meta['bytes'])
            if meta.get('motion'):
                # Preview only. The archived JPEG remains byte-for-byte unchanged.
                payload=b'DOF1'+json.dumps({k:meta[k] for k in ('frame','motion','monotonic_ns')}).encode()
                data=data[:2]+bytes([255,239])+(len(payload)+2).to_bytes(2,'big')+payload+data[2:]
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
            prev=meta['frame']
            break
"""

def metadata(raw):
    if raw[:4]!=bytes([255,216,255,239]) or raw[6:10]!=b'DOF1':
        return {}
    size=int.from_bytes(raw[4:6],'big')
    if not 6<size<=2048 or len(raw)<4+size:
        return {}
    try:
        return json.loads(raw[10:4+size])
    except ValueError:
        return {}


def busy(path):
    with path.open('a') as fd:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def stream(feed, trial, wrist, active, receive):
    from alignment_web import jpegs
    if trial:
        if not re.fullmatch('/home/pi/test1-work-runtime/rule-sort[.][a-zA-Z0-9]+',trial):
            raise ValueError('Unexpected trial directory')
        root=trial+'/results'+('/wrist' if wrist else '')
        cmd='exec python3 -c '+shlex.quote(TAIL)+' '+root
    else:
        cmd='test -f /tmp/test1_paper_live.stop || exit 42; '
        if wrist:
            cmd+=('set -- /dev/v4l/by-id/*Sonix*video-index0; test "$#" -eq 1 || exit 42; '
                  'exec ffmpeg -nostdin -loglevel error -f v4l2 -video_size 640x480 -framerate 15 '
                  '-i "$1" -vf fps=8 -c:v mjpeg -q:v 6 -f image2pipe -')
        else:
            cmd+='exec rpicam-vid -n -t 0 --width 640 --height 480 --codec mjpeg --framerate 10 --quality 88 --flush -o -'
    ssh=['ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oConnectTimeout=4',
         '-oServerAliveInterval=3','-oServerAliveCountMax=2','-oHostKeyAlias='+feed.config['KEY_ALIAS'],
         '--',feed.config['PI'],cmd]
    with subprocess.Popen(ssh,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        try:
            for raw in jpegs(proc.stdout,active):
                receive(raw)
        finally:
            proc.terminate()
            try: proc.wait(timeout=1)
            except subprocess.TimeoutExpired: proc.kill()


def run(feed):
    request=feed.field/'.sort3.request'
    pointer=feed.field/'.sort3.trial'
    while True:
        time.sleep(.18)
        if not feed.active(): continue
        with (feed.field/'.sort3.lock').open('a') as lock:
            trial=''
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if busy(request):continue
            except BlockingIOError:
                feed.message='사전 검사 중 · 영상 전환 대기'
                if not busy(request) or not pointer.exists():continue
                try: trial=pointer.read_text().strip()
                except OSError:continue
                if not trial:continue
            def active():
                if not feed.active():return False
                if trial:
                    return pointer.exists() and busy(request)
                return not busy(request)
            feed.message='두 카메라 연결 중'
            feed.wrist=None
            def save(raw):
                feed.wrist=(time.monotonic(),base64.b64encode(raw).decode())
            end=threading.Event()
            def wrist_loop():
                while not end.is_set() and active():
                    try:stream(feed,trial,True,lambda:not end.is_set() and active(),save)
                    except (OSError,ValueError):pass
                    end.wait(.4)
            thread=threading.Thread(target=wrist_loop,daemon=True)
            thread.start()
            try:
                from approach_view import Monitor
                feed.monitor=Monitor(feed.field,trial) if trial else None
                feed.stable=0
                stream(feed,trial,False,active,lambda raw:feed.publish(raw,bool(trial)))
            except (OSError,ValueError):
                feed.message='카메라 재연결 중'
            finally:
                end.set()
                thread.join(3)
                feed.frame=None
                feed.wrist=None
