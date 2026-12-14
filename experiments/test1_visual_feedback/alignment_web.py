"""Loopback-only, read-only alignment view. Acquire the Sort3 lock only while streaming."""
import base64
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
import webbrowser

import cv2
from preview73 import pads

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
ROOT = Path(__file__).resolve().parent
COLORS = ('blue','red','green')


def measure(target, current, corners):
    result = {}
    for key in COLORS:
        now = current.get(key)
        delta = [a-b for a,b in zip(target[key],now)] if now else None
        # Corner displacement is current minus reference in the controller.
        fine = corners.get(key)
        if fine is not None and delta and math.dist(delta, [-x for x in fine]) <= 5:
            shift = [-x for x in fine]
            precise = True
        else:
            shift, precise = delta, False
        result[key] = dict(target=target[key], current=now, delta=shift,
                           precise=precise, ok=bool(precise and math.hypot(*shift)<4))
    return result


def jpegs(pipe, active):
    buf = bytearray()
    start = time.monotonic()
    while active():
        if not select.select([pipe],[],[],.25)[0]:
            if time.monotonic()-start > 5:
                raise TimeoutError()
            continue
        data = os.read(pipe.fileno(),65536)
        if not data:
            return
        buf.extend(data)
        if len(buf)>2_000_000:
            raise ValueError('MJPEG frame too large')
        while True:
            i=buf.find(b'\xff\xd8')
            if i<0: break
            j=buf.find(b'\xff\xd9',i+2)
            if j<0: break
            frame=bytes(buf[i:j+2])
            del buf[:j+2]
            start=time.monotonic()
            yield frame


class Feed:
    def __init__(self, field, config, reference, match):
        self.field, self.config, self.match = field, config, match
        self.ref = cv2.imread(str(reference))
        self.target = pads(self.ref)
        if self.ref.shape!=(480,640,3) or set(self.target)!=set(COLORS):
            raise ValueError('Invalid board reference')
        self.requested = 0
        self.frame = None
        self.message = '상부 카메라 연결 중'
        self.seq = 0

    def active(self):
        return time.monotonic()-self.requested<2.5

    def get(self):
        self.requested=time.monotonic()
        frame=self.frame
        if frame and self.requested-frame[0]<1.2:
            return frame[1]
        return json.dumps(dict(message=self.message)).encode()

    def run(self):
        import numpy as np
        while True:
            if not self.active():
                time.sleep(.15)
                continue
            try:
                with (self.field/'.sort3.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    self.message='상부 카메라 연결 중'
                    cmd=['ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes',
                         '-oConnectTimeout=4','-oServerAliveInterval=3','-oServerAliveCountMax=2',
                         '-oHostKeyAlias='+self.config['KEY_ALIAS'],'--',self.config['PI'],
                         'test -f /tmp/test1_paper_live.stop || exit 42; '
                         'exec rpicam-vid -n -t 0 --width 640 --height 480 --codec mjpeg '
                         '--framerate 10 --quality 88 --flush -o -']
                    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
                        stable=0
                        try:
                            for raw in jpegs(proc.stdout,self.active):
                                im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                                if im is None or im.shape!=self.ref.shape: continue
                                stats=measure(self.target,pads(im),self.match(self.ref,im))
                                stable=stable+1 if all(row['ok'] for row in stats.values()) else 0
                                self.seq+=1
                                payload=dict(seq=self.seq,pads=stats,stable=stable,
                                             jpeg=base64.b64encode(raw).decode())
                                self.frame=(time.monotonic(),json.dumps(payload).encode())
                                self.message='영상 지연 중'
                        finally:
                            if proc.poll() is None:
                                proc.terminate()
                                try: proc.wait(timeout=1.5)
                                except subprocess.TimeoutExpired: proc.kill()
                    self.message='Pi 정지 표시를 확인하세요' if proc.returncode==42 else '카메라 연결 재시도 중'
            except BlockingIOError:
                self.message='분류 프로그램이 카메라를 사용 중입니다'
            except (OSError,ValueError,cv2.error) as exc:
                print(str(exc),flush=True)
                self.message='Pi 연결 재시도 중'
            finally:
                self.frame=None
            time.sleep(.8)


def main():
    field=Path(os.environ['FIELD'])
    cfg=json.loads((field/'sort3-local.json').read_text())
    release=Path(os.environ['DATA'])/cfg['RELEASE']
    sys.path.extend([str(release),str(release/'school_pdf')])
    from rule_sort import board_offsets
    ref=Path(os.environ['BUNDLE'])/'models/registered_board.jpg'
    feed=Feed(field,cfg,ref,board_offsets)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            if self.headers.get('Host')!=f'127.0.0.1:{PORT}' or self.headers.get('Sec-Fetch-Site')=='cross-site':
                self.send_error(403)
                return
            if self.path=='/':
                body,kind=(ROOT/'alignment.html').read_bytes(),'text/html; charset=utf-8'
            elif self.path=='/reference.jpg':
                body,kind=ref.read_bytes(),'image/jpeg'
            elif self.path=='/frame':
                body,kind=feed.get(),'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Cross-Origin-Resource-Policy','same-origin')
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
    threading.Thread(target=feed.run,daemon=True).start()
    print(URL,flush=True)
    if '--serve' not in sys.argv: webbrowser.open(URL)
    server.serve_forever()


if __name__=='__main__':
    main()
