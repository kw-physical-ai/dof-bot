"""Loopback-only alignment and supervised review. Acquire the Sort3 lock only while streaming."""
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
        from live_registration import registered_image
        self.ref = registered_image(cv2.imread(str(reference)),config.get('reference_x',0))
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

    def publish(self,raw,trial):
        import numpy as np
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if im is None or im.shape!=self.ref.shape:return
        stats=measure(self.target,pads(im),self.match(self.ref,im))
        self.stable=self.stable+1 if all(row['ok'] for row in stats.values()) else 0
        self.seq+=1
        wrist=self.wrist
        tracking=''
        if trial and self.monitor:
            from live_view import metadata
            tracking=self.monitor.update(im,metadata(raw))
            if tracking:
                raw=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,92])[1].tobytes()
        payload=dict(tracking=tracking,
                     seq=self.seq,pads=stats,stable=self.stable,trial=trial,
                     wrist=wrist[1] if wrist and time.monotonic()-wrist[0]<1 else None,
                     jpeg=base64.b64encode(raw).decode())
        self.frame=(time.monotonic(),json.dumps(payload).encode(),bool(payload["wrist"]))
        self.message='영상 지연 중'

    def run(self):
        from live_view import run
        run(self)


def main():
    field=Path(os.environ['FIELD'])
    cfg=json.loads((field/'sort3-local.json').read_text())
    release=Path(os.environ['DATA'])/cfg['RELEASE']
    sys.path.extend([str(release),str(release/'school_pdf')])
    from rule_sort import board_offsets
    ref=Path(os.environ['BUNDLE'])/'models/registered_board.jpg'
    feed=Feed(field,cfg,ref,board_offsets)
    from approach_geometry import calibration_zones
    from live_registration import registered_scene
    annotations=Path(os.environ['DATA'])/'night-scene.reviewed/renewed-three-materials/annotations.json'
    scene=registered_scene(json.loads(annotations.read_text()),cfg.get('reference_x',0))
    zones=calibration_zones(scene['camera_override'])
    from web_review import Control
    control=Control()
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if (self.path!='/control' or self.headers.get('Host')!=URL.split('//')[1]
                or self.headers.get('Origin')!=URL or self.headers.get('X-Review')!=control.token
                or self.headers.get_content_type()!='application/json'):
                self.send_error(403)
                return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=4096:raise ValueError('입력 길이 오류')
                self.connection.settimeout(3)
                req=json.loads(self.rfile.read(length))
                if not isinstance(req,dict) or not isinstance(req.get('action'),str):
                    raise ValueError('요청 형식 오류')
                control.action(req)
                code,body=200,b'{}'
            except (TypeError,ValueError,TimeoutError) as exc:
                code,body=409,json.dumps({'error':str(exc)}).encode()
            self.send_response(code)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self,*args): pass
        def do_GET(self):
            if self.headers.get('Host')!=f'127.0.0.1:{PORT}' or self.headers.get('Sec-Fetch-Site')=='cross-site':
                self.send_error(403)
                return
            if self.path=='/':
                body,kind=(ROOT/'alignment.html').read_bytes(),'text/html; charset=utf-8'
            elif self.path=='/live':
                body,kind=(ROOT/'live.html').read_bytes(),'text/html; charset=utf-8'
            elif self.path=='/state':
                body,kind=json.dumps(dict(control.state(),zones=zones)).encode(),'application/json'
            elif self.path=='/reference.jpg':
                body,kind=cv2.imencode('.jpg',feed.ref,[cv2.IMWRITE_JPEG_QUALITY,97])[1].tobytes(),'image/jpeg'
            elif self.path=='/frame':
                control.last_view=time.monotonic()
                body,kind=feed.get(),'application/json'
                frame=feed.frame
                if frame and frame[1] is body and frame[2]:
                    control.last_pair=frame[0]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.send_header('Cross-Origin-Resource-Policy','same-origin')
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
    threading.Thread(target=feed.run,daemon=True).start()
    print(URL,flush=True)
    if '--serve' not in sys.argv: webbrowser.open(URL+('/live' if '--live' in sys.argv else ''))
    server.serve_forever()


if __name__=='__main__':
    main()
