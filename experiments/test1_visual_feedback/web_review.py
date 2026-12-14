"""One operator decision for one frozen dual-camera pair. No motion on HTTP GET."""
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parent
TTL=50


def cycle_active():
    """Check the initiating web session again after preflight and model inference."""
    with socket.socket(fileno=os.dup(int(os.environ["SORT3_REVIEW_FD"]))) as peer:
        peer.settimeout(2)
        peer.sendall(b'{"cycle_check":true}\n')
        with peer.makefile('rb') as stream:
            return stream.readline(32)==b'active\n'


def ask(event, folder, plan, release, score, clicks):
    from sort3 import decision
    stop_at=time.monotonic()+TTL
    packet=dict(event=event,folder=str(folder.resolve()),release=release,score=score,
                clicks=clicks,targets={k:plan["objects"][k] for k in plan["routes"][0]["order"] if k!="home"},
                expires=stop_at,wrist_only=bool(plan.get("wrist_only")))
    with socket.socket(fileno=os.dup(int(os.environ["SORT3_REVIEW_FD"]))) as peer:
        peer.settimeout(TTL)
        peer.sendall(json.dumps(packet).encode()+b'\n')
        with peer.makefile('rb') as stream:
            try:
                line=stream.readline(4096)
            except socket.timeout:
                line=b''
    if not line or time.monotonic()>=stop_at:
        raise TimeoutError(f"{event['phase']} 단계의 웹 확인 시간이 만료됐습니다.")
    reply=json.loads(line)
    answer=decision(event,reply['key'],reply['points'],reply['index'])
    if not answer:
        raise ValueError('Invalid web decision')
    return answer


class Pending:
    def __init__(self,p):
        from sort3 import PROMPTS,contact_frames,jpeg
        self.event=e=p['event']
        self.phase=e['phase']
        self.id=secrets.token_hex(16)
        self.expires=min(time.monotonic()+TTL,p['expires'])
        self.answer=None
        self.ready=threading.Event()
        self.frames={}
        root=Path(p['folder'])
        name=e['frame']
        if Path(name).name!=name or self.phase not in PROMPTS:
            raise ValueError('Unexpected review')
        self.left=(root/name).read_bytes()
        self.right=(root/'wrist'/name).read_bytes()
        jpeg(self.left)
        jpeg(self.right)
        bounds=None
        index=None
        if self.phase=='placement':
            bounds=e['contact_window']
            lo,hi=bounds
            self.frames=dict(contact_frames(root/'frames.jsonl',root/'frames.mjpeg',bounds))
            index=p['release']
            if len(self.frames)!=hi-lo+1 or index not in self.frames:
                raise ValueError('Missing contact window')
        self.data=dict(id=self.id,phase=self.phase,material=e.get('material'),frame=name,
                       points=p['clicks'],score=p['score'],bounds=bounds,index=index,
                       targets=p['targets'] if self.phase=='prestart' else {},
                       wristOnly=p['wrist_only'],returnOnly=bool(e.get('return_only')))

    def respond(self,body):
        from sort3 import decision
        if self.answer or self.id!=body.get('id') or time.monotonic()>=self.expires:
            raise ValueError('이미 처리됐거나 만료된 화면입니다.')
        key={'approve':121,'adjust':97,'return':114}.get(body.get('action'))
        points=body.get('points',[])
        index=body.get('index')
        if not isinstance(points,list) or len(points)>2 or any(
            not isinstance(pt,list) or len(pt)!=2 or any(type(x) is not int or not 0<=x<hi
            for x,hi in zip(pt,(640,480))) for pt in points):
            raise ValueError('영상 좌표를 다시 확인하세요.')
        if self.phase=='placement':
            if type(index) is not int or index not in self.frames:
                raise ValueError('접촉 프레임을 선택하세요.')
        elif index is not None:
            raise ValueError('프레임 번호 오류')
        if key==121 and self.phase not in ('placement','wrist_center') and points:
            raise ValueError('보정하려면 두 점을 찍고 보정을 누르세요.')
        if not key or not decision(self.event,key,points,index):
            raise ValueError('현재 단계에서 허용되지 않는 입력입니다.')
        self.answer=dict(key=key,points=points,index=index)
        self.ready.set()


class Control:
    def __init__(self):
        self.lock=threading.RLock()
        self.pending=None
        self.running=False
        self.cancelled=False
        self.stopping=False
        self.message='실행 대기'
        self.last_view=0.
        self.single=False
        self.token=secrets.token_urlsafe(32)
        self.generation=secrets.token_hex(12)

    def state(self):
        with self.lock:
            p=self.pending
            review=None
            if p and not p.ready.is_set() and p.expires>time.monotonic():
                review=dict(p.data,ms=int(1000*(p.expires-time.monotonic())))
            return dict(running=self.running,stopping=self.stopping,message=self.message,
                        review=review,generation=self.generation,token=self.token)

    def photo(self,token,key):
        with self.lock:
            p=self.pending
            if not p or p.id!=token or p.ready.is_set() or time.monotonic()>=p.expires:
                return None
            if key=='left':return p.left
            if key=='right':return p.right
            if key.isdigit():return p.frames.get(int(key))

    def action(self,body):
        with self.lock:
            a=body.get('action')
            if a=='stop':
                self.cancelled=True
                if self.pending:
                    self.pending.ready.set()
                    self.pending=None
                if not self.stopping:
                    self.stopping=True
                    self.message='Pi에 정지 요청 중'
                    threading.Thread(target=self.stop,daemon=True).start()
                return
            if self.stopping:raise ValueError('정지 요청 처리 중')
            if a in ('check','run','wrist','home','pair','plastic'):
                if self.running or self.pending or self.generation!=body.get('generation'):
                    raise ValueError('현재 작업을 확인하세요.')
                single=body.get("single") is True and a in ("pair","plastic","run","home")
                if single and time.monotonic()-self.last_view>3:
                    raise ValueError('실시간 화면을 다시 연결하세요.')
                self.single=single
                self.running=True
                self.generation=secrets.token_hex(12)
                self.cancelled=False
                self.message='두 카메라와 경로 검사 중'
                threading.Thread(target=self.run,args=(a,single),daemon=True).start()
            elif self.pending and self.running and not self.cancelled:
                self.pending.respond(body)
                self.message='응답 전달 중'
            else:
                raise ValueError('승인 대기 중인 작업이 없습니다.')

    def stop(self):
        try:
            code=subprocess.run([sys.executable,'sort3.py','stop'],cwd=ROOT,timeout=16).returncode
        except (OSError,subprocess.TimeoutExpired):
            code=1
        with self.lock:
            self.stopping=False
            self.message='정지 표시 확인 · 실제 팔 상태를 확인하세요' if code==0 else '정지 전달 실패 · 현장에서 즉시 정지하세요'

    def exchange(self,peer):
        with peer.makefile('rb') as stream:
            for line in stream:
                packet=json.loads(line)
                if packet.get("cycle_check") is True:
                    with self.lock:
                        ok=(self.running and self.single and not self.cancelled and not self.stopping
                            and time.monotonic()-self.last_view<=3)
                        peer.sendall(b'active\n' if ok else b'stop\n')
                    continue
                p=Pending(packet)
                with self.lock:
                    if self.cancelled:return
                    self.pending=p
                    self.message='영상 확인 대기'
                p.ready.wait(max(0,p.expires-time.monotonic()))
                with self.lock:
                    self.pending=None
                    if self.cancelled or not p.answer or time.monotonic()>=p.expires:
                        return
                    peer.sendall(json.dumps(p.answer).encode()+b'\n')
                    self.message='다음 동작 확인 중'

    def run(self,mode,single=False):
        result='실행 실패 · Pi와 관절 상태를 확인하세요.'
        try:
            parent,child=socket.socketpair()
            with parent,child:
                fd=child.fileno()
                proc=subprocess.Popen([sys.executable,'-u','sort3.py',mode],cwd=ROOT,
                    env=dict(os.environ,SORT3_REVIEW_FD=str(fd),SORT3_SINGLE=str(int(single))),pass_fds=(fd,),
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                child.close()
                def relay():
                    try:self.exchange(parent)
                    finally:parent.close()
                thread=threading.Thread(target=relay,daemon=True)
                thread.start()
                for line in proc.stdout:
                    print(line.rstrip(),flush=True)
                    if line.startswith("단계 ·"):
                        with self.lock:
                            if not self.cancelled and not self.pending:self.message=line.strip()
                    if line.strip() and not line.startswith(('{','Traceback','  ','PLAN=','Pi 정지 표시 확인.')):
                        result=line.strip()[:190]
                code=proc.wait()
                thread.join(2)
                if not code:
                    result={'home':'기본 자세 확인 완료','pair':'종이·비닐 이송 완료','plastic':'페트병 이송 완료','check':'3종 사전 검사 통과 · 모터 동작 없음','run':'3종 이송 완료','wrist':'병 입구 관찰 완료'}[mode]
        finally:
            with self.lock:
                self.running=False
                self.pending=None
                if not self.cancelled:self.message=result
