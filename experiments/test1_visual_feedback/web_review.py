"""One start, one automatic cycle. No motion on HTTP GET."""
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



def cycle_active():
    """Check the initiating web session again after preflight and model inference."""
    with socket.socket(fileno=os.dup(int(os.environ["SORT3_REVIEW_FD"]))) as peer:
        peer.settimeout(2)
        peer.sendall(b'{"cycle_check":true}\n')
        with peer.makefile('rb') as stream:
            return stream.readline(32)==b'active\n'


class Control:
    def __init__(self):
        self.lock=threading.RLock()
        self.last_pair=0.
        self.running=False
        self.cancelled=False
        self.stopping=False
        self.message='실행 대기'
        self.profile=""
        self.started=None
        self.last_view=0.
        self.token=secrets.token_urlsafe(32)
        self.generation=secrets.token_hex(12)

    def state(self):
        with self.lock:
            label=self.message
            if self.running and self.started is not None:
                label=f"{time.monotonic()-self.started:.1f}초 · {label}"
            if self.profile and not self.cancelled:
                label=self.profile+" · "+label
            return dict(running=self.running,stopping=self.stopping,message=label,
                        generation=self.generation,token=self.token)

    def active(self):
        return (self.running and not self.cancelled and not self.stopping
                and time.monotonic()-self.last_view<=3)

    def action(self,body):
        with self.lock:
            action=body.get('action')
            if action=='stop':
                self.cancelled=True
                self.generation=secrets.token_hex(12)
                if not self.stopping:
                    self.stopping=True
                    self.message='Pi에 정지 요청 중'
                    threading.Thread(target=self.stop,daemon=True).start()
                return
            if action not in ('run','run57','run18','home_only') or set(body)!={'action','generation'}:
                raise ValueError('지원하지 않는 요청입니다. 화면을 새로고침하세요.')
            if self.stopping or self.running or self.generation!=body['generation']:
                raise ValueError('작업 중이거나 지난 실행 요청입니다.')
            if time.monotonic()-self.last_view>3 or time.monotonic()-self.last_pair>1.4:
                raise ValueError('두 카메라가 연결된 뒤 실행하세요.')
            self.profile={'run18':'3번 18시 sorter-v2','run57':'1번 DOFBOT-57','run':'2번 DOFBOT-73','home_only':''}[action]
            self.started=time.monotonic()
            self.running=True
            self.cancelled=False
            self.generation=secrets.token_hex(12)
            self.message='기본 자세와 복귀 경로 검사 중'
            threading.Thread(target=self.run,args=(action,),daemon=True).start()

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
                if json.loads(line)!={"cycle_check":True}:
                    return
                with self.lock:
                    peer.sendall(b'active\n' if self.active() else b'stop\n')

    def run(self,action="run"):
        result='실행 실패 · Pi와 관절 상태를 확인하세요.'
        try:
            stages=('home',) if action=='home_only' else ('home','run')
            for mode in stages:
                with self.lock:
                    if not self.active():
                        result='자동 실행 중단 · 제어 연결을 확인하세요.'
                        return
                    if mode=='run':
                        self.message='종이 → 비닐 → 페트병 경로 검사 중'
                ok,result=self.stage(mode, {"run57":"57","run18":"18"}.get(action,"73"))
                if not ok:
                    return
            result='기본자세 복귀 완료' if action=='home_only' else '3종 이송 완료'
        finally:
            with self.lock:
                self.running=False
                self.generation=secrets.token_hex(12)
                if not self.cancelled:
                    elapsed=time.monotonic()-self.started
                    self.message=f"직전 실행 {elapsed:.1f}초 · {result}"

    def stage(self,mode,model):
        result='자동 실행 중단'
        halt=None
        parent,child=socket.socketpair()
        with parent,child:
            fd=child.fileno()
            proc=subprocess.Popen([sys.executable,'-u','sort3.py',mode],cwd=ROOT,
                env=dict(os.environ,SORT3_MODEL=model,SORT3_REVIEW_FD=str(fd)),pass_fds=(fd,),
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            child.close()
            def relay():
                try:self.exchange(parent)
                finally:parent.close()
            thread=threading.Thread(target=relay,daemon=True)
            thread.start()
            for line in proc.stdout:
                print(line.rstrip(),flush=True)
                if line.startswith("단계 · 자동 정지"):
                    halt=line.strip()
                if line.startswith("단계 ·"):
                    with self.lock:
                        if not self.cancelled:self.message=line.strip()
                if line.strip() and not line.startswith(('{','Traceback','  ','PLAN=','Pi 정지 표시 확인.')):
                    result=line.strip()[:190]
            code=proc.wait()
            thread.join(2)
            return code==0 and not halt,halt or result
