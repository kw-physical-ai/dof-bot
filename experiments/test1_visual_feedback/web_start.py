"""Open the local console. A launch request still requires the on-screen prestart review."""
import json
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import webbrowser

URL='http://127.0.0.1:8765'


def get_state():
    with urlopen(URL+'/state',timeout=2) as response:
        return json.load(response)


def main(mode):
    try:
        state=get_state()
    except HTTPError:
        sys.exit('기존 웹 서버를 종료한 뒤 다시 실행하세요.')
    except URLError:
        proc=subprocess.Popen([sys.executable,'-u','alignment_web.py','--serve'],
                              start_new_session=True,stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for _ in range(50):
            time.sleep(.15)
            if proc.poll() is not None:
                sys.exit('웹 서버를 시작하지 못했습니다. 8765 포트를 확인하세요.')
            try:
                state=get_state()
                break
            except URLError:
                continue
        else:
            sys.exit('웹 서버 연결 시간이 초과되었습니다.')
    page=URL+('/' if mode=='align' else '/live')
    print(page,flush=True)
    webbrowser.open(page)
    if mode not in ('run','wrist','home','pair','plastic'):
        return
    req=Request(URL+'/control',data=json.dumps(dict(action=mode,generation=state['generation'])).encode(),
                headers={'Content-Type':'application/json','Origin':URL,'X-Review':state['token']})
    try:
        with urlopen(req,timeout=3) as response:
            response.read()
    except HTTPError as err:
        sys.exit('기존 작업을 웹 화면에서 확인하세요.')
    print('웹 화면에서 단계별 확인을 진행하세요. 창을 닫아도 정지 요청이 전달되지는 않습니다.')


if __name__=='__main__':
    main(sys.argv[1])
