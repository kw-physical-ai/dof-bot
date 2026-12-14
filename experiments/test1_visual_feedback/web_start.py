"""Open the local console. Start exactly one autonomous run on explicit request."""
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
    if mode in ('live','align'):
        return
    if mode!='run':
        sys.exit('자동 실행은 ./Sort3.command run 을 사용하세요.')
    for _ in range(50):
        with urlopen(URL+'/frame',timeout=2) as response:
            frame=json.load(response)
        if frame.get('jpeg') and frame.get('wrist'):
            break
        time.sleep(.2)
    else:
        sys.exit('두 카메라 연결 대기 시간 초과. 실행하지 않았습니다.')
    req=Request(URL+'/control',data=json.dumps(dict(action=mode,generation=state['generation'])).encode(),
                headers={'Content-Type':'application/json','Origin':URL,'X-Review':state['token']})
    try:
        with urlopen(req,timeout=3) as response:
            response.read()
    except HTTPError as err:
        sys.exit('기존 작업을 웹 화면에서 확인하세요.')
    print('자동 실행을 요청했습니다. 화면을 열어 두세요. 강제 정지는 Q 또는 Esc입니다.')


if __name__=='__main__':
    main(sys.argv[1])
