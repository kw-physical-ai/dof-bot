"""Mac console for a single, supervised three-material Test1 run."""
import argparse
from contextlib import contextmanager
import tempfile
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess as sp
import select
import sys
import time

import cv2
import numpy as np

from grasp73 import approach_hint, combine

ROOT = Path(__file__).resolve().parent
def jpeg(data):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.shape != (480,640,3):
        raise ValueError("Invalid camera frame")
    return im


def contact_frames(index, video, bounds):
    lo, hi = bounds
    if not 0 < lo <= hi or hi-lo > 1500:
        raise ValueError("Invalid contact window")
    with index.open() as rows, video.open("rb") as stream:
        for line in rows:
            row = json.loads(line)
            n = row["frame"]
            if lo <= n <= hi:
                stream.seek(row["offset"])
                yield n, stream.read(row["bytes"])
            if n >= hi:
                break


_review_socket = None


@contextmanager
def review_connection():
    """Share one authenticated connection for this trial, including clip reads."""
    global _review_socket
    if _review_socket is not None:
        raise RuntimeError("Review connection already active")
    with tempfile.TemporaryDirectory(prefix="dof-", dir="/tmp") as directory:
        socket = str(Path(directory) / "review")
        host = os.environ["PI"]
        try:
            _review_socket = socket
            remote("true")
            yield
        finally:
            _review_socket = None
            if Path(socket).exists():
                try:
                    sp.run(["ssh", "-S", socket, "-O", "exit", "--", host],
                           capture_output=True, timeout=2)
                except (OSError, sp.TimeoutExpired):
                    pass  # ControlPersist also expires idle connections.


def remote(cmd, data=None, timeout=12):
    reuse = (["-oControlMaster=auto", "-oControlPersist=15", "-S", _review_socket]
             if _review_socket else [])
    return sp.check_output(["ssh",*reuse,"-oBatchMode=yes","-oStrictHostKeyChecking=yes",
                            "-oConnectTimeout=5","-oHostKeyAlias="+os.environ["KEY_ALIAS"],
                            "--",os.environ["PI"],cmd], input=data,timeout=timeout)


def download(path, folder, name):
    if not re.fullmatch(r"(?:wrist/)?[a-zA-Z0-9_]+\.jpg",name):
        raise ValueError("Unexpected photo")
    data = remote(f"cd {path} && cat {name}")
    jpeg(data)
    (folder/name).write_bytes(data)


# Import torch once on the Mac, before motion. The worker has no Pi interface.
WORKER = """
import sys, json, torch
from pathlib import Path
from fusion49 import evaluate
torch.set_num_threads(4)
model = Path("models/fusion49.pt")
payload = torch.load(model, map_location="cpu", weights_only=True)
if Path("models/evaluation.json").exists():
    from fusion49 import encoder
    kwargs = dict(cached=(payload, encoder(payload["encoder"])))
else:
    kwargs = {}
print("ready", flush=True)
for line in sys.stdin:
    folder, attempt = json.loads(line)
    prediction=evaluate(model,Path(folder),attempt,**kwargs)
    prediction["sort3_model"]=Path.cwd().name
    print(json.dumps(prediction), flush=True)
"""


def download_pair(path, folder, name):
    """Read the two immutable frames in one SSH round trip."""
    if not re.fullmatch(r"[a-zA-Z0-9_]+\.jpg",name):
        raise ValueError("Unexpected photo")
    data = remote(f"cd {path} && stat -c %s -- ./{name} ./wrist/{name} && cat -- ./{name} ./wrist/{name}")
    top, hand, payload = data.split(b"\n",2)
    a,b = int(top),int(hand)
    if min(a,b) <= 0 or max(a,b)>2_000_000 or a+b != len(payload):
        raise ValueError("Invalid paired frame lengths")
    jpeg(payload[:a])
    jpeg(payload[a:])
    (folder/name).write_bytes(payload[:a])
    (folder/'wrist'/name).write_bytes(payload[a:])


def worker(bundle):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return sp.Popen([bundle/".venv/bin/python", "-u", "-c", WORKER], cwd=bundle,
                    env=env, stdin=sp.PIPE, stdout=sp.PIPE, text=True)


def response(process):
    if not select.select([process.stdout], [], [], 15)[0]:
        process.kill()
        raise TimeoutError("Model did not respond")
    return process.stdout.readline().strip()


def score_lift(process, folder, events):
    if os.environ.get("SORT3_MODEL")=="18" and events[-1]["material"] in ("paper","vinyl"):
        from field_model import infer
        with np.load(Path(os.environ["DATA"])/"models/sorter-v2.npz",allow_pickle=False) as model:
            result=infer(model,folder)
        result.update(sort3_model="sorter-v2",wrist_used=True,material_check=result["score"])
        return result
    attempt = sum(i["event"]=="grip" for i in events)
    print(json.dumps([str(folder.resolve()), attempt]), file=process.stdin, flush=True)
    result = json.loads(response(process))
    if result["material"] != events[-1]["material"]:
        raise ValueError("Unexpected model material")
    if not result["wrist_used"]:
        raise ValueError("Missing wrist data")
    return result


def refreshed_lift(process, folder, events):
    # Fusion49 selects the first lift after grip. Give it a private view of
    # the latest pair and the original measured motion, keeping raw logs intact.
    start=max(i for i,row in enumerate(events) if row["event"]=="grip")
    rows=events[start:-1]
    rows=[r for r in rows if not (r["event"]=="visual_review" and r.get("phase")=="lift")]
    rows.append(events[-1])
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        view=Path(tmp)
        (view/"wrist").mkdir()
        for row in (rows[0],rows[-1]):
            name=row["frame"]
            if not re.fullmatch(r"[a-zA-Z0-9_]+\.jpg",name):
                raise ValueError("Unexpected lift frame")
            for rel in (Path(name),Path("wrist")/name):
                (view/rel).hardlink_to(folder/rel)
        (view/"log.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        return score_lift(process,view,rows)


def display_lift(folder, result, event, flow):
    if flow is not None:
        value, tracks = flow
        name = result["material"]
        image = result["score"] if name == "paper" or result.get("sort3_model")=="DOFBOT-57" else result["material_check"]
        hint = combine(name, image, value, tracks)
        result.update(advisory=hint, flow_score=value, flow_tracks=tracks)
        if result.get("sort3_model")=="sorter-v2" and result["verdict"]=="uncertain":
            hint=result["advisory"]="review"
        message = f"{result.get('sort3_model','73')} {hint} | image {image:+.2f} flow {value:+.2f}"
    else:
        aux = f" | check {result['material_check']:+.2f}" if 'material_check' in result else ""
        message = f"Model {result['score']:+.2f}{aux} | {result['verdict']}"
    with (folder/"predictions.jsonl").open("a") as out:
        print(json.dumps(dict(result,frame=event["frame"])),file=out)
    return message


def fetch_lift_view(path, dest, prefix, lo, hi):
    if not (type(lo) is int and type(hi) is int and 0 < lo < hi <= lo+300):
        raise ValueError("Invalid lift clip bounds")
    if prefix not in ("","wrist/"):
        raise ValueError("Invalid camera")
    source = f"cd {path}/{prefix} && "
    raw = remote(source+f"sed -n '{lo},{hi}p;{hi}q' frames.jsonl")
    rows = list(map(json.loads,raw.splitlines()))
    if [row["frame"] for row in rows] != list(range(lo,hi+1)):
        raise ValueError("Incomplete lift index")
    start = rows[0]["offset"]
    size = 0
    for row in rows:
        if (type(row["offset"]) is not int or row["offset"]<0 or row["offset"]!=start+size or
                type(row["bytes"]) is not int or not 0 < row["bytes"] <= 1024*1024):
            raise ValueError("Invalid lift clip extent")
        row["offset"] = size
        size += row["bytes"]
    if size>16000000:
        raise ValueError("Lift clip exceeds limit")
    data = remote(source+f"tail -c +{start+1} frames.mjpeg | head -c {size}")
    if len(data)!=size:
        raise ValueError("Truncated lift clip")
    root = dest/prefix
    root.mkdir(parents=True,exist_ok=True)
    (root/"frames.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    (root/"frames.mjpeg").write_bytes(data)


def motion_score(path, folder, events, weights):
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    import lift_motion
    lift = events[-1]
    start = max(i for i,e in enumerate(events) if e["event"]=="acquire")
    ac = events[start]
    grip = next(e for e in reversed(events[start:]) if e["event"]=="grip")
    # Use the same interval as training even after a refreshed still-image review.
    lift = next(e for e in events[start:] if e["event"]=="visual_review"
                and e.get("phase")=="lift" and e["camera_frame"]>grip["camera_frame"])
    if not (lift["material"]==grip["material"]==ac["material"]):
        raise ValueError("Lift material changed")
    with TemporaryDirectory() as tmp:
        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(fetch_lift_view,path,Path(tmp),prefix,grip[k],lift[k])
                     for prefix,k in (("","camera_frame"),("wrist/","wrist_frame"))]
            for task in tasks:
                task.result()
        data = lift_motion.measure(tmp,ac["pixel"],grip,lift)
    value = lift_motion.score(weights[lift["material"]]["weights"],data)
    with (folder/"motion.jsonl").open("a") as log:
        print(json.dumps(dict(data,frame=lift["frame"],score=value)),file=log)
    return value, data["tracks"]


def supervise(stream, stage, process):
    with review_connection():
        return _supervise(stream, stage, process)


def _supervise(stream, stage, process):
    plan = json.loads((stage/"plan.json").read_text())
    folder = stage/"results"
    (folder/"wrist").mkdir(parents=True)
    weights_path = Path(os.environ.get("BUNDLE","."))/"models/motion.json"
    weights = json.loads(weights_path.read_text()) if weights_path.is_file() else None
    bias_file = weights_path.with_name("bias.json")
    bias = json.loads(bias_file.read_text()) if bias_file.is_file() else None
    events, path, release, success = [], None, None, False
    prediction = None
    lift_score = None
    for line in stream:
        if line.startswith("Pi trial: "):
            trial = line.strip().split()[-1]
            if path or not re.fullmatch(r"/home/pi/test1-work-runtime/rule-sort\.[a-zA-Z0-9]+",trial):
                raise ValueError("Unexpected Pi trial")
            path = trial+"/results"
            (stage/"trial.txt").write_text(trial)
            if os.environ.get("FIELD"):
                (Path(os.environ["FIELD"])/".sort3.trial").write_text(trial)
            continue
        if not line.startswith("{"):
            print(line.strip())
            continue
        e = json.loads(line)
        events.append(e)
        with (folder/"log.jsonl").open("a") as out:
            print(line.strip(),file=out)
        kind = e["event"]
        if kind in ("demo_start","demo_complete"):
            label={"paper":"종이 → 파랑","vinyl":"비닐 → 빨강","plastic":"페트병 → 초록"}[e["material"]]
            print("단계 · 빈 집게 동작 시연",label,"진행" if kind=="demo_start" else "완료",flush=True)
        if kind=="result" and e.get("demonstrated"):
            print("단계 · 실제 이송",e["count"],"건 · 빈 집게 시연",len(e["demonstrated"]),"건",flush=True)
        if kind=="stopped":
            print("동작 중단 · "+str(e.get("reason",""))[:150],flush=True)
        if kind in ("stopped","result","transfer_complete","acquire","release_start"):
            print(line.strip(),flush=True)
        if kind == "result":
            order = plan["routes"][0]["order"]
            if order == ["home"]:
                success = e.get("home_verified") is True
            elif plan.get("wrist_only"):
                success = e.get("wrist_only") is True
            else:
                success = e.get("count")==len(order) and e.get("placed")==order
        if kind in ("acquire", "grip") and os.environ.get("FIELD"):
            import approach_view
            field = Path(os.environ["FIELD"])
            (field/".sort3.track").unlink(missing_ok=True)
            if kind == "acquire" and path:
                try:
                    download(path, folder, e["frame"])
                    approach_view.seed(field,trial,dict(e,profile=plan.get("sort3_model")),(folder/e["frame"]).read_bytes(),plan.get("camera_override"))
                except (OSError, ValueError, sp.SubprocessError, cv2.error) as exc:
                    print("Pickup overlay unavailable:",type(exc).__name__,flush=True)
        if kind == "acquire":
            prediction = None
            lift_score = None
            release = None
        if kind == "fingers" and path and e.get("measured") and len(e.get("frames",[]))==2:
            for photo in e["frames"]:
                download(path,folder,photo)
        if kind == "release_start":
            release = e["camera_frame"]
        if kind not in ("visual_review","grip"):
            continue
        if not path:
            raise ValueError("Missing Pi trial")
        name = e["frame"]
        download_pair(path,folder,name)
        if kind == "grip":
            lift_score = None
            continue
        score = ""
        info = {}
        if e["phase"] in ("descent","preclose"):
            import approach_view
            ac = next((r for r in reversed(events) if r["event"]=="acquire"), None)
            if ac and ac["material"] == e["material"] and (folder/ac["frame"]).is_file():
                score = approach_view.describe(cv2.imread(str(folder/ac["frame"]),0),
                                               cv2.imread(str(folder/name),0),ac["pixel"],ac["material"])
                if plan.get("camera_override") and "measured" in e:
                    from approach_geometry import checkpoint
                    info=checkpoint(folder,plan,ac,e)
                    score += " · "+info["message"]
                if e["phase"]=="preclose":
                    from close_model import advise
                    hint = advise(weights_path.with_name("close.json"),cv2.imread(str(folder/name),0),
                                  ac["material"],ac["pixel"],e["measured"])
                    if hint:
                        score += " · "+hint
                        with (folder/"close.jsonl").open("a") as out:
                            print(json.dumps(dict(frame=name,hint=hint),ensure_ascii=False),file=out)
        if (bias and e["phase"] == "descent" and e.get("material") == "plastic"
                and "proposed" in e):
            score = " · ".join(filter(None, (score, approach_hint(bias,e["proposed"]))))
        if e["phase"] == "wrist_center":
            first, second = e["wrist_pair"]
            if first == second or second != name:
                raise ValueError("Bad wrist pair")
            download(path,folder,"wrist/"+first)
            if "wrist_middle" in e:
                download(path,folder,"wrist/"+e["wrist_middle"])
        if e["phase"] == "lift":
            # Optical flow covers the actual lifting motion only.
            if lift_score is None:
                if weights:
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(1) as pool:
                        motion = pool.submit(motion_score,path,folder,events,weights)
                        result = score_lift(process,folder,events)
                        flow = motion.result()
                        lift_score = display_lift(folder,result,e,flow if bias else None)
                        prediction = dict(result,frame=name)
                        if not bias:
                            lift_score += (" | flow uncertain" if flow[1] < 8 or abs(flow[0]) < .15
                                           else f" | flow {flow[0]:+.2f}")
                else:
                    result = score_lift(process,folder,events)
                    lift_score = display_lift(folder,result,e,None)
            elif prediction and bias and prediction["frame"] != name:
                result = refreshed_lift(process,folder,events)
                flow = prediction["flow_score"], prediction["flow_tracks"]
                lift_score = display_lift(folder,result,e,flow)
                prediction = dict(result,frame=name)
            score = lift_score
        if e["phase"] == "placement":
            # Copy only the indexed contact window over the LAN.
            lo,hi = e["contact_window"]
            if not 0 < lo <= hi or hi-lo>1500 or not lo<=release<=hi:
                raise ValueError("Invalid release range")
            rows = [json.loads(s) for s in remote(f"cd {path} && head -n {hi} frames.jsonl").splitlines()]
            rows = [r for r in rows if lo<=r["frame"]<=hi]
            start = rows[0]["offset"]
            size = rows[-1]["offset"]+rows[-1]["bytes"]-start
            if not 0 < size < 64000000:
                raise ValueError("Invalid video length")
            clip = remote(f"cd {path} && tail -c +{int(start)+1} frames.mjpeg | head -c {int(size)}")
            if len(clip)!=size:
                raise ValueError("Truncated clip")
            (folder/"frames.mjpeg").write_bytes(clip)
            (folder/"frames.jsonl").write_text("".join(json.dumps(dict(r,offset=r["offset"]-start))+"\n" for r in rows))
        if (e["phase"]=="preclose" or e.get("midway")) and e.get("material") in ("paper","vinyl"):
            from local_jaws import descent_interval
            start=max((i for i,r in enumerate(events) if r["event"]=="acquire"),default=len(events))
            bounds=descent_interval(events[start:])
            if bounds:
                fetch_lift_view(path,folder/"descent"/name,"",*bounds)
        from run_policy import evaluate
        from web_review import cycle_active
        answer = evaluate(events,folder,plan,prediction)
        if not cycle_active():
            raise RuntimeError("웹 실행이 취소되었거나 실시간 화면 연결이 끊겼습니다.")
        phase = e["phase"]
        label = {"demo":"빈 집게 시연 준비","home":"기본 자세 복귀","prestart":"작업 시작","descent":"하강",
                 "wrist_center":"병목 정렬","preclose":"집기","wide_close":"병목 닫기",
                 "lift":"들림","carry":"이송","before_release":"놓기","placement":"도착"}.get(phase,phase)
        material = {"paper":"종이","vinyl":"비닐","plastic":"페트병"}.get(e.get("material"),"")
        if answer is None:
            margin = info.get("calibration_margin_mm")
            outside = margin is not None and margin < 0
            reason = f"{material} {label} 자동 판정 불충분".strip()
            if outside:
                reason = f"{material} · 보정 범위 밖 {abs(margin):.1f} mm · 두 손끝 위치를 독립적으로 확인할 수 없음"
            attempt = e.get("capture_attempt",3)
            local = False
            if phase in ("descent","preclose") and e.get("material") in ("paper","vinyl"):
                from local_jaws import pulse_bias
                start = max((i for i,r in enumerate(events) if r["event"]=="acquire"),default=len(events))
                local = pulse_bias(events[start:]) is not None
            if (phase in ("descent","preclose") and material and info and (not outside or local)
                    and attempt in (1,2)
                    and not e.get("return_only") and not e.get("retreat_requested")
                    and 27<=e["measured"][5]<=42):
                answer = dict(action="recapture",reason=reason)
                print(f"단계 · {material} {label} · 두 카메라 재촬영 {attempt+1}/3",flush=True)
            else:
                answer = dict(action="stop",reason=reason)
                if (plan.get("sort3_model")=="57" and phase in ("descent","preclose")
                        and 27<=e["measured"][5]<=42):
                    print("단계 · 집기 보류 · 빈 집게 시연 경로 확인",flush=True)
                else:
                    print("단계 · 자동 정지 ·",reason,info.get("message",score)[:130],flush=True)
        else:
            detail="자동 판정"
            if "center_error_mm" in answer:
                detail=f"중심 오차 {answer['center_error_mm']:.1f} mm · "+("위치 재보정" if answer["action"]=="adjust" else "닫기")
            print("단계 ·",material,label,"·",detail,flush=True)
        response = "review-"+name+".json"
        if e["response"] != response:
            raise ValueError("Unexpected review file")
        remote(f"cd {path} && cat > {response}.part && ln {response}.part {response}",
               json.dumps(answer).encode())
    return success


def stop():
    remote("touch /tmp/test1_paper_live.stop && test -f /tmp/test1_paper_live.stop")
    print("Pi 정지 표시 확인. 실제 팔 상태도 현장에서 확인하세요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","run","home","pair","plastic","stop","wrist","alignment","replay","preview"),nargs="?",default="check")
    mode = parser.parse_args().mode
    config = Path(os.environ["FIELD"])/"sort3-local.json"
    settings = json.loads(config.read_text())
    for key in ("PI","KEY_ALIAS","RELEASE"):
        os.environ[key] = settings[key]
    if mode=="stop":
        stop()
        return
    field=Path(os.environ["FIELD"])
    with (field/".sort3.request").open("a") as priority:
        try:
            fcntl.flock(priority,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("이미 실행 중입니다.")
        pointer=field/".sort3.trial"
        pointer.unlink(missing_ok=True)
        try:
            with (field/".sort3.lock").open("a") as lock:
                run_locked(mode,settings,lock)
        finally:
            pointer.unlink(missing_ok=True)
            (field/".sort3.track").unlink(missing_ok=True)


def startup_issues(camera, wrist_count, joint_read, stopped):
    issues = []
    if not camera:
        issues.append("상부 카메라 미인식 (rpicam)")
    if wrist_count != 1:
        issues.append(f"손목 카메라 {wrist_count}대 감지 (Sonix 1대 필요)")
    try:
        q = json.loads(joint_read)
    except (ValueError, TypeError):
        q = None
    if not isinstance(q,list) or len(q)!=6 or any(type(a) is not int for a in q):
        m = re.search(r"Servo (\d+) angle unavailable", str(joint_read))
        issues.append((m[1]+"번 관절부터 " if m else "관절 ")+"각도 조회 실패")
    if not stopped:
        issues.append("정지 표시 없음. 실행 중인 작업이 없는지 확인 후 ./Sort3.command stop")
    return issues


def run_locked(mode,settings,lock):
    field = Path(os.environ["FIELD"])
    deadline=time.monotonic()+6
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic()>deadline:
                sys.exit("카메라 사용 중입니다.")
            time.sleep(.12)
    data = Path(os.environ["DATA"])
    bundle = Path(os.environ["BUNDLE"])
    profile=os.environ.get("SORT3_MODEL","73")
    if profile not in ("57","73","18"):
        sys.exit("모델 번호를 확인하세요.")
    lift_bundle=bundle.parent/"DOFBOT-57" if profile=="57" else bundle
    if mode in ("check","run","home") and not all((lift_bundle/file).is_file() for file in
            (".venv/bin/python","models/fusion49.pt","fusion49.py")):
        sys.exit(f"DOFBOT-{profile} 설치 파일이 없습니다.")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(data/settings["RELEASE"]),str(data/settings["RELEASE"]/"school_pdf")])
    sys.path.insert(0,str(field))
    if mode == "replay":
        from replay73 import replay
        replay(data, bundle, worker, response)
        return
    import test1 as t
    cfg = {**t.DEFAULTS,**(json.loads(t.CONFIG.read_text()) if t.CONFIG.exists() else {})}
    if cfg["pi_host"]!=os.environ["PI"] or cfg["pi_runtime_root"]!="/home/pi/test1-work-runtime":
        raise ValueError("Check Test1 Pi configuration")
    release = os.environ["RELEASE"]
    if not re.fullmatch("[a-f0-9]{16}",release):
        raise ValueError("Invalid release")
    rel = cfg["pi_runtime_root"]+"/"+release
    t.SSH_OPTS += ["-oStrictHostKeyChecking=yes","-oHostKeyAlias="+os.environ["KEY_ALIAS"]]
    t.load = lambda:cfg
    t.latest_release = lambda cfg:rel
    try:
        remote("cd "+rel+" && sha256sum -c --quiet MANIFEST.sha256")
    except (sp.CalledProcessError, sp.TimeoutExpired) as exc:
        raise SystemExit("Pi 연결 또는 배포본 검증 실패. 모터 명령 없음. 오프라인 확인은 ./Sort3.command replay") from exc
    if t.runner_pid(cfg):
        sys.exit("Pi에서 이미 작업 중입니다. 중복 실행을 중단합니다.")
    stopped = t.ssh(cfg, "test -f /tmp/test1_paper_live.stop && echo yes || echo no") == "yes"
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        cam=pool.submit(remote,"rpicam-hello --list-cameras 2>&1 | grep -m1 -E '^[0-9]+ *:' || true")
        devices=pool.submit(remote,"find /dev/v4l/by-id -name '*Sonix*video-index0' 2>/dev/null | wc -l")
        reading=remote(t.pi_py(cfg,rel,"pi_tools.py read")+" 2>&1 || true").decode().strip()
        camera=cam.result().decode().strip()
        count=int(devices.result())
    issues = startup_issues(camera, count, reading, stopped)
    print("상부",camera or "미인식","손목",count,"대","관절",reading if len(reading)<80 else "조회 실패")
    from live_registration import session_shift, registered_image
    os.environ["SORT3_REFERENCE_X"]=str(settings.get("reference_x",0))
    shift=session_shift()
    print("상부 카메라 기준점 보정(px)",shift)
    pickup_name=settings.get("pickup_bank","sorter49.npz")
    if pickup_name not in ("sorter49.npz","pickups74.npz","pickups76.npz","pickups77.npz","pickups78.npz","pickups79.npz","pickups80.npz","pickups81.npz","pickups82.npz","pickups83.npz","pickups84.npz","pickups85.npz","pickups86.npz","pickups87.npz"):
        sys.exit("알 수 없는 집기 모델입니다.")
    if mode=="preview" or (issues and camera and stopped and mode in ("check","run")):
        from preview73 import capture
        if not stopped or not camera:
            sys.exit("관찰하려면 Pi 정지 표시와 상부 카메라가 필요합니다.")
        try:
            capture(data,bundle,remote,jpeg,count,pickup_name,shift)
        except (OSError, sp.SubprocessError, ValueError, cv2.error) as exc:
            sys.exit("관찰 실패. 모터 명령 없음. "+str(exc)+"\n"+"\n".join(issues))
        if mode=="preview":
            return
    if issues:
        sys.exit("사전 검사 중단. 모터 명령 없음.\n" + "\n".join(issues))
    if mode=="home":
        import shutil
        sys.path.extend(os.environ["PYTHONPATH"].split(os.pathsep))
        from rule_sort import HOME
        q = json.loads(reading)
        if not ((14<=q[5]<27 and q[1]>=150) or 27<=q[5]<=42 or 173<=q[5]<=177):
            sys.exit("집게에 물체가 남아 있는지 확인할 수 없습니다.")
        if max(abs(a-b) for a,b in zip(q,HOME))<=3 and q[5]<=32:
            print("기본 자세 확인")
            return
        if "SORT3_REVIEW_FD" not in os.environ:
            sys.exit("웹 화면에서 실행하세요.")
        stage = Path(tempfile.mkdtemp(prefix="home-",dir=field/"trials"))
        reference = registered_image(cv2.imread(str(bundle/"models/registered_board.jpg")),shift)
        # The launcher fixes the transport filename. Preserve registered pixels losslessly.
        ok, encoded = cv2.imencode(".png", reference)
        if not ok:
            raise ValueError("Missing board reference")
        (stage/"before.jpg").write_bytes(encoded.tobytes())
        plan = stage/"plan.json"
        plan.write_text(json.dumps(dict(routes=[dict(order=["home"])],start_joints=q)))
        shutil.copyfile(ROOT/"rule_sort.py",stage/"rule_sort.py")
        launch([sys.executable,field/"test1.py","run","--rule-plan",plan,"--rule-release",release,
                "--rule-limit","1","--pi-host-key-alias",os.environ["KEY_ALIAS"]],plan,None)
        return
    if mode=="alignment":
        sys.path.extend(os.environ["PYTHONPATH"].split(os.pathsep))
        from board_alignment import inspect
        joints=json.loads(reading)
        output=data/"alignment-check"
        result=inspect(settings,bundle,output,joints)
        print("정지 상태에서 촬영한 두 장의 기준점 변위(px)",result["offsets_px"])
        print(output/"comparison.jpg")
        if not result["board_matches"] or not result["home"]:
            sys.exit("모터 동작 없음. 본체 고정, 관찰 자세와 기준점 정렬을 확인하세요.")
        print("기준점과 관찰 자세 일치. 모터 동작 없음.")
        return
    if not all(p.is_file() for p in [bundle/".venv/bin/python",bundle/"models/fusion49.pt",
                                     bundle/"models/sorter49.npz",bundle/"fusion49.py"]):
        raise ValueError("Model installation incomplete")
    env = dict(os.environ,MODEL=settings.get("MODEL",str(bundle/"models/sorter49.npz")))
    if (bundle/"models/checks.json").is_file():
        env["MODEL"] = str(bundle/"models/sorter49.npz")
    if (bundle/"models/evaluation.json").exists() or bundle.name == "DOFBOT-73":
        for filename in ("motion.json", "bias.json", "evaluation.json", "checks.json"):
            json.loads((bundle/"models"/filename).read_text())
        env["MODEL"] = str(bundle/"models/sorter49.npz")
        env["PAD_REFERENCE"] = str(bundle/"models/registered_board.jpg")
        print(f"DOFBOT-{profile} | 종이 → 비닐 → 페트병 | 영상 확인 후 이송")
    if pickup_name!="sorter49.npz":
        env["MODEL"]=str(bundle/"models"/pickup_name)
        if not Path(env["MODEL"]).is_file():
            sys.exit("추가 집기 예시 파일이 없습니다.")
    if profile=="18":
        import hashlib
        archive=data/"models/sorter-v2.npz"
        if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest()!="c03bd69b6aaeddd9645f135ed17c4a997b5e3b46406386dd811c1c3955c434ec":
            sys.exit("12월 13일 18시 sorter-v2 원본 파일을 확인하세요.")
        env["MODEL"]=str(archive)
        print("단계 · 18시 sorter-v2 원본 검증 완료",flush=True)
    print("두 카메라에서 세 물체와 색종이를 찾고 있습니다.", flush=True)
    if mode in ("check","run"):
        env["ALLOW_PARTIAL"]="1"
    observed_after=time.time()
    cycle=["bash","host_cycle.sh",mode if mode in ("wrist","pair","plastic") else "batch"]
    for attempt in range(2):
        proc = sp.run(cycle,env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
        if not proc.returncode or attempt==1 or not any(reason in proc.stdout for reason in
                ("Incomplete batch.", "Paper and vinyl both required", "Requested material unavailable")):
            break
        print("단계 · 검출점 재촬영",attempt+2,"/ 2",flush=True)
    latest_obs=data/"live-host/latest.json"
    captured=latest_obs.is_file() and latest_obs.stat().st_mtime>=observed_after
    if proc.returncode and not captured and mode in ("check","run"):
        from preview73 import capture
        if not t.runner_pid(cfg) and t.ssh(cfg, "test -f /tmp/test1_paper_live.stop && echo yes || echo no")=="yes":
            capture(data,bundle,remote,jpeg,count,pickup_name,shift)
    if proc.returncode and "Arm not stopped in observation pose" in proc.stdout:
        sys.exit("시작 보류. 팔이 관찰 자세와 다릅니다. 집게와 본체 고정 상태, 작업판 정렬을 현장에서 확인하세요. 자동 복귀하지 않습니다.")
    print(proc.stdout,flush=True)
    if proc.returncode:
        latest=data/"live-host/latest.json"
        if latest.is_file() and latest.stat().st_mtime>=observed_after:
            obs=json.loads(latest.read_text())
            if obs.get("status")=="observation_only" and "visible_pads" in obs:
                missing=[]
                for key,label in (("red","빨강"),("green","초록"),("blue","파랑")):
                    if key not in obs["visible_pads"]:
                        issue=obs.get("pad_issues",{}).get(key,"")
                        missing.append(label+" "+(issue if not issue.isascii() else "위치 미확인"))
                sys.exit("상부 카메라 정렬 필요 · 색종이 기준점 부족 · "+" / ".join(missing))
            tracks=obs.get("tracks",{})
            reasons=[]
            proposal=obs.get("proposal",{})
            skipped=proposal.get("skipped",{})
            destinations={"paper":("blue","파랑"),"vinyl":("red","빨강"),"plastic":("green","초록")}
            status_text={"unconfirmed":"두 영상에서 위치 불일치 또는 후보 중복",
                         "edge_or_pad":"화면 가장자리 또는 색종이와 겹침",
                         "needs_rim_review":"입구 윤곽 불일치"}
            for key,label in (("paper","종이"),("vinyl","비닐"),("plastic","병")):
                status=tracks.get(key,{}).get("status")
                if status!="candidate":
                    reasons.append(label+" "+status_text.get(status,"미확정"))
                elif "known_pad_pixels" in proposal and destinations[key][0] not in proposal["known_pad_pixels"]:
                    color,title=destinations[key]
                    detail=obs.get("pad_issues",{}).get(color,"기준 위치 미확인")
                    if detail.isascii():
                        detail="윤곽 미확인"
                    reasons.append(f"{label} 검출 · {title} 색종이 {detail} · 카메라 정렬 확인")
                elif key in skipped:
                    reasons.append(label+" "+str(skipped[key])[:70])
            preview=data/"preview73/observation.json"
            if preview.is_file() and preview.stat().st_mtime>=observed_after:
                colors={"green":"초록","red":"빨강","blue":"파랑"}
                hidden=json.loads(preview.read_text()).get("missing_pads",[])
                if hidden:
                    reasons.insert(0,"·".join(colors.get(k,k) for k in hidden)+" 색종이 가림")
            if reasons:
                sys.exit("시작 보류 · "+" / ".join(reasons))
        sys.exit("경로 생성 실패 · "+next((l for l in reversed(proc.stdout.splitlines())
                 if l.strip()),"카메라 또는 기준점 미확인")[:140])
    plan = Path(next(l[5:] for l in proc.stdout.splitlines() if l.startswith("PLAN=")))
    if (bundle/"models/checks.json").is_file():
        sys.path.extend(os.environ["PYTHONPATH"].split(os.pathsep))
        from rule_sort import Stop, board_offsets, check_board_offsets
        reference = cv2.imread(str(bundle/"models/registered_board.jpg"))
        reference = registered_image(reference,shift)
        current = cv2.imread(str(plan.parent/"before.jpg"))
        if reference is None or current is None or reference.shape != current.shape:
            sys.exit("작업판 기준 영상을 확인할 수 없습니다.")
        offsets = board_offsets(reference, current)
        print("색종이 기준점 이동량 (px)", offsets)
        try:
            check_board_offsets(offsets)
        except Stop:
            sys.exit("기준점이 이동했거나 가려졌습니다. 본체, 카메라와 색종이 위치를 확인하세요. 모터를 시작하지 않습니다.")
    if mode != "wrist":
        sys.path.extend(os.environ["PYTHONPATH"].split(os.pathsep))
        from sim.blue_clearance import choose_blue
        from rule_sort import SORT_ORDER
        spec = json.loads(plan.read_text())
        if mode in ("check","run") and spec.get("sort3_model")!=profile:
            sys.exit("선택한 모델과 경로의 모델 번호가 다릅니다.")
        order = spec["routes"][0]["order"]
        expected = {"pair":["paper","vinyl"],"plastic":["plastic"]}.get(mode,list(SORT_ORDER))
        if mode in ("check","run") and order and order==[m for m in expected if m in order]:
            expected=order
        if order != expected:
            sys.exit("종이 → 비닐 → 플라스틱 전체 순서를 확인할 수 없어 시작을 보류합니다.")
        print("실행 순서",order)
        selected, blocked = choose_blue(spec)
        if selected is None:
            sys.exit(f"파란색 하강 경로와 병의 간섭 예상 {blocked}. 모터 명령 없음.")
        if selected != spec:
            print("기본 86° 경로에 병이 있어 파란색 우측 83° 경로로 다시 검사합니다.")
            plan.write_text(json.dumps(selected,indent=2))
            sp.run([sys.executable,"host_preflight.py",settings["PI"],release,
                    str(plan.parent),str(data/"night-scene.reviewed"),
                    "--host-key-alias",settings["KEY_ALIAS"]],env=env,check=True)
    if mode=="check":
        print(f"{len(order)}종 사전 검사 통과. 모터 동작 없음.")
        return
    if "SORT3_REVIEW_FD" not in os.environ:
        sys.exit("실행 화면이 연결되지 않았습니다. ./Sort3.command live 로 실행하세요.")
    cmd = [sys.executable,field/"test1.py","run","--rule-plan",plan,
           "--rule-release",release,"--rule-limit",str(len(order)) if mode!="wrist" else "1","--pi-host-key-alias",os.environ["KEY_ALIAS"]]
    if mode == "wrist":
        if json.loads(plan.read_text()).get("wrist_only") is not True:
            raise ValueError("Expected wrist-only observation plan")
        launch(cmd, plan, None)
        return
    with worker(lift_bundle) as process:
        if response(process) != "ready":
            raise RuntimeError("Model failed to initialize")
        launch(cmd, plan, process)
        if mode=="run" and len(order)<3:
            labels={"paper":"종이","vinyl":"비닐","plastic":"페트병"}
            sys.exit("부분 이송 완료 · "+" → ".join(labels[m] for m in order)+" · 미처리 "+", ".join(labels[m] for m in SORT_ORDER if m not in order))


def launch(cmd, plan, process):
    from web_review import cycle_active
    if not cycle_active():
        sys.exit("자동 실행이 취소되었습니다.")
    child = sp.Popen(cmd, stdout=sp.PIPE, text=True, bufsize=1)
    try:
        success = supervise(child.stdout,plan.parent,process)
        if child.wait() or not success:
            sys.exit(1)
    except TimeoutError as exc:
        stop()
        try:
            child.wait(timeout=8)
        except sp.TimeoutExpired:
            sys.exit(f"{exc} 정지 요청 후 Pi 작업 종료를 확인하지 못했습니다.")
        sys.exit(f"{exc} 시험을 중단했습니다. 팔 자세를 확인한 다음 ./Sort3.command check 로 다시 검사하세요.")
    except BaseException:
        stop()
        raise


if __name__=="__main__":
    os.chdir(ROOT)
    main()
