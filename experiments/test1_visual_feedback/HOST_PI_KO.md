# Mac과 Pi로 DOFBOT 분리수거 실행하기

`host_cycle.sh`는 모터를 움직이지 않는다. 먼저 카메라 두 대와 실제 배치로 계획을 검사하고, 현장에서 작업 공간과 경로를 검토한 뒤 별도 명령으로 실행한다.

| 장치 | 맡는 일 |
|---|---|
| Mac 또는 Linux PC | 두 장면의 일치 여부 검사, 재질별 템플릿 검색, 병 입구 보정, 픽셀을 작업판 좌표로 변환, 고정 순서 거리 계산, 집기 기록 검색, 영상 보관과 모델 학습 |
| Raspberry Pi | CSI 상부 카메라와 USB 손목 카메라 동시 촬영, 관절 읽기, 정지 신호와 영상 지연 확인, 실물 시험 중 궤적 계산과 서보 제어, 영상과 피드백 기록 |
| 현장 검토자 | 시작 전 작업 영역 확인, 두 시점에서 집게 정렬·들림·이송 중 유지·첫 접촉 판정 |

관찰할 때 Pi가 메모리에서 두 쌍을 전송한다. Mac은 상부 영상으로 물체를 찾고 손목 영상의 누락, 흔들림, 반복을 검사한다. 두 카메라의 프레임 수신 시각 차이가 120ms를 넘으면 거부한다. 하드웨어 동기화나 스테레오 깊이 측정은 지원하지 않는다. 기본 자세에서 손목 카메라에 병이 안 보일 수 있다. 접근 후 양쪽 손가락이 병목 바깥에 있는지 두 화면으로 확인해야 한다.

## 1. 준비

기존 Test1 현장 패키지(`test1.py` 포함), 검증된 Pi 릴리스, 이 작업판의 보정 파일과 검수된 학습 자료가 필요하다. 이 저장소에는 현장 사진, 모델 파일, 접속 정보가 없다. Pi에는 기존 서보 환경, `rpicam-vid`, FFmpeg, Sonix USB 카메라, rsync가 필요하다. 먼저 기존 Test1 패키지의 setup과 check로 접속 대상, 카메라와 정지 상태를 확인한다. 다른 카메라 프로세스와 동시에 실행하지 않는다.

저장소 루트에서 아래 명령을 실행한다. 예시의 경로와 SSH 별칭은 본인 장비에 맞춘다. Python 3.11 이상을 사용한다.

```bash
cd experiments/test1_visual_feedback
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy scipy opencv-python-headless
export PI=pi@dof-bot
export FIELD="$HOME/Downloads/dofbot_test1_codex"
export DATA="$FIELD/pi-archive-20261213"
export RELEASE=e66aa5df0174c7f4
export DATASET=night-learn.lwJLeR
export RIM_MM=80
mkdir -p "$DATA"
python3 -m unittest -v test_host
```

LAN으로 접속할 때 등록된 키의 이름이 다르면 `KEY_ALIAS`에 이미 검증한 호스트 키 별칭을 지정한다. 아래 복사 명령에서도 같은 SSH 설정을 쓴다. 릴리스와 학습 폴더 이름은 해당 현장에 존재하는 값으로 바꾼다. 같은 이름의 기존 자료는 별도 폴더에 보존한다.

```bash
set -o pipefail
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o "HostKeyAlias=${KEY_ALIAS:-${PI#*@}}" "$PI" \
  "cd ~/test1-work-runtime && (cd $RELEASE && sha256sum -c --quiet MANIFEST.sha256) && \
   tar cf - $RELEASE plastic-resumed/bank.npz night-scene.reviewed/camera_fit.json \
   night-scene.reviewed/canvas_map_probe2.json night-scene.reviewed/renewed-three-materials \
   $DATASET/raw $DATASET/reviewed.json $DATASET/grasp-index.jsonl $DATASET/fallback-camera.json" \
  | tar xf - -C "$DATA"
./host_cycle.sh archive
```

## 2. 관찰과 사전 점검

```bash
./host_cycle.sh observe
./host_cycle.sh plastic
./host_cycle.sh batch
```

각 명령은 새로 촬영한다. `paper`와 `vinyl`도 단독 점검할 수 있다. `$DATA/live-host/latest.json`의 상태와 같은 폴더의 `first.jpg`, `latest.jpg`, `wrist-first.jpg`, `wrist-second.jpg`를 함께 확인한다. 실패한 경우 이전 이미지가 남아 있을 수 있어 상태와 해시를 우선한다.

- 병은 똑바로 세운다. 두 상부 영상에서 입구 타원의 8개 구간을 검사한다. 중심 차이가 3px를 넘거나 얇은 테두리를 찾지 못하면 보류한다. 80mm는 현재 병의 입구 높이 가정이다. 병이나 카메라가 바뀌면 높이와 타원 크기 범위를 다시 측정한다.
- 물체 위치를 고정하지 않는다. 바닥 투영점, 230mm 반경, 접근 가능 여부를 확인한다. 종이 → 비닐 → 플라스틱 순서로만 평면 이동거리를 계산한다. 거리가 짧아도 장애물 간격과 관절 움직임은 따로 검토한다.
- `batch`는 세 종류가 모두 있어야 통과한다. 하나가 제외되면 다른 재질만 단독 점검할 수 있다. `preflight`는 Pi에서 새 영상과 관절을 다시 확인하고 정지 파일을 유지한 채 끝난다. 출력의 `PLAN=` 경로는 이번 점검에만 사용한다.

## 3. 현장 감독하에 실물 실행

작업 영역이 비어 있고 즉시 정지할 수 있는 상태에서만 진행한다. Test1의 호스트가 위의 PI와 같고 카메라와 작업판 보정이 동일한지 확인한다. 단독 시험은 `--rule-limit 1`, 세 종류는 `--rule-limit 3`이다. 아래 명령은 실제 동작을 요청한다. 새 점검 출력에서 PLAN 값을 복사한다.

```bash
export PLAN="$FIELD/trials/여기에-새-점검-폴더/plan.json"
python3 "$FIELD/test1.py" run --rule-plan "$PLAN" --rule-release "$RELEASE" \
  --rule-limit 1 --pi-host-key-alias "${KEY_ALIAS:-${PI#*@}}"
```

Pi의 촬영 시각 기준 120초가 지나거나 사진이 달라지면 새로 점검한다. Mac과 Pi의 시계가 다를 수 있다. 정지 파일을 수동으로 지우지 않는다. 명령이 출력한 Pi 시험 폴더의 `results/log.jsonl`에서 각 `visual_review`의 `frame`, `wrist_image_index`, `response`를 확인한다. 상부 사진과 `wrist/`의 같은 이름 사진을 대조한다. 판단한 JSON을 임시 파일로 쓴 뒤 해당 response 파일명으로 변경한다. 한 단계에 60초 이내로 응답한다. 일괄 자동 승인은 하지 않는다.

| 단계 | 확인할 사항 |
|---|---|
| prestart | 현장 확인 후에만 work_area_clear 승인 |
| descent, preclose | 병목 양쪽 바깥에 손가락이 보일 때만 exterior_sides_confirmed 승인. 어긋나면 fingers와 pickup 좌표로 adjust |
| lift, carry | 물체가 함께 올라오고 이동 후에도 남아 있는지 확인. 손가락이 닫힌 것만으로 성공 처리하지 않는다 |
| before_release, placement | 지정 색종이 안에 처음 닿은 first_contact_frame과 contact_pixel을 기록한다. 이후 튀어나가도 첫 접촉을 인정한다 |

응답 형식은 [검토 절차](README.md)를 따른다. 불확실하면 stop을 선택한다. 정지 시 자동으로 원위치로 돌아간다고 가정하지 않는다. 정지 명령은 기존 Test1 패키지의 `python3 test1.py stop`이다. 재개 전 실제 관절과 집게 상태를 확인한다.

놓기는 `rule_sort.py`의 고정 관절각을 사용한다. 종이는 파랑 86°(별도 검토한 우측 경로 83°), 비닐은 빨강 32°, 플라스틱은 초록 151°로 시작한다. 이 각도는 첫 번째 관절 값이다. 180초 목표는 세 번째 첫 접촉 시각으로 평가하며 사전 점검은 성공 횟수에 넣지 않는다.

## 4. 보관·복구·학습

```bash
./host_cycle.sh archive
./host_cycle.sh retire
./host_cycle.sh train
```

- archive는 증분 복사한다. retire는 다시 복사한 뒤 Mac과 Pi 양쪽 SHA-256이 일치하고 종료 로그가 result 또는 stopped인 시험에서 10분 이상 바뀌지 않은 원본 영상만 Pi에서 제거한다. 링크와 미완료 기록은 건너뛴다. Pi에 사진·인덱스·로그·체크섬이 남는다. 예약 삭제는 없다. 시험 사이에 실행한다. 여유가 768MiB 미만이면 새 녹화를 거부한다.
- 복구는 Mac의 `$DATA/rule-sort.시험명/results/`에서 `frames.mjpeg`와 `wrist/frames.mjpeg`를 동일한 상대 경로로 복사한 뒤 각 폴더에서 `sha256sum -c frames.mjpeg.sha256`로 검증한다. 일반적인 재생과 학습은 Mac에서 바로 가능하다. RAM에만 있는 시험은 재부팅 전에 별도로 복사한다.
- train은 검수된 `grasp-index.jsonl`을 읽어 실험별로 분리해서 평가한다. 자동 라벨 생성과 실물 정책 갱신은 하지 않는다. 새 시험은 검수 후 학습 인덱스를 갱신해야 한다. 결과는 `$DATA/models/host`에 저장된다. 성공과 실패가 각각 독립 시험 두 건 미만이면 해당 재질을 보류한다.
- 2026-12-13 검수 기록 44건 중 병의 들어 올리기는 1/8이다. 양쪽 영상이 있는 표본에서 들어 올림 분류 정답은 종이 7/9, 비닐 11/14였다. 이 수치는 실물 이송 성공률과 다르다. 병목 외부 집기와 180초 이내 3종 이송은 추가 실물 검증이 필요하다.

## 5. 세운 병의 손목 카메라 정렬

`./host_cycle.sh wrist`는 정렬만 시험할 계획을 만들고 사전 점검한다. 출력된 새 계획으로 3절의 단독 명령을 실행하면 팔이 실제로 움직인다. 이 모드에서는 집게를 열고 관찰한 뒤 복귀하며 이송 횟수는 0이다. `plastic`과 `batch`의 새 계획도 이번에 측정한 구간(반경 195–210mm, 관찰 시작각 119–132°)에서는 병에 접근하기 전에 이 단계를 거친다. 다른 위치에서는 기존 상부 좌표와 육안 검토를 유지한다.

1. `wrist_center` 검토에서 현재 `results/log.jsonl`과 마지막 이벤트의 `wrist_pair` 두 파일을 Mac에 동일한 상대 경로로 복사한다. 두 사진은 `results/wrist/` 아래에 있다. 상부의 같은 이름 사진도 확인한다.
2. Mac에서 `python3 wrist_center.py --trial /해당/시험/results`를 실행한다. 파일 두 장을 직접 입력하면 오프라인으로 재생할 수 있다. 영상이 없거나 반복되거나 두 추정점이 5px 넘게 어긋나면 정렬을 승인하지 않는다.
3. 시야와 경로를 확인한 후 검토 응답에 이번 측정의 `frame` 값을 `frame_id`로, `center`를 그대로 넣고 `reason`을 기록한다. 중심에서 벗어나면 `action`은 `adjust`다. 가로 10px, 세로 12px 이내에서 두 영상이 일치해야 `proceed`를 검토한다. Pi는 관절 보정 후 새 영상으로 다시 확인한다. 검토를 중단할 때는 `stop`을 사용한다. 열린 상태로 지나온 경로를 되돌아갈 수 있는지 확인한 경우에만 `clear_for_open_return`을 승인한다.
4. 현재 관찰 자세에서 측정한 12.2° 오프셋은 상부 방위각과의 일치 여부를 점검하는 데만 쓴다. 차이가 1.5°를 넘으면 추가 접근을 중지한다. 최종 집기 좌표는 상부 보정값을 유지한다. 하강 시 손목 시야에서 병이 사라질 수 있으므로 손목 중앙 정렬만으로 집게 닫기를 승인하지 않는다.

2026-12-13 동일 배치의 실물 관찰에서 손목 영상의 병 입구는 (283, 247.5)에서 (322, 243.5)로 이동했다. 중심은 (319.5, 239.5)다. 관절 1의 실측값은 124°에서 126°로 바뀌었다. 이 시험은 집기·들기·놓기를 평가하지 않았다.

오프라인 접근 분석 도구 `fit_bottle_fingertips.py`의 `--tip-offset`은 병목 접촉 높이를 유지하며 손가락 링크 중심의 목표 높이를 바꾼다. `--neck-radius`를 지정하면 닫는 도중 병 입구 아래 15mm부터 반경 26mm인 몸통을 가정한 `shoulder_gap_mm`도 기록한다. 음수는 모델상 간섭, null은 측정 구간의 점이 없다는 뜻이다. 실제 손끝과 병목의 접촉은 따로 확인한다.

## Model49 연결 실행

위 환경 변수와 현장 패키지를 준비하고 모델 압축을 풀어 `MODEL49_DIR`을 DOFBOT-49 폴더로 지정한다. 기본 경로는 `$DATA/research/build/DOFBOT-49`다. run.command가 사용할 uv 또는 Python 3.12가 필요하다.

- `python3 sort49.py`는 별도 종이 기록으로 추론을 검사하고 두 카메라로 재관측한 뒤 세 재질의 계획과 Pi 사전 점검까지 수행한다. 관절 조회 실패, 불완전한 배치, 보정 누락 시 실행하지 않는다.
- `python3 sort49.py --material paper`처럼 단일 재질을 선택할 수 있다.
- 현장 감독하에 `python3 sort49.py --supervised-run`은 같은 검사를 새로 수행하고 통과하면 Test1의 실물 run을 호출한다. 3절의 단계별 검토가 필요하다. 검토 응답을 자동 생성하지 않는다.

실행 중 Mac은 Pi trial 경로와 이벤트를 읽고 양쪽 카메라의 grip과 visual_review 이미지를 로컬 계획 폴더의 results에 저장한다. lift 때 fusion49.pt의 보조 판정을 predictions.jsonl에 기록한다. 장면이 바뀌어 검토가 반복되면 이전 점수를 폐기한다. 모델이 이송을 승인하지 않는다. 기존 현장 판정과 고정 경로가 동작을 결정한다. 실물 3종 연속 완주 검증은 남아 있다.

## 재질별 놓기 자세

현재 작업판의 색종이 위치를 기준으로 `rule_sort.py`의 `FIXED_DROPS`에서 다음 자세를 선택한다. 각도 단위는 도이다. 놓기 좌표는 모델이 학습하지 않는다.

|재질|패드|1~5번 관절 목표|6번 개방 목표|
|---|---|---|---|
|종이|파랑|86, 21, 64, 70, 90|40|
|비닐|빨강|32, 63, 24, 58, 90|30|
|세운 페트병|초록|151, 58, 30, 64, 91에서 2번만 56으로 내림|60|

들림을 확인한 뒤 집기 명령을 유지하며 팔을 올린다. 이송 전 유지 여부를 확인하고 목적지로 회전한 뒤 지정 자세를 거친다. 영상 검토를 통과해야 집게를 연다. 종이 우측 보정은 명시적으로 선택한 경우에만 1번을 83도로 사용한다. 별도의 재배치와 단일 시험용 수동 보정은 일반 분리 경로에서 분리한다.

`fixed_placement`는 계획한 자세, `release_start`는 실제 개방을 시작하는 시점과 목표를 남긴다. 작업판이나 색종이가 움직이면 다시 보정해야 한다. 이번 PET 시험에서 현장 관찰자는 초록색 놓기를 성공으로 확인했다. 영상에서 첫 접촉 좌표를 확정하지 못했고, 병이 개방 명령 전에 이탈했으므로 의도한 개방 단계의 검증은 남아 있다.
