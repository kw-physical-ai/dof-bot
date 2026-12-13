# DOFBOT 실물 집기 모델과 재현 절차

2026년 12월 13일 기준으로 이 패키지는 들림을 평가한다. 재질 검출은 예시 매칭과 병 입구 검사를 사용한다. 물체를 놓는 자세는 고정이다. 모델이 모터를 승인하지 않는다.

## 패키지에서 재현

Mac의 Python 3.12 환경에서 압축을 풀고 아래 명령을 실행한다. 설치 후에는 인터넷과 Pi 연결 없이 재생할 수 있다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash replay.sh
```

example/results는 실물 시험 d3PGDl에서 집게를 닫고 들어 올린 직후까지 추린 로그와 상부·손목 사진 각 2장이다. 예제에서 결합 모델은 현장 환경(Python 3.15, OpenCV 5.1)에서 0.744, 패키지 환경(Python 3.12, OpenCV 4.12)에서 0.728, 손끝 주변 MobileNet은 0.768, 전체 화면 MobileNet은 0.766을 출력한다. 첫 값은 선형 점수이고 나머지 두 값은 시그모이드 출력이다. 보정된 성공 확률로 해석할 수 없다. 모델별 json에 검증 결과가 있다. 이 시험은 세 모델의 학습에 사용하지 않았다.

## 기존 현장 저장소에서 실행

Mac에서 experiments/test1_visual_feedback 디렉터리로 이동한다. DATA는 현장 아카이브 절대 경로, RELEASE는 검증된 Pi 번들 ID, PI는 SSH 대상이다. 기존 보정 파일과 참조 이미지가 필요하다. 모델 파일을 DATA 아래 models 폴더에 둔다.

```bash
export PYTHONPATH="$DATA/$RELEASE:$DATA/$RELEASE/school_pdf"
bash host_cycle.sh model
python3 field_model.py "$DATA/models/sorter-v1.npz" --trial "$TRIAL/results"
python3 learning/replay_lift.py "$DATA/models/mobilenet-crop.pt" "$TRIAL/results" --attempt 1
```

첫 명령은 Pi에서 두 카메라 영상을 받아 Mac에서 위치 후보와 보정량을 구한다. 후보는 이송 승인과 다르다. 이미 패드 위에 있거나 팔이 닿지 않는 후보도 있다. null은 적용할 보정 근거가 없다는 뜻이다. TRIAL은 plan.json이 있는 시험 폴더다. 결합 모델은 마지막 이벤트가 들림 검토일 때만 실행한다. MobileNet은 완료된 기록도 읽는다. 두 판정 모두 놓기 성공을 뜻하지 않는다. 목적지 색종이에 처음 닿은 프레임으로 별도 판정한다.

## 재학습

현장 아카이브와 같은 환경에서 실행한다. 최초에는 TorchVision의 ImageNet 가중치 다운로드가 필요하다. 원본 자료는 패키지에 포함하지 않았다.

```bash
D="$DATA/night-learn.lwJLeR"
mkdir -p "$DATA/retrained"
python3 field_model.py "$DATA/retrained/sorter-v1.npz" --train "$D" --bank "$DATA/plastic-resumed/bank.npz"
python3 learning/finetune_lift.py "$D" "$DATA/retrained/mobilenet-crop.pt" --crop
python3 learning/finetune_lift.py "$D" "$DATA/retrained/mobilenet-lift.pt"
```

42개 시험의 검수된 집기 44건을 시험 ID로 묶었다. 결합 모델은 시험 하나씩 제외하여 평가했다. 종이는 20/20, 비닐은 13/16이며 비닐 실패 5건 중 3건을 성공으로 오판했다. 병은 성공이 1건이라 재질별 들림 모델을 학습하지 않았다. 종이와 비닐에 한해 48픽셀 이내 성공 위치에서 가우시안 가중 평균으로 보정량을 구한다.

MobileNetV3-Small은 상부 사진 두 장만 사용한다. ImageNet-1K V1에서 마지막 합성곱 블록과 이진 분류층을 갱신했다. 5분할 검증에서 전체 화면 28/44, 손끝 주변 32/44였다. 같은 영역에서 분류층만 학습한 경우와 정답 수가 같았다. 손끝 모델도 유일한 페트병 성공을 놓쳤다. 감독 없는 실행 및 3종 180초 목표는 검증되지 않았다.

## 46건 후속 모델

현장에 models/sorter-46.npz가 있으면 host_cycle.sh에서 우선 사용한다. MODEL 환경 변수로 이전 버전을 선택할 수 있다. bash host_cycle.sh model은 관찰 전용이다. 두 색종이가 가려져 기준점이 부족하면 observation_only 상태와 남은 후보만 기록하고 실행 계획을 만들지 않는다. 이때 명령은 0이 아닌 종료 코드를 반환한다. latest.json의 촬영 시각과 영상 해시를 확인한다.

종이와 비닐의 검수된 성공 한 건씩을 추가한 후 시험 44개, 집기 46건으로 재학습했다. fmk65T는 포함하지 않았다. 원본을 보존하고 새 폴더를 지정한다. $DATA/models/sorter-v2.npz는 기존 예시 은행에 d3PGDl의 비닐 회전 예시 24개를 추가한 버전이다. 배포본의 sorter-46.npz에도 같은 예시 은행이 들어 있다.

```bash
export PYTHONPATH="$DATA/$RELEASE:$DATA/$RELEASE/school_pdf"
python3 learning/extend_trials.py "$DATA/night-learn.lwJLeR" "$DATA/rebuild46" "$DATA/rule-sort.d3PGDl" "$DATA/rule-sort.oRvOCc"
mkdir -p "$DATA/retrained"
python3 field_model.py "$DATA/retrained/sorter-46.npz" --train "$DATA/rebuild46" --bank "$DATA/models/sorter-46.npz"
python3 learning/finetune_lift.py "$DATA/rebuild46" "$DATA/retrained/crop-46.pt" --crop
python3 learning/finger_bias.py "$DATA/rule-sort.rim75p" "$DATA/rule-sort.SgmBgC" "$DATA/retrained/finger-bias.json"
python3 learning/neck_fit.py "$DATA/retrained/neck46.json" --axis 134.17 151.32 94.3 --seed 138 86 13 32 90 --seed 138 66 46 12 92 --seed 138 80 21 30 91 --seed 139 86 13 32 90 --seed 139 66 46 12 92 --seed 139 80 21 30 91
python3 learning/neck_visibility.py "$DATA/fit75cam.json" "$DATA/retrained/neck46.json" "$DATA/retrained/visibility.json"
```

결합 모델 들림 판정은 종이 21/21, 비닐 14/17이다. 병의 실제 들림 1/8은 외부 집기 학습에 부족하다. MobileNet 손끝 모델은 5분할 34/46이며 오탐이 10건이다. 현장 판정은 검토가 필요하다.

왼쪽 병의 개방 접근 시험은 1번 관절 실측 138° 및 132°에서 반대편 손끝이 가려졌다. 8,400개 자세 중 137개가 접촉 후보였고, 단순 투영 검사에서 두 손끝 모두 일부라도 보이는 경우는 0개였다. 이 계산은 지정한 병과 왼쪽 위치에서만 유효하다. neck 모드는 해당 위치의 관찰 전용으로 남겼다. preclose 단계에서 열린 경로의 복귀를 확인한다. 이 모드로 병목을 닫거나 옮기지 않는다.

높은 구간의 정상 이송과 관찰 명령만 최대 20% 단축했다. 관절 재전송, 집게 닫기, 하강, 놓기에는 기존 속도를 유지한다. 별도 종이 시험에서 첫 접촉 추정 시각은 170.3923초, 마지막 결과는 200.24초였다. 3종 180초와 무인 동작은 달성하지 못했다.

### 병목 후보의 가시성 및 개방 경로 검사

현장 보정 파일과 카메라 원본(640×480)에서 검출한 입구 중심이 필요하다. SciPy가 설치된 Mac 환경에서 실행한다. 다음 좌표는 오른쪽 배치를 가정한 오프라인 예시다.

```bash
python3 learning/plan_pet.py "$DATA/fit75cam.json" "$DATA/night-scene.reviewed/canvas_map_probe2.json" "$DATA/pet-preview.json" --rim 408 296
```

입구 높이 80mm, 목 반경 14mm의 세운 병을 가정한다. 두 손끝의 예상 가시 면적이 각각 25% 이상인 후보를 대상으로 집게를 연 하강 경로를 계산한다. route가 null이면 조건을 만족하는 경로를 찾지 못한 것이다. 출력은 오프라인 검토용이다. 실측 오차, 집게를 닫는 동안의 병 어깨 간섭 및 실제 들림은 따로 평가해야 한다.
