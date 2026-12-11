# Health Eat | 알약 객체 탐지

> 코드잇 AI 부트캠프 초급 프로젝트 · 2팀
> 기간: 2026.12.07 ~ 2026.12.23
> 팀 노션: [협업 페이지](https://app.notion.com/p/dongyeonkim/173ec96f44898336b148018951983a11)

[실험 기록](experiments/log.csv) · [제출 결과](submissions/)

| 프로젝트 | 내용 |
|---|---|
| 목표 | 사진 속 알약 위치·종류 탐지 |
| 모델 | YOLO, SSDlite, Faster R-CNN 등 실험 중 |
| 표준 검증 | 실제 이미지 34장 |
| 평가지표 | mAP@[0.75:0.95] |
| 상태 | 개발 및 모델 비교 진행 중 |

## 1. 프로젝트 소개

헬스케어 서비스 **Health Eat**은 사용자가 찍은 알약 사진으로 어떤 약인지 알려 주는 기능을 만들려고 합니다.
이 프로젝트에서는 이미지 한 장에 있는 **알약(최대 4개)의 위치(bounding box)와 종류(class)**를 찾는 객체 탐지 모델을 만듭니다.

- 입력: 알약 이미지
- 출력: 알약마다 클래스, 바운딩 박스 좌표, 신뢰도
- 평가: Kaggle 대회 (mAP)

## 2. 팀원과 역할

| 이름 | 역할 | GitHub |
|---|---|---|
| 김동연 | PM | [@spy630-ux](https://github.com/spy630-ux) |
| 전한길 | Data Engineer | [@hangil-jeon](https://github.com/hangil-jeon) |
| 박삼호 | Model Architect | [@Consecration-creator](https://github.com/Consecration-creator) |
| 김동현 | Experimentation Lead | [@kimdonghyeon18](https://github.com/kimdonghyeon18) |
| 고나연 | Inference & Submission | [@konayeonbusiness-design](https://github.com/konayeonbusiness-design) |

### 역할 설명

| 역할 | 담당 업무 |
|---|---|
| PM | 일정 관리, 회의, 보고서 총괄, Kaggle 제출 횟수 관리 |
| Data Engineer | EDA, 라벨 형식 변환, 데이터 분할 |
| Model Architect | 모델 선정, 학습 파이프라인 |
| Experimentation Lead | 하이퍼파라미터·증강 실험, 실험 기록 |
| Inference & Submission | 추론, 후처리(NMS, threshold), 제출 파일 검증, 오류 분석 |

## 3. 폴더 구조

| 경로 | 내용 |
|---|---|
| [src/](src/) | 전처리, 학습, 평가, 추론 코드 |
| [splits/](splits/) | 표준 train/val 분할, 클래스 대응표, 제외 목록 |
| [configs/](configs/) | 실험 설정 위치 (현재 초기 디렉터리) |
| [notebooks/](notebooks/) | EDA 및 실험 노트북 |
| [experiments/](experiments/) | 실험 로그, 실험 결과와 시각 자료 |
| [submissions/](submissions/) | Kaggle 제출 CSV |
| [assets/](assets/) | 프로젝트 자료 |
| [android/](android/) | Android 앱 |
| [requirements.txt](requirements.txt) | 공통 Python 의존성 |

> `data/`, 학습 가중치(`*.pt`), `runs/`는 용량이 커서 GitHub에 올리지 않습니다. (`.gitignore` 참고)

## 4. 시작하기

### 환경 설정

```bash
git clone https://github.com/spy630-ux/AI_16_Part2.git
cd AI_16_Part2
pip install -r requirements.txt
```

### 데이터 준비

1. 데이터는 팀 노션에 안내된 공유 드라이브에서 받습니다.
2. `train_data.zip`, `test_images.zip`의 압축을 풀어 프로젝트 루트의 `data/` 폴더에 넣습니다.
3. ⚠️ `TL_2_조합`, `TS_2_조합` 폴더는 사용하지 않습니다.
4. Colab처럼 드라이브를 쓰기 어려우면 `python src/download_data.py`로 Kaggle에서 직접 받고, `python src/convert_labels.py --data <받은 경로>`로 실행합니다. (kagglehub, Kaggle API 인증 필요)

```
data/
├── train_images/
├── train_annotations/
└── test_images/
```

### 실행

```bash
# 1) 정제 + YOLO 변환 + train/val 분할 (처음 한 번, Colab 등 새 환경에서도 한 번)
#    → data/yolo/ (학습용, data.yaml 포함), data/coco_clean/ (평가용), splits/
#    data.yaml 경로는 실행한 컴퓨터 기준이라 환경마다 다시 만들어야 합니다
python src/convert_labels.py
python src/make_coco_splits.py   # COCO 형식 train/val json (SSD·Faster R-CNN·Cascade용) → data/splits/

# 2) 평가 (대회 지표 mAP@[0.75:0.95])
python src/evaluate.py selftest                          # 평가 코드 자체 점검
python src/eval_val_submission.py --weights <가중치>     # SSD 모델로 val 예측 CSV 생성 (제출과 같은 후처리)
python src/evaluate.py val --ann data/coco_clean --images splits/val_ids.txt --pred preds_val.csv   # 표준 val 점수
python src/evaluate.py check --sub submissions/sub.csv   # 제출 전 형식 검사 (Kaggle 제출 전 필수)
```

### 모델 학습 및 추론

현재 모델별 실행 진입점은 아래와 같습니다. 모델별 환경/인자 및 가중치 요구사항이 달라 공통 학습 명령은 아직 제공하지 않습니다.

| 작업 | 진입점 |
|---|---|
| YOLO 학습 | [train_yolo.py](src/train_yolo.py) |
| YOLO 테스트 예측 | [predict_yolo_test.py](src/predict_yolo_test.py) |
| SSDlite | [모델 코드](src/mobile_ssd320_lite_model%28%EC%B5%9C%EC%A2%85%EB%B3%B8%29%28%EC%A6%9D%EA%B0%95%EC%88%98%EC%A0%95%29.py), [train_ssd_syn.py](src/train_ssd_syn.py) |
| Faster R-CNN | [faster-Rcnnv2.py](src/faster-Rcnnv2.py) |
| SSD 검증 예측 | [eval_val_submission.py](src/eval_val_submission.py) |
| 제출 생성 | [make_submission.py](src/make_submission.py) |

실행 이력 및 실험별 설정은 [실험 로그](experiments/log.csv)와 [기록 규칙](experiments/README.md)을 참고합니다.

> ⚠️ `data/coco_clean/`에는 다른 파일을 넣지 마세요. 평가 코드가 폴더 안 JSON을 전부 합쳐서, 라벨이 중복되면 오류 없이 점수가 틀어집니다.
> 제외한 이미지는 `splits/excluded.txt`, YOLO 번호 ↔ 원래 알약 번호 대응표는 `splits/class_map.csv`입니다.

### 데이터 버전

| 버전 (Git 태그) | train / val / 제외 | 변경 내용 |
|---|---|---|
| `DATA-V1` | 187 / 34 / 11 | 라벨 오류(누락·중복·좌표 오타) 이미지 제외, 오타 1건 수정 (PR #5) |
| `DATA-V2` | 196 / 34 / 2 | 제외했던 9장의 박스를 직접 그려 복구 (PR #21) |
| `DATA-V2.1` | 196 / 34 / 2 | 복구 박스 중 3개를 원본 평균 크기로 보정, 다운로드 코드 분리 |

- val 34장은 모든 버전에서 같습니다. 그래서 버전이 달라도 val 점수를 비교할 수 있고, `experiments/log.csv`의 `data_version` 칸에 사용한 버전을 적습니다.
- 예전 버전 데이터를 다시 만들 때는 해당 태그로 이동해서 실행한 뒤 main으로 돌아옵니다.

```bash
git switch --detach DATA-V2    # 태그 시점의 코드로 이동 (브랜치 없이 둘러보는 상태)
python src/convert_labels.py
python src/make_coco_splits.py
git switch main
```

## 5. 협업 규칙

### 브랜치

- `main`에는 직접 push하지 않습니다. 항상 브랜치를 만들고 PR로 합칩니다.
- 브랜치 이름은 `역할/작업내용` 형식으로 씁니다.
  - 예: `data/eda`, `model/baseline`, `exp/augment`, `infer/submit`
- PR은 다른 팀원 1명이 확인한 뒤 merge합니다.

### 커밋 메시지

```
<type>: <내용>
```

| type | 쓰는 경우 |
|---|---|
| feat | 기능 추가 |
| fix | 버그 수정 |
| exp | 실험 추가·변경 |
| docs | 문서 수정 |
| refactor | 코드 정리 |

예: `feat: 라벨을 YOLO 형식으로 변환`, `exp: imgsz 640 → 1024 비교`

### 그 밖의 규칙

- 같은 노트북 파일을 여러 명이 동시에 고치지 않습니다. 공통 코드는 `src/`의 `.py`로 옮깁니다.
- 작업 시작 전에 항상 `git pull`로 최신 코드를 받습니다.
- Kaggle 제출은 **팀 단위로 하루 10회**입니다. 제출 전에 팀 채널에 알리고 아래 실험 기록에 남깁니다.

## 6. 실험 기록

모든 실험은 [`experiments/log.csv`](experiments/log.csv)에 기록합니다. 규칙과 작성법은 [`experiments/README.md`](experiments/README.md)를 보세요.

## 7. 결과 및 진행 현황

- 최종 모델과 점수는 아직 확정하지 않았습니다.
- 중간 실험 결과와 제출 파일은 [실험 기록](experiments/log.csv), [submissions/](submissions/)에서 확인할 수 있습니다.
- 최종 결과는 공통 실제 val 및 Kaggle 점수를 구분하여 확정 후 기록합니다.
