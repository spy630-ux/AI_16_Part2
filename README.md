# 💊 AI_16_Part2 · 알약 탐지 프로젝트

> 으쌰 으쌰!

> 코드잇 AI 부트캠프 초급 프로젝트 · 2팀
> 기간: 2026.12.07 ~ 2026.12.23
> 팀 노션: [협업 페이지](https://app.notion.com/p/dongyeonkim/173ec96f44898336b148018951983a11)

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

```
AI_16_Part2/
├── README.md
├── requirements.txt
├── notebooks/        # 각자 실험 노트북 (01_eda_이름.ipynb 형식)
├── src/              # 공통 코드 (데이터 변환, 학습, 추론)
├── configs/          # 실험 설정 파일
└── submissions/      # Kaggle 제출 CSV
```

> `data/`, 학습 가중치(`*.pt`), `runs/`는 용량이 커서 GitHub에 올리지 않습니다. (`.gitignore` 참고)

## 4. 시작하기

### 환경 설정

```bash
git clone https://github.com/spy630-ux/AI_16_Part2.git
cd AI_16_Part2
pip install -r requirements.txt
```

### 데이터 준비

1. 데이터(`sprint_ai_project1_data`, 약 1.8GB)는 [공유 링크](TODO)에서 받습니다.
2. 압축을 풀고, 안의 폴더 3개를 프로젝트 루트의 `data/` 폴더에 넣습니다.
3. ⚠️ `TL_2_조합`, `TS_2_조합` 폴더는 사용하지 않습니다.
4. `data/`는 `.gitignore`에 들어 있어 GitHub에 올라가지 않습니다. 절대 커밋하지 않습니다.

```
data/
├── train_images/          # 학습 이미지 232장 (PNG)
│   └── K-001900-016548-019607-029451_0_2_0_2_70_000_200.png
├── train_annotations/     # 라벨 JSON 763개 (알약 1개당 JSON 1개)
│   └── K-001900-016548-019607-029451_json/   # 이미지 1장의 알약 조합
│       └── K-001900/                         # 알약 종류 (category_id 1900)
│           └── K-001900-016548-019607-029451_0_2_0_2_70_000_200.json
└── test_images/           # 테스트 이미지 842장 (1.png ~), 파일 이름 숫자 = 제출 image_id
```

#### 라벨 JSON 형식 (COCO와 비슷함)

| 키 | 내용 |
|---|---|
| `images[0]` | `file_name`, `width`, `height`, `id` 등 |
| `annotations[0]` | `bbox` `[x, y, w, h]` (원본 픽셀), `category_id` (예: 1900) |
| `categories[0]` | `id`, `name` (알약 이름) |

- 한 이미지의 라벨은 여러 JSON에 나뉘어 있습니다. 같은 `file_name`끼리 합쳐서 씁니다. (`src/evaluate.py`의 `load_gt` 참고)
- 클래스는 56종이고, `category_id`는 원래 알약 번호(1900~41768)입니다. YOLO로 학습할 때는 0~55 순번으로 바꾸고, **제출할 때는 다시 원래 번호로** 되돌립니다.

#### 알려진 문제

- 이미지당 라벨 수: 4개 74장, **3개 151장**, 2개 7장. 사진 속 알약보다 라벨이 적은 이미지가 있을 수 있습니다. (EDA에서 확인 중)
- 클래스당 라벨 수가 최소 3개, 최대 153개로 불균형이 큽니다. val을 나눌 때 클래스 비율을 맞춥니다.

### 실행

```bash
# 1) 라벨 형식 변환
python src/convert_labels.py        # TODO

# 2) 학습
python src/train.py --config configs/baseline.yaml   # TODO

# 3) 추론 및 제출 파일 생성
python src/predict.py --weights runs/best.pt --out submissions/   # TODO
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

## 7. 결과

- 최종 모델: TODO
- 최종 점수: TODO
- 주요 개선 포인트: TODO
