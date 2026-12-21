<div align="center">

# Health Eat | 알약 객체 탐지

**사진 한 장에서 알약의 위치와 종류를 탐지하는 AI 프로젝트**

코드잇 AI 부트캠프 · AI Engineer 16기 · Part 2 · 2팀  
2026.12.07 – 2026.12.23 · 개발 및 실험 진행 중

[![오늘의 팀 진행 현황](assets/02_notices/today-button.svg)](NOTI_TODAY.md)

[프로젝트 소개](#프로젝트-소개) · [데이터](#데이터-버전) · [실험 결과](#실험-및-평가) · [실행 방법](#시작하기) · [Android 앱](#android-앱) · [팀원](#팀원-및-역할)

</div>

| 탐지 클래스 | 이미지당 탐지 대상 | 표준 검증 이미지 | 합성 확장 패키지 |
| :---: | :---: | :---: | :---: |
| **56종** | **최대 4개** | **34장** | **2,495장** |

> 합성 데이터는 패키지 등록 상태이며, 육안 검수·학습 사용 승인·대회 규정 검증은 완료되지 않았습니다.

## 팀 작업 가이드

> 작업하기 전에 [오늘의 팀 현황](NOTI_TODAY.md)과 [협업 규칙](CONTRIBUTING.md)을 먼저 확인하세요.

**작업 순서:** 최신 main 확인 → 작업 브랜치 생성 → 기능별 폴더에서 작업 → 커밋·Push → PR 작성 및 팀원 리뷰 → Merge

```bash
# 기존 변경 파일은 먼저 커밋하거나 안전하게 백업합니다.
git switch main
git pull --ff-only origin main
git switch -c exp/your-task
# 작업 및 검증 후 변경 파일만 git add
git commit -m "exp(model): 실험 내용"
git push -u origin HEAD
```

### 어떤 폴더에 올리면 되나요?

| 작업 내용 | 저장 위치 |
| --- | --- |
| 데이터 다운로드 · 라벨 정제 · 분할 | [`src/s01_data/`](src/s01_data/) |
| 합성 · 증강 · 데이터 검수 코드 | [`src/s02_data_aug/`](src/s02_data_aug/) |
| 모델 정의 · 학습 · 분류기 | [`src/s03_models/`](src/s03_models/) |
| 평가 · 지표 · 결과 시각화 코드 | [`src/s04_evaluation/`](src/s04_evaluation/) |
| 추론 · 후처리 · 제출 생성 코드 | [`src/s05_inference/`](src/s05_inference/) |
| ONNX 변환 · 의약품 사전 | [`src/s06_deployment/`](src/s06_deployment/) · [`src/s07_drug_db/`](src/s07_drug_db/) |
| Android 앱 개발 | [별도 개발 브랜치](https://github.com/spy630-ux/AI_16_Part2/tree/feat/android-app) |
| 데이터 버전 명세 · 분할 | [`datasets/`](datasets/) · [`splits/`](splits/) |
| 실험 기록 · 제출 CSV · 문서 | [`experiments/`](experiments/) · [`submissions/`](submissions/) · [`docs/`](docs/) |

- 새 Python 파일은 기능에 맞는 폴더에 `snake_case.py`로 저장하고, 같은 역할의 코드를 중복 생성하지 않습니다.
- 실제 데이터, ZIP, 가중치, 대용량 산출물 및 인증정보는 GitHub에 올리지 않습니다. 데이터 버전과 보관 위치를 기록합니다.
- 폴더를 이동하거나 새 최상위 폴더를 만들기 전 팀에 공유하고 관련 import·실행 경로를 확인합니다. [상세 경로 안내](docs/repository-structure.md)

### PR 제출 전 확인

- [ ] 작업 유형 · 변경 목적 · 변경 내용을 작성했나요?
- [ ] 변경 파일이 적절한 폴더에 있으며 관련 없는 파일을 제외했나요?
- [ ] 검증한 내용과 미검증 사항을 적었나요? (해당 시)
- [ ] 실험인 경우 EXP 번호 · 데이터 버전 · 평가 결과를 [실험 로그](experiments/log.csv)에 기록했나요?
- [ ] 다른 팀원에게 리뷰를 요청했나요?

일반 문서·폴더 정리에는 실험 정보가 필수가 아닙니다. [PR 작성 양식](.github/pull_request_template.md) · [전체 협업 규칙](CONTRIBUTING.md)

---

## 프로젝트 소개

**Health Eat**은 사용자가 찍은 알약 사진으로 어떤 약인지 알려 주는 기능을 목표로 하는 헬스케어 서비스 프로젝트입니다.

| 입력 | 처리 | 출력 |
| --- | --- | --- |
| 알약 이미지 | 객체 탐지 · 분류 · 후처리 | 알약별 클래스, 바운딩 박스, 신뢰도 |
| 카메라/갤러리 이미지 | 온디바이스 ONNX 추론 (Android) | 탐지 결과 및 의약품 정보 |

대회에서 사용하는 평가지표는 **mAP@[0.75:0.95]**입니다. 높은 IoU 기준에서 정확한 박스 위치와 클래스 구분이 중요합니다.

> 이 프로젝트는 교육용 프로토타입이며, 의약품 판별 결과가 전문적인 의학적 판단을 대체하지 않습니다.

### 프로젝트 바로가기

| 문서 | 내용 |
| --- | --- |
| [오늘의 팀 현황](NOTI_TODAY.md) | 오늘의 작업 · 진행 상황 · 다음 액션 |
| [팀 Notion](https://app.notion.com/p/dongyeonkim/173ec96f44898336b148018951983a11) | 팀 일정 · 업무 · 의사결정 |
| [데이터 버전](datasets/README.md) | 데이터 구성 · 검수 상태 · 배포 안내 |
| [실험 로그](experiments/log.csv) · [기록 규칙](experiments/README.md) | 실험 조건 · 평가 결과 · 실패 기록 |
| [Kaggle 제출 파일](submissions/) | 제출 CSV 및 후처리 결과 |
| [Android 앱](https://github.com/spy630-ux/AI_16_Part2/blob/feat/android-app/android/README.md) | 별도 개발 브랜치 · 모바일 추론 및 빌드 안내 |
| [협업 규칙](CONTRIBUTING.md) · [저장소 구조](docs/repository-structure.md) | 브랜치 · PR · 경로 이전 안내 |

## 데이터 버전

| 버전 | 실제 train | 실제 val | 실제 제외 | 합성 train / val | 주요 변경 |
| --- | ---: | ---: | ---: | ---: | --- |
| [DATA-V1](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V1) | 187 | 34 | 11 | — | 라벨 오류 이미지 제외 및 오타 1건 수정 (#5) |
| [DATA-V2](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V2) | 196 | 34 | 2 | — | 제외 이미지 9장 박스 복구 (#21) |
| [DATA-V2.1](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V2.1) | 196 | 34 | 2 | — | 복구 박스 3개 크기 보정, 다운로드 코드 분리 |
| [DATA-V3-AUG150](datasets/DATA-V3-AUG150/README.md) | V2.1 별도 참조 | 표준 34 유지 | — | 1,996 / 499 | 별도 합성 확장 패키지 (#39) |

### DATA-V3-AUG150

- 합성 이미지 **2,495장**, 객체 **8,400개**, 클래스 **56종**
- 실제 DATA-V2.1은 별도로 관리하며 합성 val 499장은 표준 실제 val 34장을 대체하지 않습니다.
- 패키저 무결성 보고값 PASS, 표본 검수 0/162 및 전체 육안 검수 미완료(2026-12-10 패키징 보고서 기준).
- 학습 사용 및 외부 데이터 대회 규정 승인 여부는 미확정입니다. 기존 실험 기록은 승인 자체를 의미하지 않습니다.

[데이터 인덱스](datasets/README.md) · [검수 상태 및 SHA256](datasets/DATA-V3-AUG150/README.md) · [증강 코드](src/s02_data_aug/)

실제 데이터 ZIP·가중치·실행 산출물은 팀 공유 Drive에 보관합니다. 접근 경로는 팀 Notion을 참고하세요.

## 실험 및 평가

표준 실제 validation은 34장으로 고정해 비교합니다. Kaggle 제출 점수와 로컬 validation 점수는 구분합니다.

### 실험 번호 부여 규칙

실험 번호는 `EXP-XXX` 형식으로 관리합니다. 첫 번째 숫자는 모델 계열, 뒤의 두 자리는 해당 계열의 실험 번호입니다.

| 실험 번호 범위 | 모델 계열 | 예시 |
| --- | --- | --- |
| `EXP-0XX` | YOLO | EXP-001, EXP-022 |
| `EXP-1XX` | SSDLite320 | EXP-101, EXP-105 |
| `EXP-2XX` | Faster R-CNN | EXP-201 |
| `EXP-3XX` | Cascade R-CNN | EXP-301 |

### 주요 실험 기록 — 모델별 최신 실험 (2026-12-11 기준)

| 모델 계열 | 최신 실험 | 데이터 | Val mAP75–95 | Kaggle | 주요 변경 및 결과 |
| --- | --- | --- | ---: | ---: | --- |
| YOLO | **EXP-022** | DATA-V2.1 + AI Hub 10종 | 0.9870 | 0.83703 | 56→66종 분류기, 실제 crop 2,880장 추가 및 라벨 3박스 보정 |
| SSDLite320 | **EXP-105** | DATA-V2.1 + AUG150 | 0.8262 | — | 미학습 알약 15종 예측 박스 448개 제거, 실제 val 후처리 점수 유지 |
| Faster R-CNN | **EXP-203** | DATA-V2.1 + AUG150 + 식약처 | 0.9722 | — | Faster R-CNN 박스 + ResNet34 임베딩 분류 |
| Cascade R-CNN | **EXP-304** | DATA-V3 | 0.4073 (실제 val) | — | 합성 val 성능과 실제 val 성능의 격차 확인 |

최신 실험은 [실험 로그](experiments/log.csv)에서 각 계열의 가장 큰 실험 번호를 기준으로 표시합니다. **최고 점수나 최종 채택 모델을 의미하지 않습니다.** 점수가 비어 있으면 미기록, 대기는 제출 결과 대기 상태입니다. EXP-022의 0.83703은 팀원 보고값이며 기존 표준 val에는 신규 10종이 포함되지 않습니다. [상세 실험](experiments/aihub_ood_classes.md). EXP-301의 Kaggle Public Score는 2026-12-11 실제 리더보드 확인값 0.72416입니다.

<details>
<summary>이전 주요 실험 기록</summary>

| 실험 | 모델 / 접근 | 데이터 | Val mAP75–95 | Kaggle |
| --- | --- | --- | ---: | ---: |
| EXP-008 | YOLO11s | DATA-V1 | 0.9900 | 0.69831 |
| EXP-010 | YOLO11s + ResNet18 분류 | DATA-V1 | 0.9870 | 0.74740 |
| EXP-102 | SSDLite320 독립 재현 | DATA-V1 | 0.8358 | — |
| EXP-104 | SSDLite320 + 합성 데이터 | DATA-V2.1 + AUG150 | 0.8348 | — |
| EXP-201 | Faster R-CNN | DATA-V1 | 0.9704 | — |
| EXP-021 | YOLO11s + ResNet18 | DATA-V1+V3 | 0.9898 | 대기 |
| EXP-302 | Cascade R-CNN | DATA-V2 | 0.9777 | — |
| EXP-303 | Cascade R-CNN | DATA-V2 | 0.9671 | — |

위 표는 [실험 로그](experiments/log.csv)에 기록된 대표 사례이며 독립 재검증한 결과나 최종 순위가 아닙니다. EXP-301은 검증 이미지 35장 및 데이터 버전 미확인 기록이므로 표준 val 비교에서 제외했습니다. EXP-104의 동일 제출 후처리 val 점수는 0.8262로 별도 기록되어 있습니다.

</details>

- 현재 최고점: **EXP-068 (Kaggle Public 1.0)** — YOLO11s 탐지기(AI Hub 조합 사진으로 미세조정) + ResNet18 74종 분류기 + 좌우 뒤집기 TTA·박스 치우침 보정. [재현 기록](docs/reproducibility/EXP-068/README.md)에서 main 코드와 공유 가중치로 제출 CSV가 바이트 단위까지 같게 나오는 것을 확인했습니다.
  - 주의: 추가한 AI Hub 조합 사진에 대회 사진과 같은 트레이에서 찍은 사진이 섞여 있어, 1.0은 실제 환경 성능으로 볼 수 없습니다. 조합 데이터 이전 최고점은 EXP-062 (0.96484)입니다. [보고서](experiments/aihub_combo_report.md)
- 최종 제출 2개는 Private 공개 전에 팀에서 정합니다.
- 실험마다 데이터 버전·seed·환경·평가 조건을 기록하며, 실패한 실험도 보존합니다.
- Kaggle 제출은 팀 단위 하루 10회로 관리하고 제출 전 팀 채널에 공유합니다.

[전체 실험 로그](experiments/log.csv) · [실험 작성 규칙](experiments/README.md) · [제출 파일](submissions/)

## 시작하기

### 1. 환경 설정

```bash
git clone https://github.com/spy630-ux/AI_16_Part2.git
cd AI_16_Part2
pip install -r requirements.txt
```

공통 의존성은 [requirements.txt](requirements.txt)를 참고하세요. 모델별 학습 환경 및 GPU 라이브러리는 별도로 준비해야 할 수 있습니다.

### 2. 데이터 준비

1. 팀 Notion에 안내된 Drive에서 `train_data.zip`, `test_images.zip`을 받습니다.
2. 프로젝트 루트의 `data/`에 압축을 해제합니다.
3. `TL_2_조합`, `TS_2_조합` 폴더는 사용하지 않습니다.
4. Colab 등 Drive 사용이 어려운 환경에서는 `python src/s01_data/download_data.py`로 Kaggle에서 다운로드할 수 있습니다(인증 및 kagglehub 필요). 받은 경로는 `python src/s01_data/convert_labels.py --data <받은 경로>`에 전달합니다.

```text
data/
├── train_images/
├── train_annotations/
└── test_images/
```

### 3. 데이터 변환 및 분할

모든 Python 명령은 **저장소 루트**에서 실행합니다.

```bash
python src/s01_data/convert_labels.py
python src/s01_data/make_coco_splits.py
```

- YOLO 학습용 `data/yolo/`, 평가용 `data/coco_clean/`, COCO 분할 `data/splits/` 생성.
- YOLO `data.yaml` 경로는 컴퓨터마다 다르므로 새 환경에서 다시 생성합니다.
- 표준 분할과 클래스 매핑은 [splits/](splits/)에서 관리합니다.
- `data/coco_clean/`에 다른 JSON 파일을 넣으면 평가 시 라벨이 중복될 수 있습니다.

### 4. 모델별 진입점

| 모델 / 작업 | 코드 |
| --- | --- |
| YOLO 학습 | [train_yolo.py](src/s03_models/train_yolo.py) |
| YOLO + ResNet18 분류기 (56/66종) | [pill_cls.py](src/s03_models/pill_cls.py) |
| AI Hub 실제 알약 crop 추출 | [aihub_crops.py](src/s02_data_aug/s01_crops/aihub_crops.py) |
| 분류 후보 후처리 | [cls_postproc.py](src/s05_inference/cls_postproc.py) |
| SSDLite320 모델 / 합성 데이터 학습 | [ssdlite_320.py](src/s03_models/ssdlite_320.py) · [train_ssd_syn.py](src/s03_models/train_ssd_syn.py) |
| Faster R-CNN 학습 | [train_faster_rcnn_v2.py](src/s03_models/train_faster_rcnn_v2.py) |
| YOLO 테스트 예측 | [predict_yolo_test.py](src/s05_inference/predict_yolo_test.py) |
| SSD 검증 예측 | [eval_val_submission.py](src/s04_evaluation/eval_val_submission.py) |
| 제출 CSV 생성 | [make_submission.py](src/s05_inference/make_submission.py) |
| **EXP-068 (현재 최고점) 제출 CSV** | [make_068.py](src/s05_inference/make_068.py) · [재현 기록](docs/reproducibility/EXP-068/README.md) |
| ONNX 변환 | [export_ssdlite_onnx.py](src/s06_deployment/export_ssdlite_onnx.py) |

모델별 환경과 인자가 다르므로 각 스크립트 및 해당 EXP 기록을 확인합니다.

### 5. 평가 및 제출 검사

```bash
python src/s04_evaluation/evaluate.py selftest
python src/s04_evaluation/eval_val_submission.py --weights <가중치>
python src/s04_evaluation/evaluate.py val --ann data/coco_clean --images splits/val_ids.txt --pred preds_val.csv
python src/s04_evaluation/evaluate.py check --sub submissions/sub.csv
```

`<가중치>` 및 CSV 파일명은 실제 경로로 대체합니다. Kaggle 제출 전 형식 검사를 수행합니다.

<details>
<summary>이전 데이터 버전 재현 및 경로 이전 안내</summary>

과거 태그의 코드는 당시 경로를 사용합니다. 실행 전 작업 변경분을 커밋하거나 백업하세요.

```bash
git switch --detach DATA-V2
python src/convert_labels.py
python src/make_coco_splits.py
git switch main
```

[기존 → 새 src 경로 매핑표](docs/repository-structure.md) · [제외 목록](splits/excluded.txt) · [클래스 매핑](splits/class_map.csv)

</details>

## 저장소 구조

```text
AI_16_Part2/
├── assets/        # 의약품 정보 및 정적 리소스
├── datasets/      # 데이터 버전 인덱스 · 검수 기록
├── docs/          # 기술 및 협업 안내
├── experiments/   # 실험 로그 · 결과 · 시각 자료
├── splits/        # 표준 분할 · 클래스 매핑
├── src/
│   ├── s01_data/      # 데이터 다운로드 · 정제 · 분할
│   ├── s02_data_aug/  # 데이터 증강 · 합성 · QC
│   ├── s03_models/    # 모델 정의 · 학습
│   ├── s04_evaluation/# 평가 · 검증
│   ├── s05_inference/ # 추론 · 제출
│   ├── s06_deployment/# ONNX 변환
│   └── s07_drug_db/   # 의약품 정보 수집 · 가공
├── submissions/   # Kaggle 제출 CSV
├── CONTRIBUTING.md
├── NOTI_TODAY.md  # 팀 진행 현황판
├── requirements.txt
└── README.md
```

[폴더별 상세 역할 및 이전 경로 안내](docs/repository-structure.md)

`data/`, 학습 가중치(`*.pt` 등), `runs/`는 GitHub에 올리지 않습니다. 원칙은 [.gitignore](.gitignore) 및 [CONTRIBUTING.md](CONTRIBUTING.md)를 참고하세요.

## Android 앱

Android 프로토타입은 **SSDLite320 + ONNX Runtime**을 기반으로 서버 없이 모바일에서 추론합니다. 현재 모델 성능 개선을 우선하기 위해 앱 소스·모델·빌드 설정은 [`feat/android-app`](https://github.com/spy630-ux/AI_16_Part2/tree/feat/android-app) 브랜치에 보존하고 별도로 개발합니다.

- CameraX 카메라 및 갤러리 이미지 입력
- 바운딩 박스, 신뢰도, 의약품 정보 표시
- APK 빌드 설정 보존 (앱 브랜치에서 개발, 현재 모델 개발 브랜치에서는 APK 빌드 워크플로 제외)

[Android 상세 설명](https://github.com/spy630-ux/AI_16_Part2/blob/feat/android-app/android/README.md) · [보존된 Android APK workflow](https://github.com/spy630-ux/AI_16_Part2/blob/feat/android-app/.github/workflows/android.yml)

## 팀원 및 역할

| 팀원 | 역할 | 담당 | GitHub |
| --- | --- | --- | --- |
| 김동연 | PM | 일정 · 회의 · 보고서 · 제출 관리 | [@spy630-ux](https://github.com/spy630-ux) |
| 전한길 | Data Engineer | EDA · 라벨 변환 · 데이터 분할 | [@hangil-jeon](https://github.com/hangil-jeon) |
| 박삼호 | Model Architect | 모델 선정 · 학습 파이프라인 | [@Consecration-creator](https://github.com/Consecration-creator) |
| 김동현 | Experimentation Lead | 하이퍼파라미터 · 증강 실험 · 기록 | [@kimdonghyeon18](https://github.com/kimdonghyeon18) |
| 고나연 | Inference & Submission | 추론 · NMS/threshold · 제출 검증 · 오류 분석 | [@konayeonbusiness-design](https://github.com/konayeonbusiness-design) |

## 협업 규칙

- 최신 main을 기준으로 브랜치를 생성하고 PR을 통해 병합합니다. 팀 규칙은 다른 팀원 1명 이상 리뷰입니다.
- 브랜치: `영역/작업명` (예: `data/eda`, `model/baseline`, `exp/augment`, `infer/submit`).
- 커밋: `type(scope): 변경 목적` (예: `feat(data): 라벨을 YOLO 형식으로 변환`).
- 공통 코드는 `src/`로 관리합니다.
- 변경 내용, 검증 기록, 미확인 사항은 PR에 남깁니다.

[상세 기여 가이드](CONTRIBUTING.md) · [PR 템플릿](.github/pull_request_template.md)

---

<div align="center">

**Health Eat · AI 16기 Part 2 · Team 02**

으쌰 으쌰!

</div>
