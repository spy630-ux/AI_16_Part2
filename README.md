# Health Eat | 경구약제 이미지 인식

코드잇 AI 엔지니어 16기 · Part 2 · 2팀  |  2026.12.07 – 12.23

한 장의 사진에서 최대 4개 알약의 위치와 종류를 찾습니다. YOLO11s가 알약의 위치를 찾고 ResNet18이 각 영역을 74종으로 분류합니다. 대회 지표는 **mAP@[0.75:0.95]**입니다.

**[팀 보고서 PDF](docs/Health_Eat_Report.pdf)** · [PDF 다운로드](docs/Health_Eat_Report.pdf?raw=true) · [발표 자료 PDF](docs/Health_Eat_Presentation.pdf) · [최고점 재현 명세](docs/reproducibility/EXP-068/README.md) · [제출 CSV](submissions/EXP-068_cls3.csv) · [개인 협업일지](https://dongyeonkim.notion.site/42cec96f448981a2af14dc80f066fb6f)

| 12월 22일 기준 | 결과 |
| --- | --- |
| Kaggle Public 최고점 | **EXP-068 · 1.00000** |
| Kaggle Private | 12월 22일 18시 공개 예정 |
| 제출 파일 | 842장 · 예측 박스 3,424개 × 상위 3종 = 10,272행 |
| 재현 범위 | 공유 가중치로 제출 CSV 재생성 확인 [#74](https://github.com/spy630-ux/AI_16_Part2/pull/74) |

![EXP-068 예측 예시: test 사진 2장에 표시한 알약 위치와 종류](experiments/figures/exp068_test_example.jpg)

*EXP-068이 test 사진 2장(787번, 82번)에서 찾은 알약입니다. 숫자는 탐지 확신과 분류 확률을 곱한 점수입니다.*

> 교육용 프로토타입입니다. Public 점수는 대회 평가 범위에 한정되며 실제 복약 판단에 사용할 수 없습니다.

## EXP-068 재현

**제출 파일 검증**은 저장소 루트에서 Python 표준 라이브러리만으로 실행할 수 있습니다.

```bash
git clone https://github.com/spy630-ux/AI_16_Part2.git
cd AI_16_Part2
python docs/reproducibility/EXP-068/verify_submission.py
```

**공유 가중치 추론**에는 별도 데이터와 GPU 실행 환경이 필요합니다.

1. [실행 환경](docs/reproducibility/EXP-068/EXP-068_requirements_freeze.txt)과 [재현 명세](docs/reproducibility/EXP-068/README.md)를 확인합니다. 기록된 환경은 Windows 11, Python 3.12.10, RTX 5070입니다.
2. [공유 가중치 2개](https://drive.google.com/drive/folders/1UInX-5pRKFzVo03-rGsDZXOi9P5-hOT3)를 루트에 두고 [SHA256](docs/reproducibility/EXP-068/EXP-068_weights_sha256.txt)을 확인합니다.
3. 아래 [시작하기](#시작하기)의 2~3번을 따라 대회 데이터를 받고 변환합니다. test 842장과 표준 val 34장을 사용합니다.
4. 클래스 이름으로 된 빈 폴더를 만듭니다. 추론은 폴더 이름만 읽으므로 **AI Hub 데이터를 받지 않아도 됩니다.**

```powershell
# 클래스 목록용 빈 폴더 만들기 (외부 crop 사진은 필요 없습니다)
New-Item -ItemType Directory -Force data/ood18_crops_color | Out-Null
Import-Csv docs/reproducibility/EXP-068/combo_crops_counts.csv | Where-Object K_code -like "K-*" |
  ForEach-Object { New-Item -ItemType Directory -Force "data/combo_crops/$($_.K_code)" | Out-Null }
```

5. 새 제출 파일을 만들고 검증합니다. 기존 제출 파일은 그대로 둡니다.

```powershell
$root = (Get-Location).Path
$out = Join-Path $root "reproduced_068.csv"
python src/s05_inference/make_068.py "$root" "$root/EXP-068_det_best.pt" "$root/EXP-068_resnet18_combo.pt" "$out"
if ($LASTEXITCODE -eq 0) { python docs/reproducibility/EXP-068/verify_submission.py "$out" }
```

[추론 코드](src/s05_inference/make_068.py) · [학습 설정](docs/reproducibility/EXP-068/EXP-068_detector_args.yaml) · [학습 결과](docs/reproducibility/EXP-068/EXP-068_detector_results.csv)

재학습 시에는 원본 데이터를 별도로 확보해야 합니다. 처음부터 학습한 모델의 바이트 일치 여부는 검증하지 않았습니다.

## 주요 실험

| 실험 | 변경 사항 | Public |
| --- | --- | ---: |
| EXP-002 | YOLO11n, 입력 960 | 0.70687 |
| EXP-010 | 위치 탐지와 종류 분류 분리 | 0.74740 |
| EXP-026 | 단일 알약 데이터로 56종에서 74종으로 확장 | 0.95749 |
| EXP-050A / B | 단일 탐지기와 두 탐지기의 좌표 평균 비교 | 0.96029 / 0.96255 |
| EXP-062 | 검증셋에서 측정한 박스 테두리 편차 보정 | 0.96484 |
| EXP-066 | 조합 이미지에서 자른 알약 23,588개로 분류기 보강 | 0.98487 |
| **EXP-068** | 조합 사진 10,323장으로 탐지기 미세조정, 좌우 반전 추론과 보정 | **1.00000** |
| EXP-069 | 평가 조합과 유사한 조합을 제외하고 재학습 | 0.99586 |

[계열별 실험 정리](experiments/experiments_summary.md) · [실험 로그](experiments/log.csv) · [좌표 앙상블 검증](docs/reproducibility/EXP-050/README.md) · [실환경 강건성](experiments/robustness_mediseg.md)

## 데이터와 검증 한계

- [DATA-V2](datasets/DATA-V2/README.md)의 학습 196장과 검증 34장을 사용했습니다. 검증셋에는 추가 18종이 없고 박스 보정에도 사용하므로 독립적인 74종 평가에는 한계가 있습니다.
- [신규 클래스 후보](experiments/aihub_ood_classes.md)는 test 이미지의 각인과 모양을 관찰해 선정했습니다. 팀 기록상 test 라벨은 학습에 사용하지 않았습니다. AI Hub 조합 데이터는 TS/TL 1, 3–8을 사용했고 금지 파일 `TS_2_조합.zip`, `TL_2_조합.zip`은 제외했습니다.
- [독립 감사](experiments/exp068_dupcheck/PHASE5_FINAL_REPORT.md)에서 train·val과 재구축 조합 이미지 2,374,290쌍의 파일 및 RGB 완전 일치는 0건이었습니다. EXP-068의 원본 학습 목록 10,323장으로 다시 비교한 결과도 0건입니다. 실제 촬영 세션은 미확인입니다.
- [EXP-069](experiments/aihub_combo_report.md)는 EXP-062 예측으로 평가 조합을 추정했습니다. 사진 수도 10,323장에서 4,843장으로 줄어 Public 차이 0.00414를 유사 조합만의 영향으로 해석하기 어렵습니다.

## 팀원 및 개인 협업일지

[개인 협업일지 전체 보기](https://dongyeonkim.notion.site/42cec96f448981a2af14dc80f066fb6f)에서 **제출자**를 기준으로 팀원별 기록을 확인할 수 있습니다. Notion 및 공유 드라이브는 접근 권한이 필요할 수 있습니다.

| 팀원 | 역할 | 담당 | GitHub |
| --- | --- | --- | --- |
| 김동연 | PM | 일정 · 회의 · 보고서 · 제출 관리 | [@spy630-ux](https://github.com/spy630-ux) |
| 전한길 | Data Engineer | EDA · 라벨 변환 · 데이터 분할 | [@hangil-jeon](https://github.com/hangil-jeon) |
| 박삼호 | Model Architect | 모델 선정 · 학습 파이프라인 | [@Consecration-creator](https://github.com/Consecration-creator) |
| 김동현 | Experimentation Lead | 하이퍼파라미터 · 증강 실험 · 기록 | [@kimdonghyeon18](https://github.com/kimdonghyeon18) |
| 고나연 | Inference & Submission | 추론 · NMS/threshold · 제출 검증 · 오류 분석 | [@konayeonbusiness-design](https://github.com/konayeonbusiness-design) |

## 시작하기

<details>
<summary>환경 설정, 대회 데이터 준비 및 모델별 실행 방법</summary>

### 1. 환경 설정

```bash
git clone https://github.com/spy630-ux/AI_16_Part2.git
cd AI_16_Part2
pip install -r requirements.txt
```

공통 의존성은 [requirements.txt](requirements.txt)를 참고하세요. 모델별 학습 환경 및 GPU 라이브러리는 별도로 준비해야 할 수 있습니다.

### 2. 데이터 준비

1. [Kaggle 대회 페이지](https://www.kaggle.com/competitions/ai-16-object-detection/data)에서 데이터를 받습니다. 비공개 대회이므로 참가한 Kaggle 계정으로 로그인해야 열립니다.
2. 압축을 풀어 아래 구조가 되도록 프로젝트 루트의 `data/`에 넣습니다.
3. `TL_2_조합`, `TS_2_조합` 폴더는 사용하지 않습니다.
4. Colab 등에서는 `python src/s01_data/download_data.py`로 Kaggle에서 다운로드할 수 있습니다(인증 및 kagglehub 필요). 받은 경로는 `python src/s01_data/convert_labels.py --data <받은 경로>`에 전달합니다.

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

</details>

## Android 앱


Android 프로토타입은 **SSDLite320 + ONNX Runtime**을 기반으로 서버 없이 모바일에서 추론합니다. 현재 모델 성능 개선을 우선하기 위해 앱 소스·모델·빌드 설정은 [`feat/android-app`](https://github.com/spy630-ux/AI_16_Part2/tree/feat/android-app) 브랜치에 보존하고 별도로 개발합니다.

- CameraX 카메라 및 갤러리 이미지 입력
- 바운딩 박스, 신뢰도, 의약품 정보 표시
- APK 빌드 설정 보존 (앱 브랜치에서 개발, 현재 모델 개발 브랜치에서는 APK 빌드 워크플로 제외)

[Android 상세 설명](https://github.com/spy630-ux/AI_16_Part2/blob/feat/android-app/android/README.md) · [보존된 Android APK workflow](https://github.com/spy630-ux/AI_16_Part2/blob/feat/android-app/.github/workflows/android.yml)


## 프로젝트 문서

[데이터 버전](datasets/README.md) · [저장소 구조](docs/repository-structure.md) · [협업 규칙](CONTRIBUTING.md) · [진행 기록](NOTI_TODAY.md) · [팀 Notion](https://dongyeonkim.notion.site/173ec96f44898336b148018951983a11)
