# EXP-068 — 최고점 모델 재현 기록

## 1. 개요

- 날짜: 2026-12-18
- 대상: EXP-068 (Kaggle Public Score **1.0**, 현재 팀 최고점)
- 재현 기준 커밋: `0222b02` (main, PR #73 병합 시점)
- 관련 PR: #70 (코드·제출 파일), #72 (누수 점검), #73 (실험 전체 정리)
- 결과: **재현 PASS** — main 코드와 공유 가중치로 만든 제출 CSV가 Kaggle에 낸 `submissions/EXP-068_cls3.csv`와 바이트 단위까지 같습니다.

EXP-050B 재현 기록은 [../EXP-050/README.md](../EXP-050/README.md)에 있습니다. 이 문서는 같은 방식으로 EXP-068을 기록했습니다.

## 2. 모델 구성

| 구성 | 내용 | 가중치 |
|---|---|---|
| 탐지기 | YOLO11s, 클래스 구분 없음, imgsz 960. EXP-038 best.pt에서 이어서 미세조정 | `EXP-068_det_best.pt` |
| 분류기 | ResNet18, 74종, 입력 224, 4방향 회전 TTA | `EXP-068_resnet18_combo.pt` |
| 후처리 | 좌우 뒤집기 TTA로 박스 평균 -> val 34장에서 잰 테두리 치우침만큼 보정 | 없음 (`make_068.py` 안에서 계산) |
| 제출 형식 | 박스마다 상위 3종(cls3), score = 탐지 확신 x 분류 확률 | — |

## 3. 가중치

| 파일 | 크기 | SHA256 |
|---|---:|---|
| `EXP-068_det_best.pt` | 18 MB | `7889bca2361e09a26e571214c95d264ef4b428a5f2d13790df9bf77a73fdb634` |
| `EXP-068_resnet18_combo.pt` | 43 MB | `0cd650a029157bb0dc4536456eb544860770181d67fb7aa7144e42b6c1297063` |

- 받는 곳: [팀 공유 드라이브 EXP-068 폴더](https://drive.google.com/drive/folders/1UInX-5pRKFzVo03-rGsDZXOi9P5-hOT3)
- 확인: 가중치를 repo 루트에 두고 `sha256sum -c docs/reproducibility/EXP-068/EXP-068_weights_sha256.txt`

## 4. 데이터

| 데이터 | 쓰는 곳 | 수량 |
|---|---|---|
| 대회 train (DATA-V2) | 탐지기 학습 | 196장 |
| 대회 val (DATA-V2) | 탐지기 val, 박스 치우침 계산 | 34장 |
| AI Hub 경구약제조합 TL/TS 1·3~8 | 탐지기 학습 | 10,323장 ([combo_src_counts.csv](combo_src_counts.csv)) |
| AI Hub 조합 crop | 분류기 학습 | 23,588개, 72종 ([combo_crops_counts.csv](combo_crops_counts.csv)) |
| AI Hub 단일 알약 crop (ood18) | 분류기 학습 | EXP-050과 같음 |

- 대회 규정상 금지된 TS_2·TL_2는 쓰지 않았습니다. `extract.py`가 이름에 `_2_`가 있는 파일을 만나면 멈춥니다.
- test 사진과 test 라벨은 학습에 쓰지 않았습니다.
- AI Hub 데이터는 재배포할 수 없어서 repo에 없습니다. 각자 AI Hub에서 받아야 합니다.

## 5. 탐지기 학습 설정

전체 설정: [EXP-068_detector_args.yaml](EXP-068_detector_args.yaml) (학습한 컴퓨터의 경로가 그대로 들어 있는 원본입니다)

| 항목 | 값 |
|---|---|
| 시작 가중치 | EXP-038 best.pt |
| epochs / batch / imgsz | 12 / 8 / 960 |
| optimizer / lr0 | AdamW / 0.000167 |
| close_mosaic / mosaic / fliplr | 3 / 1.0 / 0.5 |
| seed / single_cls | 42 / True |
| 장치 | RTX 5070 (CUDA) |

epoch별 결과: [EXP-068_detector_results.csv](EXP-068_detector_results.csv) (마지막 epoch val mAP50-95 0.99707)

## 6. 재현 방법

모든 명령은 repo 루트에서 실행합니다.

### 6.1 제출 CSV만 다시 만들기 (가중치가 있을 때, 약 2분)

```bash
python src/s05_inference/make_068.py <repo 절대경로> <EXP-068_det_best.pt> <EXP-068_resnet18_combo.pt> <출력 CSV>
```

- 필요한 데이터: `data/test_images/` 842장, val 34장, `data/ood18_crops_color/`, `data/combo_crops/` (분류기 클래스 목록을 폴더 이름에서 읽습니다)
- 출력 경로를 `submissions/` 밖으로 잡아야 기존 제출 파일을 덮어쓰지 않습니다.

### 6.2 처음부터 학습하기

[experiments/aihub_combo_report.md](../../../experiments/aihub_combo_report.md)의 "8. 재현 방법" 1~8단계를 따릅니다. 순서만 적으면 다음과 같습니다.

1. `src/s01_data/combo/extract.py`: AI Hub 조합 사진 추출, COCO 변환
2. `src/s01_data/combo/overlap.py`: test와 같은 사진 검사
3. `src/s01_data/combo/make_crops.py`: 분류기 crop
4. `src/s01_data/combo/yolo_labels.py`: 탐지기 라벨, `train_combo.txt`
5. `src/s03_models/train_cls_combo.py`: 분류기 학습 -> `resnet18_combo.pt`
6. `src/s03_models/train_det_combo.py`: 탐지기 학습 -> `best.pt`
7. `src/s05_inference/make_068.py`: 제출 CSV

다시 학습하면 GPU 연산의 비결정성 때문에 가중치가 조금 달라질 수 있습니다. 바이트 단위 재현은 6.1(공유 가중치 사용)에서만 확인했습니다.

## 7. 재현 결과

| 항목 | 원본 (`submissions/EXP-068_cls3.csv`) | 재현 |
|---|---:|---:|
| 행 수 | 10,272 | 10,272 |
| 이미지 수 | 842 | 842 |
| annotation_id / image_id / category_id 불일치 | — | 0 / 0 / 0 |
| bbox, score 최대 절대 오차 | — | 0.0 |
| 파일 SHA256 | `f60c23b0…88a1` | `f60c23b0…88a1` |
| 실행 시간 | — | 120초 |

val에서 잰 박스 치우침(x, y, w, h)은 `[-0.21, -0.15, -0.77, -0.78]` px로, 원본 실행과 같습니다.

## 8. 실행 환경

| 항목 | 버전 |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 5070 |
| Python | 3.12.10 |
| PyTorch / Torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| Ultralytics | 8.4.231 |
| NumPy / Pandas | 2.5.3 / 3.0.6 |
| OpenCV / Pillow / SciPy | 5.1.0 / 12.3.0 / 1.18.1 |

전체 패키지: [EXP-068_requirements_freeze.txt](EXP-068_requirements_freeze.txt)

## 9. 한계 (점수 해석 주의)

EXP-068은 재현은 되지만, **1.0을 실제 환경 성능으로 볼 수는 없습니다.**

- 추가한 AI Hub 조합 사진 중에는 대회 사진과 **같은 트레이에서 알약 1개만 바꿔 찍은 사진**이 있습니다. pHash와 임베딩 유사도로 찾았고, 상위 쌍을 눈으로 확인했습니다.
  - 대회 train 196장 중 128장, val 34장 중 24장에 이런 쌍이 있습니다.
  - 그래서 val 점수(mAP50-95 0.997)도 부풀려져 있습니다.
- test도 같은 원천에서 나온 것으로 보입니다. 알약 crop 비교에서 test 842장 중 373장에 같은 촬영 세션의 알약이 있었습니다.
- 라벨 섞기 검사와 Grad-CAM으로는, 모델이 배경이 아닌 알약 자체를 보고 판단한다는 것까지 확인했습니다. 자세한 내용은 [aihub_combo_report.md](../../../experiments/aihub_combo_report.md) 4.1절에 있습니다.
- 조합 데이터를 넣기 전 마지막 점수는 EXP-062의 0.96484입니다.
