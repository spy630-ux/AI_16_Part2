# 저장소 구조 및 소스 경로 이전 안내

PR #37·#39 이후 기능별로 정리된 소스를 실행 단계 순서로 재구성합니다. 최초 기준 main: `764afec`, 최신 통합 기준 main: `73cccdc`. 기존 폴더 경로와 파일별 새 경로는 아래 표와 [증강 안내](../src/s02_data_aug/README.md)를 참고합니다. 기존 경로를 제거하므로 **병합 후 새 경로를 사용해야 합니다**. 기존 리팩터링은 모델 알고리즘을 변경하지 않으며, 후속 PR #54의 클래스 확장과 라벨 보정은 별도 통합합니다. 표준 데이터 분할, 체크포인트 및 과거 Git 태그는 변경하지 않습니다.

## 폴더별 역할과 추가할 파일

| 폴더 | 뜻 | 무엇을 추가하는 곳인가 |
|---|---|---|
| src/s01_data/ | 데이터 준비 | 데이터를 다운로드하거나 라벨/분할을 정제·변환하는 Python 코드 |
| src/s02_data_aug/ | Data Augmentation, 데이터 증강 | 합성 이미지 생성, crop·mask 제작, 증강 검수·패키징 코드. DATA-V3 기존 코드 유지 |
| src/s03_models/ | 모델 | YOLO, SSDlite, Faster R-CNN 등의 모델 정의 및 학습 코드 |
| src/s04_evaluation/ | 평가 | mAP 계산, 검증 의사정답 비교, 평가 결과 시각화 코드 |
| src/s05_inference/ | 추론 | 학습된 모델로 새 이미지를 예측하거나 제출 CSV를 만드는 코드 |
| src/s06_deployment/ | 배포 준비 | 학습 가중치를 모바일용 ONNX 등 배포 형식으로 변환하는 코드 |
| src/s07_drug_db/ | Drug Database, 의약품 DB | 의약품 정보를 수집·가공·조회하는 코드 |
| datasets/ | 데이터 버전 | DATA-V3 등의 명세, 검수 기록, SHA256 (실제 데이터 제외) |
| docs/ | 문서 | 기술 문서, 의사결정, 실행 안내 |
| experiments/ | 실험 | EXP별 실험 기록·결과·그래프 |
| splits/ | 분할 | 표준 train/val 분할 목록과 클래스 매핑 |
| submissions/ | 제출 | Kaggle 제출 CSV |
| assets/ | 리소스 | 의약품 사전 및 문서용 이미지 ([안내](../assets/README.md)) |
| [feat/android-app](https://github.com/spy630-ux/AI_16_Part2/tree/feat/android-app) | 앱 (별도 브랜치) | Android 소스, ONNX 모델 및 APK 빌드 설정 보존 |

주의: `src/s01_data/`는 소스 코드 폴더입니다. 실제 이미지/라벨 데이터는 루트 `data/`에 두고 Git에 올리지 않습니다. 체크포인트/ZIP/대용량 산출물은 팀 Drive에 유지합니다.

## 기능별 폴더 이전표

| 이전 | 새 경로 |
|---|---|
| `src/data/` | `src/s01_data/` |
| `src/data_aug/` | `src/s02_data_aug/` (기능별 하위 폴더) |
| `src/models/` | `src/s03_models/` |
| `src/evaluation/` | `src/s04_evaluation/` |
| `src/inference/` | `src/s05_inference/` |
| `src/deployment/` | `src/s06_deployment/` |
| `src/drug_db/` | `src/s07_drug_db/` |

## data_aug 파일별 이동표

| 이전 파일명 (src/data_aug/) | 현재 위치 (src/s02_data_aug/) |
|---|---|
| `make_pill_synthetic_pilot_v1_1.py` | [common/make_pill_synthetic_pilot_v1_1.py](../src/s02_data_aug/common/make_pill_synthetic_pilot_v1_1.py) |
| `make_pill_synthetic_pilot_v3.py` | [common/make_pill_synthetic_pilot_v3.py](../src/s02_data_aug/common/make_pill_synthetic_pilot_v3.py) |
| `make_pill_synthetic_pilot_v1.py` | [legacy/make_pill_synthetic_pilot_v1.py](../src/s02_data_aug/legacy/make_pill_synthetic_pilot_v1.py) |
| `make_pill_synthetic_pilot_v2.py` | [legacy/make_pill_synthetic_pilot_v2.py](../src/s02_data_aug/legacy/make_pill_synthetic_pilot_v2.py) |
| `make_synthetic.py` | [legacy/make_synthetic.py](../src/s02_data_aug/legacy/make_synthetic.py) |
| `audit_pill_crops_v1.py` | [s01_crops/audit_pill_crops_v1.py](../src/s02_data_aug/s01_crops/audit_pill_crops_v1.py) |
| `prepare_pill_crops.py` | [s01_crops/prepare_pill_crops.py](../src/s02_data_aug/s01_crops/prepare_pill_crops.py) |
| `prepare_pill_masks.py` | [s02_masks/prepare_pill_masks.py](../src/s02_data_aug/s02_masks/prepare_pill_masks.py) |
| `prepare_pill_masks_sam_v2.py` | [s02_masks/prepare_pill_masks_sam_v2.py](../src/s02_data_aug/s02_masks/prepare_pill_masks_sam_v2.py) |
| `audit_pill_v3_training.py` | [s03_quality_control/audit_pill_v3_training.py](../src/s02_data_aug/s03_quality_control/audit_pill_v3_training.py) |
| `finalize_pill_crop_qc.py` | [s03_quality_control/finalize_pill_crop_qc.py](../src/s02_data_aug/s03_quality_control/finalize_pill_crop_qc.py) |
| `make_aug150_sample_qc.py` | [s03_quality_control/make_aug150_sample_qc.py](../src/s02_data_aug/s03_quality_control/make_aug150_sample_qc.py) |
| `make_crop_class_qc_sheets.py` | [s03_quality_control/make_crop_class_qc_sheets.py](../src/s02_data_aug/s03_quality_control/make_crop_class_qc_sheets.py) |
| `make_crop_second_qc_sheets.py` | [s03_quality_control/make_crop_second_qc_sheets.py](../src/s02_data_aug/s03_quality_control/make_crop_second_qc_sheets.py) |
| `make_mask_qc_contact_sheets.py` | [s03_quality_control/make_mask_qc_contact_sheets.py](../src/s02_data_aug/s03_quality_control/make_mask_qc_contact_sheets.py) |
| `prepare_full_mask_qc.py` | [s03_quality_control/prepare_full_mask_qc.py](../src/s02_data_aug/s03_quality_control/prepare_full_mask_qc.py) |
| `make_pill_synthetic_aug150.py` | [s04_generation/make_pill_synthetic_aug150.py](../src/s02_data_aug/s04_generation/make_pill_synthetic_aug150.py) |
| `make_pill_synthetic_full_v3.py` | [s04_generation/make_pill_synthetic_full_v3.py](../src/s02_data_aug/s04_generation/make_pill_synthetic_full_v3.py) |
| `prepare_pill_aug150.py` | [s04_generation/prepare_pill_aug150.py](../src/s02_data_aug/s04_generation/prepare_pill_aug150.py) |
| `resume_pill_aug150.py` | [s04_generation/resume_pill_aug150.py](../src/s02_data_aug/s04_generation/resume_pill_aug150.py) |
| `package_data_v3_aug150.py` | [s05_packaging/package_data_v3_aug150.py](../src/s02_data_aug/s05_packaging/package_data_v3_aug150.py) |

## PR #37 이전 파일 → 현재 경로

| 이전 | 새 경로 |
|---|---|
| `src/download_data.py` | `src/s01_data/download_data.py` |
| `src/convert_labels.py` | `src/s01_data/convert_labels.py` |
| `src/label_restore.py` | `src/s01_data/label_restore.py` |
| `src/make_coco_splits.py` | `src/s01_data/make_coco_splits.py` |
| `src/make_synthetic.py` | `src/s02_data_aug/legacy/make_synthetic.py` |
| `src/train_yolo.py` | `src/s03_models/train_yolo.py` |
| `src/train_ssd_syn.py` | `src/s03_models/train_ssd_syn.py` |
| `src/faster-Rcnnv2.py` | `src/s03_models/train_faster_rcnn_v2.py` |
| `src/mobile_ssd320_lite_model(최종본)(증강수정).py` | `src/s03_models/ssdlite_320.py` |
| `src/evaluate.py` | `src/s04_evaluation/evaluate.py` |
| `src/eval_ssd.py` | `src/s04_evaluation/eval_ssd.py` |
| `src/eval_val_submission.py` | `src/s04_evaluation/eval_val_submission.py` |
| `src/test_visual.py` | `src/s04_evaluation/visualize_ssd_predictions.py` |
| `src/make_submission.py` | `src/s05_inference/make_submission.py` |
| `src/predict_yolo_test.py` | `src/s05_inference/predict_yolo_test.py` |
| `src/build_drug_dict.py` | `src/s07_drug_db/build_drug_dict.py` |
| `src/dict+final.py` | `src/s06_deployment/export_ssdlite_onnx.py` |
| `src/play_fin.py` | `src/s05_inference/predict_mobile_onnx.py` |

- SSD 모델 파일을 직접 불러오는 다섯 코드의 경로는 스크립트 위치 기준으로 수정했습니다.
- YOLO 학습 코드의 평가 모듈 import를 새 패키지 경로로 변경했습니다.
- 루트에서 실행하며 데이터 경로와 가중치 경로는 변경하지 않습니다.
- 기존 DATA-V1/V2/V2.1 Git 태그 및 당시 실험 기록은 이전 경로를 그대로 보존합니다. 이전 태그의 재현 명령은 당시 경로를 사용합니다.
- 이전 브랜치 또는 팀원 로컬 스크립트가 옛 경로를 참조하는 경우 위 표를 참고해 수정해야 합니다.

## 추가 병합된 분류기 코드 (PR #49)

| 팀원 작업 브랜치의 이전 경로 | 현재 경로 |
|---|---|
| `src/pill_cls.py` | [src/s03_models/pill_cls.py](../src/s03_models/pill_cls.py) |
| `experiments/cls_postproc.py` | [src/s05_inference/cls_postproc.py](../src/s05_inference/cls_postproc.py) |

분류기 CV는 `cv --group`으로 같은 조합의 사진을 동일 fold에 할당합니다. EXP-018 결과와 EXP-021 기록도 함께 반영하되 다른 신규 실험 로그는 유지합니다. 과거 후처리 재현에 필요한 V1 백업 이미지/라벨 및 EXP-010 제출 CSV는 실행 환경에서 별도 준비해야 합니다.

## 이번 단계별 폴더 변경 검증

- 최초 구조 변경 시 전체 Python 46개 AST 파싱, 기존 파일 46개 보존, 새 모듈 경로 및 SSD 동적 로딩 경로 확인. PR #49 관련 2개 소스 추가 후 Python 48개 AST 파싱 통과.
- 분류기 CV 함수는 합성 fixture와 stub 분류기를 사용하여 기본 이미지 fold 순서 유지, 조합 단위 그룹 격리 및 모든 객체의 1회 검증 할당을 확인했습니다. 실제 GPU 학습과 정확도 독립 재현은 미실시.
- 증강 Python 20개 import, 레거시를 제외한 18개 증강 CLI `--help` 실행, 라벨 변환 CLI `--help` 통과.
- 기존 splits 5개 파일 및 DATA-V3의 QC·패키지 메타데이터 바이트 동일.
- 실제 학습, 원본/합성 이미지 생성, SAM 실행, GPU 평가, ONNX export 및 제출 재생성은 미검증. 평가 selftest는 pycocotools와 실제 입력이 없어 실행하지 못했습니다.

## 이전 PR #37의 검증 기록 및 제한

- Python 파일 42개 AST 문법 검사 통과. 기존 18개 모두 새 위치에 배치.
- SSD 동적 모델 로딩 경로 5개 모두 실제 새 파일로 연결 확인 (PyTorch 모델 로딩 자체는 미실행).
- YOLO의 평가 import는 누락된 제3자 라이브러리만 stub으로 대체해 실제 평가 모듈 연결을 확인 (학습 및 mAP 계산 미실행).
- convert_labels.py --help 실행 및 변경 전후의 라벨 보정 상수, 10개 시드 조합 분할, YOLO 좌표 변환 비교 통과.
- 작은 테스트용 COCO fixture에서 변경 전후 train/val JSON 바이트 일치.
- EDA 노트북 전체 텍스트 범위를 확인했고 이동 대상의 소스 경로 참조가 없어 수정하지 않았습니다.
- 실제 학습/가중치 로딩/ONNX export/표준 실제 val 34장 mAP 및 제출 생성은 현 환경에 원본 데이터·가중치·GPU 및 일부 라이브러리가 없어 미실시. 팀 환경에서 검증한 후 병합 권장.

## 병합 후 팀원 작업

1. 기존 작업 브랜치의 미커밋 변경을 먼저 커밋하거나 안전하게 백업합니다.
2. 최신 main을 받은 후 작업 브랜치에 반영하고 이동 충돌을 해결합니다.
3. 이전 경로를 참조하는 자기 스크립트/노트북/명령은 위 표에 맞게 업데이트합니다.
4. 새 경로에서 학습/추론/평가를 실행하고 기존 결과와 비교합니다.

## Notion / GitHub / Drive의 역할

- Notion: 팀 운영, 일정, 의사결정, 회의록, 역할 및 작업 현황.
- GitHub: 실행 코드, 재현 가능한 설정, 협업 규칙, 실험 로그, 데이터 버전 메타데이터.
- Drive: 원본·파생 이미지, 대용량 모델, 검수용 시각 자료.
- README: 위 세 곳의 진입점. 동일 원문을 반복 복사하지 않고 필요한 문서와 기록을 연결합니다.

## PR #54 후속 통합

| 이전 경로 | 통합 경로 |
|---|---|
| `src/aihub_crops.py` | [src/s02_data_aug/s01_crops/aihub_crops.py](../src/s02_data_aug/s01_crops/aihub_crops.py) |

분류기 `--aihub` 옵션(56→66종), 기존 조합 단위 CV, 최신 라벨 보정 3박스 및 EXP-022 기록을 보존합니다. 최신 main의 EXP-302~304도 반영합니다. [원본 실험 문서](../experiments/aihub_ood_classes.md).

- 후속 통합 검증: Python 49개 AST 파싱, AI Hub 56→66종 매핑·학습 전용 crop·4가지 점수 모드 fixture, ZIP 라벨·회전 필터, train 2장 보정 3박스, 기존 실험 행 보존 및 4개 신규 행 원본 비교 통과. 의약품 사전·표준 분할·V3 기록·제출 파일은 직전 브랜치와 동일합니다.
- OpenCV/torch/ultralytics 및 실제 원본/가중치가 없는 환경이므로 실제 ZIP 이미지 crop, GPU 학습·추론·Kaggle 재제출은 미실시입니다.
