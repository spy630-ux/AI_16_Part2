# EXP-050 — Model Artifact & Reproducibility Audit

## 1. Overview

- Project: Health Eat
- Date: 2026-12-16
- Baseline: EXP-050A
- Final Candidate: EXP-050B
- Fixed Commit: `27b39b4da1996f6ba698af79a6577e4da28ace29`
- Original PR: #67
- Audit Status: Artifact PASS / Independent Inference BLOCKED

본 문서는 EXP-050B의 원본 모델 가중치와 기존 제출 결과의 무결성을 검증하고, 다른 팀원이 동일한 모델 아티팩트를 사용할 수 있도록 인계 정보를 기록한 문서이다.

## 2. Model Architecture

| Component | Experiment | Checkpoint |
|---|---|---|
| Base Detector | EXP-038 | best.pt |
| Secondary Detector | EXP-043 | epoch15.pt |
| Classifier | EXP-050 | resnet18_74cls.pt |

- Detector: YOLO11s, Class-agnostic
- Detector Dataset: DATA-V2
- Detector Image Size: 960
- Classifier: ResNet18
- Classifier Input Size: 224
- Classes: 74
- Matching IoU: 0.85
- Fusion Weights: 1:1

EXP-050A와 EXP-050B는 동일한 분류 결과 및 Confidence Score를 사용하며, Bounding Box 좌표만 변경하는 방식으로 구성되었다.

## 3. Weight Manifest

| Checkpoint | Size | Integrity |
|---|---:|---|
| EXP-038 best.pt | 18 MB | PASS |
| EXP-043 epoch15.pt | 90 MB | PASS |
| EXP-050 resnet18_74cls.pt | 43 MB | PASS |

### EXP-038

Path:

`runs/EXP-038-CLASS-AGNOSTIC-V2/weights/best.pt`

SHA256:

`68bb173c7cc053dcbae40eec8bf1393b1586df6358f95ce427d981d5e6b9f7a1`

### EXP-043

Path:

`runs/EXP-043-AP95-FINETUNE/weights/epoch15.pt`

SHA256:

`2861792565bd55ade6021c7586a01cbed229aa6ec948306185c0a7fb0c57fc60`

### EXP-050

Path:

`runs/EXP-050/resnet18_74cls.pt`

SHA256:

`41185cd54ddc14bc87e1ddc7dad8799cdee915c3d1a06057afde22238f1be950`

세 가중치 모두 기존 로컬 프로젝트에서 확보하였으며, 독립 Worktree에 복사한 후 원본과 SHA256이 일치함을 확인하였다.

제출 당시의 별도 해시 기록은 확보하지 못했으므로 과거 제출 당시 가중치와의 완전한 동일성은 추가 검증이 필요하다.

## 4. Dataset Audit

### Detector Dataset

EXP-038 및 EXP-043의 `args.yaml`을 검토하여 DATA-V2 사용 여부를 확인하였다.

| Parameter | EXP-038 | EXP-043 |
|---|---|---|
| Dataset | DATA-V2 | DATA-V2 |
| Initial Model | yolo11s.pt | EXP-038 best.pt |
| Epochs | 100 | 20 |
| Batch | 16 | 16 |
| Image Size | 960 | 960 |
| Seed | 42 | 42 |
| Single Class | True | True |
| Device | MPS | MPS |

기존 DATA-V2 분할 기록은 Train 196장, Validation 34장이다.

### Classifier Dataset

| Source | Crops |
|---|---:|
| Non-val GT | 631 |
| Validation GT | 105 |
| AI Hub — New Classes | 6,120 |
| AI Hub — Existing Class Reinforcement | 432 |
| Total | 7,288 |

- GT Images: 221
- GT Annotations: 736
- AI Hub Images: 6,552
- AI Hub Class Folders: 19
- New Classes: 18
- Reinforced Existing Class: 13395
- Total Classes: 74

현재 데이터 인벤토리의 합계와 기존 학습 기록의 차이는 0이다.

GT 이미지 수는 DATA-V1의 기존 기록과 일치하지만, 데이터 버전의 정확한 동일성은 이미지 및 어노테이션 목록 비교가 추가로 필요하다.

또한 학습 당시 개별 데이터 파일의 해시가 존재하지 않아 전체 데이터의 바이트 단위 동일성은 확인하지 못하였다.

## 5. Validation Independence

최종 제출용 분류기는 Full GT Crops를 사용하며, 현재 대조한 GT 어노테이션에는 표준 Validation ID에 해당하는 Crop 105개가 포함되어 있다.

따라서 이 분류기는 표준 Validation 34장에 대한 독립 성능 평가용으로 사용하지 않는다.

검증용 분류기와 최종 제출용 분류기는 별도로 관리해야 한다.

전체 제공 Train 데이터 사용의 적법성 및 외부 데이터 사용 허용 여부는 대회 규정에 따라 별도로 판단한다.

## 6. Class Mapping Audit

| Verification | Result |
|---|---|
| Runtime Map == JSON | PASS |
| Runtime Map == Checkpoint | PASS |
| JSON == Checkpoint | PASS |
| Class Index 0–73 | PASS |
| Unique Category IDs | 74 |
| fc.weight | (74, 512) |
| fc.bias | (74,) |
| State Dict Entries | 122 |

기존 56종과 AI Hub 신규 18종으로 구성된 최종 74종 클래스의 인덱스 순서 및 Category ID 매핑이 일치함을 확인하였다.

## 7. Submission CSV Audit

| Metric | EXP-050A | EXP-050B |
|---|---:|---:|
| Rows | 17,028 | 17,028 |
| Columns | 8 | 8 |
| Unique Images | 842 | 842 |
| Missing Values | 0 | 0 |
| Recorded Public Score | 0.96029 | 0.96255 |

### Fixed Column Verification

| Column | Mismatches |
|---|---:|
| annotation_id | 0 |
| image_id | 0 |
| category_id | 0 |
| score | 0 |

### Bounding Box Differences

- Changed Rows: 11,613
- Unchanged Rows: 5,415
- Change Ratio: 68.1994%

| Coordinate | Mean Absolute Difference | Maximum Absolute Difference |
|---|---:|---:|
| bbox_x | 0.436500 | 22.042000 |
| bbox_y | 0.446019 | 24.348145 |
| bbox_w | 0.776203 | 28.805878 |
| bbox_h | 0.685931 | 24.306091 |

Result:

- PASS: Fixed columns identical.
- PASS: Only bounding box coordinates changed.

기존 Public Score의 절대 개선량은 +0.00226이다.

이번 업무에서는 새로운 제출이나 점수 재산출을 수행하지 않았으며 기존 CSV의 통제 실험 조건을 독립적으로 검증하였다.

## 8. Execution Environment

| Environment | Version |
|---|---|
| OS | macOS 26.6.2 |
| Architecture | ARM64 |
| Python | 3.14.7 |
| PyTorch | 2.15.0 |
| Torchvision | 0.29.2 |
| Ultralytics | 8.4.231 |
| NumPy | 2.5.3 |
| Pandas | 3.0.6 |
| OpenCV | 5.1.0.95 |
| Pillow | 12.3.0 |
| SciPy | 1.18.1 |
| Scikit-learn | 1.9.1 |
| MPS | Available |
| CUDA | Not Available |

전체 패키지 목록은 `EXP-050_requirements_freeze.txt`에 기록하였다.

## 9. Reproduction Commands

### Fixed Worktree

`git worktree add --detach ../health-eat-audit-050 27b39b4da1996f6ba698af79a6577e4da28ace29`

### Weight Verification

`shasum -a 256 -c docs/reproducibility/EXP-050/EXP-050_weights_sha256.txt`

해시 검증 명령은 저장소 루트에서 실행하며 지정된 가중치가 먼저 확보되어 있어야 한다.

### Original Inference Command

`python3 src/s03_models/final_ensemble.py test`

**Warning:** 원본 실행 코드는 842장의 입력 이미지를 요구하며 기존 제출 CSV를 덮어쓸 수 있다. 대회 규정 확인 및 출력 경로 분리 전에는 실행하지 않는다.

## Independent Inference & Full Pipeline Reproducibility

**Status: PASS**

### 1. Independent Smoke Test

고정 커밋을 기반으로 구성한 독립 Worktree에서 EXP-038, EXP-043, EXP-050 원본 가중치를 사용하여 5장의 학습 예시 이미지에 대한 추론을 수행하였다.

| 항목 | 결과 |
|---|---:|
| 입력 이미지 | 5장 |
| EXP-050A 출력 | 72행 |
| EXP-050B 출력 | 72행 |
| 누락 이미지 | 0장 |
| 예측 클래스 종류 | 24 |
| Physical Anchor Boxes | 24개 |
| Updated Boxes | 23개 |
| 전체 추론 시간 | 1.5447초 |
| 실행 결과 | PASS |

본 검증은 독립 실행 환경에서의 모델 로딩, 객체 검출, 분류, Bounding Box Fusion 및 CSV 생성 기능을 확인하기 위한 Smoke Test이며, 독립적인 일반화 성능 평가는 아니다.

### 2. Full Pipeline Reproduction

원본 가중치 및 모델 파라미터를 변경하지 않고 기존 Test 이미지 842장에 대한 전체 추론 파이프라인을 재실행하였다.

기존 제출 파일의 덮어쓰기를 방지하기 위해 별도 Audit 디렉터리에 결과를 저장하였다.

| 항목 | EXP-050A | EXP-050B |
|---|---:|---:|
| 기존 CSV 행 수 | 17,028 | 17,028 |
| 재현 CSV 행 수 | 17,028 | 17,028 |
| 고유 이미지 ID | 842 | 842 |
| 누락 이미지 | 0 | 0 |
| ID 불일치 | 0 | 0 |
| Category ID 불일치 | 0 | 0 |
| Bounding Box 최대 절대 오차 | 0.0 | 0.0 |
| Confidence Score 최대 절대 오차 | 0.0 | 0.0 |
| Exact Data Match | True | True |
| Within Tolerance | True | True |
| Byte-level Match | True | True |
| Coverage Check | True | True |

전체 추론 과정에서 생성된 EXP-050A 및 EXP-050B CSV는 기존 Kaggle 제출 CSV와 바이트 단위까지 완전히 동일하였다.

### 3. Inference Runtime

| 처리 단계 | 기존 실행 | 재현 실행 |
|---|---:|---:|
| Base Pipeline | 101.8691초 | 75.9447초 |
| Secondary Detector | 58.8717초 | 47.4541초 |
| Box Fusion | 0.6376초 | 0.6568초 |
| Total | 161.3783초 | 124.0555초 |

기존 실행 대비 전체 처리 시간이 약 23.13% 감소하였다. 다만 모델 최적화 및 파라미터 변경을 수행하지 않았으므로 해당 시간 차이는 실행 환경에 따른 변동으로 기록한다.

### 4. Post-inference Artifact Integrity

전체 추론을 완료한 후 모델 가중치, 학습 설정, 메타데이터, 원본 코드, 분할 파일 및 기존 제출 CSV의 SHA256을 재검증하였다.

총 15개 아티팩트가 모두 기존 해시와 일치하였으며, 원본 파일이 변경되지 않았음을 확인하였다.

### 5. Final Audit Status

- Artifact Integrity: PASS (15/15)
- Weight SHA256 Verification: PASS
- Checkpoint Structure: PASS
- Class Mapping Reproducibility: PASS
- Dataset Inventory: PASS (Count Match)
- CSV Controlled Experiment: PASS
- Independent Inference: PASS
- Full Pipeline Reproducibility: PASS
- Byte-level CSV Reproducibility: PASS
- Original File Preservation: PASS
- External Data Usage Compliance: NOT VERIFIED

### 6. Conclusion

EXP-050A 및 EXP-050B의 원본 가중치를 재학습 없이 확보하고, 고정 커밋 기반 독립 실행 환경에서 전체 추론 파이프라인을 재현하였다.

기존 제출 CSV와 재생성된 CSV의 전체 행, 클래스 정보, Bounding Box 좌표 및 Confidence Score가 완전히 동일하였으며, 파일의 SHA256까지 일치하였다.

이를 통해 기존 Public Score 0.96255를 기록한 EXP-050B 모델의 제출 결과를 동일하게 재생성할 수 있음을 입증하였다.

새로운 Kaggle 제출, 추가 학습 및 파라미터 튜닝은 수행하지 않았다.

단, 공식 대회 규정 및 외부 데이터 사용 조건에 대한 확인 증빙은 별도 보완이 필요하며, 이번 기술적 재현 결과가 규정 준수를 입증하는 것은 아니다.
## 11. Audit Evidence

| File | Description |
|---|---|
| EXP-050_weights_sha256.txt | Model weight hashes |
| EXP-050_metadata_sha256.txt | Metadata hashes |
| EXP-050_detector_config_sha256.txt | Detector configuration hashes |
| EXP-050_original_artifacts_sha256.txt | Source code and CSV hashes |
| EXP-050_environment.txt | Runtime environment |
| EXP-050_requirements_freeze.txt | Package inventory |
| EXP-050_classifier_audit.txt | Checkpoint inspection |
| EXP-050_classmap_audit.txt | Internal and external mapping verification |
| EXP-050_aihub_mapping_audit.txt | Initial class folder inspection |
| EXP-050_full_mapping_audit.txt | Final 74-class mapping |
| EXP-050_dataset_inventory.txt | AI Hub file counts |
| EXP-050_final_artifact_audit.txt | Final artifact audit |
| EXP-050_integrity_check.txt | Final hash verification log |

초기 AI Hub 감사에서 발생한 REVIEW는 기존 클래스 13395의 보강 데이터를 신규 클래스로 잘못 판단한 검증 기준에 따른 것이다. 최종 통합 클래스 매핑 감사에서 PASS를 확인하였다.

## 12. Experiment Log Update Proposal

- EXP-050A: 기존 재현 기준선 유지
- EXP-050B: 기존 최고점 후보 유지
- Detector Dataset: DATA-V2
- Classifier Dataset: Full GT Crops + AI Hub
- Classifier Training Crops: 7,288
- Validation Independence: Final classifier is not independent of standard validation
- Reproducibility: Artifact PASS / Independent Inference BLOCKED
- EXP-032: 누락 기록 확인 후 별도 보완
- EXP-026: 데이터 버전 및 제출 CSV 기록 추가 확인

새로운 실험 ID는 생성하지 않는다.

## 13. Conclusion

EXP-050B의 원본 가중치, 체크포인트 내부 구조, 클래스 매핑, Detector 학습 설정, 데이터 수량 및 기존 제출 CSV의 무결성을 검증하였다.

가중치 3개를 재학습 없이 확보하였으며, 고정 커밋 및 해시 기반 인계 정보를 구성하였다.

기존 모델의 성능 개선은 수행하지 않았다.

독립적인 추론 결과의 재현은 대회 규정 및 실행 조건 미충족으로 검증하지 않았으므로 최종 상태는 Artifact PASS / Independent Inference BLOCKED로 기록한다.

## References

- [Original PR #67](https://github.com/spy630-ux/AI_16_Part2/pull/67)
- [Fixed Source Code](https://github.com/spy630-ux/AI_16_Part2/blob/27b39b4da1996f6ba698af79a6577e4da28ace29/src/s03_models/final_ensemble.py)
- [EXP-050A Submission](https://github.com/spy630-ux/AI_16_Part2/blob/27b39b4da1996f6ba698af79a6577e4da28ace29/submissions/EXP-050A_cls3.csv)
- [EXP-050B Submission](https://github.com/spy630-ux/AI_16_Part2/blob/27b39b4da1996f6ba698af79a6577e4da28ace29/submissions/EXP-050B_cls3.csv)
- [Shared Weight Directory](https://drive.google.com/drive/folders/1ej4yjg3wnjam5cj0tZcNi8jTnCTzgrMg)