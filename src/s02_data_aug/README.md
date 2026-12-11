# 데이터 증강 · 합성 · 품질 검수

기존 DATA-V3의 Python 21개를 역할별로 정리했습니다. 파일명과 생성 알고리즘은 유지하며 폴더 이동에 필요한 import만 수정합니다. 20개 원본 첨부 스크립트와 기존 구형 합성 코드 1개를 모두 보존합니다.

## 단계별 구성

| 폴더 | 파일 및 역할 |
|---|---|
| [s01_crops](s01_crops/) | crop 준비 및 원본 검사(prepare_pill_crops, audit_pill_crops_v1), AI Hub 실제 이미지 crop(aihub_crops) |
| [s02_masks](s02_masks/) | 기존 mask 유틸리티와 SAM 기반 mask 생성 |
| [s03_quality_control](s03_quality_control/) | crop·mask·학습 입력·최종 표본 QC |
| [s04_generation](s04_generation/) | full V3 생성, AUG150 준비·생성·재개 |
| [s05_packaging](s05_packaging/) | 최종 데이터 검증 및 ZIP 패키징 |
| [common](common/) | 최신 V3에서 사용하는 Pilot v1.1 및 v3 공용 모듈(이름 유지) |
| [legacy](legacy/) | 과거 Pilot v1/v2 및 초기 단순 합성 코드(보존 전용) |

`common/`의 Pilot 스크립트와 `s02_masks/prepare_pill_masks.py`, `s04_generation/make_pill_synthetic_full_v3.py`는 기존 V3의 의존 코드이므로 삭제하지 않습니다. QC 단계는 생성 전후에 모두 사용합니다.

## 실행 환경

Python 3.10+ 환경에서 루트의 [requirements-augmentation.txt](../../requirements-augmentation.txt)를 사용합니다. SciPy 1.9 이상이 필요하며 별도로 기존 원 작업 환경의 SAM 1(segment_anything) 설치 버전과 체크포인트를 준비해야 합니다. 정확한 버전은 원 환경 확인 후 고정합니다.

모든 명령은 저장소 루트에서 실행합니다. `data/`, `external_data/`, `splits/` 및 QC 파일 위치는 기존과 동일합니다.

```bash
python -m src.s02_data_aug.s04_generation.prepare_pill_aug150 --help
python -m src.s02_data_aug.s04_generation.make_pill_synthetic_aug150 --help
python -m src.s02_data_aug.s05_packaging.package_data_v3_aug150 --help
```

기존 생성 산출물과 사전 검증 입력이 갖춰진 경우에만 아래 읽기 전용 패키지 검사를 실행합니다.

```bash
python -c "from pathlib import Path; import shutil; [shutil.copy2(p, Path.cwd()/p.name) for p in Path('datasets/DATA-V3-AUG150/qc').glob('*.csv') if not (Path.cwd()/p.name).exists()]"
python -m src.s02_data_aug.s05_packaging.package_data_v3_aug150
# 새 output 경로에만 패키지 생성 (검수 승인 및 업로드와 별개)
# python -m src.s02_data_aug.s05_packaging.package_data_v3_aug150 --build
```

기존 루트 QC CSV를 덮어쓰지 않습니다. 원 작업 환경의 파일 해시와 입력 목록을 확인합니다.

## 품질 및 재현성 주의사항

- `legacy/make_synthetic.py`는 타원형 마스크, 회전 캔버스 기반 bbox, 원본 이미지 폴더에 출력, JSON 덮어쓰기 방지 부족으로 신규 데이터 생성에 사용하지 않는 것을 권장합니다. 기존 V3 스크립트의 품질 문제로 단정하지 않습니다.
- V3의 생성 코드에는 고정 데이터 분할·해시와 원천 그룹 격리 검사가 있으며 이번 구조 변경에서 보존합니다.
- 원본/합성 이미지, `external_data/synthetic/training_preflight_v3.json`, leakage screen 결과, crop/mask manifest, SAM checkpoint, 생성 계획·중단 산출물 및 최종 표본 review CSV는 저장소에 없습니다. 원 작업 환경에서 제공해야 합니다.
- 이전 로컬 작업의 별도 crop 버전, `prepare_pill_masks_sam.py`, `screen_aihub_leakage.py`는 추가 확인이 필요합니다.
- [DATA-V3 데이터 카드](../../datasets/DATA-V3-AUG150/README.md)의 검수·승인 상태를 참고합니다. 파일 무결성 PASS는 품질 승인과 동일하지 않습니다.
- V4 생성은 별도 버전으로 개발하며 기존 V3 패키지·검수 기록·해시는 변경하지 않습니다.

## AI Hub 외부 이미지 추출 (EXP-022)

[실험 문서](../../experiments/aihub_ood_classes.md)의 원천 ZIP 및 라벨을 준비하고 다음 명령을 사용합니다. 이 기능은 기존 V3 합성 알고리즘과 별개입니다.

```bash
python src/s02_data_aug/s01_crops/aihub_crops.py --ts "<원천 ZIP 폴더>" --tl data/aihub_labels --out data/aihub_crops
```
