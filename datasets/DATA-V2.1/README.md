# DATA-V2.1 — 바운딩 박스 정밀 보정

[Git 태그](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V2.1) · 기준 커밋 `d08a7cf`

## 데이터 구성

| 항목 | 수량 |
|---|---:|
| 실제 train 이미지 | 196장 |
| 실제 val 이미지 | 34장 |
| 제외 이미지 | 2장 |
| 클래스 매핑 | 56종 |
| 합성 데이터 | 별도 관리 |

클래스 매핑 56종은 전체 라벨 체계이며, 개별 분할에 모든 클래스가 포함된다는 의미가 아닙니다.

## 변경 사항

- [DATA-V2](../DATA-V2/)와 train, val, val ID, 제외 목록, 클래스 매핑 5개 파일이 모두 동일합니다.
- `convert_labels.py`의 bbox 기존 수정 항목 1건 및 누락 추가 항목 2건을 같은 약품의 원본 평균 크기를 기준으로 조정했습니다.
- Kaggle 다운로드를 라벨 변환 코드에서 분리한 `download_data.py`가 추가되었습니다.
- 실제 학습 이미지 수는 196장, 표준 검증 이미지는 34장으로 유지됩니다.

## 검수 및 제한

- 태그의 train 196장·val 34장 파일명 중복 및 교집합 0을 확인했습니다.
- DATA-V2와 분할·클래스 매핑 파일 5개의 내용이 동일함을 확인했습니다.
- 바운딩 박스 재보정 3건은 태그의 소스 변경을 통해 확인했습니다. 실제 이미지·라벨의 전수 육안 검수 및 ZIP 해시 검증은 이번 문서 작업 범위가 아닙니다.

## 조합 단위 교차 검증 (PR #49)

[분류기 교차 검증 PR](https://github.com/spy630-ux/AI_16_Part2/pull/49)의 보고 결과입니다. DATA-V2.1 자체의 라벨이나 split을 수정한 작업은 아닙니다.

| 지표 | 사진 단위 | 조합 단위 |
|---|---:|---:|
| 전체 분류 정확도 | 0.986 | 0.908 |
| 학습에 있던 종류만 | 0.990 | 0.990 |
| 학습에 없던 종류의 객체 수 | 3 | 63 |

동일 조합의 각도별 사진을 같은 fold로 묶는 방식에서 전체 정확도가 하락했지만, 학습에 있던 종류만의 정확도는 동일하다는 보고입니다. 해당 결과는 분류 정확도이며 대회 탐지 mAP 또는 Kaggle 점수가 아닙니다. train 라벨 오류 2건(3박스)도 발견됐다고 보고되었으나, PR #49 당시에는 라벨을 수정하지 않았습니다. 이후 PR #54가 최신 변환 코드에서 해당 2건(3박스)을 보정했습니다. DATA-V2.1 태그 자체는 그대로입니다.

```bash
python src/s03_models/pill_cls.py cv
python src/s03_models/pill_cls.py cv --group
```

[분류기 코드](../../src/s03_models/pill_cls.py) · 실제 데이터를 사용한 독립 재실행은 미실시.

## 버전 재현 자료

| 파일 | 역할 |
|---|---|
| [train.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2.1/splits/train.txt) | 학습 이미지 목록 |
| [val.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2.1/splits/val.txt) | 표준 검증 이미지 목록 |
| [val_ids.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2.1/splits/val_ids.txt) | 검증 이미지 ID |
| [excluded.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2.1/splits/excluded.txt) | 제외 목록 및 사유 |
| [class_map.csv](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2.1/splits/class_map.csv) | 클래스 매핑 |
| [convert_labels.py](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2.1/src/convert_labels.py) | 해당 버전 라벨 정제 코드 |

실제 데이터는 팀 공유 Drive에 보관합니다. Git 태그에는 분할 목록과 코드가 있으며, 역사적 버전 재현 시 해당 태그의 실행 경로와 보정 규칙을 사용합니다.

## 관련 실험

EXP-104, EXP-105, EXP-202, EXP-203은 DATA-V2.1과 DATA-V3-AUG150을 결합한 실험으로 기록되어 있습니다. EXP-203에는 식약처 낱알 사진 56종 102장도 추가되었습니다.

[실험 로그](../../experiments/log.csv) · [데이터 버전 목록](../README.md)

### EXP-022 후속 보정 및 클래스 확장

[PR #54 실험 문서](../../experiments/aihub_ood_classes.md): DATA-V2.1 기반 최신 변환 코드의 3박스 보정 및 AI Hub 단일 10종 추가. 분류기만 66종으로 확장하며 표준 splits/ 클래스 매핑 56종은 그대로 유지합니다. 기존 V2.1 재현에는 태그의 코드와 데이터를 사용합니다.
