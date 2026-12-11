# DATA-V1 — 초기 표준 분할

[Git 태그](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V1) · 기준 커밋 `b7e3762`

## 데이터 구성

| 항목 | 수량 |
|---|---:|
| 실제 train 이미지 | 187장 |
| 실제 val 이미지 | 34장 |
| 제외 이미지 | 11장 |
| 클래스 매핑 | 56종 |
| 합성 데이터 | 별도 관리 |

클래스 매핑 56종은 전체 라벨 체계이며, 개별 분할에 모든 클래스가 포함된다는 의미가 아닙니다.

## 변경 사항

- 원본 라벨 정제 및 조합 단위 train/val 분할의 초기 기준.
- `convert_labels.py`에 원본 이미지 너비를 초과한 bbox x 좌표 오타 1건을 수정하는 규칙이 포함되어 있습니다.
- 라벨 누락·중복 bbox 등으로 제외된 이미지 11장을 유지합니다.

## 검수 및 제한

- 태그의 train 187장·val 34장 파일명 중복 및 교집합 0을 확인했습니다.
- 제외 목록의 라벨 오류는 DATA-V2에서 일부 복구했습니다.
- 실제 이미지와 정제된 COCO/YOLO 결과의 전수 검수 및 파일 해시 검증은 이번 문서 작업 범위가 아닙니다.

## 버전 재현 자료

| 파일 | 역할 |
|---|---|
| [train.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V1/splits/train.txt) | 학습 이미지 목록 |
| [val.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V1/splits/val.txt) | 표준 검증 이미지 목록 |
| [val_ids.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V1/splits/val_ids.txt) | 검증 이미지 ID |
| [excluded.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V1/splits/excluded.txt) | 제외 목록 및 사유 |
| [class_map.csv](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V1/splits/class_map.csv) | 클래스 매핑 |
| [convert_labels.py](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V1/src/convert_labels.py) | 해당 버전 라벨 정제 코드 |

실제 데이터는 팀 공유 Drive에 보관합니다. Git 태그에는 분할 목록과 코드가 있으며, 역사적 버전 재현 시 해당 태그의 실행 경로와 보정 규칙을 사용합니다.

## 관련 실험

EXP-001~008, EXP-010~011, EXP-017~020, EXP-101~103, EXP-201 (현재 실험 로그의 DATA-V1 표기 기준). EXP-009는 DATA-V1에 별도 합성을 추가한 실험이며, EXP-021은 DATA-V1+V3를 사용한 기록입니다.

[실험 로그](../../experiments/log.csv) · [데이터 버전 목록](../README.md)
