# DATA-V2 — 누락·중복 라벨 복구

[Git 태그](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V2) · 기준 커밋 `bf23dfc`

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

- [DATA-V1](../DATA-V1/) 대비 누락 bbox 7건 추가, 중복 bbox 좌표 2건 수정.
- 제외 목록 11장 중 9장을 학습 목록으로 복구: train 187 → 196장.
- 표준 val 34장, val ID 목록, 56종 클래스 매핑은 V1과 동일합니다.
- 남은 2장은 라벨 오류가 있는 검증 조합으로 유지합니다.

## 검수 및 제한

- 태그의 train 196장·val 34장 파일명 중복 및 교집합 0을 확인했습니다.
- V1 대비 train 파일명 9개 추가, 제외 파일명 9개 감소를 확인했습니다.
- 남은 제외 목록 2장은 별도 사유와 함께 기록되어 있습니다. 실제 이미지의 전체 육안 검수와 ZIP 해시 검증은 이번 문서 작업 범위가 아닙니다.

## 버전 재현 자료

| 파일 | 역할 |
|---|---|
| [train.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2/splits/train.txt) | 학습 이미지 목록 |
| [val.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2/splits/val.txt) | 표준 검증 이미지 목록 |
| [val_ids.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2/splits/val_ids.txt) | 검증 이미지 ID |
| [excluded.txt](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2/splits/excluded.txt) | 제외 목록 및 사유 |
| [class_map.csv](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2/splits/class_map.csv) | 클래스 매핑 |
| [convert_labels.py](https://github.com/spy630-ux/AI_16_Part2/blob/DATA-V2/src/convert_labels.py) | 해당 버전 라벨 정제 코드 |

실제 데이터는 팀 공유 Drive에 보관합니다. Git 태그에는 분할 목록과 코드가 있으며, 역사적 버전 재현 시 해당 태그의 실행 경로와 보정 규칙을 사용합니다.

## 관련 실험

EXP-015, EXP-016 (현재 실험 로그의 DATA-V2 표기 기준).

[실험 로그](../../experiments/log.csv) · [데이터 버전 목록](../README.md)
