# 표준 데이터 분할 및 클래스 매핑

모든 모델의 공통 기준입니다. DATA-V3의 합성 데이터 분할과 별개로 유지합니다.

| 파일 | 역할 | 현재 기준 |
|---|---|---:|
| [class_map.csv](class_map.csv) | YOLO ID(0부터), SSD 레이블(1부터), COCO category_id, 식약처 품목번호(item_seq), 약품명 대응표 | 56종 |
| [train.txt](train.txt) | 실제 학습 이미지 파일명 | 196장 |
| [val.txt](val.txt) | 실제 검증 이미지 파일명 | 34장 |
| [val_ids.txt](val_ids.txt) | 평가용 실제 검증 이미지 ID | 34개 |
| [excluded.txt](excluded.txt) | 제외 파일명과 사유(탭 구분) | 2장 |

- 학습과 검증 목록은 파일명 및 알약 조합 그룹이 겹치지 않도록 고정합니다.
- 실제 검증 34장은 모든 실험의 비교 기준입니다. 합성 val 결과는 별도로 기록합니다.
- 루트 `splits/`는 Git 관리 기준 목록이며, `data/splits/`는 로컬에서 생성하는 COCO JSON 등 실행 산출물입니다.
- 클래스 매핑이나 분할을 변경하려면 새 데이터 버전, 변경 근거, 기존 실험과의 비교 가능성, 팀 리뷰를 먼저 확보합니다.

## 관련 실행 코드

- [데이터 라벨 변환](../src/s01_data/convert_labels.py)
- [COCO 분할 생성](../src/s01_data/make_coco_splits.py)
- [표준 검증 평가](../src/s04_evaluation/evaluate.py)
