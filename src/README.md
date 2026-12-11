# 소스 코드 실행 단계

저장소 루트에서 실행합니다. `sNN_` 접두어는 GitHub 탐색 순서와 Python import 호환성을 함께 고려한 이름입니다.

| 단계 | 폴더 | 역할 |
|---|---|---|
| 01 | [s01_data](s01_data/) | 데이터 다운로드·라벨 정제·분할 |
| 02 | [s02_data_aug](s02_data_aug/) | crop·mask·합성·검수·패키징 |
| 03 | [s03_models](s03_models/) | 모델 정의·학습 |
| 04 | [s04_evaluation](s04_evaluation/) | mAP 평가·시각화 |
| 05 | [s05_inference](s05_inference/) | 예측·후처리·Kaggle 제출 |
| 06 | [s06_deployment](s06_deployment/) | ONNX 변환 |
| 07 | [s07_drug_db](s07_drug_db/) | 의약품 사전 수집·가공·조회 |

의약품 사전은 학습 단계와 독립적으로도 사용합니다. 번호는 탐색 순서이며 모든 실행의 필수 순서를 의미하지 않습니다.

- 실제 데이터는 루트 `data/`, 표준 분할은 [splits/](../splits/), 데이터 버전 기록은 [datasets/](../datasets/)에 둡니다.
- 새 Python 파일명은 기능 중심 snake_case를 사용합니다.
- 경로 변경 시 기존 실행 명령과 import, 동적 파일 로딩을 함께 수정합니다.
- [경로 이전 안내](../docs/repository-structure.md) · [팀 협업 규칙](../CONTRIBUTING.md)
