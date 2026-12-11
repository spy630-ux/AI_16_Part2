# 프로젝트 리소스

실행 코드가 아닌 의약품 정보 자료와 GitHub 문서용 시각 리소스를 관리합니다. Android 앱의 번들 리소스와는 별개입니다.

## 01. 의약품 데이터베이스

| 파일 | 역할 |
|---|---|
| [drug_dict.sqlite.gz](01_drug_db/drug_dict.sqlite.gz) | 식약처 의약품 SQLite 사전 압축본 |
| [drug_full_dictionary.json](01_drug_db/drug_full_dictionary.json) | 대회 대상 56종 의약품 정보 사전 |

관련 생성 코드와 실행 방법은 [src/s07_drug_db/](../src/s07_drug_db/)를 참고합니다.

## 02. 팀 현황판

| 파일 | 역할 |
|---|---|
| [overview.webp](02_notices/overview.webp) | 오늘의 우선순위 |
| [roadmap.webp](02_notices/roadmap.webp) | 팀 작업 진행도 |
| [experiment-status.webp](02_notices/experiment-status.webp) | 검증 및 다음 단계 |
| [today-button.svg](02_notices/today-button.svg) | README에서 오늘의 팀 현황으로 이동하는 버튼 |

현황판을 갱신할 때는 동일 파일명으로 이미지 내용만 교체합니다. [NOTI_TODAY.md](../NOTI_TODAY.md)와 [README.md](../README.md)의 참조 경로를 유지합니다.

## 관리 기준

- 원본 학습 이미지와 모델 체크포인트는 루트 `assets/`에 추가하지 않습니다.
- [Android 앱 리소스](https://github.com/spy630-ux/AI_16_Part2/tree/feat/android-app/android/app/src/main/assets)는 앱에 포함되는 별도 파일입니다. 루트 의약품 사전을 옮기더라도 앱 리소스는 자동 변경되지 않습니다.
