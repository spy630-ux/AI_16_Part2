# 데이터 버전 (Datasets)

알약 탐지 프로젝트의 데이터 버전, 구성 및 검수 기록을 정리한 인덱스입니다. 실제 이미지·라벨 ZIP과 학습 가중치는 팀 공유 Drive에 보관하며, GitHub는 버전 명세와 재현성 정보만 관리합니다.

## 버전 목록

| 버전 | 실제 train | 실제 val | 실제 제외 | 합성 train / val | 상세 |
|---|---:|---:|---:|---:|---|
| [DATA-V1](DATA-V1/) | 187 | 34 | 11 | — | 초기 표준 분할 · [태그](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V1) |
| [DATA-V2](DATA-V2/) | 196 | 34 | 2 | — | 누락·중복 라벨 복구 · [태그](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V2) |
| [DATA-V2.1](DATA-V2.1/) | 196 | 34 | 2 | — | 바운딩 박스 정밀 보정 · [태그](https://github.com/spy630-ux/AI_16_Part2/tree/DATA-V2.1) |
| [DATA-V3-AUG150](DATA-V3-AUG150/) | DATA-V2.1 별도 참조 | 표준 34장 유지 | — | 1,996 / 499 | 합성 56종, 클래스별 객체 150개 |

> DATA-V3-AUG150은 합성 데이터 확장 패키지입니다. 등록과 학습 사용 승인은 별개이며, 기존 실제 검증 데이터 34장을 합성 val로 대체하지 않습니다.

## 관리 기준

- 각 버전 폴더의 README에 데이터 구성, 변경 이력, 검수 상태, 재현 기준 및 관련 실험을 기록합니다.
- 과거 Git 태그와 원본 분할·라벨 보정 규칙을 유지합니다. 현재 `splits/`와 과거 태그의 목록을 혼동하지 않습니다.
- 실제 데이터 ZIP, 원본 이미지 및 학습 산출물은 기존 배포 위치에 유지합니다.
- 새 버전 등록 시 데이터 카드와 이 인덱스를 함께 갱신하고, 합성 데이터의 검수 및 승인 상태를 명시합니다.

## DATA-V3-AUG150

- [데이터 구성 및 검수 현황](DATA-V3-AUG150/README.md)
- [패키징 보고서 요약](DATA-V3-AUG150/package_report_snapshot.json)
- [패키지 SHA256](DATA-V3-AUG150/SHA256SUMS.txt)
- [crop·mask 검수 원본](DATA-V3-AUG150/qc/)
- [증강 및 패키징 코드](../src/s02_data_aug/)

기존 패키징 보고서 기준: 합성 2,495장, 객체 8,400개, 56개 클래스. 무결성은 패키저 보고값 PASS이며 육안 검수 및 학습 사용 승인은 미완료입니다.

## 관련 경로

| 경로 | 역할 |
|---|---|
| [src/s01_data/](../src/s01_data/) | 데이터 다운로드·라벨 정제·분할 |
| [src/s02_data_aug/](../src/s02_data_aug/) | 증강·합성·검수·패키징 코드 |
| [splits/](../splits/) | 표준 분할 및 클래스 매핑 |
| [experiments/](../experiments/) | 데이터 버전별 실험 기록 |

데이터 다운로드 및 실행 방법은 [프로젝트 README](../README.md)를 참고하세요.
