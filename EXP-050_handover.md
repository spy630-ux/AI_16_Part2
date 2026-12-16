# EXP-050A/B 원본 아티팩트 감사 및 인계 기록

- 작성일: 2026-12-16
- 상태: 부분 검증 / 원본 가중치 및 CSV 본문 미확보
- 후보: EXP-050B (Public 0.96255), 기준: EXP-050A (0.96029)
- 고정 커밋: `27b39b4da1996f6ba698af79a6577e4da28ace29`

## 확인 결과
PR #67은 2026-12-15 main 병합. 1:1 IoU 0.85 매칭, 좌표 평균 가중치 [1,1], 분류 및 score 유지. PR 보고 기준 842장, 17,028행, 물리 박스 5,676개 중 3,871개 결합(68.20%). GitHub에서 두 CSV 각각 헤더 포함 17,029줄 확인. 행별 실제 대조는 미수행.

| 파일 | SHA256 | 상태 |
|---|---|---|
| runs/EXP-038-CLASS-AGNOSTIC-V2/weights/best.pt | 미확보 | 코드 경로 확인 |
| runs/EXP-043-AP95-FINETUNE/weights/epoch15.pt | 미확보 | 코드 경로 확인 |
| runs/EXP-050/resnet18_74cls.pt | 미확보 | 코드 경로 확인 |

## 데이터 및 분류기
Detector DATA-V2(196/34 분할 기록); 제출용 Classifier 전체 GT crops + AI Hub `data/ood18_crops_color`, 74 classes, 224, seed 42, 25 epochs, 예상 학습 crops 7,288. 실제 구성 및 외부 데이터 사용 승인 미확인. 제출용 분류기의 학습 범위에 표준 val이 포함된다는 업무 기록에 따라 해당 val을 독립 평가에 사용하지 않는다. 검증용 가중치는 별도 확보한다. DATA-V1/V2 매핑 및 AI Hub 18종 매핑 실물 확인 필요. 체크포인트 config의 class_map과 런타임 Y2CAT, class_map.json 일치 여부 검증 필요.

## 실행 절차
기존 브랜치 및 CSV를 보존하기 위해 별도 worktree에서 실행한다. 아래 명령은 로컬 저장소에서 실행하며, 경로는 환경에 맞게 수정한다.

```bash
git worktree add --detach ../health-eat-audit-050 27b39b4da1996f6ba698af79a6577e4da28ace29
cd ../health-eat-audit-050
# 원본 가중치/데이터를 위 지정 경로로 복사 (원본 보존)
python /path/to/audit_exp050.py . > ../EXP-050_audit.json
```

감사 JSON에 해시, 파일 크기, git 상태, Python 및 패키지 버전, CSV 비교 결과가 기록된다. 현재 환경의 네트워크 DNS 실패로 clone 및 원본 다운로드 불가. 스크립트 실행 결과는 아직 실제 프로젝트 데이터로 검증되지 않음.

## Smoke test
원본 CLI는 train/test 모드만 지원하고 test는 고정 경로에 CSV를 저장한다. 원본에서 바로 실행하지 않는다. 규정 및 외부 데이터 승인, 신뢰된 원본 가중치, 매핑, 독립 예시 3~5장 확보 후 별도 worktree에서 입력 이미지 목록만 제한하는 복제 스크립트를 작성하고 변경 diff를 보존한다. 동일 샘플 2회 실행, 이미지 ID/클래스/score/좌표 및 허용 오차 기록. 표준 val 점수로 해석하지 않는다. 실제 실행 차단: 가중치와 예시 미확보, 규정 미확인.

전체 실행 명령은 `python src/s03_models/final_ensemble.py test` (격리 작업공간에서만, 규정 승인 후). train 모드는 실행하지 않는다. 원본 CSV와 summary 덮어쓰기 위험이 있다.

## 정정 제안
EXP-032 누락, EXP-026 데이터 표기, 제출 CSV 누락은 log.csv 및 원본 기록 대조 후 별도 PR에서 수정한다. 확인 전 임의 ID/수치 수정 금지. 기존 EXP-050A/B 점수 유지. 실제 SHA256 및 독립 실행 로그 확보 시 본 문서 갱신.

## 근거
- https://github.com/spy630-ux/AI_16_Part2/pull/67
- https://github.com/spy630-ux/AI_16_Part2/blob/27b39b4da1996f6ba698af79a6577e4da28ace29/src/s03_models/final_ensemble.py
- https://github.com/spy630-ux/AI_16_Part2/blob/27b39b4da1996f6ba698af79a6577e4da28ace29/submissions/EXP-050A_cls3.csv
- https://github.com/spy630-ux/AI_16_Part2/blob/27b39b4da1996f6ba698af79a6577e4da28ace29/submissions/EXP-050B_cls3.csv
- https://drive.google.com/drive/folders/1ej4yjg3wnjam5cj0tZcNi8jTnCTzgrMg
