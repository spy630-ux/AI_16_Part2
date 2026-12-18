# EXP-068 독립 검증 증빙

기존 PR #75의 최종 검토용 자료. 분석 자체의 결론과 제한 사항은 [상위 독립 검증 문서](../exp068_independent_dup_audit.md)를 참고한다.

| 파일 | 출처 / 내용 |
| --- | --- |
| PHASE5_FINAL_REPORT.md | 첨부 최종 보고서의 문구 정정본 |
| PRESENTATION_SUMMARY.md | 첨부 발표 요약의 문구 정정본 |
| human_judgments.csv | 제공된 사람 판정 원본(50행, 수정하지 않음) |
| phase4_visual_judgments.csv | 제공된 AI 판정 원본(300행, 수정하지 않음) |
| README.md | 이번 PR 검토에서 작성한 증빙 인덱스 |

## CSV 검증

두 CSV는 원본 파일 바이트를 유지하여 추가한다. 연결 키: split, comp, combo. 고유 키 50/300, 사람 50/50 연결, 누락 판정 0. 42/50 일치, κ=0.7293640054. Train 20/25 κ=0.6355685, Val 22/25 κ=0.8071979. 불일치 pair ID: 7, 12, 31, 80, 155, 240, 286, 295. 해밍거리 0은 양측 B 5·C 2(67, 91)로 일치한다. 정확한 원본 SHA256:

- `human_judgments.csv`: `8c18d292b84284cccbeedf3346b0cee2609ecadf3e64e4efa146a327b464006a` (10631 bytes)
- `phase4_visual_judgments.csv`: `2e45a2cd87ff13917dae711936ea053948b2be29c336f78d527cce86d8db754f` (93051 bytes)

재현 방법: 표준 CSV reader로 두 파일의 (split, comp, combo)를 키로 일대일 join하고 A–E 혼동행렬 및 일치율, κ=(관측일치율−기대일치율)/(1−기대일치율)를 계산한다. AI CSV의 순위 열 및 Val nn1 구분 열은 비어 있어 순위 및 Val nn1 부분 집계는 보고서에 의존한다. 실제 사진 판정 내용은 전체 재검증하지 않았다.

## 미포함 및 미확보

- PHASE4B_REPORT.md, SAMPLE50_CRITERIA.md, PHASE3_REPORT.md, human_judgments.json, 원본 EXP-068 train_combo.txt/train_base.txt 및 전체 비교 매트릭스: 원문/원본 미확보. 경로/수치는 로컬 보고에 근거하며 임의 파일을 만들지 않았다.
- AI Hub 원천·라벨·발표 이미지 5쌍: 재배포 허용 범위 미확인으로 업로드 제외. 발표 이미지는 로컬 phase5_present/에 있다고 보고됐다.
- 검수 UI 및 분석 스크립트: 미확보 및 이번 문서 반영 범위 밖. Phase 2~3 재실행 및 모델 학습은 하지 않았다.

보고서의 'PASS'는 제공된 비교 기록, CSV 및 문서 검토에 대한 범위 한정 판정이다. 대회 규정 준수, 모든 누수 경로 부재 또는 Public 1.0의 원인을 확정하지 않는다.
