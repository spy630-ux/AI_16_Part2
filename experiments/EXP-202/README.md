# EXP-202 Faster R-CNN v3 박스 모델 (1클래스)

- 날짜: 2026-12-11
- 담당: 박삼호 (Model Architect)
- 기준: EXP-201 (Faster R-CNN v2), 비교 기준 제출: EXP-105
- 코드: [`src/s03_models/train_frcnn_v3.py`](../../src/s03_models/train_frcnn_v3.py), 제출 파일: [`src/s05_inference/make_submission_exp203.py`](../../src/s05_inference/make_submission_exp203.py)

## 바꾼 것
알약의 위치만 찾는 1클래스 검출기(fasterrcnn_mobilenet_v3_large_fpn)를 따로 학습하고, 종류는 다른 모델이 정한다. 박스 정확도(IoU 0.75~0.95)와 종류 판정을 나눠서 각각 개선하려는 목적이다.

## 학습 조건
- 데이터: DATA_V3 (실제 train 196장 + 합성 1,996장 = 2,192장, 박스 7,380개), 검증은 실제 val 34장
- 원본 Colab 코드에서 고친 점
  - 앵커 인자 중복으로 모델 생성이 멈추던 오류 수정 (사전학습 모델 생성 후 앵커와 RPN 헤드만 교체)
  - 증강: 180도 자유 회전, 원근, 렌즈 왜곡은 박스를 헐겁게 만들어 제거. 뒤집기, 90도 회전, 15도 이내 회전, 색, 노이즈만 사용
  - best 기준: recall@0.5 대신 실제 val mAP75-95(클래스 무관, `src/s04_evaluation/evaluate.py`)
- 60에폭, batch 4, AdamW + warmup/cosine, 시드 42

## 결과
- 실제 val 클래스 무관 mAP75-95: 최고 0.9787 (ep 52, 최종 값 확인 필요)
- 실제 val 클래스 구분 mAP75-95 (대회 지표, 종류는 EXP-104 SSD)

| 방식 | val | 박스 |
|---|---|---|
| A EXP-104 SSD 단독 (기준) | 0.8262 | 105 |
| B FRCNN 박스 + SSD 클래스 | **0.9600** | 105 |
| C B + 점수 FRCNN x 클래스 | 0.9602 | 105 |
| D C + 2등 클래스 보험 | 0.9708 | 205 |
| E C + 점수 0.05, 최대 15개 | 0.9602 | 105 |
| F E + 2등 클래스 보험 | 0.9708 | 205 |

- 박스만 바꿔도 +0.134. EXP-104 점수 손실의 대부분은 종류가 아니라 SSD 박스 위치(IoU 0.75 이상)였다.
- 제출은 종류 판정까지 바꾼 EXP-203으로 한다.

## 다음 단계
- 종류 판정을 SSD 대신 임베딩으로 바꾼 것이 [EXP-203](../EXP-203/README.md)
