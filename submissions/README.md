# Kaggle 제출 결과

알약 객체 탐지 모델의 테스트 예측 CSV를 보관합니다. 파일을 등록하는 것과 실제 Kaggle에 제출하는 것은 별개입니다.

## 파일명 규칙

신규 파일은 `EXP-XXX.csv` 형식을 사용해 [실험 기록](../experiments/README.md)과 일치시킵니다. 과거 파일명은 재현성을 위해 유지합니다.

## 제출 형식

```csv
annotation_id,image_id,category_id,bbox_x,bbox_y,bbox_w,bbox_h,score
```

- `category_id`: [클래스 매핑](../splits/class_map.csv)에 정의된 원본 알약 ID
- `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`: 예측 박스의 좌표와 크기
- `score`: 예측 신뢰도

Kaggle 제출 전에 [평가·제출 검사 코드](../src/s04_evaluation/evaluate.py)로 형식 및 테스트 이미지 누락 여부를 확인합니다. 점수와 학습 조건은 [experiments/log.csv](../experiments/log.csv)에 기록하며 CSV 원본을 임의로 덮어쓰지 않습니다.
