동일한 ResNet18 74종 분류기를 사용하여 기존 YOLO와 Class-agnostic YOLO의 성능을 비교했습니다.

ResNet18: 25 Epoch / MPS / Seed 42

Training Accuracy: 99.97%

Training Loss: 0.7504

Training Time: 14.6분

분류기 가중치 저장 및 재사용 기능 구현 완료

Validation 결과 (34장)

EXP-032A (EXP-008, 56 Class): 0.988506

EXP-032B (Class-agnostic, 1 Class): 0.973328

Difference: -0.015179

검출 후보 박스 비교

EXP-032A: 142개 (CSV 426행)

EXP-032B: 1,483개 (CSV 4,449행)

Class-agnostic 모델의 후보 박스가 약 10.44배 많음

동일 분류기에서도 신규 검출기 적용 시 성능이 하락하는 것을 확인했습니다. 현재 Confidence 및 NMS 설정이 Class-agnostic 모델에 적합하지 않을 가능성이 있어, 저장된 가중치를 재사용하여 후처리 최적화 실험을 진행할 계획입니다.
