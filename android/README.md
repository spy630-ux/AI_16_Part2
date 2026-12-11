# 알약 검출 안드로이드 앱

팀 프로젝트 이 저장소(AI_16_Part2)의 SSDLite320 MobileNetV3 알약 탐지 모델을 폰에서 직접 실행하는 앱입니다. 서버 없이 ONNX Runtime으로 온디바이스 추론합니다.

## 기능
- 앱 내 카메라(CameraX): 기본 2배 확대로 열림, 1x/2x/2.5x 전환, 가운데 가이드 프레임
- 갤러리에서 사진 선택
- 알약 최대 4개 검출, 박스·번호 표시, 신뢰도 표시
  - 0.50 미만 제외, 0.85 이상 "확정", 그 사이 "재확인"(각인 확인 안내)
- 알약 카드 탭 시 식약처 정보(제조사, 성분, 구분, 각인, 모양·색, 효능, 복용법, 병용 금기)
- 검출된 약끼리 병용 금기 문구 교차 확인

## 모델
| 항목 | 값 |
|---|---|
| 파일 | `app/src/main/assets/pill_mobile.onnx` (11.7 MB) |
| 원본 | `best_step4.pth` (step 4, epoch 4, best_val_loss 2.16) |
| 입력 | `image` float32 [1, 3, 320, 320], RGB, /255, 비율 무시하고 320x320으로 리사이즈(학습과 동일) |
| 출력 | `boxes` [N,4] (320 입력 좌표), `labels` [N] int64 (1~56), `scores` [N] |
| 클래스 | `class_map.json` (= AI_16_Part2 `splits/class_map.csv`의 `ssd_label`) |
| 약 정보 | `drug_full_dictionary.json` (`assets/`) |

정규화와 NMS는 모델 내부에 포함되어 있습니다.

### 전처리 주의 (letterbox 금지)
학습 코드는 원본 이미지(976x1280)를 그대로 넣고, torchvision 내부에서 320x320으로 비율을 무시하고 늘립니다. 그래서 추론할 때도 똑같이 늘려야 합니다. `src/s05_inference/predict_mobile_onnx.py`처럼 비율을 유지하고 검은 패딩(letterbox)을 넣으면 검출률이 크게 떨어집니다.

| 전처리 (val 34장, 알약 105개, IoU 0.5) | recall | precision |
|---|---|---|
| letterbox (play_fin.py 방식) | 0.343 | 0.706 |
| stretch (학습과 동일, 앱 적용) | 0.857 | 0.909 |

### 멀리서 찍은 사진 대응
학습 데이터는 알약이 화면 폭의 약 30%를 차지하는 근접 사진이라, 멀리서 찍어 알약이 작아지면 거의 찾지 못합니다. 그래서 앱은 전체 이미지와 중앙 확대(0.7, 0.5) 세 가지로 추론한 뒤 신뢰도 합이 가장 큰 결과를 씁니다.

| 상황 (val 축소 시뮬레이션) | 단일 추론 recall | 다중 확대 recall |
|---|---|---|
| 원본 거리 | 0.857 | 0.857 |
| 0.7배 거리 | 0.000 | 0.867 |
| 0.5배 거리 | 0.000 | 0.876 |

근본적으로는 학습할 때 축소(zoom-out)·랜덤 크롭 증강을 넣으면 거리 변화에 강해집니다.

### 모델 교체
새 가중치로 다시 변환한 뒤 `app/src/main/assets/pill_mobile.onnx`만 바꾸면 됩니다. 변환할 때는 학습 코드와 같은 구조가 되도록 `ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)`로 모델을 만들어야 합니다. `weights_backbone`을 빼면 reduced tail 구조가 달라져 `size mismatch` 오류가 납니다.

## 빌드
- Android Studio에서 `android/` 폴더를 열고 Run을 누르면 됩니다. JDK 17, compileSdk 35, minSdk 24.
- 명령줄: `cd android && ./gradlew assembleDebug` → `app/build/outputs/apk/debug/app-debug.apk`
- GitHub Actions(`Android APK`)가 `android/` 변경 시 APK를 빌드해 Artifacts에 올립니다.

## 주의
검출 결과는 참고용이며 의학적 판단을 대신하지 않습니다.
