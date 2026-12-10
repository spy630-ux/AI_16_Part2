
from pathlib import Path
import json
import csv
import torch

from mmdet.apis import init_detector, inference_detector

# ==========================================
# 1. 경로 설정
# ==========================================

CONFIG = Path(
    "/content/drive/MyDrive/cascade_outputs/"
    "20261210_030511/vis_data/config.py"
)

CHECKPOINT = Path(
    "/content/drive/MyDrive/cascade_outputs/"
    "best_coco_bbox_mAP_epoch_22.pth"
)

TEST_DIR = Path("/content/cascade_data/test/test_images")

ANNOTATION_JSON = Path(
    "/content/cascade_data/merged_annotations/train.json"
)

OUTPUT_CSV = Path(
    "/content/drive/MyDrive/cascade_outputs/"
    "cascade_test_predictions.csv"
)

# ==========================================
# 2. COCO category_id 매핑
# ==========================================

with open(ANNOTATION_JSON, "r", encoding="utf-8") as f:
    coco_data = json.load(f)

category_name_to_id = {
    category["name"].strip(): category["id"]
    for category in coco_data["categories"]
}

# ==========================================
# 3. 모델 불러오기
# ==========================================

print("[1] Cascade R-CNN 모델 불러오기")

model = init_detector(
    str(CONFIG),
    str(CHECKPOINT),
    device="cuda:0"
)

classes = model.dataset_meta["classes"]

print("모델 로딩 완료")
print("클래스 수:", len(classes))

class_to_category_id = {}

for class_name in classes:
    normalized_name = class_name.strip()

    if normalized_name not in category_name_to_id:
        raise ValueError(
            f"COCO category에서 클래스를 찾을 수 없습니다: {class_name}"
        )

    class_to_category_id[class_name] = (
        category_name_to_id[normalized_name]
    )

print("Category ID 매핑 완료")

# ==========================================
# 4. Test 이미지 목록
# ==========================================

image_paths = sorted(
    [
        p for p in TEST_DIR.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ],
    key=lambda p: int(p.stem) if p.stem.isdigit() else p.name
)

print("\n[2] Test 이미지 확인")
print("이미지 수:", len(image_paths))

if len(image_paths) != 842:
    raise ValueError(
        f"예상 이미지 수는 842장인데 현재 {len(image_paths)}장입니다."
    )

# ==========================================
# 5. Test 추론
# ==========================================

print("\n[3] Test 추론 시작")

rows = []
annotation_id = 1

for idx, image_path in enumerate(image_paths, start=1):

    result = inference_detector(model, str(image_path))

    pred = result.pred_instances

    bboxes = pred.bboxes.cpu().numpy()
    scores = pred.scores.cpu().numpy()
    labels = pred.labels.cpu().numpy()

    image_id = int(image_path.stem)

    for bbox, score, label in zip(bboxes, scores, labels):

        x1, y1, x2, y2 = bbox

        class_name = classes[int(label)]
        category_id = class_to_category_id[class_name]

        rows.append({
            "annotation_id": annotation_id,
            "image_id": image_id,
            "category_id": category_id,
            "bbox_x": float(x1),
            "bbox_y": float(y1),
            "bbox_w": float(x2 - x1),
            "bbox_h": float(y2 - y1),
            "score": float(score)
        })

        annotation_id += 1

    if idx % 50 == 0 or idx == len(image_paths):
        print(
            f"진행: {idx}/{len(image_paths)} "
            f"({idx / len(image_paths) * 100:.1f}%)"
        )

# ==========================================
# 6. CSV 저장
# ==========================================

print("\n[4] 예측 결과 저장")

fieldnames = [
    "annotation_id",
    "image_id",
    "category_id",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "score"
]

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("\n===== 추론 완료 =====")
print("Test 이미지:", len(image_paths))
print("총 예측 객체:", len(rows))
print("CSV 저장 위치:", OUTPUT_CSV)
print("GPU:", torch.cuda.get_device_name(0))
