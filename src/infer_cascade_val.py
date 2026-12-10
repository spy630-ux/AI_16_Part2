
from pathlib import Path
import json
import csv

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

VAL_JSON = Path(
    "/content/cascade_data/merged_annotations/val.json"
)

IMAGE_DIR = Path("/content/cascade_data/train")

OUTPUT_CSV = Path(
    "/content/drive/MyDrive/cascade_outputs/"
    "cascade_val_predictions.csv"
)

# ==========================================
# 2. Validation 데이터 읽기
# ==========================================

with open(VAL_JSON, "r", encoding="utf-8") as f:
    val_data = json.load(f)

images = val_data["images"]
categories = val_data["categories"]

print("Validation 이미지:", len(images))
print("Validation 클래스:", len(categories))

# ==========================================
# 3. 모델 불러오기
# ==========================================

print("\n모델 불러오는 중...")

model = init_detector(
    str(CONFIG),
    str(CHECKPOINT),
    device="cuda:0"
)

classes = model.dataset_meta["classes"]

category_name_to_id = {
    c["name"].strip(): c["id"]
    for c in categories
}

class_to_category_id = {}

for class_name in classes:
    normalized_name = class_name.strip()

    if normalized_name not in category_name_to_id:
        raise ValueError(
            f"클래스 매핑 실패: {class_name}"
        )

    class_to_category_id[class_name] = (
        category_name_to_id[normalized_name]
    )

print("모델 로딩 및 클래스 매핑 완료")

# ==========================================
# 4. Validation 추론
# ==========================================

rows = []
annotation_id = 1

for idx, image_info in enumerate(images, start=1):

    image_id = int(image_info["id"])
    file_name = image_info["file_name"]

    image_path = IMAGE_DIR / file_name

    if not image_path.exists():
        candidates = list(
            IMAGE_DIR.rglob(Path(file_name).name)
        )

        if not candidates:
            raise FileNotFoundError(
                f"Validation 이미지 없음: {file_name}"
            )

        image_path = candidates[0]

    result = inference_detector(
        model,
        str(image_path)
    )

    pred = result.pred_instances

    bboxes = pred.bboxes.cpu().numpy()
    scores = pred.scores.cpu().numpy()
    labels = pred.labels.cpu().numpy()

    for bbox, score, label in zip(
        bboxes, scores, labels
    ):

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

    if idx % 10 == 0 or idx == len(images):
        print(f"진행: {idx}/{len(images)}")

# ==========================================
# 5. CSV 저장
# ==========================================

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

with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)

print("\n===== Validation 추론 완료 =====")
print("이미지:", len(images))
print("예측 객체:", len(rows))
print("저장 위치:", OUTPUT_CSV)
