"""표준 분할을 COCO JSON 2개로 나눔 (SSD 등 COCO 형식 학습 코드용).

입력: data/coco_clean/annotations.json, splits/val_ids.txt  (convert_labels.py가 만든 것)
출력: data/splits/train.json, data/splits/val.json
      두 파일 모두 categories 56종 전체를 담아 클래스 번호가 어긋나지 않게 함.

사용법
  python src/s01_data/convert_labels.py      # 먼저 한 번
  python src/s01_data/make_coco_splits.py
  이미지 폴더는 data/train_images 입니다.
"""
import json
import os

SRC = "data/coco_clean/annotations.json"
VAL_IDS = "splits/val_ids.txt"
OUT_DIR = "data/splits"  # data/ 아래라 GitHub에 올라가지 않음. 루트의 splits/와 다른 폴더


def subset(coco, keep):
    return {"images": [i for i in coco["images"] if i["id"] in keep],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
            "categories": coco["categories"]}


def main():
    with open(SRC, encoding="utf-8") as f:
        coco = json.load(f)
    with open(VAL_IDS, encoding="utf-8") as f:
        val_ids = {int(x) for x in f.read().split()}
    all_ids = {i["id"] for i in coco["images"]}
    assert val_ids <= all_ids, "val_ids에 coco_clean에 없는 이미지가 있습니다"

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, keep in [("train", all_ids - val_ids), ("val", val_ids)]:
        part = subset(coco, keep)
        with open(os.path.join(OUT_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(part, f, ensure_ascii=False)
        print(f"{name}: 이미지 {len(part['images'])}장, 박스 {len(part['annotations'])}개, "
              f"클래스 {len(part['categories'])}종")
    print(f"저장: {OUT_DIR}/train.json, {OUT_DIR}/val.json (이미지 폴더: data/train_images)")


if __name__ == "__main__":
    main()
