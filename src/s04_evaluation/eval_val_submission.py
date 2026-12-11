"""make_submission.py와 같은 후처리로 val 34장 예측 CSV를 만든다 (Kaggle 점수와 같은 조건으로 val 채점용).

실행 (레포 루트):
    python src/s04_evaluation/eval_val_submission.py                                   # 제출과 같은 조건 (conf 0.25, 이미지당 최대 4개)
    python src/s04_evaluation/eval_val_submission.py --conf 0.001 --out preds_val_low.csv  # 임계값만 낮춘 비교용
채점:
    python src/s04_evaluation/evaluate.py val --pred preds_val.csv --ann data/coco_clean --images splits/val_ids.txt
"""
import argparse
import csv
import importlib.util
from pathlib import Path
import json
import os

import torch
import torchvision.transforms.functional as F
from PIL import Image
from torchvision.ops import nms

spec = importlib.util.spec_from_file_location("train_mod", Path(__file__).resolve().parents[1] / "s03_models" / "ssdlite_320.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

IMG_DIR = "data/train_images"  # val 이미지도 원본 폴더에 있다


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights", "best_step4.pth"))
    ap.add_argument("--conf", type=float, default=0.25)  # make_submission.py와 같은 값
    ap.add_argument("--max-per-img", type=int, default=4)
    ap.add_argument("--out", default="preds_val.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = train_mod.PillCocoDataset(IMG_DIR, "data/splits/train.json", is_train=False)
    label2cat = {lbl: cid for cid, lbl in train_ds.cat2label.items()}

    model = train_mod.build_mobile_ssd(len(train_ds.cat2label), freeze_backbone=False)
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    with open("data/splits/val.json", encoding="utf-8") as f:
        val_images = json.load(f)["images"]

    rows = []
    for im in val_images:
        img = Image.open(os.path.join(IMG_DIR, im["file_name"])).convert("RGB")
        w_img, h_img = img.size
        pred = model([F.to_tensor(img).to(device)])[0]
        boxes, labels, scores = pred["boxes"].cpu(), pred["labels"].cpu(), pred["scores"].cpu()

        # 아래는 make_submission.py와 같은 후처리
        if len(boxes) > 0:
            k = nms(boxes, scores, iou_threshold=0.5)
            boxes, labels, scores = boxes[k], labels[k], scores[k]
        order = torch.argsort(scores, descending=True)
        boxes, labels, scores = boxes[order], labels[order], scores[order]
        keep = scores >= args.conf
        if keep.sum() == 0 and len(scores) > 0:
            keep[0] = True

        for box, lbl, scr in zip(boxes[keep][:args.max_per_img], labels[keep][:args.max_per_img], scores[keep][:args.max_per_img]):
            x1, y1, x2, y2 = box.tolist()
            x1 = max(0.0, min(float(w_img - 1), x1))
            y1 = max(0.0, min(float(h_img - 1), y1))
            x2 = max(x1 + 1.0, min(float(w_img), x2))
            y2 = max(y1 + 1.0, min(float(h_img), y2))
            rows.append([len(rows) + 1, im["id"], label2cat[int(lbl)],  # image_id는 val.json의 id (파일명 숫자 아님)
                         round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2),
                         round(max(0.0, min(1.0, float(scr))), 6)])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        w.writerows(rows)
    print(f"val {len(val_images)}장, 예측 박스 {len(rows)}개 저장: {args.out}")


if __name__ == "__main__":
    main()
