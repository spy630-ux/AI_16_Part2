"""YOLO 학습 + 표준 val 34장 대회 지표 채점 (kaggle 트랙 EXP-0xx).

학습은 ultralytics 기본값 그대로, 끝나면 best.pt로 val을 예측해
YOLO 번호(0~55)를 splits/class_map.csv로 원래 category_id로 되돌리고 evaluate.py로 채점합니다
ultralytics가 고르는 best.pt는 자기 지표(mAP50-95 위주) 기준이라 대회 지표와 조금 다를 수 있습니다

사용법
  python src/s03_models/train_yolo.py --exp EXP-001                       # yolo11n, imgsz 640, 100 epochs
  python src/s03_models/train_yolo.py --exp EXP-002 --imgsz 960
  python src/s03_models/train_yolo.py --exp EXP-001 --weights runs/EXP-001/weights/best.pt   # 채점
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.s04_evaluation.evaluate import load_gt, map_75_95

VAL_DIR = "data/yolo/images/val"


def predict_val(weights, imgsz, out_csv):
    yolo2cat = pd.read_csv("splits/class_map.csv", encoding="utf-8-sig") \
        .set_index("yolo_id")["category_id"].to_dict()
    with open("data/coco_clean/annotations.json", encoding="utf-8") as f:
        name2id = {im["file_name"]: im["id"] for im in json.load(f)["images"]}

    rows = []
    for r in YOLO(weights).predict(VAL_DIR, imgsz=imgsz, conf=0.001, max_det=300,
                                   stream=True, verbose=False):
        img_id = name2id[os.path.basename(r.path)]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
                                          r.boxes.conf.tolist()):
            rows.append({"image_id": img_id, "category_id": yolo2cat[int(c)], "bbox_x": x1,
                         "bbox_y": y1, "bbox_w": x2 - x1, "bbox_h": y2 - y1, "score": s})
    df = pd.DataFrame(rows)
    df.insert(0, "annotation_id", range(1, len(df) + 1))
    df.to_csv(out_csv, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", default="data/yolo/data.yaml", help="학습 data.yaml (val 채점은 VAL_DIR)")
    ap.add_argument("--weights", help="이미 학습한 가중치로 채점만")
    args = ap.parse_args()

    out = os.path.join("runs", args.exp)
    weights = args.weights
    if not weights:
        YOLO(args.model).train(
            data=args.data,
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            device=args.device,
            project=os.path.abspath("runs"),
            name=args.exp,
            exist_ok=True
        )
        weights = os.path.join(out, "weights", "best.pt")

    os.makedirs(out, exist_ok=True)
    df = predict_val(weights, args.imgsz, os.path.join(out, "val_pred.csv"))
    with open("splits/val_ids.txt", encoding="utf-8") as f:
        val_ids = [int(x) for x in f.read().split()]
    score = map_75_95(load_gt("data/coco_clean"), df, val_ids)
    print(f"{args.exp} val mAP@[0.75:0.95] = {score:.4f}  (예측 {len(df)}개 → {out}/val_pred.csv)")


if __name__ == "__main__":
    main()
