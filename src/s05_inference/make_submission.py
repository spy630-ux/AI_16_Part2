import os
import csv
import importlib.util
from pathlib import Path
import torch
from torchvision.ops import nms
from PIL import Image
import torchvision.transforms.functional as F

spec = importlib.util.spec_from_file_location("train_mod", Path(__file__).resolve().parents[1] / "s03_models" / "ssdlite_320.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

@torch.no_grad()
def generate_submission():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights")
    weights_path = os.path.join(weights_dir, "best_step4.pth")
    out_csv_path = os.path.join(weights_dir, "submission.csv")

    img_dir = "data/raw/images"
    train_json = "data/splits/train.json"
    test_dir = "data/test_images"

    train_ds = train_mod.PillCocoDataset(img_dir, train_json, is_train=False)
    label2cat = {lbl: cid for cid, lbl in train_ds.cat2label.items()}
    n_cls = len(train_ds.cat2label)

    model = train_mod.build_mobile_ssd(n_cls, freeze_backbone=False)
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    test_files = sorted([f for f in os.listdir(test_dir) if f.endswith(".png")])
    print(f"총 {len(test_files)}장의 테스트 이미지 추론 시작 (Class-agnostic NMS 적용)...")

    rows = []
    ann_id = 1

    for fname in test_files:
        image_id = int(os.path.splitext(fname)[0])
        img_path = os.path.join(test_dir, fname)

        orig_img = Image.open(img_path).convert("RGB")
        w_img, h_img = orig_img.size
        img_tensor = F.to_tensor(orig_img).to(device)

        pred = model([img_tensor])[0]
        boxes = pred["boxes"].cpu()
        labels = pred["labels"].cpu()
        scores = pred["scores"].cpu()

        # [핵심 개선] 클래스가 다르더라도 위치가 50% 이상 겹치면 1등 예측만 남김
        if len(boxes) > 0:
            keep_nms = nms(boxes, scores, iou_threshold=0.5)
            boxes = boxes[keep_nms]
            labels = labels[keep_nms]
            scores = scores[keep_nms]

        # score 내림차순 정렬
        order = torch.argsort(scores, descending=True)
        boxes, labels, scores = boxes[order], labels[order], scores[order]

        # score >= 0.25 이상 선택 (최대 4개), 0개면 최소 1개 보장
        keep = scores >= 0.25
        if keep.sum() == 0 and len(scores) > 0:
            keep[0] = True

        for box, lbl, scr in zip(boxes[keep][:4], labels[keep][:4], scores[keep][:4]):
            x1, y1, x2, y2 = box.tolist()
            x1 = max(0.0, min(float(w_img - 1), x1))
            y1 = max(0.0, min(float(h_img - 1), y1))
            x2 = max(x1 + 1.0, min(float(w_img), x2))
            y2 = max(y1 + 1.0, min(float(h_img), y2))

            rows.append([
                ann_id,
                image_id,
                label2cat[int(lbl.item())],
                round(x1, 2),
                round(y1, 2),
                round(x2 - x1, 2),
                round(y2 - y1, 2),
                round(max(0.0, min(1.0, float(scr.item()))), 6)
            ])
            ann_id += 1

    os.makedirs(weights_dir, exist_ok=True)
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        writer.writerows(rows)

    print(f"저장 완료! 총 {len(rows)}개 예측 박스 -> {out_csv_path}")

if __name__ == "__main__":
    generate_submission()
