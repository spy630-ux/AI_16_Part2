import os
import csv
import time
import importlib.util
from pathlib import Path
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.ops import nms
from PIL import Image
import torchvision.transforms.functional as F
from torchmetrics.detection.mean_ap import MeanAveragePrecision

spec = importlib.util.spec_from_file_location("train_mod", Path(__file__).resolve().parents[1] / "s03_models" / "ssdlite_320.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

@torch.no_grad()
def eval_val(model, val_loader, device):
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    for imgs, targets in val_loader:
        imgs = [im.to(device) for im in imgs]
        preds = model(imgs)
        metric.update(
            [{"boxes": p["boxes"].cpu(), "scores": p["scores"].cpu(), "labels": p["labels"].cpu()} for p in preds],
            [{"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()} for t in targets],
        )
    res = metric.compute()
    return res["map"].item(), res["map_75"].item()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights")
    base_weights = os.path.join(weights_dir, "best_step4.pth")
    best_syn_weights = os.path.join(weights_dir, "best_syn_ssd.pth")
    out_csv_path = os.path.join(weights_dir, "submission_syn.csv")

    img_dir = "data/raw/images"
    train_syn_json = "data/splits/train_syn.json"
    val_json = "data/splits/val.json"

    train_ds = train_mod.PillCocoDataset(img_dir, train_syn_json, is_train=True)
    val_ds = train_mod.PillCocoDataset(img_dir, val_json, is_train=False, cat2label=train_ds.cat2label)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=train_mod.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=train_mod.collate_fn)

    model = train_mod.build_mobile_ssd(len(train_ds.cat2label), freeze_backbone=False)
    ckpt = torch.load(base_weights, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-6)

    best_map, _ = eval_val(model, val_loader, device)
    torch.save({"model_state_dict": model.state_dict()}, best_syn_weights)
    print(f"시작 기준(best_step4) Val mAP: {best_map:.4f} | 987장(원본+합성) 15에폭 추가 학습 시작...")

    for epoch in range(1, 16):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for imgs, targets in train_loader:
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        val_map, val_map75 = eval_val(model, val_loader, device)
        msg = f"[Syn Epoch {epoch:02d}/15] Loss: {total_loss/len(train_loader):.4f} | Val mAP: {val_map:.4f} (mAP75: {val_map75:.4f}) | {time.time()-t0:.1f}s"
        if val_map >= best_map:
            best_map = val_map
            torch.save({"model_state_dict": model.state_dict()}, best_syn_weights)
            msg += " --> ★ 최고 성능 갱신!"
        print(msg)

    # 최고 가중치 로드 후 테스트 추론 (Class-agnostic NMS 적용)
    print("\n최고 가중치로 테스트 842장 추론 시작...")
    model.load_state_dict(torch.load(best_syn_weights, map_location=device)["model_state_dict"])
    model.eval()
    label2cat = {lbl: cid for cid, lbl in train_ds.cat2label.items()}
    test_dir = "data/test_images"
    test_files = sorted([f for f in os.listdir(test_dir) if f.endswith(".png")])

    rows, ann_id = [], 1
    with torch.no_grad():
        for fname in test_files:
            image_id = int(os.path.splitext(fname)[0])
            orig_img = Image.open(os.path.join(test_dir, fname)).convert("RGB")
            w_img, h_img = orig_img.size
            pred = model([F.to_tensor(orig_img).to(device)])[0]
            boxes, labels, scores = pred["boxes"].cpu(), pred["labels"].cpu(), pred["scores"].cpu()

            if len(boxes) > 0:
                keep_nms = nms(boxes, scores, iou_threshold=0.5)
                boxes, labels, scores = boxes[keep_nms], labels[keep_nms], scores[keep_nms]

            order = torch.argsort(scores, descending=True)
            boxes, labels, scores = boxes[order], labels[order], scores[order]

            keep = scores >= 0.25
            if keep.sum() == 0 and len(scores) > 0:
                keep[0] = True

            for box, lbl, scr in zip(boxes[keep][:4], labels[keep][:4], scores[keep][:4]):
                x1, y1, x2, y2 = box.tolist()
                x1, y1 = max(0.0, min(float(w_img - 1), x1)), max(0.0, min(float(h_img - 1), y1))
                x2, y2 = max(x1 + 1.0, min(float(w_img), x2)), max(y1 + 1.0, min(float(h_img), y2))
                rows.append([ann_id, image_id, label2cat[int(lbl.item())],
                             round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2),
                             round(max(0.0, min(1.0, float(scr.item()))), 6)])
                ann_id += 1

    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        writer.writerows(rows)
    print(f"제출 파일 생성 완료: {out_csv_path}")

if __name__ == "__main__":
    main()
