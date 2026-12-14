from PIL import Image
import os
import json
import time
import torch
import torchvision
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms.functional as F

# 1. 경로 및 하이퍼파라미터 설정 (EXP-204: 74종 통합 데이터셋)
DATA_ROOT = Path(r"C:\Users\redsi\Desktop\dataset_74_combo")
SAVE_DIR = Path(r"C:\Users\redsi\Desktop\pill_weights_exp204")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 4
NUM_EPOCHS = 25
LR = 0.005
NUM_WORKERS = 2

class Pill74CocoDataset(Dataset):
    def __init__(self, img_dir, json_path, cat_id_to_idx, is_train=True):
        self.img_dir = Path(img_dir)
        self.is_train = is_train
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.images = data["images"]
        self.anns_by_img = {}
        for ann in data["annotations"]:
            self.anns_by_img.setdefault(ann["image_id"], []).append(ann)

        # 0번은 배경이므로 클래스 인덱스는 1 ~ 74
        self.cat_id_to_label = {int(k): int(v) + 1 for k, v in cat_id_to_idx.items()}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        im_info = self.images[idx]
        img_path = self.img_dir / im_info["file_name"]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        anns = self.anns_by_img.get(im_info["id"], [])
        boxes, labels, areas, iscrowd = [], [], [], []
        for a in anns:
            x, y, bw, bh = a["bbox"]
            if bw <= 1 or bh <= 1:
                continue
            boxes.append([x, y, x + bw, y + bh])
            labels.append(self.cat_id_to_label[int(a["category_id"])])
            areas.append(bw * bh)
            iscrowd.append(0)

        boxes = torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        # 학습 시 좌우 반전 증강 적용
        if self.is_train and torch.rand(1).item() < 0.5 and len(boxes) > 0:
            img = F.hflip(img)
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        img_tensor = F.to_tensor(img)
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([im_info["id"]]),
            "area": areas,
            "iscrowd": iscrowd
        }
        return img_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))

def build_model(num_classes):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

@torch.no_grad()
def evaluate_map50(model, val_loader, device, iou_thresh=0.5):
    model.eval()
    tp_all, fp_all, scores_all = [], [], []
    total_gt = 0

    for images, targets in val_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            gt_boxes = tgt["boxes"].to(device)
            gt_labels = tgt["labels"].to(device)
            total_gt += len(gt_boxes)

            pred_boxes = out["boxes"]
            pred_labels = out["labels"]
            pred_scores = out["scores"]

            # 점수 내림차순 정렬
            order = torch.argsort(pred_scores, descending=True)
            pred_boxes = pred_boxes[order]
            pred_labels = pred_labels[order]
            pred_scores = pred_scores[order]

            matched_gt = set()
            for pb, pl, ps in zip(pred_boxes, pred_labels, pred_scores):
                if ps < 0.05:
                    continue
                scores_all.append(ps.item())
                if len(gt_boxes) == 0:
                    tp_all.append(0)
                    fp_all.append(1)
                    continue

                ious = torchvision.ops.box_iou(pb.unsqueeze(0), gt_boxes).squeeze(0)
                same_cls = (gt_labels == pl)
                ious = torch.where(same_cls, ious, torch.zeros_like(ious))
                best_iou, best_idx = torch.max(ious, dim=0)

                if best_iou.item() >= iou_thresh and best_idx.item() not in matched_gt:
                    matched_gt.add(best_idx.item())
                    tp_all.append(1)
                    fp_all.append(0)
                else:
                    tp_all.append(0)
                    fp_all.append(1)

    if total_gt == 0 or not scores_all:
        return 0.0

    order = sorted(range(len(scores_all)), key=lambda i: scores_all[i], reverse=True)
    tp_cum, fp_cum = 0, 0
    precisions, recalls = [], []
    for i in order:
        tp_cum += tp_all[i]
        fp_cum += fp_all[i]
        recalls.append(tp_cum / total_gt)
        precisions.append(tp_cum / (tp_cum + fp_cum))

    # 101-point interpolated AP 계산
    ap = 0.0
    for r_thr in [x / 100.0 for x in range(101)]:
        p_vals = [p for p, r in zip(precisions, recalls) if r >= r_thr]
        ap += (max(p_vals) if p_vals else 0.0) / 101.0
    return ap

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [EXP-204 Faster R-CNN v3 학습 시작] Device: {device} ===", flush=True)

    mapping = json.load(open(DATA_ROOT / "mapping_74.json", "r", encoding="utf-8"))
    num_classes = mapping["num_classes"] + 1  # 74종 + 배경 1 = 75

    train_ds = Pill74CocoDataset(DATA_ROOT / "images" / "train", DATA_ROOT / "train_74.json", mapping["cat_id_to_idx"], is_train=True)
    val_ds = Pill74CocoDataset(DATA_ROOT / "images" / "val", DATA_ROOT / "val_74.json", mapping["cat_id_to_idx"], is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)

    model = build_model(num_classes).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_map50 = 0.0
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0

        for step, (images, targets) in enumerate(train_loader, 1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += losses.item()
            if step % 40 == 0 or step == len(train_loader):
                print(f"  Epoch [{epoch:02d}/{NUM_EPOCHS}] Step [{step:03d}/{len(train_loader)}] Loss: {losses.item():.4f}", flush=True)

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        val_map50 = evaluate_map50(model, val_loader, device, iou_thresh=0.5)
        elapsed = time.time() - t0

        print(f"==> Epoch [{epoch:02d}/{NUM_EPOCHS}] Avg Loss: {avg_loss:.4f} | Val mAP@0.5: {val_map50:.4f} | Time: {elapsed:.1f}s", flush=True)

        if val_map50 > best_map50:
            best_map50 = val_map50
            ckpt_path = SAVE_DIR / "best_frcnn_exp204.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_map50": best_map50,
                "num_classes": num_classes,
                "mapping": mapping
            }, ckpt_path)
            print(f"    [BEST 갱신] Val mAP@0.5: {best_map50:.4f} -> {ckpt_path} 저장 완료!", flush=True)

    print(f"\n=== [EXP-204 학습 완료] 최종 최고 Val mAP@0.5: {best_map50:.4f} ===", flush=True)

if __name__ == "__main__":
    main()
