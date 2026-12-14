from PIL import Image
import re, json, time, torch, torchvision
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms.functional as F
from frcnn_v3_exp204 import Pill74CocoDataset, collate_fn, evaluate_map50

DATA_ROOT = Path(r"C:\Users\redsi\Desktop\dataset_74_combo")
PREV_CKPT = Path(r"C:\Users\redsi\Desktop\pill_weights_exp204\best_frcnn_exp204.pth")
SAVE_DIR = Path(r"C:\Users\redsi\Desktop\pill_weights_exp205")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(PREV_CKPT, map_location=device)
    mapping, num_classes = ckpt["mapping"], ckpt["num_classes"]

    train_ds = Pill74CocoDataset(DATA_ROOT / "images/train", DATA_ROOT / "train_74.json", mapping["cat_id_to_idx"], is_train=True)
    val_ds = Pill74CocoDataset(DATA_ROOT / "images/val", DATA_ROOT / "val_74.json", mapping["cat_id_to_idx"], is_train=False)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=2, collate_fn=collate_fn, pin_memory=True)

    # 고해상도(1024px) 모델 구성 및 EXP-204 가중치 이어받기
    model = fasterrcnn_resnet50_fpn_v2(weights=None, min_size=1024, max_size=1600)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0005, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_map = 0.0
    best_path = SAVE_DIR / "best_frcnn_exp205.pth"

    for epoch in range(1, 9):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        for step, (imgs, tgts) in enumerate(train_loader, 1):
            imgs = [im.to(device) for im in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                losses = sum(model(imgs, tgts).values())
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
            tot_loss += losses.item()
            if step % 90 == 0 or step == len(train_loader):
                print(f"  Epoch [{epoch}/8] Step [{step}/{len(train_loader)}] Loss: {losses.item():.4f}", flush=True)

        scheduler.step()
        val_m50 = evaluate_map50(model, val_loader, device, iou_thresh=0.5)
        val_m90 = evaluate_map50(model, val_loader, device, iou_thresh=0.9)
        print(f"==> Epoch [{epoch}/8] Loss: {tot_loss/len(train_loader):.4f} | mAP@.5: {val_m50:.4f} | mAP@.90: {val_m90:.4f} | {time.time()-t0:.1f}s", flush=True)

        if val_m90 > best_map:
            best_map = val_m90
            torch.save({"model_state_dict": model.state_dict(), "mapping": mapping, "num_classes": num_classes}, best_path)
            print(f"    [BEST 갱신] mAP@.90: {best_map:.4f} 저장 완료!", flush=True)

    # 최고 가중치로 캐글 제출 CSV 생성
    model.load_state_dict(torch.load(best_path, map_location=device)["model_state_dict"])
    model.eval()
    idx_to_cid = {int(k) + 1: int(v) for k, v in mapping["idx_to_cat_id"].items()}
    rows, aid = [], 1
    with torch.no_grad():
        for img_p in sorted(Path("data/test_images").glob("*.*")):
            m = re.search(r"(\d+)", img_p.stem)
            iid = int(m.group(1)) if m else img_p.stem
            out = model([F.to_tensor(Image.open(img_p).convert("RGB")).to(device)])[0]
            keep = torchvision.ops.nms(out["boxes"], out["scores"], 0.45)
            used = set()
            for b, l, s in zip(out["boxes"][keep].cpu(), out["labels"][keep].cpu(), out["scores"][keep].cpu()):
                if s.item() < 0.35: continue
                cid = idx_to_cid[int(l.item())]
                if cid in used: continue
                used.add(cid)
                x1, y1, x2, y2 = b.tolist()
                rows.append([aid, iid, cid, round(x1, 2), round(y1, 2), round(x2-x1, 2), round(y2-y1, 2), round(s.item(), 4)])
                aid += 1
                if len(used) == 4: break

    sub_p = Path(r"C:\Users\redsi\Desktop\submission_exp205.csv")
    pd.DataFrame(rows, columns=["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"]).to_csv(sub_p, index=False, encoding="utf-8-sig")
    print(f"=== [완료] 캐글 제출 파일 생성됨: {sub_p} ({len(rows)}행) ===", flush=True)

if __name__ == "__main__":
    main()
