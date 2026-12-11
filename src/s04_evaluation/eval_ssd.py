import os
import importlib.util
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

# 기존 학습 파일에서 클래스/함수 불러오기
spec = importlib.util.spec_from_file_location("train_mod", Path(__file__).resolve().parents[1] / "s03_models" / "ssdlite_320.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

@torch.no_grad()
def evaluate_map():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights", "best_step4.pth")
    img_dir = "data/raw/images"
    train_json = "data/splits/train.json"
    val_json = "data/splits/val.json"

    print(f"평가 장치: {device}")

    train_ds = train_mod.PillCocoDataset(img_dir, train_json, is_train=False)
    val_ds = train_mod.PillCocoDataset(img_dir, val_json, is_train=False, cat2label=train_ds.cat2label)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=train_mod.collate_fn)

    n_cls = len(train_ds.cat2label)
    print(f"총 클래스 수: {n_cls}개 | 검증 이미지 수: {len(val_ds)}장")

    model = train_mod.build_mobile_ssd(n_cls, freeze_backbone=False)
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)

    print("검증 데이터 추론 및 mAP 계산 중...")
    for images, targets in val_loader:
        images = [img.to(device) for img in images]
        preds = model(images)
        metric.update(
            [{"boxes": p["boxes"].cpu(), "scores": p["scores"].cpu(), "labels": p["labels"].cpu()} for p in preds],
            [{"boxes": t["boxes"].cpu(), "labels": t["labels"].cpu()} for t in targets],
        )

    results = metric.compute()
    print("\n" + "=" * 60)
    print(f"모델 가중치: {weights_path}")
    print("=" * 60)
    print(f"▶ mAP (IoU 0.50:0.95) : {results['map'].item():.4f}  <-- 대회/COCO 표준 핵심 지표")
    print(f"▶ mAP@50 (IoU 0.50)    : {results['map_50'].item():.4f}  <-- 알약 위치 대략 맞춤")
    print(f"▶ mAP@75 (IoU 0.75)    : {results['map_75'].item():.4f}  <-- 알약 위치 정밀 맞춤")
    print(f"▶ mAR@100 (재현율)     : {results['mar_100'].item():.4f} <-- 실제 알약을 놓치지 않은 비율")
    print("=" * 60)

    if "map_per_class" in results and results["map_per_class"].ndim > 0:
        class_maps = results["map_per_class"].tolist()
        valid_scores = [(idx + 1, score) for idx, score in enumerate(class_maps) if score >= 0]
        valid_scores.sort(key=lambda x: x[1])
        print("\n[점수가 가장 낮은 취약 알약 Top 5]")
        for label_id, score in valid_scores[:5]:
            pill_name = train_ds.label2name.get(label_id, f"ID:{label_id}")
            print(f" - {pill_name}: mAP = {score:.4f}")

if __name__ == "__main__":
    evaluate_map()
