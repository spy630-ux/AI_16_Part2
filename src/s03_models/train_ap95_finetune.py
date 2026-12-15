from pathlib import Path

import yaml
import torch
from ultralytics import YOLO

ROOT = Path.cwd()

BASE = ROOT / "runs/EXP-038-CLASS-AGNOSTIC-V2"

WEIGHTS = BASE / "weights/best.pt"
CONFIG = BASE / "args.yaml"

assert WEIGHTS.is_file(), "EXP-038 best.pt missing"
assert CONFIG.is_file(), "EXP-038 args.yaml missing"
assert torch.backends.mps.is_available(), "MPS unavailable"

configs = list(
    (ROOT / "data/DATA_V2").rglob("data_local.yaml")
)

assert len(configs) == 1, "DATA-V2 YAML check required"

with open(CONFIG, encoding="utf-8") as f:
    old = yaml.safe_load(f)

keys = """
batch imgsz device workers
optimizer lr0 lrf momentum weight_decay
warmup_epochs warmup_momentum warmup_bias_lr
box cls dfl seed deterministic single_cls
degrees translate scale shear perspective
fliplr flipud mosaic close_mosaic
mixup cutmix copy_paste copy_paste_mode
hsv_h hsv_s hsv_v bgr
cos_lr rect amp cache nbs multi_scale
""".split()

args = {
    k: old[k] for k in keys if k in old
}

args.update({
    "data": str(configs[0].resolve()),
    "epochs": 20,
    "patience": 20,
    "imgsz": 960,
    "batch": 16,
    "device": "mps",
    "optimizer": "AdamW",
    "lr0": 0.00001,
    "lrf": 0.1,
    "warmup_epochs": 1,
    "warmup_bias_lr": 0.0,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "mosaic": 0.0,
    "close_mosaic": 0,
    "translate": 0.02,
    "scale": 0.05,
    "degrees": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "single_cls": True,
    "seed": 42,
    "project": str(ROOT / "runs"),
    "name": "EXP-043-AP95-FINETUNE",
    "exist_ok": False,
    "resume": False,
    "save": True,
    "save_period": 1,
    "val": True,
    "plots": True,
    "verbose": True
})

print("\n===== EXP-043 Fine-tuning =====")
print("Initial weights:", WEIGHTS)

for k, v in args.items():
    print(f"{k}: {v}")

model = YOLO(str(WEIGHTS))

model.train(**args)

print("\n===== EXP-043 Training Completed =====")
