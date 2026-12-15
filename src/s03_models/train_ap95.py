import argparse
from pathlib import Path

import yaml
import torch
from ultralytics import YOLO


parser = argparse.ArgumentParser()

parser.add_argument(
    "experiment",
    choices=["041", "042", "043", "044"]
)

cli = parser.parse_args()

ROOT = Path.cwd()

BASE = (
    ROOT /
    "runs/EXP-038-CLASS-AGNOSTIC-V2/args.yaml"
)

assert BASE.is_file(), "EXP-038 args.yaml missing"

configs = list(
    (ROOT / "data/DATA_V2").rglob("data_local.yaml")
)

assert len(configs) == 1, "DATA-V2 YAML missing"
assert torch.backends.mps.is_available()

with open(BASE, encoding="utf-8") as f:
    old = yaml.safe_load(f)

keys = """
epochs patience batch imgsz device workers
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

experiments = {
    "041": {
        "suffix": "1280",
        "model": "yolo11s.pt",
        "params": {
            "imgsz": 1280,
            "batch": 8
        }
    },
    "042": {
        "suffix": "BOX-DFL",
        "model": "yolo11s.pt",
        "params": {
            "box": 10.0,
            "dfl": 2.0
        }
    },
    "043": {
        "suffix": "LOW-AUG",
        "model": "yolo11s.pt",
        "params": {
            "mosaic": 0.5,
            "close_mosaic": 30,
            "translate": 0.05,
            "scale": 0.2
        }
    },
    "044": {
        "suffix": "YOLO11M",
        "model": "yolo11m.pt",
        "params": {
            "batch": 8
        }
    }
}

exp = experiments[cli.experiment]

name = (
    f"EXP-{cli.experiment}"
    f"-AP95-{exp['suffix']}"
)

args.update({
    "data": str(configs[0].resolve()),
    "epochs": 100,
    "device": "mps",
    "project": str(ROOT / "runs"),
    "name": name,
    "exist_ok": False,
    "resume": False,
    "pretrained": True,
    "save": True,
    "save_period": 5,
    "val": True,
    "plots": True,
    "verbose": True
})

args.update(exp["params"])

print("\n===== AP95 Training =====")
print("Experiment:", name)
print("Model:", exp["model"])

print("\n===== Changed Parameters =====")

for k, v in exp["params"].items():
    print(f"{k}: {old.get(k)} -> {v}")

print("\n===== Full Configuration =====")

for k, v in args.items():
    print(f"{k}: {v}")

model = YOLO(exp["model"])

model.train(**args)

print(f"\n{name} Training completed!")
