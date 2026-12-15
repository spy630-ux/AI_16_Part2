from pathlib import Path
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
import torchvision

from torch import nn

import pill_cls as p

from box_fusion import fuse_boxes

ROOT = Path.cwd()

sys.path.insert(
    0, str(ROOT / "src/s04_evaluation")
)

import evaluate as ev

OUT = ROOT / "runs/EXP-049"
OUT.mkdir(parents=True, exist_ok=True)

W1 = (
    ROOT / "runs/EXP-038-CLASS-AGNOSTIC-V2"
    / "weights/best.pt"
)

W2 = (
    ROOT / "runs/EXP-043-AP95-FINETUNE"
    / "weights/epoch15.pt"
)

CKPT = (
    ROOT / "runs/EXP-032/val/resnet18_74cls.pt"
)

BOX = [
    "bbox_x", "bbox_y",
    "bbox_w", "bbox_h"
]

for path in [W1, W2, CKPT]:
    assert path.is_file(), path

# -----------------------------------
# 1. 분류기 복원
# -----------------------------------

p.DATA = "data"
p.SIZE = 224
p.N_MODELS = 1
p.EXTRA = None
p.AIHUB = "data/ood18_crops_color"

p.add_aihub_classes(p.AIHUB)

p.TF_TRAIN, p.TF_EVAL = p.make_tfs(224)

p.MODES = ("cls3",)

assert p.NC == 74

val_ids = [
    int(x)
    for x in (
        ROOT / "splits/val_ids.txt"
    ).read_text().split()
]

ckpt = torch.load(
    CKPT,
    map_location="cpu",
    weights_only=True
)

config = {
    "mode": "val",
    "classes": 74,
    "size": 224,
    "epochs": 25,
    "seed": 42,
    "aihub": p.AIHUB,
    "class_map": {
        int(k): int(v)
        for k, v in p.Y2CAT.items()
    },
    "val_ids": val_ids
}

assert ckpt["config"] == config

model = torchvision.models.resnet18(
    weights=None
)

model.fc = nn.Linear(
    model.fc.in_features, 74
)

model.load_state_dict(
    ckpt["state_dict"]
)

model = model.to(p.DEV).eval()

# -----------------------------------
# 2. Validation 이미지
# -----------------------------------

with open(
    ROOT / "data/coco_clean/annotations.json",
    encoding="utf-8"
) as f:

    ann = json.load(f)

n2i = {
    im["file_name"]: int(im["id"])
    for im in ann["images"]
}

paths = [
    str(path)
    for path in sorted(
        (ROOT / "data/yolo/images/val").iterdir()
    )
    if path.name in n2i
    and n2i[path.name] in val_ids
]

assert len(paths) == 34

assert {
    n2i[Path(path).name]
    for path in paths
} == set(val_ids)

def name2id(path):
    return n2i[Path(path).name]

def sync():
    if str(p.DEV).startswith("mps"):
        torch.mps.synchronize()

def to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def xywh(box):

    box = np.asarray(
        box, dtype=np.float64
    ).reshape(-1, 4).copy()

    box[:, 2] -= box[:, 0]
    box[:, 3] -= box[:, 1]

    return box

print("\n===== EXP-049C Configuration =====")
print("Device:", p.DEV)
print("Validation images:", len(paths))
print("Classifier classes:", p.NC)
print("Additional training: None")

# -----------------------------------
# 3. 기준 검출기 및 분류기 추론
# -----------------------------------

print("\n===== Base Detector + Classifier =====")

sync()
start = time.perf_counter()

with torch.inference_mode():

    base = p.run(
        str(W1),
        paths,
        name2id,
        [model]
    )["cls3"]

sync()

base_seconds = time.perf_counter() - start

assert len(base) == 1122

print("Base prediction rows:", len(base))
print("Base seconds:", round(base_seconds, 3))

# -----------------------------------
# 4. 보조 검출기 추론
# -----------------------------------

print("\n===== Secondary Detector =====")

secondary = {}

sync()
start = time.perf_counter()

with torch.inference_mode():

    for i, item in enumerate(
        p.detect(
            str(W2),
            paths,
            imgsz=960
        ), 1
    ):

        path, rgb, boxes, conf, sc = item

        iid = name2id(path)

        secondary[iid] = xywh(
            to_numpy(boxes)
        )

        if i == 1 or i % 10 == 0 or i == 34:
            print(f"Inference {i}/34")

sync()

secondary_seconds = (
    time.perf_counter() - start
)

assert set(secondary) == set(val_ids)

print(
    "Secondary seconds:",
    round(secondary_seconds, 3)
)

# -----------------------------------
# 5. 앙상블 좌표 결합
# -----------------------------------

start = time.perf_counter()

fused = base.copy()

fused["box_id"] = fused.groupby(
    ["image_id"] + BOX,
    sort=False
).ngroup()

anchors = (
    fused.drop_duplicates("box_id")
    .set_index("box_id")
)

assert len(anchors) == 374

# FIX: Box Fusion float64 dtype compatibility
anchors = anchors.copy()
anchors[BOX] = anchors[BOX].astype("float64")

total_updated = 0

for iid in val_ids:

    a = anchors[
        anchors["image_id"] == iid
    ]

    boxes, updated = fuse_boxes(
        a[BOX].to_numpy(),
        secondary[iid],
        match_iou=0.85
    )

    anchors.loc[a.index, BOX] = boxes

    total_updated += updated

for col in BOX:

    fused[col] = fused["box_id"].map(
        anchors[col]
    )

fused = fused.drop(columns=["box_id"])

fusion_seconds = (
    time.perf_counter() - start
)

assert total_updated == 159

for col in ["category_id", "score", "image_id"]:

    assert np.array_equal(
        base[col].to_numpy(),
        fused[col].to_numpy()
    )

print("Updated boxes:", total_updated)

# -----------------------------------
# 6. 성능 재현 검증
# -----------------------------------

gt = ev.load_gt(
    str(ROOT / "data/coco_clean")
)

def evaluate(df):

    old = ev.IOU_THRS

    try:

        ev.IOU_THRS = np.array([0.95])

        ap95 = float(
            ev.map_75_95(gt, df, val_ids)
        )

        ev.IOU_THRS = np.linspace(
            0.75, 0.95, 5
        )

        score = float(
            ev.map_75_95(gt, df, val_ids)
        )

    finally:
        ev.IOU_THRS = old

    return ap95, score

base_ap, base_map = evaluate(base)

fusion_ap, fusion_map = evaluate(fused)

assert abs(
    base_map - 0.9777873439517865
) < 0.00001

assert abs(
    fusion_map - 0.986483
) < 0.00001

base.to_csv(
    OUT / "EXP-049C_base_val.csv",
    index=False
)

fused.to_csv(
    OUT / "EXP-049C_ensemble_val.csv",
    index=False
)

# -----------------------------------
# 7. 추론 비용 비교
# -----------------------------------

ensemble_seconds = (
    base_seconds
    + secondary_seconds
    + fusion_seconds
)

result = pd.DataFrame([
    {
        "method": "EXP-038",
        "AP95": base_ap,
        "mAP75-95": base_map,
        "seconds": base_seconds,
        "ms_per_image": base_seconds/34*1000
    },
    {
        "method": "EXP-038+043",
        "AP95": fusion_ap,
        "mAP75-95": fusion_map,
        "seconds": ensemble_seconds,
        "ms_per_image": ensemble_seconds/34*1000
    }
])

result.to_csv(
    OUT / "benchmark_results.csv",
    index=False
)

print("\n===== EXP-049C Benchmark Results =====")

print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n===== Runtime Breakdown =====")

print("Base pipeline seconds:", base_seconds)
print("Secondary detector seconds:", secondary_seconds)
print("Fusion seconds:", fusion_seconds)
print("Ensemble total seconds:", ensemble_seconds)
print("Runtime ratio:", ensemble_seconds/base_seconds)

print("\n===== Reproducibility Check =====")
print("Base mAP reproduced: PASSED")
print("Ensemble mAP reproduced: PASSED")
print("Updated boxes reproduced: PASSED")
print("Classification and scores unchanged: PASSED")

print("\nSaved:", OUT)
print("\n===== EXP-049C Completed =====")
