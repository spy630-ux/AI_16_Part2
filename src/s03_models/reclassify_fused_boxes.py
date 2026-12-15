from pathlib import Path
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from scipy.optimize import linear_sum_assignment

import pill_cls as p

ROOT = Path.cwd()

sys.path.insert(
    0, str(ROOT / "src/s04_evaluation")
)

import evaluate as ev

OUT = ROOT / "runs/EXP-048"
OUT.mkdir(parents=True, exist_ok=True)

BOX = [
    "bbox_x", "bbox_y",
    "bbox_w", "bbox_h"
]

CHECKPOINT = (
    ROOT / "runs/EXP-032/val/resnet18_74cls.pt"
)

WEIGHTS = (
    ROOT / "runs/EXP-038-CLASS-AGNOSTIC-V2"
    / "weights/best.pt"
)

BASE_CSV = (
    ROOT / "runs/EXP-039/EXP-039A_val_cls3.csv"
)

FUSED_CSV = (
    ROOT / "runs/EXP-047/EXP-047D_val_cls3.csv"
)

for path in [
    CHECKPOINT, WEIGHTS, BASE_CSV, FUSED_CSV
]:
    assert path.is_file(), f"Missing: {path}"

# --------------------------------------
# 1. 기존 분류기 설정 복원
# --------------------------------------

p.DATA = "data"
p.SIZE = 224
p.N_MODELS = 1
p.EXTRA = None
p.AIHUB = "data/ood18_crops_color"

p.add_aihub_classes(p.AIHUB)

p.TF_TRAIN, p.TF_EVAL = p.make_tfs(p.SIZE)

p.MODES = ("cls3",)

assert p.NC == 74

val_ids = [
    int(x)
    for x in (
        ROOT / "splits/val_ids.txt"
    ).read_text().split()
]

assert len(val_ids) == 34

class_map = {
    int(k): int(v)
    for k, v in p.Y2CAT.items()
}

config = {
    "mode": "val",
    "classes": 74,
    "size": 224,
    "epochs": 25,
    "seed": 42,
    "aihub": p.AIHUB,
    "class_map": class_map,
    "val_ids": val_ids
}

ckpt = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

assert ckpt["config"] == config, (
    "Classifier configuration mismatch"
)

model = torchvision.models.resnet18(
    weights=None
)

model.fc = nn.Linear(
    model.fc.in_features,
    p.NC
)

model.load_state_dict(
    ckpt["state_dict"]
)

model = model.to(p.DEV).eval()

models = [model]

print("\n===== EXP-048 Configuration =====")
print("Device:", p.DEV)
print("Classifier classes:", p.NC)
print("Classifier checkpoint:", CHECKPOINT)
print("Classifier training: None")
print("Validation images:", len(val_ids))

# --------------------------------------
# 2. 기존 및 결합 예측 불러오기
# --------------------------------------

base = pd.read_csv(BASE_CSV)
fused = pd.read_csv(FUSED_CSV)

assert len(base) == len(fused) == 1122

fused = (
    fused.set_index("annotation_id")
    .loc[base["annotation_id"]]
    .reset_index()
)

for col in [
    "annotation_id",
    "image_id",
    "category_id",
    "score"
]:
    assert np.array_equal(
        base[col].to_numpy(),
        fused[col].to_numpy()
    ), f"Mismatch: {col}"

base["box_id"] = base.groupby(
    ["image_id"] + BOX,
    sort=False
).ngroup()

fused["box_id"] = base["box_id"]

base_boxes = (
    base.drop_duplicates("box_id")
    .set_index("box_id")
)

fused_boxes = (
    fused.drop_duplicates("box_id")
    .set_index("box_id")
)

assert len(base_boxes) == 374
assert len(fused_boxes) == 374

assert base.groupby("box_id").size().eq(3).all()

print("Physical boxes:", len(base_boxes))
print("Original prediction rows:", len(base))

# --------------------------------------
# 3. Validation 이미지 설정
# --------------------------------------

with open(
    ROOT / "data/coco_clean/annotations.json",
    encoding="utf-8"
) as f:
    ann = json.load(f)

n2i = {
    im["file_name"]: int(im["id"])
    for im in ann["images"]
}

vdir = ROOT / "data/yolo/images/val"

paths = [
    str(path)
    for path in sorted(vdir.iterdir())
    if path.name in n2i
    and n2i[path.name] in val_ids
]

assert len(paths) == 34

assert {
    n2i[Path(path).name]
    for path in paths
} == set(val_ids)

gt = ev.load_gt(
    str(ROOT / "data/coco_clean")
)

# --------------------------------------
# 4. 좌표 변환 및 평가 함수
# --------------------------------------

def xywh_to_xyxy(boxes):

    result = np.asarray(
        boxes, dtype=np.float64
    ).copy()

    result[:, 2] += result[:, 0]
    result[:, 3] += result[:, 1]

    return result


def to_numpy(value):

    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def evaluate(data):

    old = ev.IOU_THRS

    try:
        ev.IOU_THRS = np.array([0.95])

        ap95 = float(
            ev.map_75_95(
                gt, data, val_ids
            )
        )

        ev.IOU_THRS = np.linspace(
            0.75, 0.95, 5
        )

        map75 = float(
            ev.map_75_95(
                gt, data, val_ids
            )
        )

    finally:
        ev.IOU_THRS = old

    return ap95, map75


def format_rows(rows):

    data = pd.DataFrame(rows)

    data.insert(
        0,
        "annotation_id",
        range(1, len(data) + 1)
    )

    return data


# --------------------------------------
# 5. 기존 점수 재현 및 결합 박스 재분류
# --------------------------------------

original_rows = []
new_rows = []
changes = []

start = time.time()

with torch.inference_mode():

    detector = p.detect(
        str(WEIGHTS),
        paths,
        imgsz=960
    )

    for i, item in enumerate(detector, 1):

        path, rgb, box, conf, ycls = item

        iid = n2i[Path(path).name]

        box = to_numpy(box)
        conf = to_numpy(conf).reshape(-1)
        ycls = to_numpy(ycls)

        anchors = base_boxes[
            base_boxes["image_id"] == iid
        ]

        anchor_xyxy = xywh_to_xyxy(
            anchors[BOX].to_numpy()
        )

        assert len(box) == len(anchors), (
            f"Box count mismatch: image {iid}"
        )

        if len(box) == 0:
            continue

        # 기존 CSV 박스와 실제 검출 박스를
        # 좌표 기준으로 정확히 1:1 연결.
        distance = np.max(
            np.abs(
                box[:, None, :]
                - anchor_xyxy[None, :, :]
            ),
            axis=2
        )

        rr, cc = linear_sum_assignment(
            distance
        )

        assert distance[rr, cc].max() < 0.01, (
            f"Anchor coordinate mismatch: {iid}"
        )

        order = np.empty(
            len(box), dtype=int
        )

        order[rr] = cc

        box_ids = (
            anchors.index.to_numpy()[order]
        )

        new_box = xywh_to_xyxy(
            fused_boxes.loc[
                box_ids, BOX
            ].to_numpy()
        )

        assert np.all(
            new_box[:, 2] > new_box[:, 0]
        )

        assert np.all(
            new_box[:, 3] > new_box[:, 1]
        )

        # 기존 crop 함수 및 TTA 재사용.
        original_pils = [
            p.crop(rgb, *b)
            for b in box
        ]

        fused_pils = [
            p.crop(rgb, *b)
            for b in new_box
        ]

        original_prob = p.cls_probs(
            models,
            original_pils
        )

        fused_prob = p.cls_probs(
            models,
            fused_pils
        )

        # 동일 Detector Confidence와 ycls 유지.
        original_rows.extend(
            p.rows_for(
                iid,
                box,
                conf,
                ycls,
                original_prob,
                "cls3"
            )
        )

        new_rows.extend(
            p.rows_for(
                iid,
                new_box,
                conf,
                ycls,
                fused_prob,
                "cls3"
            )
        )

        for j, bid in enumerate(box_ids):

            old_prob = original_prob[j]
            new_prob = fused_prob[j]

            old_top1 = int(old_prob.argmax())
            new_top1 = int(new_prob.argmax())

            old_top3 = set(
                old_prob.argsort()[-3:]
            )

            new_top3 = set(
                new_prob.argsort()[-3:]
            )

            changes.append({
                "image_id": int(iid),
                "box_id": int(bid),
                "detector_confidence": float(conf[j]),
                "box_changed": bool(
                    np.max(
                        np.abs(new_box[j] - box[j])
                    ) > 0.001
                ),
                "old_category": p.Y2CAT[old_top1],
                "new_category": p.Y2CAT[new_top1],
                "top1_changed": old_top1 != new_top1,
                "top3_changed": old_top3 != new_top3,
                "old_top1_prob": float(old_prob.max()),
                "new_top1_prob": float(new_prob.max()),
                "prob_delta": float(
                    new_prob.max() - old_prob.max()
                )
            })

        if i == 1 or i % 5 == 0 or i == len(paths):

            print(
                f"Inference {i}/{len(paths)} | "
                f"Elapsed {time.time()-start:.2f}s",
                flush=True
            )

original = format_rows(original_rows)
reclassified = format_rows(new_rows)

assert len(original) == 1122
assert len(reclassified) == 1122

# --------------------------------------
# 6. 기존 결과 재현 검증
# --------------------------------------

print("\n===== Baseline Reproduction =====")

base_ap, base_map = evaluate(
    base.drop(columns=["box_id"])
)

repro_ap, repro_map = evaluate(original)

print("Saved baseline AP95:",
      f"{base_ap:.6f}")

print("Reproduced AP95:",
      f"{repro_ap:.6f}")

print("Saved baseline mAP75-95:",
      f"{base_map:.6f}")

print("Reproduced mAP75-95:",
      f"{repro_map:.6f}")

original.to_csv(
    OUT / "baseline_reproduced.csv",
    index=False
)

assert abs(base_map - 0.9777873439517865) < 0.00001

assert abs(repro_map - base_map) < 0.00001, (
    "Baseline reproduction mismatch"
)

assert abs(repro_ap - base_ap) < 0.00001, (
    "Baseline AP95 mismatch"
)

print("Baseline reproduction: PASSED")

# --------------------------------------
# 7. 최종 평가
# --------------------------------------

fusion_ap, fusion_map = evaluate(
    fused.drop(columns=["box_id"])
)

assert abs(fusion_map - 0.986483) < 0.00001

new_ap, new_map = evaluate(reclassified)

reclassified.to_csv(
    OUT / "EXP-048_val_cls3.csv",
    index=False
)

comparison = pd.DataFrame([
    {
        "experiment": "EXP-039A",
        "method": "Original box + original class",
        "AP95": base_ap,
        "mAP75-95": base_map
    },
    {
        "experiment": "EXP-047D",
        "method": "Fused box + fixed class",
        "AP95": fusion_ap,
        "mAP75-95": fusion_map
    },
    {
        "experiment": "EXP-048",
        "method": "Fused box + reclassification",
        "AP95": new_ap,
        "mAP75-95": new_map
    }
])

comparison["delta_AP95"] = (
    comparison["AP95"] - base_ap
)

comparison["delta_mAP75_95"] = (
    comparison["mAP75-95"] - base_map
)

comparison.to_csv(
    OUT / "reclassification_results.csv",
    index=False
)

print("\n===== EXP-048 Final Comparison =====")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# --------------------------------------
# 8. 분류 및 Score 변화 분석
# --------------------------------------

change_df = pd.DataFrame(changes)

assert len(change_df) == 374

change_df.to_csv(
    OUT / "classification_changes.csv",
    index=False
)

changed = change_df[
    change_df["box_changed"]
].copy()

print("\n===== Classification Changes =====")

print("Total boxes:", len(change_df))

print("Coordinate changed boxes:", len(changed))

print("Top1 changed:",
      int(changed["top1_changed"].sum()))

print("Top3 set changed:",
      int(changed["top3_changed"].sum()))

print("Mean old probability:",
      f"{changed['old_top1_prob'].mean():.6f}")

print("Mean new probability:",
      f"{changed['new_top1_prob'].mean():.6f}")

print("Mean probability delta:",
      f"{changed['prob_delta'].mean():+.6f}")

print("Probability increased:",
      int((changed["prob_delta"] > 0).sum()))

print("Probability decreased:",
      int((changed["prob_delta"] < 0).sum()))

print("\n===== EXP-047D vs EXP-048 =====")

print(
    f"AP95: {fusion_ap:.6f} -> {new_ap:.6f} "
    f"(Delta {new_ap-fusion_ap:+.6f})"
)

print(
    f"mAP75-95: {fusion_map:.6f} -> {new_map:.6f} "
    f"(Delta {new_map-fusion_map:+.6f})"
)

summary = {
    "baseline_AP95": base_ap,
    "baseline_mAP75_95": base_map,
    "fusion_AP95": fusion_ap,
    "fusion_mAP75_95": fusion_map,
    "reclassified_AP95": new_ap,
    "reclassified_mAP75_95": new_map,
    "changed_boxes": len(changed),
    "top1_changed": int(
        changed["top1_changed"].sum()
    ),
    "top3_changed": int(
        changed["top3_changed"].sum()
    ),
    "elapsed_seconds": time.time()-start
}

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\nSaved:", OUT)

print("\n===== EXP-048 Completed =====")
