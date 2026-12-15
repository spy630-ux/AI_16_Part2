from pathlib import Path
import gc
import json
import argparse

import numpy as np
import pandas as pd
import torch

from scipy.optimize import linear_sum_assignment

import pill_cls as p

ROOT = Path.cwd()

OUT = ROOT / "runs/EXP-046"
OUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--device",
    choices=["cpu", "mps"],
    default="mps"
)

args = parser.parse_args()

p.DEV = torch.device(args.device)

MODELS = {
    "EXP-038": {
        "weights": (
            "runs/EXP-038-CLASS-AGNOSTIC-V2/"
            "weights/best.pt"
        ),
        "imgsz": 960
    },
    "EXP-041": {
        "weights": (
            "runs/EXP-041-AP95-1280/"
            "weights/best.pt"
        ),
        "imgsz": 1280
    },
    "EXP-042": {
        "weights": (
            "runs/EXP-042-AP95-BOX-DFL/"
            "weights/best.pt"
        ),
        "imgsz": 960
    },
    "EXP-043": {
        "weights": (
            "runs/EXP-043-AP95-FINETUNE/"
            "weights/epoch15.pt"
        ),
        "imgsz": 960
    }
}

# -----------------------------------
# 1. 기존 GT 및 Validation 불러오기
# -----------------------------------

gt = pd.read_csv(
    ROOT / "runs/EXP-044/bbox_error_details.csv"
)

assert len(gt) == 105

gt = gt.sort_values(
    ["image_id", "gt_id"]
).reset_index(drop=True)

val_ids = set(
    gt["image_id"].astype(int)
)

assert len(val_ids) == 34

ann_path = (
    ROOT / "data/coco_clean/annotations.json"
)

with open(ann_path, encoding="utf-8") as f:
    annotations = json.load(f)

name2id = {}

for im in annotations["images"]:
    name = Path(im["file_name"])
    name2id[name.name] = int(im["id"])
    name2id[name.stem] = int(im["id"])

paths = []
path2id = {}

for path in sorted(
    (ROOT / "data/yolo/images/val").rglob("*")
):

    if path.suffix.lower() not in {
        ".png", ".jpg", ".jpeg"
    }:
        continue

    iid = name2id.get(
        path.name,
        name2id.get(path.stem)
    )

    if iid is None and path.stem.isdigit():
        iid = int(path.stem)

    if iid in val_ids:
        paths.append(path)
        path2id[str(path.resolve())] = iid

assert len(paths) == 34, (
    f"Expected 34 images, found {len(paths)}"
)

assert set(path2id.values()) == val_ids

for config in MODELS.values():
    assert (ROOT / config["weights"]).is_file()

print("\n===== EXP-046 Configuration =====")
print("Device:", p.DEV)
print("Models:", len(MODELS))
print("Validation images:", len(paths))
print("GT objects:", len(gt))

# -----------------------------------
# 2. IoU 계산
# -----------------------------------

def box_iou(a, b):

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    iw = max(
        0,
        min(ax+aw, bx+bw)-max(ax,bx)
    )

    ih = max(
        0,
        min(ay+ah, by+bh)-max(ay,by)
    )

    inter = iw * ih
    union = aw*ah + bw*bh - inter

    return inter/union if union > 0 else 0.0


GT_BOX = ["gt_x", "gt_y", "gt_w", "gt_h"]

PRED_BOX = [
    "bbox_x", "bbox_y",
    "bbox_w", "bbox_h"
]

result = gt[
    ["image_id", "gt_id", "class_name"]
    + GT_BOX
].copy()

# -----------------------------------
# 3. 모델별 검출 추론
# -----------------------------------

for name, config in MODELS.items():

    print(f"\n===== {name} =====")
    print("Weights:", config["weights"])
    print("imgsz:", config["imgsz"])

    records = []

    detected = p.detect(
        str(ROOT / config["weights"]),
        paths,
        imgsz=config["imgsz"]
    )

    for i, item in enumerate(detected, 1):

        path, rgb, boxes, conf, sc = item

        iid = path2id[
            str(Path(path).resolve())
        ]

        boxes = np.asarray(
            torch.as_tensor(boxes)
            .detach().cpu()
        )

        conf = np.asarray(
            torch.as_tensor(conf)
            .detach().cpu()
        ).reshape(-1)

        for j, box in enumerate(boxes):

            x1, y1, x2, y2 = map(float, box)

            if x2 <= x1 or y2 <= y1:
                continue

            records.append({
                "image_id": iid,
                "bbox_x": x1,
                "bbox_y": y1,
                "bbox_w": x2-x1,
                "bbox_h": y2-y1,
                "score": float(conf[j])
            })

        if i == 1 or i % 10 == 0 or i == 34:
            print(f"{name}: {i}/34 images")

    pred = pd.DataFrame(
        records,
        columns=[
            "image_id",
            *PRED_BOX,
            "score"
        ]
    )

    pred.to_csv(
        OUT / f"{name}_predictions.csv",
        index=False
    )

    print("Candidate boxes:", len(pred))

    # -----------------------------------
    # 4. GT 기준 1:1 매칭
    # -----------------------------------

    result[name] = 0.0
    result[f"{name}_max_candidate_iou"] = 0.0

    for suffix in [
        "x", "y", "w", "h",
        "score", "center_dx",
        "center_dy", "width_error_pct",
        "height_error_pct"
    ]:
        result[f"{name}_{suffix}"] = np.nan

    for iid in sorted(val_ids):

        g = gt[
            gt["image_id"] == iid
        ]

        q = pred[
            pred["image_id"] == iid
        ].reset_index(drop=True)

        if q.empty:
            continue

        gidx = g.index.to_list()

        matrix = np.zeros(
            (len(g), len(q))
        )

        for gi, (_, grow) in enumerate(
            g.iterrows()
        ):
            for pi, prow in q.iterrows():

                matrix[gi, pi] = box_iou(
                    grow[GT_BOX].values,
                    prow[PRED_BOX].values
                )

        for gi, idx in enumerate(gidx):
            result.loc[
                idx,
                f"{name}_max_candidate_iou"
            ] = matrix[gi].max()

        reward = (
            matrix
            + (matrix >= 0.5) * (len(g)+1)
        )

        rr, cc = linear_sum_assignment(
            -reward
        )

        for gi, pi in zip(rr, cc):

            quality = float(matrix[gi, pi])

            if quality < 0.5:
                continue

            idx = gidx[gi]

            grow = g.iloc[gi]
            prow = q.iloc[pi]

            gx, gy, gw, gh = map(
                float, grow[GT_BOX].values
            )

            px, py, pw, ph = map(
                float, prow[PRED_BOX].values
            )

            result.loc[idx, name] = quality

            result.loc[idx, [
                f"{name}_x",
                f"{name}_y",
                f"{name}_w",
                f"{name}_h",
                f"{name}_score",
                f"{name}_center_dx",
                f"{name}_center_dy",
                f"{name}_width_error_pct",
                f"{name}_height_error_pct"
            ]] = [
                px, py, pw, ph,
                float(prow["score"]),
                px+pw/2-gx-gw/2,
                py+ph/2-gy-gh/2,
                (pw/gw-1)*100,
                (ph/gh-1)*100
            ]

    print(
        "Mean IoU:",
        round(result[name].mean(), 6)
    )

    print(
        "IoU >= 0.95:",
        int((result[name] >= 0.95).sum())
    )

    result.to_csv(
        OUT / "object_comparison.csv",
        index=False
    )

    del detected, pred

    gc.collect()

    if args.device == "mps":
        torch.mps.empty_cache()

# -----------------------------------
# 5. 기존 EXP-044 결과 재현 확인
# -----------------------------------

baseline = gt["iou"].to_numpy()

delta = np.abs(
    result["EXP-038"].to_numpy()
    - baseline
)

print("\n===== Baseline Reproduction =====")

print("Mean absolute IoU difference:",
      f"{delta.mean():.8f}")

print("Max absolute IoU difference:",
      f"{delta.max():.8f}")

if delta.max() > 0.0001:
    raise RuntimeError(
        "EXP-038 baseline mismatch. "
        "Check detector and coordinate settings "
        "before interpreting results."
    )

# -----------------------------------
# 6. 모델별 비교
# -----------------------------------

model_names = list(MODELS)

bad = result["EXP-038"] < 0.95
good = ~bad

summary = []

for name in model_names:

    scores = result[name]

    summary.append({
        "model": name,
        "mean_iou": scores.mean(),
        "median_iou": scores.median(),
        "matched": int((scores >= 0.5).sum()),
        "pass_095": int((scores >= 0.95).sum()),
        "fail_095": int((scores < 0.95).sum()),
        "recovered_baseline_failures": int(
            (bad & (scores >= 0.95)).sum()
        ),
        "new_failures": int(
            (good & (scores < 0.95)).sum()
        )
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "model_summary.csv",
    index=False
)

print("\n===== Model Summary =====")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# -----------------------------------
# 7. 모델 간 상호 보완 Oracle
# -----------------------------------

result["oracle_best_iou"] = (
    result[model_names].max(axis=1)
)

result["oracle_best_model"] = (
    result[model_names].idxmax(axis=1)
)

oracle_pass = int(
    (result["oracle_best_iou"] >= 0.95).sum()
)

recovered = int(
    (
        bad
        & (result["oracle_best_iou"] >= 0.95)
    ).sum()
)

print("\n===== Multi-Model Oracle =====")

print("GT objects:", len(result))

print("Baseline pass:",
      int((~bad).sum()))

print("Oracle pass:", oracle_pass)

print("Oracle fail:", len(result)-oracle_pass)

print("Recovered baseline failures:",
      f"{recovered}/{int(bad.sum())}")

print("Oracle mean IoU:",
      f"{result['oracle_best_iou'].mean():.6f}")

# -----------------------------------
# 8. 기존 실패 객체 비교
# -----------------------------------

failure_comparison = result[
    bad
].copy()

failure_comparison = failure_comparison[
    [
        "image_id",
        "gt_id",
        "class_name",
        *model_names,
        "oracle_best_model",
        "oracle_best_iou"
    ]
].sort_values("EXP-038")

failure_comparison.to_csv(
    OUT / "failure_comparison.csv",
    index=False
)

print("\n===== Original Failure Cases =====")

print(
    failure_comparison.drop(columns=["gt_id"])
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# -----------------------------------
# 9. 모델별 결합 잠재력
# -----------------------------------

pair_summary = []

for name in model_names[1:]:

    best = result[
        ["EXP-038", name]
    ].max(axis=1)

    pair_summary.append({
        "pair": f"EXP-038 + {name}",
        "oracle_mean_iou": best.mean(),
        "oracle_pass_095": int(
            (best >= 0.95).sum()
        ),
        "recovered_failures": int(
            (bad & (best >= 0.95)).sum()
        )
    })

pair_summary = pd.DataFrame(
    pair_summary
).sort_values(
    "oracle_pass_095",
    ascending=False
)

pair_summary.to_csv(
    OUT / "pair_complementarity.csv",
    index=False
)

print("\n===== Pair Complementarity =====")

print(
    pair_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

result.to_csv(
    OUT / "object_comparison.csv",
    index=False
)

print("\nSaved:", OUT)

print("\n===== EXP-046 Completed =====")
