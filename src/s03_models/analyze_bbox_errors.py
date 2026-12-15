from pathlib import Path
import sys
import copy
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path.cwd()

sys.path.insert(
    0, str(ROOT / "src/s04_evaluation")
)

import evaluate as ev

OUT = ROOT / "runs/EXP-044"
OUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--pred",
    type=Path,
    default=None
)

args = parser.parse_args()

# --------------------------------------
# 1. Validation 예측 CSV 선택
# --------------------------------------

required = {
    "image_id", "category_id",
    "bbox_x", "bbox_y",
    "bbox_w", "bbox_h", "score"
}

if args.pred is None:

    candidates = []

    for path in sorted(
        (ROOT / "runs/EXP-039").rglob("*.csv")
    ):
        cols = set(
            pd.read_csv(path, nrows=0).columns
        )

        if required.issubset(cols):
            candidates.append(path)

    assert candidates, "Prediction CSV not found"

    print("\n===== Prediction CSV candidates =====")

    for i, path in enumerate(candidates, 1):
        print(f"{i}. {path.relative_to(ROOT)}")

    print("\nSelect EXP-039A (EXP-038 best.pt).")

    choice = int(input("File number: "))

    assert 1 <= choice <= len(candidates)

    pred_path = candidates[choice - 1]

else:
    pred_path = args.pred

pred = pd.read_csv(pred_path)

assert required.issubset(pred.columns)
assert not pred[list(required)].isna().any().any()

pred["image_id"] = pred["image_id"].astype(int)
pred["category_id"] = pred["category_id"].astype(int)

assert (pred["bbox_w"] > 0).all()
assert (pred["bbox_h"] > 0).all()
assert pred["score"].between(0, 1).all()

# --------------------------------------
# 2. Ground Truth 및 Validation ID
# --------------------------------------

val_ids = {
    int(x)
    for x in (
        ROOT / "splits/val_ids.txt"
    ).read_text().split()
}

gt = ev.load_gt(str(ROOT / "data/coco_clean"))

gt_ann = [
    a for a in gt["annotations"]
    if int(a["image_id"]) in val_ids
]

gt_df = pd.DataFrame(gt_ann)

assert len(val_ids) == 34, "Unexpected val count"
assert len(gt_df) == 105, "Unexpected GT count"

extra_ids = set(pred["image_id"]) - val_ids

assert not extra_ids, "Non-validation predictions found"

names = {
    int(c["id"]): c["name"]
    for c in gt["categories"]
}

image_info = {
    int(im["id"]): im
    for im in gt["images"]
}

print("\n===== EXP-044 Configuration =====")
print("Prediction:", pred_path)
print("Validation images:", len(val_ids))
print("GT objects:", len(gt_df))
print("Prediction rows:", len(pred))

# --------------------------------------
# 3. 기존 평가 점수 재확인
# --------------------------------------

base_map = float(
    ev.map_75_95(gt, pred, sorted(val_ids))
)

print(f"Baseline mAP75-95: {base_map:.6f}")

if abs(base_map - 0.9777873439517865) > 0.00001:
    raise RuntimeError(
        "Baseline mismatch. "
        "Select EXP-039A prediction CSV."
    )

# --------------------------------------
# 4. IoU 함수
# --------------------------------------

def iou(a, b):

    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)

    ix = max(
        0,
        min(ax + aw, bx + bw) - max(ax, bx)
    )

    iy = max(
        0,
        min(ay + ah, by + bh) - max(ay, by)
    )

    inter = ix * iy
    union = aw * ah + bw * bh - inter

    return inter / union if union > 0 else 0.0


BOX = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]

# cls3는 하나의 박스에 최대 3개 클래스 후보를
# 저장하므로 동일 좌표는 하나의 물리적 박스로 묶음.

pred["box_id"] = pred.groupby(
    ["image_id"] + BOX,
    sort=False
).ngroup()

unique_boxes = (
    pred.sort_values("score", ascending=False)
    .drop_duplicates("box_id")
)

records = []
oracle_rows = []

# --------------------------------------
# 5. GT와 예측 박스 1:1 매칭
# --------------------------------------

for image_id in sorted(val_ids):

    g = gt_df[
        gt_df["image_id"] == image_id
    ].reset_index(drop=True)

    p = unique_boxes[
        unique_boxes["image_id"] == image_id
    ].reset_index(drop=True)

    matrix = np.zeros((len(g), len(p)))

    for gi, grow in g.iterrows():
        for pi, prow in p.iterrows():
            matrix[gi, pi] = iou(
                grow["bbox"],
                prow[BOX].values
            )

    matches = {}

    if len(g) and len(p):
        # IoU 0.5 이상 매칭 수를 우선 최대화하고
        # 그 안에서 전체 IoU를 최대화.
        reward = (
            matrix
            + (matrix >= 0.5) * (len(g) + 1)
        )

        rr, cc = linear_sum_assignment(-reward)

        matches = {
            int(r): int(c)
            for r, c in zip(rr, cc)
            if matrix[r, c] >= 0.5
        }

    for gi, grow in g.iterrows():

        gx, gy, gw, gh = map(float, grow["bbox"])

        cat = int(grow["category_id"])

        rec = {
            "image_id": int(image_id),
            "gt_id": int(grow["id"]),
            "category_id": cat,
            "class_name": names.get(cat, str(cat)),
            "gt_x": gx,
            "gt_y": gy,
            "gt_w": gw,
            "gt_h": gh,
            "gt_area": gw * gh,
            "matched": False,
            "iou": 0.0,
            "max_candidate_iou": (
                float(matrix[gi].max())
                if len(p) else 0.0
            ),
            "top1_correct": False,
            "top3_correct": False,
            "error_type": "unmatched"
        }

        if gi not in matches:
            records.append(rec)
            continue

        pi = matches[gi]

        prow = p.iloc[pi]

        px, py, pw, ph = map(
            float, prow[BOX].values
        )

        quality = float(matrix[gi, pi])

        group = pred[
            pred["box_id"] == prow["box_id"]
        ].sort_values("score", ascending=False)

        top1 = int(group.iloc[0]["category_id"])

        cats = (
            group["category_id"]
            .drop_duplicates()
            .head(3)
            .tolist()
        )

        correct = group[
            group["category_id"] == cat
        ]

        rec.update({
            "matched": True,
            "iou": quality,
            "box_id": int(prow["box_id"]),
            "pred_x": px,
            "pred_y": py,
            "pred_w": pw,
            "pred_h": ph,
            "pred_category": top1,
            "top1_correct": top1 == cat,
            "top3_correct": cat in cats,
            "top1_score": float(group.iloc[0]["score"]),
            "correct_class_score": (
                float(correct["score"].max())
                if len(correct) else np.nan
            ),
            "center_dx_px": (
                px + pw / 2 - gx - gw / 2
            ),
            "center_dy_px": (
                py + ph / 2 - gy - gh / 2
            ),
            "width_error_px": pw - gw,
            "height_error_px": ph - gh,
            "width_error_pct": (
                (pw / gw - 1) * 100
            ),
            "height_error_pct": (
                (ph / gh - 1) * 100
            )
        })

        if quality < 0.95:
            rec["error_type"] = "localization"

            if cat not in cats:
                rec["error_type"] = (
                    "localization_and_classification"
                )

        elif cat not in cats:
            rec["error_type"] = "classification"

        elif top1 != cat:
            rec["error_type"] = "top1_error_top3_correct"

        else:
            rec["error_type"] = "correct"

        records.append(rec)

        # Oracle: 정답 클래스를 부여하고
        # 매칭된 박스만 남기는 낙관적 진단 지표.
        oracle_rows.append({
            "image_id": int(image_id),
            "category_id": cat,
            "bbox_x": px,
            "bbox_y": py,
            "bbox_w": pw,
            "bbox_h": ph,
            "score": float(group["score"].max()),
            "oracle_iou": quality
        })

df = pd.DataFrame(records)

df.to_csv(
    OUT / "bbox_error_details.csv",
    index=False
)

matched = df[df["matched"]].copy()

failures = df[
    (df["iou"] < 0.95)
    | (~df["top3_correct"])
].sort_values("iou")

failures.to_csv(
    OUT / "failure_cases.csv",
    index=False
)

# --------------------------------------
# 6. 전체 오류 통계
# --------------------------------------

summary = {
    "validation_images": len(val_ids),
    "gt_objects": len(df),
    "prediction_rows": len(pred),
    "unique_prediction_boxes": len(unique_boxes),
    "matched_objects": len(matched),
    "unmatched_objects": int((~df["matched"]).sum()),
    "mean_iou_matched": float(matched["iou"].mean()),
    "median_iou_matched": float(matched["iou"].median()),
    "iou_below_095": int((df["iou"] < 0.95).sum()),
    "max_candidate_iou_below_095": int(
        (df["max_candidate_iou"] < 0.95).sum()
    ),
    "top1_accuracy_matched": float(
        matched["top1_correct"].mean()
    ),
    "top3_accuracy_matched": float(
        matched["top3_correct"].mean()
    ),
    "mean_center_dx_px": float(
        matched["center_dx_px"].mean()
    ),
    "mean_center_dy_px": float(
        matched["center_dy_px"].mean()
    ),
    "mean_abs_center_dx_px": float(
        matched["center_dx_px"].abs().mean()
    ),
    "mean_abs_center_dy_px": float(
        matched["center_dy_px"].abs().mean()
    ),
    "mean_width_error_pct": float(
        matched["width_error_pct"].mean()
    ),
    "mean_height_error_pct": float(
        matched["height_error_pct"].mean()
    )
}

print("\n===== Bounding Box Error Summary =====")

for k, v in summary.items():
    print(f"{k}: {v}")

print("\n===== Error Types =====")
print(df["error_type"].value_counts())

# --------------------------------------
# 7. 클래스별 및 크기별 오차
# --------------------------------------

class_summary = (
    df.groupby(["category_id", "class_name"])
    .agg(
        objects=("iou", "size"),
        mean_iou=("iou", "mean"),
        min_iou=("iou", "min"),
        below_095=("iou", lambda x: (x < 0.95).sum()),
        top1_acc=("top1_correct", "mean"),
        top3_acc=("top3_correct", "mean")
    )
    .reset_index()
    .sort_values("mean_iou")
)

# 팀 평가기를 이용해 실제 클래스별 AP95 산출.
# 미등장 클래스는 제외.

def eval_at95(ground_truth, predictions):

    old = ev.IOU_THRS

    try:
        ev.IOU_THRS = np.array([0.95])

        return float(
            ev.map_75_95(
                ground_truth,
                predictions,
                sorted(val_ids)
            )
        )
    finally:
        ev.IOU_THRS = old


class_ap = {}

for cat in class_summary["category_id"]:

    class_gt = copy.deepcopy(gt)

    class_gt["categories"] = [
        c for c in gt["categories"]
        if int(c["id"]) == int(cat)
    ]

    class_gt["annotations"] = [
        a for a in gt_ann
        if int(a["category_id"]) == int(cat)
    ]

    class_pred = pred[
        pred["category_id"] == cat
    ].copy()

    class_ap[int(cat)] = (
        eval_at95(class_gt, class_pred)
        if len(class_pred) else 0.0
    )

class_summary["AP95"] = (
    class_summary["category_id"].map(class_ap)
)

class_summary.to_csv(
    OUT / "class_error_summary.csv",
    index=False
)

df["size_group"] = pd.qcut(
    df["gt_area"],
    q=3,
    duplicates="drop"
)

size_summary = (
    df.groupby("size_group", observed=True)
    .agg(
        objects=("iou", "size"),
        mean_iou=("iou", "mean"),
        below_095=("iou", lambda x: (x < 0.95).sum())
    )
    .reset_index()
)

size_summary.to_csv(
    OUT / "size_error_summary.csv",
    index=False
)

print("\n===== Weakest Classes =====")
print(class_summary.head(10).to_string(index=False))

print("\n===== Size Analysis =====")
print(size_summary.to_string(index=False))

# --------------------------------------
# 8. Oracle 진단 평가
# --------------------------------------

def submission_format(data):

    data = data.drop(
        columns=["annotation_id"],
        errors="ignore"
    ).copy()

    data = data[
        ["image_id", "category_id"] + BOX + ["score"]
    ]

    data.insert(
        0, "annotation_id",
        np.arange(1, len(data) + 1)
    )

    return data


oracle = pd.DataFrame(oracle_rows)

assert len(oracle), "No matched predictions"

# 기존 예측 좌표와 클래스는 유지하고
# 정답과의 최대 IoU를 score로 사용.
# GT를 이용한 진단용이며 실제 제출에 사용 금지.

rank_oracle = pred.copy()

gt_lookup = {}

for a in gt_ann:
    key = (
        int(a["image_id"]),
        int(a["category_id"])
    )
    gt_lookup.setdefault(key, []).append(a["bbox"])

rank_oracle["score"] = [
    max(
        [
            iou(row[BOX].values, b)
            for b in gt_lookup.get(
                (int(row["image_id"]),
                 int(row["category_id"])),
                []
            )
        ],
        default=0.0
    )
    for _, row in pred.iterrows()
]

class_oracle = submission_format(oracle)

full_oracle = oracle.copy()
full_oracle["score"] = full_oracle["oracle_iou"]
full_oracle = submission_format(full_oracle)

variants = {
    "original": submission_format(pred),
    "score_oracle": submission_format(rank_oracle),
    "class_and_fp_oracle": class_oracle,
    "matched_class_score_oracle": full_oracle
}

oracle_results = []

for name, data in variants.items():

    oracle_results.append({
        "method": name,
        "AP95": eval_at95(gt, data),
        "mAP75-95": float(
            ev.map_75_95(
                gt, data, sorted(val_ids)
            )
        )
    })

oracle_df = pd.DataFrame(oracle_results)

oracle_df.to_csv(
    OUT / "oracle_comparison.csv",
    index=False
)

print("\n===== Oracle Comparison =====")
print(oracle_df.to_string(index=False))

# --------------------------------------
# 9. IoU 분포 그래프
# --------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    df["iou"],
    bins=np.linspace(0, 1, 51),
    edgecolor="black"
)

ax.axvline(
    0.95,
    linestyle="--",
    color="red",
    label="IoU 0.95"
)

ax.set_xlabel("Matched IoU")
ax.set_ylabel("GT object count")
ax.set_title("EXP-044 Bounding Box IoU Distribution")
ax.legend()

fig.tight_layout()

fig.savefig(
    OUT / "iou_distribution.png",
    dpi=160
)

plt.close(fig)

# --------------------------------------
# 10. Width / Height 오차 그래프
# --------------------------------------

fig, ax = plt.subplots(figsize=(7, 7))

ax.scatter(
    matched["width_error_pct"],
    matched["height_error_pct"],
    alpha=0.7
)

ax.axhline(0, linestyle="--")
ax.axvline(0, linestyle="--")

ax.set_xlabel("Width error (%)")
ax.set_ylabel("Height error (%)")
ax.set_title("EXP-044 Box Size Error")

fig.tight_layout()

fig.savefig(
    OUT / "box_size_error.png",
    dpi=160
)

plt.close(fig)

# --------------------------------------
# 11. GT / 예측 박스 시각화
# --------------------------------------

VIS = OUT / "visualizations"
VIS.mkdir(exist_ok=True)

image_paths = {}

for path in (
    ROOT / "data/yolo/images/val"
).rglob("*"):

    if path.suffix.lower() in {
        ".png", ".jpg", ".jpeg"
    }:
        image_paths[path.name] = path
        image_paths[path.stem] = path

worst = failures.head(10)

saved_images = 0

for _, row in worst.iterrows():

    iid = int(row["image_id"])
    gid = int(row["gt_id"])

    info = image_info.get(iid, {})

    filename = Path(
        str(info.get("file_name", ""))
    )

    path = (
        image_paths.get(filename.name)
        or image_paths.get(filename.stem)
        or image_paths.get(str(iid))
    )

    if path is None:
        print("Image not found:", iid)
        continue

    img = Image.open(path).convert("RGB")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)

    ax.add_patch(Rectangle(
        (row["gt_x"], row["gt_y"]),
        row["gt_w"],
        row["gt_h"],
        fill=False,
        color="lime",
        linewidth=2,
        label="GT"
    ))

    if row["matched"]:
        ax.add_patch(Rectangle(
            (row["pred_x"], row["pred_y"]),
            row["pred_w"],
            row["pred_h"],
            fill=False,
            color="red",
            linewidth=2,
            linestyle="--",
            label="Prediction"
        ))

    ax.set_title(
        f"Image {iid} / GT {gid}\n"
        f"IoU={row['iou']:.5f} / "
        f"{row['error_type']}"
    )

    ax.legend()
    ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        VIS / f"{iid}_{gid}.png",
        dpi=160
    )

    plt.close(fig)

    saved_images += 1

summary["saved_failure_images"] = saved_images

summary["prediction_file"] = str(pred_path)

with open(
    OUT / "summary.json", "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary, f,
        ensure_ascii=False,
        indent=2
    )

print("\n===== Worst 10 Objects =====")

print(
    df.nsmallest(10, "iou")[
        [
            "image_id",
            "class_name",
            "iou",
            "max_candidate_iou",
            "error_type"
        ]
    ].to_string(index=False)
)

print("\nSaved:", OUT)
print("Failure visualizations:", saved_images)
print("\n===== EXP-044 Analysis Completed =====")
