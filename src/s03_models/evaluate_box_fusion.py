from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment

ROOT = Path.cwd()

sys.path.insert(
    0, str(ROOT / "src/s04_evaluation")
)

import evaluate as ev

OUT = ROOT / "runs/EXP-047"
OUT.mkdir(parents=True, exist_ok=True)

BOX = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]

MODELS = [
    "EXP-038",
    "EXP-041",
    "EXP-042",
    "EXP-043"
]

# --------------------------------------
# 1. 기존 예측 파일 불러오기
# --------------------------------------

base = pd.read_csv(
    ROOT / "runs/EXP-039/EXP-039A_val_cls3.csv"
)

predictions = {
    name: pd.read_csv(
        ROOT / "runs/EXP-046"
        / f"{name}_predictions.csv"
    )
    for name in MODELS
}

gt = ev.load_gt(
    str(ROOT / "data/coco_clean")
)

val_ids = sorted({
    int(x)
    for x in (
        ROOT / "splits/val_ids.txt"
    ).read_text().split()
})

assert len(val_ids) == 34
assert len(base) == 1122

gt_objects = pd.read_csv(
    ROOT / "runs/EXP-044/bbox_error_details.csv"
)

assert len(gt_objects) == 105

# 기존 cls3 후보는 동일 물리 박스로 묶음.

base["box_id"] = base.groupby(
    ["image_id"] + BOX,
    sort=False
).ngroup()

anchors = (
    base.drop_duplicates("box_id")
    [["box_id", "image_id"] + BOX]
    .sort_values("box_id")
    .reset_index(drop=True)
)

assert len(anchors) == 374

print("\n===== EXP-047 Configuration =====")
print("Validation images:", len(val_ids))
print("GT objects:", len(gt_objects))
print("Anchor boxes:", len(anchors))
print("Prediction rows:", len(base))
print("Additional training: None")
print("Classification scores: Fixed")

# --------------------------------------
# 2. IoU 계산
# --------------------------------------

def iou(a, b):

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


def iou_matrix(a, b):

    matrix = np.zeros((len(a), len(b)))

    for i, x in enumerate(a):
        for j, y in enumerate(b):
            matrix[i, j] = iou(x, y)

    return matrix


# --------------------------------------
# 3. GT 없이 모델 간 예측 박스 매칭
# --------------------------------------

MATCH_IOU = 0.85

matched_boxes = {}

for name in MODELS[1:]:

    matches = {}

    for iid in val_ids:

        a = anchors[
            anchors["image_id"] == iid
        ].reset_index(drop=True)

        b = predictions[name][
            predictions[name]["image_id"] == iid
        ].reset_index(drop=True)

        if a.empty or b.empty:
            continue

        matrix = iou_matrix(
            a[BOX].to_numpy(),
            b[BOX].to_numpy()
        )

        reward = (
            matrix
            + (matrix >= MATCH_IOU)
            * (min(len(a), len(b)) + 1)
        )

        rr, cc = linear_sum_assignment(-reward)

        for i, j in zip(rr, cc):

            if matrix[i, j] < MATCH_IOU:
                continue

            bid = int(a.iloc[i]["box_id"])

            matches[bid] = (
                b.iloc[j][BOX]
                .to_numpy(dtype=float)
            )

    matched_boxes[name] = matches

    print(
        f"{name}: "
        f"{len(matches)} matched anchor boxes"
    )

# --------------------------------------
# 4. 평가 함수
# --------------------------------------

def evaluate_scores(data):

    old = ev.IOU_THRS

    try:

        ev.IOU_THRS = np.array([0.95])

        ap95 = float(
            ev.map_75_95(gt, data, val_ids)
        )

        ev.IOU_THRS = np.linspace(
            0.75, 0.95, 5
        )

        map75 = float(
            ev.map_75_95(gt, data, val_ids)
        )

    finally:
        ev.IOU_THRS = old

    return ap95, map75


def object_metrics(boxes):

    records = []

    for iid in val_ids:

        g = gt_objects[
            gt_objects["image_id"] == iid
        ].reset_index(drop=True)

        p = boxes[
            boxes["image_id"] == iid
        ].reset_index(drop=True)

        gb = g[
            ["gt_x", "gt_y", "gt_w", "gt_h"]
        ].to_numpy()

        pb = p[BOX].to_numpy()

        quality = np.zeros(len(g))

        if len(g) and len(p):

            matrix = iou_matrix(gb, pb)

            reward = (
                matrix
                + (matrix >= 0.5)
                * (len(g) + 1)
            )

            rr, cc = linear_sum_assignment(-reward)

            for i, j in zip(rr, cc):

                if matrix[i, j] >= 0.5:
                    quality[i] = matrix[i, j]

        for i, r in g.iterrows():

            records.append({
                "image_id": int(iid),
                "gt_id": int(r["gt_id"]),
                "class_name": r["class_name"],
                "original_iou": float(r["iou"]),
                "fused_iou": float(quality[i])
            })

    return pd.DataFrame(records)


# --------------------------------------
# 5. 고정된 가중치 조합
# --------------------------------------

EXPERIMENTS = {
    "BASE":      [1, 0, 0, 0],
    "EXP-047A":  [1, 1, 0, 0],
    "EXP-047B":  [2, 1, 0, 0],
    "EXP-047C":  [1, 0, 1, 0],
    "EXP-047D":  [1, 0, 0, 1],
    "EXP-047E":  [2, 1, 1, 0],
    "EXP-047F":  [1, 1, 1, 1],
    "EXP-047G":  [2, 1, 1, 1],
    "EXP-047H":  [3, 1, 1, 1],
    "EXP-047I":  [4, 1, 1, 1]
}

summary = []
object_results = {}

# --------------------------------------
# 6. Anchor-based Weighted Box Fusion
# --------------------------------------

for exp, weights in EXPERIMENTS.items():

    print(f"\n===== {exp} =====")
    print("Weights:", weights)

    fused = anchors.copy()
    updated = 0

    for idx, anchor in anchors.iterrows():

        bid = int(anchor["box_id"])

        original = anchor[BOX].to_numpy(
            dtype=float
        )

        boxes = [original]
        ws = [weights[0]]

        for model, weight in zip(
            MODELS[1:], weights[1:]
        ):

            if weight <= 0:
                continue

            candidate = matched_boxes[
                model
            ].get(bid)

            if candidate is not None:

                boxes.append(candidate)
                ws.append(weight)

        new_box = np.average(
            np.asarray(boxes),
            axis=0,
            weights=ws
        )

        fused.loc[idx, BOX] = new_box

        if len(boxes) > 1:
            updated += 1

    # 기존 클래스 및 score 유지.
    # 좌표만 결합된 박스로 교체.

    coord_map = fused.set_index("box_id")

    result = base.copy()

    for col in BOX:

        result[col] = result["box_id"].map(
            coord_map[col]
        )

    result = result.drop(columns=["box_id"])

    assert len(result) == len(base)

    assert np.array_equal(
        result["score"].to_numpy(),
        base["score"].to_numpy()
    )

    assert np.array_equal(
        result["category_id"].to_numpy(),
        base["category_id"].to_numpy()
    )

    result.to_csv(
        OUT / f"{exp}_val_cls3.csv",
        index=False
    )

    ap95, map75 = evaluate_scores(result)

    obj = object_metrics(fused)

    original_bad = obj["original_iou"] < 0.95
    new_bad = obj["fused_iou"] < 0.95

    row = {
        "experiment": exp,
        "weights": ":".join(map(str, weights)),
        "updated_boxes": updated,
        "AP95": ap95,
        "mAP75-95": map75,
        "mean_iou": obj["fused_iou"].mean(),
        "pass_095": int((~new_bad).sum()),
        "fail_095": int(new_bad.sum()),
        "recovered": int(
            (original_bad & ~new_bad).sum()
        ),
        "new_failures": int(
            (~original_bad & new_bad).sum()
        )
    }

    summary.append(row)

    obj.to_csv(
        OUT / f"{exp}_object_details.csv",
        index=False
    )

    object_results[exp] = obj

    print(f"AP95: {ap95:.6f}")
    print(f"mAP75-95: {map75:.6f}")
    print("Pass IoU95:", row["pass_095"])
    print("Recovered:", row["recovered"])
    print("New failures:", row["new_failures"])

    if exp == "BASE":

        assert abs(
            map75 - 0.9777873439517865
        ) < 0.00001, "Baseline mAP mismatch"

        assert row["pass_095"] == 99

    pd.DataFrame(summary).to_csv(
        OUT / "fusion_results.csv",
        index=False
    )

# --------------------------------------
# 7. 최종 성능 비교
# --------------------------------------

df = pd.DataFrame(summary)

baseline = df[
    df["experiment"] == "BASE"
].iloc[0]

df["delta_AP95"] = (
    df["AP95"] - baseline["AP95"]
)

df["delta_mAP75_95"] = (
    df["mAP75-95"] - baseline["mAP75-95"]
)

df = df.sort_values(
    ["mAP75-95", "AP95"],
    ascending=False
)

df.to_csv(
    OUT / "fusion_results.csv",
    index=False
)

print("\n===== EXP-047 Fusion Results =====")

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

best = df.iloc[0]

print("\n===== Best Fusion Configuration =====")
print(best.to_string())

# --------------------------------------
# 8. 기존 실패 객체별 비교
# --------------------------------------

best_obj = object_results[
    best["experiment"]
].copy()

bad = best_obj["original_iou"] < 0.95

failure = best_obj[bad].copy()

failure["improvement"] = (
    failure["fused_iou"]
    - failure["original_iou"]
)

failure.to_csv(
    OUT / "best_failure_comparison.csv",
    index=False
)

print("\n===== Best Configuration: Original Failures =====")

print(
    failure.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n===== Baseline vs Best =====")

for metric in [
    "AP95",
    "mAP75-95",
    "mean_iou",
    "pass_095"
]:

    old = float(baseline[metric])
    new = float(best[metric])

    print(
        f"{metric}: {old:.6f} -> {new:.6f}"
        f" (Delta {new-old:+.6f})"
    )

print("\nSaved:", OUT)
print("\n===== EXP-047 Completed =====")
