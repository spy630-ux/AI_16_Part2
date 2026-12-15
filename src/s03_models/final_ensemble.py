from pathlib import Path
import argparse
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

OUT = ROOT / "runs/EXP-050"
OUT.mkdir(parents=True, exist_ok=True)

SUB = ROOT / "submissions"
SUB.mkdir(parents=True, exist_ok=True)

CKPT = OUT / "resnet18_74cls.pt"

W1 = (
    ROOT / "runs/EXP-038-CLASS-AGNOSTIC-V2"
    / "weights/best.pt"
)

W2 = (
    ROOT / "runs/EXP-043-AP95-FINETUNE"
    / "weights/epoch15.pt"
)

BOX = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]

COLUMNS = [
    "annotation_id", "image_id", "category_id",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    "score"
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "mode",
    choices=["train", "test"]
)

args = parser.parse_args()

# -------------------------------------
# 1. 고정 실험 설정
# -------------------------------------

p.DATA = "data"
p.SIZE = 224
p.N_MODELS = 1
p.EXTRA = None
p.AIHUB = "data/ood18_crops_color"

p.add_aihub_classes(p.AIHUB)

p.TF_TRAIN, p.TF_EVAL = p.make_tfs(224)

p.MODES = ("cls3",)

assert p.NC == 74

CLASS_MAP = {
    int(k): int(v)
    for k, v in p.Y2CAT.items()
}

CONFIG = {
    "mode": "test",
    "classes": 74,
    "size": 224,
    "epochs": 25,
    "seed": 42,
    "aihub": p.AIHUB,
    "class_map": CLASS_MAP,
    "expected_crops": 7288
}

print("\n===== EXP-050 Configuration =====")
print("Mode:", args.mode)
print("Device:", p.DEV)
print("Classes:", p.NC)
print("Checkpoint:", CKPT)

# -------------------------------------
# 2. 최종 제출용 분류기 학습
# -------------------------------------

def train_classifier():

    if CKPT.exists():

        print("Checkpoint already exists.")
        print("Existing weights will not be overwritten.")
        return

    items = p.gt_crops()

    assert len(items) == 7288, (
        f"Unexpected crop count: {len(items)}"
    )

    print("\n===== Final Classifier Training =====")
    print("Total crops:", len(items))
    print("Epochs: 25")
    print("Seed: 42")

    start = time.perf_counter()

    model = p.train_cls(
        items,
        epochs=25,
        seed=42
    )

    state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
    }

    temp = CKPT.with_suffix(".tmp")

    torch.save({
        "state_dict": state,
        "config": CONFIG
    }, temp)

    temp.replace(CKPT)

    elapsed = time.perf_counter() - start

    with open(
        OUT / "class_map.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            CLASS_MAP, f, indent=2
        )

    with open(
        OUT / "training_summary.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump({
            "training_crops": len(items),
            "classes": 74,
            "epochs": 25,
            "seed": 42,
            "training_seconds": elapsed,
            "training_minutes": elapsed / 60
        }, f, indent=2)

    print("\n===== Training Completed =====")
    print("Training minutes:", elapsed / 60)
    print("Saved:", CKPT)

# -------------------------------------
# 3. 저장된 분류기 불러오기
# -------------------------------------

def load_classifier():

    assert CKPT.is_file(), (
        "Run train mode first."
    )

    ckpt = torch.load(
        CKPT,
        map_location="cpu",
        weights_only=True
    )

    assert ckpt["config"] == CONFIG, (
        "Classifier configuration mismatch"
    )

    model = torchvision.models.resnet18(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        74
    )

    model.load_state_dict(
        ckpt["state_dict"]
    )

    return model.to(p.DEV).eval()

# -------------------------------------
# 4. 공통 함수
# -------------------------------------

def sync():

    if str(p.DEV).startswith("mps"):
        torch.mps.synchronize()

    elif str(p.DEV).startswith("cuda"):
        torch.cuda.synchronize()


def to_numpy(x):

    if torch.is_tensor(x):
        return x.detach().cpu().numpy()

    return np.asarray(x)


def xywh(boxes):

    boxes = np.asarray(
        boxes, dtype=np.float64
    ).reshape(-1, 4).copy()

    boxes[:, 2] -= boxes[:, 0]
    boxes[:, 3] -= boxes[:, 1]

    return boxes


def validate_submission(df, expected_ids):

    assert list(df.columns) == COLUMNS
    assert len(df) > 0
    assert not df.isna().any().any()
    assert df["annotation_id"].is_unique

    numeric = df[COLUMNS].to_numpy(dtype=float)

    assert np.isfinite(numeric).all()

    assert df["score"].between(0, 1).all()

    assert (df["bbox_x"] >= 0).all()
    assert (df["bbox_y"] >= 0).all()
    assert (df["bbox_w"] > 0).all()
    assert (df["bbox_h"] > 0).all()

    assert set(df["category_id"]).issubset(
        set(CLASS_MAP.values())
    )

    actual_ids = set(
        df["image_id"].astype(int)
    )

    assert actual_ids.issubset(expected_ids)

    missing = expected_ids - actual_ids

    print("Rows:", len(df))
    print("Image IDs:", len(actual_ids))
    print("Missing image IDs:", len(missing))
    print("Predicted classes:", df["category_id"].nunique())

    if missing:
        print("WARNING: Images without detections")
        print(sorted(missing))

    return {
        "rows": len(df),
        "image_ids": len(actual_ids),
        "missing_image_ids": sorted(missing),
        "predicted_classes": int(
            df["category_id"].nunique()
        )
    }

# -------------------------------------
# 5. 최종 Test 추론
# -------------------------------------

def run_test():

    for path in [W1, W2, CKPT]:
        assert path.is_file(), path

    model = load_classifier()

    paths = [
        str(f)
        for f in sorted(
            (ROOT / "data/test_images").iterdir()
        )
        if f.is_file()
        and f.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp"
        }
        and f.stem.isdigit()
    ]

    expected_ids = {
        int(Path(path).stem)
        for path in paths
    }

    assert len(paths) == 842
    assert len(expected_ids) == 842

    print("\n===== EXP-050 Test Inference =====")
    print("Test images:", len(paths))

    def name2id(path):
        return int(Path(path).stem)

    # 기준 검출기 + 기존 분류기

    print("\n===== EXP-050A Base Pipeline =====")

    original_detect = p.detect

    def monitored_detect(
        weights, paths, imgsz=960
    ):

        start = time.perf_counter()

        for i, result in enumerate(
            original_detect(
                weights, paths, imgsz
            ), 1
        ):

            yield result

            if i == 1 or i % 50 == 0 or i == len(paths):

                elapsed = (
                    time.perf_counter() - start
                )

                print(
                    f"Base {i}/{len(paths)} | "
                    f"{elapsed:.1f}s",
                    flush=True
                )

    p.detect = monitored_detect

    sync()
    start = time.perf_counter()

    try:

        with torch.inference_mode():

            base = p.run(
                str(W1),
                paths,
                name2id,
                [model]
            )["cls3"]

    finally:

        p.detect = original_detect

    sync()

    base_seconds = time.perf_counter() - start

    base = base[COLUMNS].copy()

    # dtype 충돌 방지
    base = base.astype({
        col: "float64"
        for col in BOX
    })

    base_report = validate_submission(
        base, expected_ids
    )

    base_file = SUB / "EXP-050A_cls3.csv"

    base.to_csv(base_file, index=False)

    print("Saved:", base_file)

    # 보조 검출기

    print("\n===== EXP-050B Secondary Detector =====")

    secondary = {}

    sync()
    start = time.perf_counter()

    with torch.inference_mode():

        for i, result in enumerate(
            original_detect(
                str(W2), paths, imgsz=960
            ), 1
        ):

            path, rgb, boxes, conf, sc = result

            secondary[name2id(path)] = xywh(
                to_numpy(boxes)
            )

            if i == 1 or i % 50 == 0 or i == len(paths):
                print(
                    f"Secondary {i}/{len(paths)}",
                    flush=True
                )

    sync()

    secondary_seconds = (
        time.perf_counter() - start
    )

    assert set(secondary) == expected_ids

    # -------------------------------------
    # 6. EXP-047D 방식 좌표 앙상블
    # -------------------------------------

    print("\n===== Anchor-based Box Fusion =====")

    start = time.perf_counter()

    fused = base.copy()

    fused["box_id"] = fused.groupby(
        ["image_id"] + BOX,
        sort=False
    ).ngroup()

    anchors = (
        fused.drop_duplicates("box_id")
        .set_index("box_id")
        .copy()
    )

    anchors[BOX] = anchors[BOX].astype(
        "float64"
    )

    total_updated = 0

    for iid, a in anchors.groupby(
        "image_id", sort=False
    ):

        boxes, updated = fuse_boxes(
            a[BOX].to_numpy(),
            secondary[int(iid)],
            match_iou=0.85
        )

        anchors.loc[a.index, BOX] = boxes

        total_updated += updated

    for col in BOX:

        fused[col] = fused["box_id"].map(
            anchors[col]
        )

    fused = fused.drop(
        columns=["box_id"]
    )[COLUMNS]

    fusion_seconds = (
        time.perf_counter() - start
    )

    assert len(base) == len(fused)

    for col in [
        "annotation_id",
        "image_id",
        "category_id",
        "score"
    ]:

        assert np.array_equal(
            base[col].to_numpy(),
            fused[col].to_numpy()
        ), f"Changed column: {col}"

    print("\n===== EXP-050B Submission Validation =====")

    fused_report = validate_submission(
        fused, expected_ids
    )

    fused_file = SUB / "EXP-050B_cls3.csv"

    fused.to_csv(fused_file, index=False)

    total_seconds = (
        base_seconds
        + secondary_seconds
        + fusion_seconds
    )

    report = {
        "test_images": len(paths),
        "classes": 74,
        "physical_anchor_boxes": len(anchors),
        "updated_boxes": total_updated,
        "match_iou": 0.85,
        "fusion_weights": [1, 1],
        "base_seconds": base_seconds,
        "secondary_seconds": secondary_seconds,
        "fusion_seconds": fusion_seconds,
        "ensemble_seconds": total_seconds,
        "base_submission": str(base_file),
        "ensemble_submission": str(fused_file),
        "base_validation": base_report,
        "ensemble_validation": fused_report
    }

    with open(
        OUT / "test_summary.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)

    print("\n===== EXP-050 Final Results =====")

    print("Test images:", len(paths))
    print("Base prediction rows:", len(base))
    print("Ensemble prediction rows:", len(fused))
    print("Physical anchor boxes:", len(anchors))
    print("Updated boxes:", total_updated)
    print("Base seconds:", base_seconds)
    print("Secondary seconds:", secondary_seconds)
    print("Fusion seconds:", fusion_seconds)
    print("Ensemble total seconds:", total_seconds)

    print("\nSaved:")
    print(base_file)
    print(fused_file)

    print("\n===== EXP-050 Test Completed =====")


if __name__ == "__main__":

    if args.mode == "train":
        train_classifier()

    else:
        run_test()
