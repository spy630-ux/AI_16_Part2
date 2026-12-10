
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch

from mmengine.config import Config
from mmengine.runner import Runner


# ============================================================
# 1. 경로 및 기본 설정
# ============================================================

PROJECT_DIR = Path("/content/AI_16_Part2")

TRAIN_ROOT = Path("/content/cascade_data/train")

ANNOTATION_ROOT = Path(
    "/content/cascade_data/merged_annotations"
)

TRAIN_ANN = ANNOTATION_ROOT / "train.json"
VAL_ANN = ANNOTATION_ROOT / "val.json"

OUTPUT_DIR = Path(
    "/content/drive/MyDrive/cascade_outputs"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 1
NUM_WORKERS = 2
MAX_EPOCHS = 24

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available(), "CUDA GPU를 사용할 수 없습니다."

# Annotation 파일 존재 여부 확인
assert TRAIN_ANN.exists(), f"Train JSON이 없습니다: {TRAIN_ANN}"
assert VAL_ANN.exists(), f"Validation JSON이 없습니다: {VAL_ANN}"


# ============================================================
# 2. 통합 COCO annotation 불러오기
# ============================================================

print("\n[1] 통합 COCO annotation 불러오기")

with open(TRAIN_ANN, "r", encoding="utf-8") as f:
    train_json = json.load(f)

with open(VAL_ANN, "r", encoding="utf-8") as f:
    val_json = json.load(f)

categories = sorted(
    train_json["categories"],
    key=lambda x: x["id"]
)

CLASSES = tuple(cat["name"] for cat in categories)
NUM_CLASSES = len(CLASSES)

print("Train annotation:", TRAIN_ANN)
print("Validation annotation:", VAL_ANN)

print("\nTrain 이미지:", len(train_json["images"]))
print("Train 객체:", len(train_json["annotations"]))

print("Validation 이미지:", len(val_json["images"]))
print("Validation 객체:", len(val_json["annotations"]))

print("클래스 수:", NUM_CLASSES)

if NUM_CLASSES != 56:
    raise ValueError(
        f"예상 클래스는 56개입니다. 실제 클래스: {NUM_CLASSES}"
    )

# Train / Validation 클래스 ID 일치 확인
train_category_ids = {
    cat["id"] for cat in train_json["categories"]
}

val_category_ids = {
    cat["id"] for cat in val_json["categories"]
}

if train_category_ids != val_category_ids:
    raise ValueError("Train과 Validation의 클래스 ID가 다릅니다.")

# 이미지 경로 확인
print("\n[2] 이미지 경로 확인")

for dataset_name, dataset in [
    ("Train", train_json),
    ("Validation", val_json)
]:
    missing = []

    for image_info in dataset["images"]:
        image_path = TRAIN_ROOT / image_info["file_name"]

        if not image_path.is_file():
            missing.append(str(image_path))

    print(f"{dataset_name} 누락 이미지:", len(missing))

    if missing:
        print("누락 예시:", missing[:5])
        raise FileNotFoundError(
            f"{dataset_name} 이미지 경로를 확인해 주세요."
        )

# Train / Validation 데이터 누수 확인
train_image_names = {
    img["file_name"] for img in train_json["images"]
}

val_image_names = {
    img["file_name"] for img in val_json["images"]
}

overlap = train_image_names & val_image_names

if overlap:
    raise ValueError(
        f"Train / Validation 이미지 중복: {len(overlap)}"
    )

print("Train / Validation 중복 이미지:", len(overlap))


# ============================================================
# 3. 클래스 분포 확인
# ============================================================

print("\n[3] 클래스 분포 확인")

from collections import Counter

train_counts = Counter(
    ann["category_id"]
    for ann in train_json["annotations"]
)

val_counts = Counter(
    ann["category_id"]
    for ann in val_json["annotations"]
)

print("Train에 등장하는 클래스:", len(train_counts))
print("Validation에 등장하는 클래스:", len(val_counts))

missing_train_classes = [
    cat["name"]
    for cat in categories
    if train_counts[cat["id"]] == 0
]

missing_val_classes = [
    cat["name"]
    for cat in categories
    if val_counts[cat["id"]] == 0
]

if missing_train_classes:
    print("주의: Train에 없는 클래스:", missing_train_classes)

if missing_val_classes:
    print("참고: Validation에 없는 클래스:", missing_val_classes)


# ============================================================
# 4. MMDetection Cascade R-CNN 설정
# ============================================================

print("\n[4] Cascade R-CNN 설정")

BASE_CONFIG = (
    "/content/cascade-env/lib/python3.10/site-packages/"
    "mmdet/.mim/configs/cascade_rcnn/"
    "cascade-rcnn_r50_fpn_1x_coco.py"
)

cfg = Config.fromfile(BASE_CONFIG)


cfg.dataset_type = "CocoDataset"
cfg.data_root = str(TRAIN_ROOT) + "/"

cfg.metainfo = dict(classes=CLASSES)

# -----------------------------
# Train DataLoader
# -----------------------------

cfg.train_dataloader.batch_size = BATCH_SIZE
cfg.train_dataloader.num_workers = NUM_WORKERS
cfg.train_dataloader.persistent_workers = True

cfg.train_dataloader.dataset = dict(
    type="CocoDataset",
    data_root=cfg.data_root,
    ann_file=str(TRAIN_ANN),
    data_prefix=dict(img=""),
    metainfo=cfg.metainfo,
    filter_cfg=dict(
        filter_empty_gt=True,
        min_size=32
    ),
    pipeline=cfg.train_pipeline
)

# -----------------------------
# Validation DataLoader
# -----------------------------

cfg.val_dataloader.batch_size = 1
cfg.val_dataloader.num_workers = NUM_WORKERS
cfg.val_dataloader.persistent_workers = True

cfg.val_dataloader.dataset = dict(
    type="CocoDataset",
    data_root=cfg.data_root,
    ann_file=str(VAL_ANN),
    data_prefix=dict(img=""),
    metainfo=cfg.metainfo,
    test_mode=True,
    pipeline=cfg.test_pipeline
)

cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)

# -----------------------------
# Evaluator
# -----------------------------

cfg.val_evaluator = dict(
    type="CocoMetric",
    ann_file=str(VAL_ANN),
    metric="bbox",
    format_only=False
)

cfg.test_evaluator = copy.deepcopy(cfg.val_evaluator)

# -----------------------------
# 클래스 수 변경
# -----------------------------

# Cascade R-CNN은 3개의 bbox head를 사용합니다.
for bbox_head in cfg.model.roi_head.bbox_head:
    bbox_head.num_classes = NUM_CLASSES

# -----------------------------
# Optimizer
# -----------------------------

cfg.optim_wrapper.optimizer.lr = 0.00125

# -----------------------------
# Training schedule
# -----------------------------

cfg.train_cfg.max_epochs = MAX_EPOCHS
cfg.train_cfg.val_interval = 1

cfg.param_scheduler = [
    dict(
        type="MultiStepLR",
        begin=0,
        end=MAX_EPOCHS,
        by_epoch=True,
        milestones=[16, 22],
        gamma=0.1
    )
]

# -----------------------------
# Checkpoint
# -----------------------------

cfg.default_hooks.checkpoint.interval = 1
cfg.default_hooks.checkpoint.max_keep_ckpts = 3
cfg.default_hooks.checkpoint.save_best = "coco/bbox_mAP"

cfg.default_hooks.logger.interval = 20

cfg.work_dir = str(OUTPUT_DIR)

cfg.launcher = "none"
cfg.env_cfg.cudnn_benchmark = False

cfg.randomness = dict(
    seed=SEED,
    deterministic=False
)

print("Model: Cascade R-CNN")
print("Backbone: ResNet-50")
print("Neck: FPN")
print("Classes:", NUM_CLASSES)
print("Train images:", len(train_json["images"]))
print("Validation images:", len(val_json["images"]))
print("Batch size:", BATCH_SIZE)
print("Epochs:", MAX_EPOCHS)
print("Work dir:", cfg.work_dir)


# ============================================================
# 5. 학습 시작
# ============================================================

print("\n[5] 학습 시작")

runner = Runner.from_cfg(cfg)

runner.train()

print("\n학습 완료!")
print("결과 저장 위치:", OUTPUT_DIR)
