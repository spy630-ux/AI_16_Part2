import sys
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.s03_models import pill_cls as p

# CPU에서 먼저 안정적으로 검증
DEVICE = torch.device("cpu")

OUT = ROOT / "experiments/verification"
GRAD_DIR = OUT / "gradcam/comparisons"
SAL_DIR = OUT / "saliency/comparisons"

GRAD_DIR.mkdir(parents=True, exist_ok=True)
SAL_DIR.mkdir(parents=True, exist_ok=True)

# 실제 모델의 전처리와 클래스 매핑 재사용
_, TF_EVAL = p.make_tfs(224)

p.add_aihub_classes("data/ood18_crops_color")

assert p.NC == 74, f"Unexpected class count: {p.NC}"
assert len(p.Y2CAT) == 74
assert set(p.Y2CAT) == set(range(74))

WEIGHTS = {
    "EXP-050": ROOT /
    "runs/EXP-050/resnet18_74cls.pt",

    "EXP-066": ROOT /
    "runs/EXP-068-VERIFICATION/weights/"
    "EXP-068_resnet18_combo.pt"
}

CLASSES = {
    4378: "TYLENOL",
    23223: "V100",
    27653: "C77",
    5886: "TYLENOL_ER",
    22627: "MG"
}

SAMPLE_ROOT = ROOT / "data/ood18_crops_color"

EXTENSIONS = {".png", ".jpg", ".jpeg"}

SAMPLES_PER_CLASS = 5


def load_model(path):
    sd = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if "state_dict" in sd:
        sd = sd["state_dict"]

    model = torchvision.models.resnet18(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        sd["fc.weight"].shape[0]
    )

    model.load_state_dict(sd, strict=True)

    return model.to(DEVICE).eval()


def normalize_map(arr):
    arr = np.asarray(arr, dtype=np.float32)

    return (
        (arr - arr.min()) /
        (arr.max() - arr.min() + 1e-8)
    )


def explain(model, image, target_idx):

    x = TF_EVAL(image).unsqueeze(0)
    x = x.to(DEVICE)
    x.requires_grad_(True)

    features = {}

    def forward_hook(module, inputs, output):
        features["activation"] = output

    handle = model.layer4[-1].register_forward_hook(
        forward_hook
    )

    try:
        model.zero_grad(set_to_none=True)

        logits = model(x)

        probs = logits.softmax(dim=1)[0]

        pred_idx = int(probs.argmax().item())

        # 두 모델 모두 동일한 정답 클래스 설명
        score = logits[0, target_idx]

        activation = features["activation"]

        feature_grad, input_grad = torch.autograd.grad(
            score,
            (activation, x)
        )

        # Grad-CAM
        weights = feature_grad.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * activation
        ).sum(dim=1).relu()

        cam = cam[0].detach().cpu().numpy()

        cam = normalize_map(cam)

        cam = cv2.resize(cam, (224, 224))

        # Saliency Map
        saliency = input_grad.abs().amax(dim=1)[0]

        saliency = normalize_map(
            saliency.detach().cpu().numpy()
        )

        return {
            "cam": cam,
            "saliency": saliency,
            "pred_idx": pred_idx,
            "pred_cat": p.Y2CAT[pred_idx],
            "confidence": float(
                probs[pred_idx].item()
            ),
            "target_prob": float(
                probs[target_idx].item()
            )
        }

    finally:
        handle.remove()


def overlay(image, cam):
    rgb = np.array(
        image.resize((224, 224))
    )

    heat = cv2.applyColorMap(
        np.uint8(cam * 255),
        cv2.COLORMAP_JET
    )

    heat = cv2.cvtColor(
        heat,
        cv2.COLOR_BGR2RGB
    )

    return cv2.addWeighted(
        rgb, 0.55,
        heat, 0.45,
        0
    )


models = {
    name: load_model(path)
    for name, path in WEIGHTS.items()
}

rows = []

print("===== XAI VERIFICATION =====")
print("Device:", DEVICE)
print("Classes:", p.NC)
print("Models:", list(models))
print("Sample source: training crops")
print("Target: same ground-truth class")

for cat, pill_name in CLASSES.items():

    target_idx = p.CAT2Y[cat]

    folder = SAMPLE_ROOT / f"K-{cat:06d}"

    paths = sorted(
        x for x in folder.rglob("*")
        if x.is_file()
        and x.suffix.lower() in EXTENSIONS
    )

    if not paths:
        print("No images:", folder)
        continue

    indices = np.linspace(
        0,
        len(paths) - 1,
        min(SAMPLES_PER_CLASS, len(paths)),
        dtype=int
    )

    paths = [paths[i] for i in indices]

    print(f"\n{pill_name}: {len(paths)} images")

    for i, path in enumerate(paths):

        image = Image.open(path).convert("RGB")

        results = {}

        for name, model in models.items():

            r = explain(
                model,
                image,
                target_idx
            )

            results[name] = r

            rows.append({
                "image": path.name,
                "pill": pill_name,
                "target_category": cat,
                "target_index": target_idx,
                "model": name,
                "predicted_category": r["pred_cat"],
                "confidence": r["confidence"],
                "target_probability": r["target_prob"],
                "correct": int(r["pred_cat"] == cat),
                "sample_source": "training_crop"
            })

            print(
                f"{name} | "
                f"pred={r['pred_cat']} | "
                f"conf={r['confidence']:.4f} | "
                f"target={r['target_prob']:.4f}"
            )

        # Grad-CAM comparison
        fig, axes = plt.subplots(
            1, 3, figsize=(12, 4.5)
        )

        axes[0].imshow(image)
        axes[0].set_title(
            f"Original\nGT: {cat}"
        )

        for ax, (name, r) in zip(
            axes[1:], results.items()
        ):
            ax.imshow(
                overlay(image, r["cam"])
            )

            ax.set_title(
                f"{name}\n"
                f"Pred: {r['pred_cat']}\n"
                f"P(target): {r['target_prob']:.3f}"
            )

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{pill_name} | Grad-CAM"
        )

        fig.tight_layout()

        fig.savefig(
            GRAD_DIR / f"{pill_name}_{i+1:02d}.png",
            dpi=150
        )

        plt.close(fig)

        # Saliency comparison
        fig, axes = plt.subplots(
            1, 3, figsize=(12, 4.5)
        )

        axes[0].imshow(image)
        axes[0].set_title("Original")

        for ax, (name, r) in zip(
            axes[1:], results.items()
        ):
            ax.imshow(
                r["saliency"],
                cmap="hot",
                vmin=0,
                vmax=1
            )

            ax.set_title(name)

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{pill_name} | Saliency Map"
        )

        fig.tight_layout()

        fig.savefig(
            SAL_DIR / f"{pill_name}_{i+1:02d}.png",
            dpi=150
        )

        plt.close(fig)


if not rows:
    raise RuntimeError("No XAI samples processed")


for folder, filename in [
    (OUT / "gradcam", "gradcam_metrics.csv"),
    (OUT / "saliency", "saliency_metrics.csv")
]:
    with open(
        folder / filename,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


print("\n===== SUMMARY =====")

for name in models:

    subset = [
        r for r in rows
        if r["model"] == name
    ]

    accuracy = np.mean([
        r["correct"] for r in subset
    ])

    target_prob = np.mean([
        r["target_probability"]
        for r in subset
    ])

    print(
        name,
        "samples:", len(subset),
        "accuracy:", round(float(accuracy), 4),
        "mean_target_probability:",
        round(float(target_prob), 4)
    )

print("\n===== XAI COMPLETE =====")
print("Grad-CAM:", GRAD_DIR)
print("Saliency:", SAL_DIR)
