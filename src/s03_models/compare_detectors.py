
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torchvision
from torch import nn

import pill_cls as p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["val", "test"])
    args = parser.parse_args()

    detectors = {
        "EXP-032A": "01_Weights/02_YOLO/EXP-008/best.pt",
        "EXP-032B": "runs/EXP-CLASS-AGNOSTIC-V1-FIX01/weights/best.pt",
    }

    for name, path in detectors.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name}: {path}")

    # EXP-026 학습 설정 유지
    p.DATA = "data"
    p.SIZE = 224
    p.N_MODELS = 1
    p.EXTRA = None
    p.AIHUB = "data/ood18_crops_color"

    p.add_aihub_classes(p.AIHUB)
    p.TF_TRAIN, p.TF_EVAL = p.make_tfs(p.SIZE)

    # Class-agnostic YOLO에서는 cls3만 사용
    p.MODES = ("cls3",)

    outdir = Path("runs/EXP-032") / args.mode
    outdir.mkdir(parents=True, exist_ok=True)

    checkpoint = outdir / "resnet18_74cls.pt"

    class_map = {
        int(k): int(v) for k, v in p.Y2CAT.items()
    }

    config = {
        "mode": args.mode,
        "classes": int(p.NC),
        "size": 224,
        "epochs": 25,
        "seed": 42,
        "aihub": p.AIHUB,
        "class_map": class_map,
    }

    print("\n===== EXP-032 =====", flush=True)
    print(f"Mode: {args.mode}", flush=True)
    print(f"Device: {p.DEV}", flush=True)
    print(f"Classes: {p.NC}", flush=True)

    if p.NC != 74:
        raise ValueError(f"74종이어야 합니다. 현재: {p.NC}")

    val_ids = []

    if args.mode == "val":
        with open("splits/val_ids.txt") as f:
            val_ids = [int(x) for x in f.read().split()]

        config["val_ids"] = val_ids

    # 기존 가중치가 있다면 재학습하지 않음
    if checkpoint.exists():
        print("저장된 ResNet18 가중치 불러오는 중", flush=True)

        ckpt = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        if ckpt["config"] != config:
            raise ValueError("저장된 학습 설정 또는 클래스 매핑 불일치")

        model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, p.NC)
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(p.DEV).eval()

    else:
        items = p.gt_crops()

        # Validation 데이터 누수 방지
        if args.mode == "val":
            excluded = set(val_ids)
            items = [
                it for it in items
                if it[0] not in excluded
            ]

        print(f"Training crops: {len(items)}", flush=True)

        model = p.train_cls(
            items,
            epochs=25,
            seed=42,
        )

        state = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        }

        torch.save({
            "state_dict": state,
            "config": config,
        }, checkpoint)

        print(f"가중치 저장 완료: {checkpoint}", flush=True)

    with open(outdir / "class_map.json", "w") as f:
        json.dump(class_map, f, indent=2)

    models = [model]

    # 평가 이미지 설정
    if args.mode == "val":
        vdir = Path("data/yolo/images/val")

        with open("data/coco_clean/annotations.json") as f:
            n2i = {
                im["file_name"]: im["id"]
                for im in json.load(f)["images"]
            }

        paths = [
            str(vdir / f)
            for f in sorted(os.listdir(vdir))
            if f in n2i
        ]

        def name2id(path):
            return n2i[os.path.basename(path)]

        gt = p.load_gt("data/coco_clean")

    else:
        tdir = Path("data/test_images")

        paths = [
            str(f) for f in sorted(tdir.iterdir())
            if f.is_file()
            and f.suffix.lower() in (
                ".jpg", ".jpeg", ".png", ".webp"
            )
            and f.stem.isdigit()
        ]

        def name2id(path):
            return int(Path(path).stem)

    if not paths:
        raise RuntimeError("평가 이미지가 없습니다.")

    if args.mode == "val":
        actual_ids = {name2id(path) for path in paths}
        if actual_ids != set(val_ids):
            raise ValueError("Validation 이미지와 val_ids 불일치")

    # 기존 detect 함수에 추론 진행률 추가
    original_detect = p.detect

    def monitored_detect(weights, paths, imgsz=960):
        start = time.time()
        total = len(paths)

        for i, result in enumerate(
            original_detect(weights, paths, imgsz), 1
        ):
            yield result

            if i == 1 or i % 25 == 0 or i == total:
                elapsed = time.time() - start
                eta = elapsed / i * (total - i)

                print(
                    f"Inference {i}/{total} | "
                    f"{100*i/total:.1f}% | "
                    f"Elapsed: {elapsed/60:.2f}m | "
                    f"ETA: {eta/60:.2f}m",
                    flush=True,
                )

    p.detect = monitored_detect

    scores = {}

    for exp, weights in detectors.items():
        print(f"\n===== {exp} =====", flush=True)
        print(f"Detector: {weights}", flush=True)
        print(f"Images: {len(paths)}", flush=True)

        results = p.run(
            weights,
            paths,
            name2id,
            models,
        )

        df = results["cls3"]

        if args.mode == "val":
            output = outdir / f"{exp}_val_cls3.csv"

            score = p.map_75_95(gt, df, val_ids)
            scores[exp] = float(score)

            print(
                f"{exp} mAP75-95: {score:.6f}",
                flush=True,
            )

        else:
            Path("submissions").mkdir(exist_ok=True)
            output = Path("submissions") / f"{exp}_cls3.csv"

        df.to_csv(output, index=False)

        print(
            f"Saved: {output} ({len(df)} rows)",
            flush=True,
        )

    if scores:
        print("\n===== FINAL COMPARISON =====")
        for exp, score in scores.items():
            print(f"{exp}: {score:.6f}")

        diff = scores["EXP-032B"] - scores["EXP-032A"]
        print(f"Difference (B-A): {diff:+.6f}")

        with open(outdir / "scores.json", "w") as f:
            json.dump(scores, f, indent=2)

    print("\nAll completed!", flush=True)


if __name__ == "__main__":
    main()

