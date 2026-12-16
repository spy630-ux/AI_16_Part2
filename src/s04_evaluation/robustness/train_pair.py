"""EXP-038 설정 그대로 두 번 학습: baseline(DATA-V2만) vs +MEDISEG 1000장. 바뀌는 건 학습 데이터뿐.
사용: python train_pair.py <best.pt> <mediseg_train> <runs_dir>
"""
import sys
from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    W, D, RUNS = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    args = torch.load(W, weights_only=False, map_location="cpu")["train_args"]
    for k in ["data", "project", "name", "save_dir", "resume", "device", "workers", "exist_ok", "model"]:
        args.pop(k, None)

    imgs = sorted((D / "images/train").glob("*.jpg")) + sorted((D / "images/train").glob("*.png"))
    (D / "train_base.txt").write_text("\n".join(p.as_posix() for p in imgs if not p.name.startswith("ms_")) + "\n")
    (D / "base.yaml").write_text(f"path: {D.as_posix()}\ntrain: train_base.txt\nval: images/val\nnames:\n  0: pill\n", encoding="utf-8")

    for name, yaml in [("base_v2", "base.yaml"), ("v2_mediseg", "data.yaml")]:
        if (RUNS / name / "weights/best.pt").exists():
            continue
        YOLO("yolo11s.pt").train(data=str(D / yaml), project=str(RUNS), name=name, device=0, workers=4, exist_ok=True, **{**args, "batch": 8})  # 16은 다른 프로그램과 GPU를 나눠 쓰면 메모리가 넘쳐 10배 느려짐


if __name__ == "__main__":  # Windows는 dataloader 워커가 spawn이라 필요
    main()
