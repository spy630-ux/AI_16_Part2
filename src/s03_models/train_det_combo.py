"""EXP-068 탐지기: EXP-038 best.pt에서 이어서, DATA-V2 train 196장 + AI Hub 조합10,323장으로 미세조정. val은 대회 val 34장.
사용: python train_det_combo.py <038 best.pt> <prep_mediseg_train.py로 만든 폴더(train_base.txt, images/val)> <data/combo/train_combo.txt> <runs_dir>"""
import sys
from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    W, D, C, RUNS = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    args = torch.load(W, weights_only=False, map_location="cpu")["train_args"]
    for k in ["data", "project", "name", "save_dir", "resume", "device", "workers", "exist_ok", "model", "epochs", "close_mosaic", "patience"]:
        args.pop(k, None)
    y = D / "combo.yaml"
    y.write_text(f"path: {D.as_posix()}\ntrain:\n  - {(D / 'train_base.txt').as_posix()}\n  - {Path(C).as_posix()}\nval: images/val\nnames:\n  0: pill\n", encoding="utf-8")
    # 사진이 50배 많아 epoch 수는 줄임. ponytail: 12 epoch 고정, val이 계속 오르면 늘림
    YOLO(W).train(data=str(y), project=RUNS, name="det_combo", device=0, workers=4, exist_ok=True,
                  epochs=12, close_mosaic=3, patience=12, **{**args, "batch": 8})


if __name__ == "__main__":
    main()
