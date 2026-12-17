"""050B 제출 파일의 박스만 고친다 (종류·점수·줄 순서 그대로).
EXP-062: 테두리 치우침 보정만 (038 단독으로 val에서 잰 값)
EXP-063: 060·061 test 박스와 IoU>=0.85 1:1 짝으로 좌표 평균 + 치우침 보정 (038+060+061로 val에서 잰 값)
사용: python make_boxfix.py <repo> <050B.csv> <out_dir> <038.pt> <060.pt> <061.pt>"""
import sys
from pathlib import Path

REPO, SRC, OUT, W38, W60, W61 = sys.argv[1:7]
sys.argv = [sys.argv[0], REPO, "out_boxens"]  # box_ens(stress)가 import 때 sys.argv를 읽음
sys.path.insert(1, str(Path(__file__).parents[1] / "s04_evaluation/robustness"))
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO
import box_ens as B

COLS = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]


def main():
    out = Path(OUT)
    m38, m60, m61 = YOLO(W38), YOLO(W60), YOLO(W61)
    val = B.load_val()
    vims = [i for i, _ in val]
    p38, p60, p61 = (B.predict(m, vims) for m in (m38, m60, m61))
    o62 = np.median(B.edge_diffs(val, p38), 0)
    o63 = np.median(B.edge_diffs(val, B.fuse(p38, [p60, p61])), 0)
    print("치우침 062:", o62.round(2), " 063:", o63.round(2))

    df = pd.read_csv(SRC)
    df[COLS] = df[COLS].astype(float)
    tdir = Path(REPO) / "data/test_images"
    ids = sorted(df.image_id.unique())
    tims = [cv2.imread(str(tdir / f"{i}.png")) for i in ids]
    assert all(im is not None for im in tims), "test 사진 이름이 image_id.png가 아님"
    t60, t61 = B.predict(m60, tims), B.predict(m61, tims)

    d62, d63 = df.copy(), df.copy()
    n_fused = 0
    for k, iid in enumerate(ids):
        rows = df.index[df.image_id == iid]
        boxes, inv = np.unique(df.loc[rows, COLS].to_numpy(), axis=0, return_inverse=True)  # cls3: 같은 박스가 3줄
        anchor = np.c_[boxes, np.ones(len(boxes))]
        fused = B.fuse([anchor], [[t60[k]], [t61[k]]])[0][:, :4]
        n_fused += int((np.abs(fused - boxes).sum(1) > 1e-6).sum())
        d62.loc[rows, COLS] = B.shift(boxes, o62)[inv.ravel()]
        d63.loc[rows, COLS] = B.shift(fused, o63)[inv.ravel()]
    for name, d in [("EXP-062_cls3.csv", d62), ("EXP-063_cls3.csv", d63)]:
        d.to_csv(out / name, index=False)
    print("사진", len(ids), "줄", len(df), "060·061과 평균된 박스", n_fused)


if __name__ == "__main__":
    main()
