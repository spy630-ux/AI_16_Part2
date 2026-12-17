"""앙상블 박스의 테두리별 치우침(px)을 val에서 재고, 2-fold로 보정 효과를 정직하게 확인.
사용: python box_bias.py <repo> <기준.pt> [보조.pt ...]"""
import sys
REPO, WS = sys.argv[1], sys.argv[2:]
sys.argv = [sys.argv[0], REPO, "out_boxens"]
import box_ens as B
import numpy as np
from ultralytics import YOLO

val = B.load_val()
P = [B.predict(YOLO(w), [i for i, _ in val]) for w in WS]
ens = B.fuse(P[0], P[1:])

d = B.edge_diffs(val, ens)
print("테두리 치우침 px (x1,y1,x2,y2) 중앙값:", np.median(d, 0).round(2), "평균:", d.mean(0).round(2), "n", len(d))
print("보정 전:", {k: round(v, 4) for k, v in B.evaluate(val, ens).items() if "AP" in k})
rng, res = np.random.default_rng(0), []
for _ in range(10):
    idx = rng.permutation(len(val))
    folds, pred = [idx[:17], idx[17:]], [None] * len(val)
    for tr, te in [(folds[0], folds[1]), (folds[1], folds[0])]:
        o = np.median(B.edge_diffs([val[i] for i in tr], [ens[i] for i in tr]), 0)
        for i in te:
            pred[i] = B.shift(ens[i], o)
    r = B.evaluate(val, pred)
    res.append([r["AP95"], r["AP75-95 (대회)"]])
print("2-fold 보정 후 (10회 평균) AP95, AP75-95:", np.mean(res, 0).round(4), "최소", np.min(res, 0).round(4))
