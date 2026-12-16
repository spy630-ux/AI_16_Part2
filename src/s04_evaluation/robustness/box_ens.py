"""박스 정밀도 비교: 탐지기 단독 / 좌우·상하 뒤집기 TTA / 좌표 앙상블(050B 방식: 기준 모델 박스에 IoU>=0.85로 짝지은 박스 좌표 평균).
val 34장 class-agnostic AP75-95·AP95 + test 842장에서 모델 간 박스 일치도(정답 없이 보는 대리 지표).
사용: python box_ens.py <repo> <out_dir> name=pt [name=pt ...]   (첫 모델이 기준)
"""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

sys.argv, ARGS = sys.argv[:1] + [sys.argv[1], "x", sys.argv[2]], sys.argv[1:]
import stress  # load_val, evaluate, iou_xywh 재사용
from stress import load_val, evaluate, iou_xywh

REPO, OUT = Path(ARGS[0]), Path(ARGS[1])
MODELS = dict(a.split("=", 1) for a in ARGS[2:])
MATCH = 0.85


def predict(model, ims, flip=None):
    out = []
    for k in range(0, len(ims), 16):
        batch = ims[k:k + 16] if flip is None else [cv2.flip(i, flip) for i in ims[k:k + 16]]
        for im, r in zip(batch, model.predict(batch, imgsz=960, conf=0.001, iou=0.6, max_det=50, verbose=False)):
            b = r.boxes.xyxy.cpu().numpy().copy()
            h, w = im.shape[:2]
            if flip == 1:
                b[:, [0, 2]] = w - b[:, [2, 0]]
            if flip == 0:
                b[:, [1, 3]] = h - b[:, [3, 1]]
            out.append(np.c_[b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], r.boxes.conf.cpu().numpy()])
    return out


def fuse(anchor, others):
    """anchor 박스마다 다른 예측에서 IoU>=MATCH로 1:1 짝을 찾아 좌표를 평균. 점수·박스 수는 anchor 그대로."""
    out = []
    for i, a in enumerate(anchor):
        acc, n = a[:, :4].copy(), np.ones(len(a))
        for o in others:
            p = o[i]
            if not len(a) or not len(p):
                continue
            iou = iou_xywh(a[:, :4], p[:, :4])
            r, c = linear_sum_assignment(-iou)
            ok = iou[r, c] >= MATCH
            acc[r[ok]] += p[c[ok], :4]
            n[r[ok]] += 1
        out.append(np.c_[acc / n[:, None], a[:, 4]])
    return out


def edge_diffs(items, preds):
    """짝지은 박스(IoU>0.5)의 테두리 차이 x1,y1,x2,y2 (pred-gt), 확신 0.25 이상. 중앙값이 치우침."""
    d = []
    for (_, gt), q in zip(items, preds):
        q = q[q[:, 4] >= 0.25]
        iou = iou_xywh(gt, q[:, :4])
        for i, j in zip(*linear_sum_assignment(-iou)):
            if iou[i, j] > 0.5:
                a, b = q[j, :4], gt[i]
                d.append([a[0] - b[0], a[1] - b[1], a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]])
    return np.array(d)


def shift(b, o):
    """b: N x (xywh[, 나머지]) 박스에서 테두리 치우침 o(x1,y1,x2,y2)를 빼서 보정. 나머지 열(점수)은 그대로."""
    return np.c_[b[:, 0] - o[0], b[:, 1] - o[1], b[:, 2] - (o[2] - o[0]), b[:, 3] - (o[3] - o[1]), b[:, 4:]]


def agreement(p1, p2, conf=0.25):
    """test에서 두 예측의 확신 박스끼리 IoU (정답 없이 박스가 얼마나 흔들리는지)."""
    v = []
    for a, b in zip(p1, p2):
        a, b = a[a[:, 4] >= conf], b[b[:, 4] >= conf]
        if len(a) and len(b):
            v += list(iou_xywh(a[:, :4], b[:, :4]).max(1))
    v = np.array(v)
    return {"박스 수": len(v), "IoU 중앙값": np.median(v), "IoU<0.95 비율": (v < 0.95).mean(), "IoU<0.90 비율": (v < 0.90).mean()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_val()
    vims = [im for im, _ in val]
    tdir = REPO / "data/test_images"
    tims = [cv2.imread(str(p)) for p in sorted(tdir.glob("*.png"))]
    P, T = {}, {}
    for name, w in MODELS.items():
        m = YOLO(w)
        for fl, tag in [(None, ""), (1, "+좌우"), (0, "+상하")]:
            P[name + tag] = predict(m, vims, fl)
            T[name + tag] = predict(m, tims, fl)
        print("done", name, flush=True)
    names = list(MODELS)
    base = names[0]
    combos = {n: (n, []) for n in P}
    for n in names:
        combos[f"{n} 뒤집기TTA"] = (n, [n + "+좌우", n + "+상하"])
    for n in names[1:]:
        combos[f"{base}+{n}"] = (base, [n])
        combos[f"{base}+{n} 뒤집기TTA"] = (base, [base + "+좌우", base + "+상하", n, n + "+좌우", n + "+상하"])
    if len(names) > 2:
        combos["전부"] = (base, names[1:])
        combos["전부 뒤집기TTA"] = (base, [k for k in P if k != base])
    rows = []
    for c, (a, o) in combos.items():
        r = evaluate(val, fuse(P[a], [P[k] for k in o]))
        rows.append({"조합": c, **{k: r[k] for k in ["AP75", "AP95", "AP75-95 (대회)"]}})
    df = pd.DataFrame(rows).round(4)
    df.to_csv(OUT / "box_ens_val.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    ag = [{"비교": f"{base} vs {k}", **agreement(T[base], T[k])} for k in T if k != base]
    ag = pd.DataFrame(ag).round(4)
    ag.to_csv(OUT / "box_agree_test.csv", index=False, encoding="utf-8-sig")
    print(ag.to_string(index=False))


if __name__ == "__main__":
    main()
