"""pycocotools COCOeval(bbox, area=all, maxDets=100)과 같은 방식으로 IoU 기준별 AP를 계산한다.
pycocotools 없는 환경에서 클래스 부분집합·클래스 무시 채점을 하려고 만든 것.
"""
from collections import defaultdict

import numpy as np

REC_THRS = np.linspace(0.0, 1.0, 101)


def _iou_matrix(d, g):  # d: (n,4) g: (m,4) xywh
    dx1, dy1, dx2, dy2 = d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
    iw = np.clip(np.minimum(dx2[:, None], gx2) - np.maximum(dx1[:, None], gx1), 0, None)
    ih = np.clip(np.minimum(dy2[:, None], gy2) - np.maximum(dy1[:, None], gy1), 0, None)
    inter = iw * ih
    return inter / (d[:, 2:3] * d[:, 3:4] + (g[:, 2] * g[:, 3])[None] - inter)


def ap_by_iou(gt, preds, iou_thrs, cat_ids=None, agnostic=False, max_dets=100):
    """반환: IoU 기준별 AP 배열 (정답이 없는 클래스는 평균에서 제외)."""
    remap = (lambda c: 1) if agnostic else (lambda c: c)
    keep = (lambda c: True) if cat_ids is None else (lambda c: c in cat_ids)
    G, D = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        if keep(a["category_id"]):
            G[(a["image_id"], remap(a["category_id"]))].append(a["bbox"])
    for p in preds:
        if keep(p["category_id"]):
            D[(p["image_id"], remap(p["category_id"]))].append((p["score"], p["bbox"]))
    cats = sorted({k[1] for k in G})
    imgs = [im["id"] for im in gt["images"]]
    aps = np.zeros((len(iou_thrs), len(cats)))
    for ci, c in enumerate(cats):
        npig = sum(len(G[(i, c)]) for i in imgs)
        scores, tps = [], [[] for _ in iou_thrs]
        for i in imgs:
            dts = sorted(D.get((i, c), []), key=lambda x: -x[0])[:max_dets]
            if not dts:
                continue
            gts = G.get((i, c), [])
            ious = _iou_matrix(np.array([b for _, b in dts], float), np.array(gts, float)) if gts else None
            scores += [s for s, _ in dts]
            for ti, t in enumerate(iou_thrs):
                used = set()
                for di in range(len(dts)):
                    best, m = min(t, 1 - 1e-10), -1
                    for gi in range(len(gts)):
                        if gi in used or ious[di, gi] < best:
                            continue
                        best, m = ious[di, gi], gi
                    if m >= 0:
                        used.add(m)
                    tps[ti].append(m >= 0)
        order = np.argsort(-np.array(scores), kind="mergesort")
        for ti in range(len(iou_thrs)):
            tp = np.array(tps[ti], bool)[order]
            tpc, fpc = np.cumsum(tp), np.cumsum(~tp)
            rc = tpc / npig
            pr = (tpc / np.maximum(tpc + fpc, np.spacing(1))).tolist()
            for k in range(len(pr) - 1, 0, -1):
                pr[k - 1] = max(pr[k - 1], pr[k])
            inds = np.searchsorted(rc, REC_THRS, side="left")
            q = [pr[j] if j < len(pr) else 0.0 for j in inds]
            aps[ti, ci] = np.mean(q)
    return aps.mean(axis=1), cats
