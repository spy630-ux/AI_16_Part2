import numpy as np
from scipy.optimize import linear_sum_assignment

def box_iou(a, b):

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    iw = max(
        0,
        min(ax+aw, bx+bw)-max(ax,bx)
    )

    ih = max(
        0,
        min(ay+ah, by+bh)-max(ay,by)
    )

    inter = iw * ih
    union = aw*ah + bw*bh - inter

    return inter/union if union > 0 else 0.0


def fuse_boxes(
    anchors,
    secondary,
    match_iou=0.85,
    weights=(1.0, 1.0)
):

    anchors = np.asarray(
        anchors, dtype=np.float64
    ).reshape(-1, 4)

    secondary = np.asarray(
        secondary, dtype=np.float64
    ).reshape(-1, 4)

    weights = np.asarray(weights, dtype=np.float64)

    if weights.shape != (2,):
        raise ValueError("Expected two weights")

    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite")

    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid fusion weights")

    if not 0 <= match_iou <= 1:
        raise ValueError("Invalid match_iou")

    wa, wb = weights

    result = anchors.copy()

    if not len(anchors) or not len(secondary):
        return result, 0

    matrix = np.zeros(
        (len(anchors), len(secondary))
    )

    for i, a in enumerate(anchors):
        for j, b in enumerate(secondary):
            matrix[i, j] = box_iou(a, b)

    reward = (
        matrix
        + (matrix >= match_iou)
        * (min(len(anchors), len(secondary)) + 1)
    )

    rr, cc = linear_sum_assignment(-reward)

    updated = 0

    for i, j in zip(rr, cc):

        if matrix[i, j] < match_iou:
            continue

        result[i] = (
            wa * anchors[i] + wb * secondary[j]
        ) / (wa + wb)

        updated += 1

    return result, updated
