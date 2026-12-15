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
    match_iou=0.85
):

    anchors = np.asarray(
        anchors, dtype=np.float64
    ).reshape(-1, 4)

    secondary = np.asarray(
        secondary, dtype=np.float64
    ).reshape(-1, 4)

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
            anchors[i] + secondary[j]
        ) / 2.0

        updated += 1

    return result, updated
