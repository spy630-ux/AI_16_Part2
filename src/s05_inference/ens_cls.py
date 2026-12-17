"""두 제출 CSV(cls3)의 종류 점수를 박스별로 평균한다. 박스 좌표는 기준(첫 파일) 그대로.
같은 사진에서 IoU가 가장 큰 박스끼리 짝짓고(IoU>=0.7), 짝이 없으면 기준 줄을 그대로 둔다.
사용: python ens_cls.py <기준.csv> <다른.csv> <출력.csv> [다른 쪽 가중치, 기본 0.5. 1이면 짝지은 박스는 다른 쪽 점수로 바꿈]"""
import sys
import numpy as np
import pandas as pd

B = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]


def boxes(df):  # 사진별 [(박스 xywh, {종류: 점수})]
    out = {}
    for (iid, *box), g in df.groupby(["image_id"] + B, sort=False):
        out.setdefault(iid, []).append((np.array(box), dict(zip(g.category_id, g.score))))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / (a[2] * a[3] + b[2] * b[3] - i)


def main():
    a, b = (pd.read_csv(f) for f in sys.argv[1:3])
    w = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    b = b[b.category_id.isin(set(a.category_id))]  # 기준에 없는 종류(V4에만 있는 원더칼·디카테오)는 버림
    base, other = boxes(a), boxes(b)
    rows, matched = [], 0
    for iid, items in base.items():
        cand = other.get(iid, [])
        for box, sc in items:
            best = max(cand, key=lambda c: iou(box, c[0]), default=None)
            if best is not None and iou(box, best[0]) >= 0.7:
                matched += 1
                sc = {k: (1 - w) * sc.get(k, 0) + w * best[1].get(k, 0) for k in sc.keys() | best[1].keys()}
            for k, s in sorted(sc.items(), key=lambda x: -x[1])[:3]:
                rows.append((iid, k, *box, s))
    out = pd.DataFrame(rows, columns=["image_id", "category_id"] + B + ["score"])
    out.insert(0, "annotation_id", range(1, len(out) + 1))
    out.to_csv(sys.argv[3], index=False)
    print("박스", sum(map(len, base.values())), "짝지음", matched, "줄", len(out))


if __name__ == "__main__":
    main()
