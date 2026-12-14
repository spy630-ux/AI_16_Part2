"""업무 008 선택 항목: 박스 변환(후처리) 방식 비교.
개발 split(실제 train)에서 예측/정답 폭·높이 비율의 중앙값으로 배율을 정하고, 표준 val에는 그 값을 한 번만 적용한다.
표준 val로 배율을 맞추지 않는다.

사용법 (저장소 루트에서):
    python -X utf8 src/s04_evaluation/box_correction.py 개발GT.json 개발예측.json 표준valGT.json 표준val예측.json
"""
import json
import sys

import numpy as np

from coco_ap import ap_by_iou

THRS = np.array([0.75, 0.80, 0.85, 0.90, 0.95])
dev_gt, dev_pred, val_gt, val_pred = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:5])
size = {im["id"]: (im["width"], im["height"]) for im in dev_gt["images"] + val_gt["images"]}


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / (a[2] * a[3] + b[2] * b[3] - ix * iy)


def ratios(gt, preds):  # box_error_analysis.py와 같은 짝짓기(점수순, 클래스 무시, IoU>=0.5)
    gts = {}
    for a in gt["annotations"]:
        gts.setdefault(a["image_id"], []).append(a["bbox"])
    out = []
    for iid, gl in gts.items():
        used = set()
        for p in sorted((p for p in preds if p["image_id"] == iid), key=lambda d: -d["score"]):
            cand = [(iou(p["bbox"], g), i) for i, g in enumerate(gl) if i not in used]
            if not cand:
                break
            best, i = max(cand)
            if best >= 0.5:
                used.add(i)
                out.append((p["bbox"][2] / gl[i][2], p["bbox"][3] / gl[i][3]))
    return np.array(out)


def scale(preds, sw, sh):  # 중심 고정, 폭·높이 배율 적용, 이미지 밖은 자름
    out = []
    for p in preds:
        x, y, w, h = p["bbox"]
        cx, cy, (W, H) = x + w / 2, y + h / 2, size[p["image_id"]]
        x1, y1 = max(0, cx - w * sw / 2), max(0, cy - h * sh / 2)
        x2, y2 = min(W, cx + w * sw / 2), min(H, cy + h * sh / 2)
        out.append({**p, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return out


r = ratios(dev_gt, dev_pred)
sw, sh = 1 / np.median(r[:, 0]), 1 / np.median(r[:, 1])
print(f"개발 split 짝지어진 박스 {len(r)}개 → 배율 폭 x{sw:.4f}, 높이 x{sh:.4f}")
for name, gt, preds in (("개발 split", dev_gt, dev_pred), ("표준 val", val_gt, val_pred)):
    for tag, p in (("보정 없음", preds), ("배율 적용", scale(preds, sw, sh))):
        ap, _ = ap_by_iou(gt, p, THRS)
        print(f"{name:8s} {tag:6s} mAP75-95 {ap.mean():.4f} | " + " ".join(f"AP{int(t*100)} {a:.3f}" for t, a in zip(THRS, ap)))
