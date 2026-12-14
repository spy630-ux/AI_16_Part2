"""업무 008: 예측 박스와 정답 박스를 짝지어 어긋남 유형(크기/위치)을 분석한다.

사용법 (저장소 루트에서):
    python -X utf8 src/s04_evaluation/box_error_analysis.py 정답.json 예측.json [저장폴더]
    - 정답.json: COCO 형식 (예: data/splits/val.json)
    - 예측.json: COCO 결과 형식 리스트 [{image_id, category_id, bbox[x,y,w,h], score}, ...]
출력: 요약 출력 + matches.csv (GT 1개당 한 줄)
pycocotools가 있으면 IoU 구간별 AP(클래스 구분 / 클래스 무시)도 출력한다.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def iou(a, b):  # [x, y, w, h]
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


gt_path, pred_path = Path(sys.argv[1]), Path(sys.argv[2])
out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else pred_path.parent
gt = json.loads(gt_path.read_text(encoding="utf-8"))
preds = json.loads(pred_path.read_text(encoding="utf-8"))
names = {im["id"]: im["file_name"] for im in gt["images"]}
cats = {c["id"]: c["name"] for c in gt["categories"]}

gts, dts = defaultdict(list), defaultdict(list)
for a in gt["annotations"]:
    gts[a["image_id"]].append(a)
for p in preds:
    dts[p["image_id"]].append(p)

# 이미지마다 점수 높은 예측부터, 아직 안 짝지어진 GT 중 IoU 최대(클래스 무시, IoU>=0.5)와 짝짓기
rows = []
for img_id, g_list in gts.items():
    used = set()
    for p in sorted(dts[img_id], key=lambda d: -d["score"]):
        cand = [(iou(p["bbox"], g["bbox"]), i) for i, g in enumerate(g_list) if i not in used]
        if not cand:
            break
        best, i = max(cand)
        if best < 0.5:
            continue
        used.add(i)
        g, (px, py, pw, ph) = g_list[i], p["bbox"]
        gx, gy, gw, gh = g["bbox"]
        rows.append({
            "file": names[img_id], "gt_class": cats[g["category_id"]],
            "class_ok": p["category_id"] == g["category_id"], "score": round(p["score"], 4),
            "iou": round(best, 4), "w_ratio": round(pw / gw, 4), "h_ratio": round(ph / gh, 4),
            # 변별 차이(px): +면 예측 박스가 정답보다 바깥까지, -면 안쪽까지 그림
            "d_left": round(gx - px, 1), "d_top": round(gy - py, 1),
            "d_right": round((px + pw) - (gx + gw), 1), "d_bottom": round((py + ph) - (gy + gh), 1),
            "dcx_rel": round(((px + pw / 2) - (gx + gw / 2)) / gw, 4),
            "dcy_rel": round(((py + ph / 2) - (gy + gh / 2)) / gh, 4),
        })
    for i, g in enumerate(g_list):
        if i not in used:
            rows.append({"file": names[img_id], "gt_class": cats[g["category_id"]], "class_ok": False,
                         "score": "", "iou": 0.0})

n_gt = sum(len(v) for v in gts.values())
m = [r for r in rows if r["iou"] > 0]
ious = np.array([r["iou"] for r in m])
print(f"GT {n_gt}개 중 짝지어진 박스 {len(m)}개 (IoU>=0.5), 놓친 박스 {n_gt - len(m)}개")
print(f"짝지어진 박스 중 클래스 일치 {sum(r['class_ok'] for r in m)}개")
print("IoU 분포: 중앙값 {:.3f} | 0.75 이상 {:.1%} | 0.85 이상 {:.1%} | 0.90 이상 {:.1%} | 0.95 이상 {:.1%}".format(
    np.median(ious), *(np.mean(ious >= t) for t in (0.75, 0.85, 0.90, 0.95))))
for k in ("w_ratio", "h_ratio", "dcx_rel", "dcy_rel", "d_left", "d_top", "d_right", "d_bottom"):
    v = np.array([r[k] for r in m], dtype=float)
    print(f"{k:9s} 중앙값 {np.median(v):8.3f} | 평균 {v.mean():8.3f} | 25~75% [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]")

out_dir.mkdir(parents=True, exist_ok=True)
fields = ["file", "gt_class", "class_ok", "score", "iou", "w_ratio", "h_ratio",
          "d_left", "d_top", "d_right", "d_bottom", "dcx_rel", "dcy_rel"]
with open(out_dir / "matches.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: r["iou"]))
print("저장:", out_dir / "matches.csv")

try:  # 대회 지표(mAP@[0.75:0.95])를 클래스 구분 / 클래스 무시로 나눠 계산
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError:
    sys.exit(0)

thrs = np.array([0.75, 0.80, 0.85, 0.90, 0.95])
for agnostic in (False, True):
    g2 = json.loads(json.dumps(gt))
    p2 = json.loads(json.dumps(preds))
    if agnostic:  # 모든 클래스를 '알약' 하나로 합쳐 박스 정밀도만 본다
        g2["categories"] = [{"id": 1, "name": "pill"}]
        for a in g2["annotations"]:
            a["category_id"] = 1
        for p in p2:
            p["category_id"] = 1
    coco_gt = COCO()
    coco_gt.dataset = g2
    coco_gt.createIndex()
    ev = COCOeval(coco_gt, coco_gt.loadRes(p2) if p2 else COCO(), "bbox")
    ev.params.iouThrs = thrs
    ev.evaluate()
    ev.accumulate()
    pr = ev.eval["precision"][:, :, :, 0, -1]  # IoU, recall, class (area=all, maxDets=100)
    aps = [pr[i][pr[i] > -1].mean() for i in range(len(thrs))]
    label = "클래스 무시" if agnostic else "클래스 구분"
    print(f"[{label}] mAP@[0.75:0.95] {np.mean(aps):.4f} | " +
          " ".join(f"AP{int(t * 100)} {a:.3f}" for t, a in zip(thrs, aps)))
