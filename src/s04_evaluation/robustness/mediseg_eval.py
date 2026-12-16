"""MEDISEG(실제 촬영 공개 데이터, CC BY 4.0)로 EXP-038 탐지기 시험. 학습에는 안 씀.
사용: python mediseg_eval.py <mediseg_x> <best.pt> <out_dir> [split.json: 학습에 쓴 사진 빼기]
"""
import json, re, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import stress as s  # evaluate, predict, iou_xywh 재사용 (stress는 import 시 argv 3개 필요)

X, W, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_KEYS = set(json.load(open(sys.argv[4], encoding="utf-8"))["train_keys"]) if len(sys.argv) > 4 else set()


def load(ann, img_dir, dedupe=False):
    d = json.load(open(ann, encoding="utf-8"))
    boxes = {i["id"]: [] for i in d["images"]}
    for a in d["annotations"]:
        boxes[a["image_id"]].append(a["bbox"])
    seen, out = set(), []
    for i in d["images"]:
        key = re.sub(r"_(jpg|jpeg|png)\.rf\..*", "", i["file_name"], flags=re.I)
        if dedupe and (key in seen or key in TRAIN_KEYS):  # Roboflow 증강 복사본 제외
            continue
        seen.add(key)
        out.append((key, cv2.imread(str(img_dir / i["file_name"])), np.array(boxes[i["id"]], float).reshape(-1, 4)))
    return out


def overlapped(b):
    return len(b) > 1 and (np.triu(s.iou_xywh(b, b), 1) > 0).any()


def main():
    m = s.YOLO(W)
    big = load(X / "MEDISEG/32pills/annotations.json", X / "MEDISEG/32pills/images", dedupe=True)
    dep = load(X / "10-shot/10-shot_annotations.coco.json", X / "10-shot/images") + \
          load(X / "query/query_annotations.coco.json", X / "query/images")
    allp = s.predict(m, [im for _, im, _ in big + dep])
    pb, pd_ = allp[:len(big)], allp[len(big):]
    rows = []

    def add(name, idx, items, preds):
        it = [(items[i][1], items[i][2]) for i in idx]
        if it:
            rows.append({"세트": name, **s.evaluate(it, [preds[i] for i in idx])})
            print(rows[-1], flush=True)

    n = [len(b) for _, _, b in big]
    rel = [np.sqrt(b[:, 2] * b[:, 3]).mean() / 640 if len(b) else 0 for _, _, b in big]
    add("32pills 전체 (중복 제외)", range(len(big)), big, pb)
    add("알약 1개", [i for i in range(len(big)) if n[i] == 1], big, pb)
    add("알약 2~4개", [i for i in range(len(big)) if 2 <= n[i] <= 4], big, pb)
    add("알약 5개 이상", [i for i in range(len(big)) if n[i] >= 5], big, pb)
    add("알약끼리 겹침", [i for i in range(len(big)) if overlapped(big[i][2])], big, pb)
    add("작은 알약 (사진 폭 5% 미만)", [i for i in range(len(big)) if 0 < rel[i] < 0.05], big, pb)
    add("빈 사진", [i for i in range(len(big)) if n[i] == 0], big, pb)
    for tag, desc in [("front", "앞면"), ("back", "뒷면"), ("side", "옆면(세워서)"), ("light", "밝은 조명"),
                      ("red", "빨간 배경"), ("mixed", "여러 약 섞임"), ("box", "약통 안")]:
        hit = lambda t: t.endswith("box") if tag == "box" else t.startswith("mixed") if tag == "mixed" else t == tag
        idx = [i for i, (k, _, _) in enumerate(dep) if any(hit(t) for t in k.split("_"))]
        add(f"Deploy {desc}", idx, dep, pd_)
    pd.DataFrame(rows).to_csv(OUT / "mediseg_results.csv", index=False, encoding="utf-8-sig")

    # 크기 기준 비교 (V4처럼 정답 박스가 더 빡빡한지)
    r = []
    for (_, _, g), p in zip(big, pb):
        p = p[p[:, 4] >= s.CONF]
        if len(g) and len(p):
            iou = s.iou_xywh(g, p[:, :4]); j = iou.argmax(1)
            r += [[p[jj, 2] / g[k, 2], p[jj, 3] / g[k, 3], iou[k, jj]] for k, jj in enumerate(j) if iou[k, jj] > 0.5]
    r = np.array(r)
    print("pred/GT 폭", np.median(r[:, 0]).round(3), "높이", np.median(r[:, 1]).round(3), "IoU 중간값", np.median(r[:, 2]).round(3))

    # 놓친 알약이 많은 사진 + Deploy 예시 그림
    miss = []
    for i, ((_, im, g), p) in enumerate(zip(big, pb)):
        p = p[p[:, 4] >= s.CONF]
        hit = (s.iou_xywh(g, p[:, :4]) >= 0.5).any(1).sum() if len(g) and len(p) else 0
        miss.append((len(g) - hit + max(len(p) - hit, 0), i))
    pick = [("big", i) for _, i in sorted(miss, reverse=True)[:12]] + [("dep", i) for i in range(len(dep)) if "mixed" in dep[i][0]][:6]
    tiles = []
    for src, i in pick:
        _, im, g = (big if src == "big" else dep)[i]
        p = (pb if src == "big" else pd_)[i]
        v = im.copy()
        for x, y, w, h in g.astype(int):
            cv2.rectangle(v, (x, y), (x + w, y + h), (0, 200, 0), 2)
        for x, y, w, h, sc in p[p[:, 4] >= s.CONF]:
            cv2.rectangle(v, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 2)
        tiles.append(cv2.resize(v, (240, 240)))
    grid = np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles) - len(tiles) % 6, 6)])
    cv2.imwrite(str(OUT / "mediseg_examples.jpg"), grid)


if __name__ == "__main__":
    main()
