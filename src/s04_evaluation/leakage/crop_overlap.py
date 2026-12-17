"""알약 crop 단위 누수 검사: test 알약 하나하나가 외부 학습 crop(조합, 단일 18종)과 같은 사진에서 나왔는지.
32x32 컬러로 줄여 평균 절대 차이(0~255). 기준: test 알약 -> 대회 train 알약(출처가 같은 데이터, 서로 다른 사진).
사용: python -I crop_overlap.py <repo> <EXP-068.csv> <out_dir>"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch

R, SUB, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
PAD, S = 0.08, 32  # PAD는 pill_cls.crop, make_crops와 같은 값
dev = "cuda" if torch.cuda.is_available() else "cpu"


def imread(f):
    return cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)  # 한글 경로


def crop(img, x, y, w, h):
    H, W = img.shape[:2]
    x1, y1 = max(0, int(x - w * PAD)), max(0, int(y - h * PAD))
    x2, y2 = min(W, int(x + w + w * PAD)), min(H, int(y + h + h * PAD))
    return img[y1:y2, x1:x2]


def sig(im):
    return cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def test_crops():
    d = pd.read_csv(SUB).sort_values("score", ascending=False)
    d = d.drop_duplicates(["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"])
    names, sigs, imgs, cur, img = [], [], [], None, None
    for r in d.sort_values("image_id").itertuples():
        if r.image_id != cur:
            cur, img = r.image_id, imread(R / f"data/test_images/{r.image_id}.png")
        c = crop(img, r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h)
        names.append(f"test {r.image_id} / {r.category_id}"), sigs.append(sig(c)), imgs.append(c)
    return names, np.stack(sigs), imgs


def folder_crops(root):
    fs = sorted(f for d in sorted(os.listdir(root)) for f in (Path(root) / d).iterdir())
    return [f"{f.parent.name}/{f.name}" for f in fs], np.stack([sig(imread(f)) for f in fs]), fs


def train_crops():
    d = json.load(open(R / "data/coco_clean/annotations.json", encoding="utf-8"))
    val = {int(x) for x in open(R / "splits/val_ids.txt", encoding="utf-8").read().split()}
    files = {i["id"]: i["file_name"] for i in d["images"]}
    names, sigs, cache = [], [], {}
    for a in d["annotations"]:
        iid = a["image_id"]
        if iid not in cache:
            cache[iid] = imread(R / f"data/yolo/images/{'val' if iid in val else 'train'}/{files[iid]}")
        names.append(files[iid]), sigs.append(sig(crop(cache[iid], *a["bbox"])))
    return names, np.stack(sigs)


def nearest(A, B):
    """A의 각 행에 대해 B에서 가장 가까운 행 번호와 평균 절대 차이."""
    Bt = torch.from_numpy(B).to(dev)
    idx, dist = [], []
    for i in range(0, len(A), 128):
        dd = torch.cdist(torch.from_numpy(A[i:i + 128]).to(dev), Bt, p=1) / A.shape[1]
        v, j = dd.min(1)
        idx.append(j.cpu().numpy()), dist.append(v.cpu().numpy())
    return np.concatenate(idx), np.concatenate(dist)


tn, T, timgs = test_crops()
cn, C, cfiles = folder_crops(R / "data/combo_crops")
on, O, ofiles = folder_crops(R / "data/ood18_crops_color")
rn, Rr = train_crops()
print("test 알약", len(T), "조합 crop", len(C), "단일 18종 crop", len(O), "대회 train/val 알약", len(Rr), flush=True)

res = {}
for key, B in [("combo", C), ("ood18", O), ("train", Rr)]:
    res[key] = nearest(T, B)
rows = ["비교,min,1%,5%,50%"]
for key, (_, d) in res.items():
    rows.append(f"test->{key},{d.min():.2f},{np.percentile(d, 1):.2f},{np.percentile(d, 5):.2f},{np.median(d):.2f}")
summary = "\n".join(rows)
print(summary, flush=True)
(OUT / "crop_overlap_summary.csv").write_text(summary + "\n", encoding="utf-8-sig")
pd.DataFrame({"test": tn, "combo": [cn[j] for j in res["combo"][0]], "combo_dist": res["combo"][1].round(2),
              "ood18": [on[j] for j in res["ood18"][0]], "ood18_dist": res["ood18"][1].round(2),
              "train_dist": res["train"][1].round(2)}).to_csv(OUT / "crop_overlap.csv", index=False, encoding="utf-8-sig")

# 가장 가까운 짝 그림: 조합 6쌍, 단일 18종 3쌍
pairs = [(i, "combo") for i in np.argsort(res["combo"][1])[:6]] + [(i, "ood18") for i in np.argsort(res["ood18"][1])[:3]]
tiles = []
for i, key in pairs:
    j, d = res[key][0][i], res[key][1][i]
    other = imread((cfiles if key == "combo" else ofiles)[j])
    a, b = (cv2.resize(x, (160, 160)) for x in (timgs[i], other))
    bar = np.full((24, 324, 3), 255, np.uint8)
    cv2.putText(bar, f"{key} dist {d:.1f}", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    tiles.append(np.vstack([bar, np.hstack([a, np.full((160, 4, 3), 255, np.uint8), b])]))
grid = np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)])
cv2.imencode(".jpg", grid)[1].tofile(str(OUT / "crop_closest_pairs.jpg"))
print("그림 저장 (왼쪽 test, 오른쪽 외부 crop)")

# 공정 비교: 조합 crop을 대회 train 알약 수만큼 무작위로 뽑아 20번 반복 (crop이 많으면 가까운 짝이 쉽게 나오므로)
rng = np.random.default_rng(0)
sub = np.array([np.percentile(nearest(T, C[rng.choice(len(C), len(Rr), replace=False)])[1], [0, 1, 5, 50]) for _ in range(20)])
rows.append("test->combo(%d장 표본 20회 평균),%.2f,%.2f,%.2f,%.2f" % (len(Rr), *sub.mean(0)))
_, d_rc = nearest(Rr, C)
rows.append("대회train->combo,%.2f,%.2f,%.2f,%.2f" % (d_rc.min(), *np.percentile(d_rc, [1, 5, 50])))
for lim in (1.0, 2.0):
    rows.append(f"거리<{lim} 비율: test->combo {(res['combo'][1] < lim).mean():.3f} / test->train {(res['train'][1] < lim).mean():.3f} / 대회train->combo {(d_rc < lim).mean():.3f},,,,")
summary = "\n".join(rows)
print(summary)
(OUT / "crop_overlap_summary.csv").write_text(summary + "\n", encoding="utf-8-sig")

# 가장 가까운 짝 3개의 원본 사진 전체 (같은 사진인지 확인)
top = []
for i in np.argsort(res["combo"][1])[:3]:
    tid = tn[i].split()[1]
    cfile = cfiles[res["combo"][0][i]].name
    cimg = cfile.rsplit("_", 1)[0] + ".png"
    a = imread(R / f"data/test_images/{tid}.png")
    b = imread(R / f"data/combo/images/{cimg}")
    h = 300
    a, b = (cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h)) for x in (a, b))
    top.append(np.hstack([a, np.full((h, 6, 3), 255, np.uint8), b]))
    print("짝", tn[i], "<->", cimg)
w = max(t.shape[1] for t in top)
cv2.imencode(".jpg", np.vstack([np.pad(t, ((0, 6), (0, w - t.shape[1]), (0, 0)), constant_values=255) for t in top]))[1].tofile(str(OUT / "crop_closest_full.jpg"))
