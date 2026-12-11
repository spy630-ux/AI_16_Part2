# -*- coding: utf-8 -*-
"""EXP-202/203 제출 파일: Faster R-CNN(1클래스, EXP-202) 박스 + 클래스(EXP-203 임베딩 56종 사전 / EXP-104 SSD) + 미학습 15종 박스 제거
   클래스 후보: G~K 는 EXP-203 임베딩으로 대회 56종만 추린 사전(식약처 사진 + 대회 train 크롭)에서 가장 가까운 약
                A~F 는 SSD 클래스 (임베딩 가중치가 없으면 이쪽만 비교)

1) 실제 val 34장에서 후처리 방식별 mAP75-95 비교 (EXP-104 후처리 기준 0.8262)
2) val 에서 가장 좋은 방식으로 test 842장 추론 -> 미학습 15종 박스(IoU>=0.5) 제거 -> 사진마다 최소 1개 유지
3) 형식 검사(evaluate.check_submission) 후 Desktop/pill_weights_frcnn/EXP-202.csv(B~F) 또는 EXP-203.csv(G~K) 저장 (업로드는 하지 않음)

실행 (프로젝트 폴더):  python -u src/make_sub_exp203.py  (팀 저장소: python -u src/s05_inference/make_submission_exp203.py)
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse, importlib.util, json, sys, time, functools, urllib.request
from PIL import Image
import numpy as np, pandas as pd, torch
import torchvision.transforms.functional as TF
from torchvision.ops import box_iou, nms
print = functools.partial(print, flush=True)
sys.path[:0] = ["src", "src/s04_evaluation"]   # PR #37 이후 evaluate.py 는 src/s04_evaluation/ 로 이동
from evaluate import map_75_95, check_submission

HOME = os.path.expanduser("~")
FRCNN_W = os.path.join(HOME, "Desktop", "pill_weights_frcnn", "best_frcnn_map.pth")
SSD_W = os.path.join(HOME, "Desktop", "pill_weights_v3", "best_step3.pth")
OUT_DIR = os.path.join(HOME, "Desktop", "pill_weights_frcnn")
IMG_DIR = "data_v3_merged/data/train_images"
VAL = "data_v3_merged/data/splits/val_real.json"
TRAIN = "data_v3_merged/data/splits/train_merged.json"
UNK_LOCAL = os.path.join(HOME, "Desktop", "pill_weights_frcnn", "unknown_pills_test.csv")  # 프로젝트 폴더에는 쓰지 않음
UNK_URL = ("https://raw.githubusercontent.com/spy630-ux/AI_16_Part2/"
           "main/experiments/EXP-105/unknown_pills_test.csv")
COLS = ["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"]


def load_module(name, *paths):
    """팀 저장소 위치(src/s03_models/...)와 개인 작업 폴더 위치(src/...) 중 있는 파일을 씀"""
    path = next((p for p in paths if os.path.exists(p)), None)
    if path is None:
        sys.exit(f"{name} 파일을 찾지 못했습니다: {paths}")
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


EMB_W = next((w for w in [os.path.join(HOME, "Desktop", d, "best_pill_embedder_resnet34.pth")
              for d in ("pill_weights_embed56", "pill_weights_embed")] if os.path.exists(w)),
             os.path.join(HOME, "Desktop", "pill_weights_embed56", "best_pill_embedder_resnet34.pth"))  # EXP-203(56종) 우선
PER_CLASS = 40          # 56종 사전에 넣을 대회 train 크롭 수 (클래스당)


class Emb56:
    """EXP-203 임베딩 + 대회 56종 사전. 박스 -> (56종 중 1등/2등 라벨, 확률)"""
    def __init__(self, dev, l2c):
        import random
        E = load_module("embed_v1", "src/s03_models/train_embedder_v1.py", "src/embed_v1.py")
        self.E, self.dev = E, dev
        self.m = E.PillEmbedder(E.DIM, pretrained=False)
        self.m.load_state_dict(torch.load(EMB_W, map_location="cpu")); self.m.to(dev).eval()
        self.tf = E.eval_tf()
        c2l = {c: l for l, c in l2c.items()}
        seq2l = {E.CAT2SEQ[c]: c2l[c] for c in c2l if c in E.CAT2SEQ}
        paths, labs = [], []
        for c in json.load(open(E.CATALOG, encoding="utf-8")):            # 식약처 사진 (56종 것만)
            if c["code"] in seq2l and os.path.exists(c["img_path"]):
                paths.append(c["img_path"]); labs.append(seq2l[c["code"]])
        n_cat = len(paths)
        by = {}
        for p, c, _ in E.cut_boxes(TRAIN, "train"):                        # 대회 train 크롭 (embed_cache 재사용)
            if c in c2l:
                by.setdefault(c2l[c], []).append(p)
        rnd = random.Random(0)
        for l, ps in by.items():
            for p in rnd.sample(ps, min(PER_CLASS, len(ps))):
                paths.append(p); labs.append(l)
        self.gv = E.embed(self.m, paths, dev, 0)
        self.gl = torch.tensor(labs); self.n = len(l2c)
        print(f"56종 사전: {len(paths)}장 (식약처 {n_cat} + 대회 크롭 {len(paths) - n_cat}), 클래스 {len(set(labs))}개")

    @torch.no_grad()
    def classify(self, img, boxes):
        """img: RGB numpy, boxes: [[x1,y1,x2,y2]] -> (라벨 top2, 확률 top2)"""
        E, H, W = self.E, img.shape[0], img.shape[1]
        xs = []
        for x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            a, b = max(0, int(x1 - w * E.PAD)), max(0, int(y1 - h * E.PAD))
            c, d = min(W, int(x2 + w * E.PAD)), min(H, int(y2 + h * E.PAD))
            crop = img[b:max(d, b + 2), a:max(c, a + 2)]
            xs.append(self.tf(image=np.ascontiguousarray(crop))["image"])
        q = self.m(torch.stack(xs).to(self.dev)).float().cpu()
        sim = q @ self.gv.T
        best = torch.full((len(q), self.n + 1), -2.0).scatter_reduce(1, self.gl.expand(len(q), -1), sim, "amax")
        prob = (best * 30).softmax(1)                                      # ArcFace s=30 과 같은 온도
        p, l = prob.topk(2, 1)
        return l, p


def emb_combine(fp, sp, img, emb, thr=0.25, top=4, mode="frcnn", k2=0, fuse=False):
    """FRCNN 박스 + 임베딩 56종 클래스. fuse=True 면 SSD 클래스 점수와 평균"""
    fb, fs = fp["boxes"], fp["scores"]
    keep = (fs >= thr).nonzero().flatten()[:top]
    if len(keep) == 0 and len(fs):
        keep = torch.tensor([0])
    if len(keep) == 0:
        return []
    l, p = emb.classify(img, fb[keep].tolist())
    if fuse and len(sp["boxes"]):
        iou = box_iou(fb[keep], sp["boxes"])
    out = []
    for j, i in enumerate(keep.tolist()):
        cand = {int(l[j, 0]): float(p[j, 0]), int(l[j, 1]): float(p[j, 1])}
        if fuse and len(sp["boxes"]):
            m = iou[j] >= 0.5
            ssd = {}
            for lab, sc in zip(sp["labels"][m].tolist(), sp["scores"][m].tolist()):
                ssd[lab] = max(ssd.get(lab, 0.0), sc)
            cand = {k: 0.5 * cand.get(k, 0.0) + 0.5 * ssd.get(k, 0.0) for k in set(cand) | set(ssd)}
        rank = sorted(cand.items(), key=lambda t: -t[1])
        base = float(fs[i])
        lab, cs = rank[0]
        out.append((fb[i].tolist(), lab, base * cs if mode == "mul" else base))
        if k2 and len(rank) > 1:
            lab2, cs2 = rank[1]
            out.append((fb[i].tolist(), lab2, (base * cs2 if mode == "mul" else base) * k2))
    return out


def load_models(dev):
    fr = load_module("frcnn_v3", "src/s03_models/train_frcnn_v3.py", "src/frcnn_v3.py")
    ssdm = load_module("ssd_v3", "src/mobile_ssd320_lite_model_v3data.py", "src/s03_models/ssdlite_320.py")
    f = fr.build_pill_detector(pretrained=False, score_thresh=0.01)
    f.load_state_dict(torch.load(FRCNN_W, map_location="cpu", weights_only=False)["model_state_dict"])
    cats = sorted(c["id"] for c in json.load(open(TRAIN, encoding="utf-8"))["categories"])
    s = ssdm.build_mobile_ssd(len(cats))
    s.load_state_dict(torch.load(SSD_W, map_location="cpu", weights_only=False)["model_state_dict"])
    s.score_thresh, s.detections_per_img = 0.001, 300   # 클래스 후보를 넉넉히
    return f.to(dev).eval(), s.to(dev).eval(), {i + 1: c for i, c in enumerate(cats)}


@torch.no_grad()
def raw_preds(fr, ssd, path, dev):
    """사진 1장 -> (FRCNN 박스, 점수), (SSD 박스, 라벨, 점수)  (CPU 텐서)"""
    im = Image.open(path).convert("RGB")
    x = TF.to_tensor(im).to(dev)
    a, b = fr([x])[0], ssd([x])[0]
    return ({k: v.cpu() for k, v in a.items()}, {k: v.cpu() for k, v in b.items()}, im.size, np.asarray(im))


def ssd_only(sp, thr=0.25, top=4):
    """EXP-104 후처리 그대로: 클래스 무관 NMS 0.5 -> 점수 thr 이상 최대 top 개 (최소 1개)"""
    b, l, s = sp["boxes"], sp["labels"], sp["scores"]
    if len(b) == 0:
        return []
    k = nms(b, s, 0.5); b, l, s = b[k], l[k], s[k]
    keep = (s >= thr).nonzero().flatten()[:top]
    if len(keep) == 0:
        keep = torch.tensor([0])
    return [(b[i].tolist(), int(l[i]), float(s[i])) for i in keep]


def combine(fp, sp, thr=0.25, top=4, mode="frcnn", k2=0):
    """FRCNN 박스마다 IoU>=0.5 로 겹치는 SSD 예측에서 클래스별 최고 점수 -> 1등 클래스
    mode: 박스 점수 = frcnn 점수("frcnn") 또는 frcnn x SSD 클래스 점수("mul")
    k2 > 0 이면 2등 클래스도 같은 박스로 점수 x k2 로 추가 (클래스 헷갈릴 때 보험)"""
    fb, fs = fp["boxes"], fp["scores"]
    keep = (fs >= thr).nonzero().flatten()[:top]
    if len(keep) == 0 and len(fs):
        keep = torch.tensor([0])
    out = []
    sb, sl, ss = sp["boxes"], sp["labels"], sp["scores"]
    iou = box_iou(fb[keep], sb) if len(sb) and len(keep) else None
    for j, i in enumerate(keep.tolist()):
        cls = {}
        if iou is not None:
            m = iou[j] >= 0.5
            if not m.any():                      # 0.5 이상 겹침이 없으면 가장 많이 겹치는 SSD 박스
                m = iou[j] == iou[j].max()
            for lab, sc in zip(sl[m].tolist(), ss[m].tolist()):
                cls[lab] = max(cls.get(lab, 0.0), sc)
        if not cls:
            continue
        rank = sorted(cls.items(), key=lambda t: -t[1])
        base = float(fs[i])
        lab, cs = rank[0]
        out.append((fb[i].tolist(), lab, base * cs if mode == "mul" else base))
        if k2 and len(rank) > 1:
            lab2, cs2 = rank[1]
            out.append((fb[i].tolist(), lab2, (base * cs2 if mode == "mul" else base) * k2))
    return out


def to_rows(dets, image_id, size, l2c, start):
    W, H = size; rows = []
    for (x1, y1, x2, y2), lab, sc in dets:
        x1 = max(0.0, min(W - 1.0, x1)); y1 = max(0.0, min(H - 1.0, y1))
        x2 = max(x1 + 1.0, min(float(W), x2)); y2 = max(y1 + 1.0, min(float(H), y2))
        rows.append([start + len(rows), image_id, l2c[lab], round(x1, 2), round(y1, 2),
                     round(x2 - x1, 2), round(y2 - y1, 2), round(max(0.0, min(1.0, sc)), 6)])
    return rows


VARIANTS = {
    "A EXP-104 SSD 단독 (기준)":           lambda f, s, im, e: ssd_only(s),
    "B FRCNN 박스 + SSD 클래스":            lambda f, s, im, e: combine(f, s),
    "C B + 점수 FRCNN x 클래스":          lambda f, s, im, e: combine(f, s, mode="mul"),
    "D C + 2등 클래스 보험":         lambda f, s, im, e: combine(f, s, mode="mul", k2=0.3),
    "E C + 점수 0.05, 최대 15개":       lambda f, s, im, e: combine(f, s, thr=0.05, top=15, mode="mul"),
    "F E + 2등 클래스 보험":     lambda f, s, im, e: combine(f, s, thr=0.05, top=15, mode="mul", k2=0.3),
}
EMB_VARIANTS = {
    "G FRCNN 박스 + 임베딩 56종":         lambda f, s, im, e: emb_combine(f, s, im, e),
    "H G + 점수 FRCNN x 확률":            lambda f, s, im, e: emb_combine(f, s, im, e, mode="mul"),
    "I H + 2등 클래스 보험":              lambda f, s, im, e: emb_combine(f, s, im, e, mode="mul", k2=0.3),
    "J H + SSD 클래스와 평균":            lambda f, s, im, e: emb_combine(f, s, im, e, mode="mul", fuse=True),
    "K J + 점수 0.05, 최대 15개":         lambda f, s, im, e: emb_combine(f, s, im, e, thr=0.05, top=15, mode="mul", fuse=True),
}


def find_test_dir(arg):
    for d in [arg, "data/test_images", "data_v3_merged/data/test_images", "data/raw/test_images"]:
        if d and os.path.isdir(d) and any(f.endswith(".png") for f in os.listdir(d)):
            return d
    sys.exit("test 이미지 폴더를 찾지 못했습니다. --test-dir 로 지정하세요")


def load_unknown():
    if not os.path.exists(UNK_LOCAL):
        os.makedirs(os.path.dirname(UNK_LOCAL), exist_ok=True)
        urllib.request.urlretrieve(UNK_URL, UNK_LOCAL)
    u = pd.read_csv(UNK_LOCAL)
    return {k: torch.tensor(g[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32) for k, g in u.groupby("image_id")}, len(u)


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fr, ssd, l2c = load_models(dev)
    emb = None
    if os.path.exists(EMB_W):
        emb = Emb56(dev, l2c); VARIANTS.update(EMB_VARIANTS)
    else:
        print(f"임베딩 가중치 없음 ({EMB_W}) -> SSD 클래스 방식만 비교")
    gt = json.load(open(VAL, encoding="utf-8"))
    t0 = time.time()
    cache = [(info, *raw_preds(fr, ssd, os.path.join(IMG_DIR, info["file_name"]), dev)) for info in gt["images"]]
    print(f"장치 {dev} | val {len(cache)}장 추론 {time.time() - t0:.0f}초\n\n실제 val mAP75-95 (클래스 구분, 대회 지표)")
    scores = {}
    for name, fn in VARIANTS.items():
        rows = []
        for info, fp, sp, size, im in cache:
            rows += to_rows(fn(fp, sp, im, emb), info["id"], size, l2c, len(rows) + 1)
        scores[name] = map_75_95(gt, pd.DataFrame(rows, columns=COLS))
        print(f"  {name:28s} {scores[name]:.4f}  ({len(rows)}박스)")
    pick = next((n for n in VARIANTS if a.variant and n.startswith(a.variant.upper())), None) or max((n for n in VARIANTS if "기준" not in n), key=lambda n: scores[n])
    exp_id = "EXP-203" if pick[0] in "GHIJK" else ("EXP-202" if pick[0] != "A" else "EXP-104")
    OUT = os.path.join(OUT_DIR, f"{exp_id}.csv")
    print(f"\n제출에 쓸 방식: {pick.strip()} (val {scores[pick]:.4f}) -> {exp_id}")

    test_dir = find_test_dir(a.test_dir)
    files = sorted(f for f in os.listdir(test_dir) if f.endswith(".png"))
    unk, n_unk = load_unknown()
    rows, removed, t0 = [], 0, time.time()
    for n, f in enumerate(files, 1):
        iid = int(os.path.splitext(f)[0])
        fp, sp, size, im = raw_preds(fr, ssd, os.path.join(test_dir, f), dev)
        dets = sorted(VARIANTS[pick](fp, sp, im, emb), key=lambda d: -d[2])
        if iid in unk and dets:
            hit = box_iou(torch.tensor([d[0] for d in dets]), unk[iid]).max(1).values >= 0.5
            kept = [d for d, h in zip(dets, hit.tolist()) if not h]
            removed += len(dets) - len(kept)
            dets = kept or dets[:1]               # 다 지워지면 1개는 남김
        rows += to_rows(dets, iid, size, l2c, len(rows) + 1)
        if n % 100 == 0:
            print(f"  test {n}/{len(files)} | {time.time() - t0:.0f}초")
    sub = pd.DataFrame(rows, columns=COLS)
    cats = sorted(c["id"] for c in json.load(open(TRAIN, encoding="utf-8"))["categories"])
    err = check_submission(sub, test_dir=test_dir, category_ids=cats)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    sub.to_csv(OUT, index=False)
    print(f"\n미학습 박스 목록 {n_unk}개 -> 제거 {removed}개 | 최종 {len(sub)}박스 / {sub.image_id.nunique()}장")
    print("형식 검사: " + ("통과" if not err else " / ".join(err)))
    print(f"저장 {OUT}  (아직 업로드하지 않음)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default="")
    ap.add_argument("--variant", default="", help="val 1등 대신 쓸 방식 글자 (A~K)")
    main(ap.parse_args())
