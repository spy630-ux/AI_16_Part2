"""2단계: YOLO로 알약 위치 -> 잘라낸 알약을 분류기(resnet18)로 종류 판정.

YOLO는 박스만 쓰고(종류 무시 NMS), 종류는 분류기와 YOLO 점수를 섞어 상위 k개를 모두 제출합니다.
mAP는 순위로 채점하므로 1순위가 틀려도 2·3순위에 정답이 있으면 점수를 받습니다.

사용법
  python src/s03_models/pill_cls.py cv                                  # 이미지 단위 5-fold 분류 정확도
  python src/s03_models/pill_cls.py cv --group                          # 조합 단위 5-fold (같은 조합의 각도별 사진을 한 묶음으로)
  python src/s03_models/pill_cls.py val  --yolo runs/EXP-008/weights/best.pt   # val에서 제출 방식별 대회 지표
  python src/s03_models/pill_cls.py test --yolo runs/EXP-008/weights/best.pt --exp EXP-010   # 제출 CSV
  python src/s03_models/pill_cls.py test --aihub data/ood18_crops --exp EXP-022            # AI Hub 알약을 새 종류로 추가 (src/s02_data_aug/s01_crops/aihub_crops.py로 만듦)
  python src/s03_models/pill_cls.py test --aihub data/ood18_crops_color --pair --exp EXP-023  # 3종 색 보정(src/s02_data_aug/s01_crops/aihub_color.py) + 써스펜/타이레놀ER 320 재분류
"""
import argparse
import json
import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch import nn
from torchvision import transforms as T
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.s04_evaluation.evaluate import load_gt, map_75_95

PAD = 0.08          # 자를 때 박스 바깥 여유
SIZE = 224          # --size 로 바꿈
DATA = "data"       # --data data/v1_backup 이면 V1 라벨
N_MODELS = 1        # --n 개 분류기(시드만 다름) 확률 평균
EXTRA = None        # --extra data/DATA_V3 이면 합성 train 알약도 학습에 추가 (image_id=-1)
AIHUB = None        # --aihub data/ood18_crops 이면 폴더(K-xxxxxx)마다 새 종류로 추가 (image_id=-1)
TOPK = 3
PAIR = (13395, 5886)  # --pair: 써스펜8시간이알서방정 / 타이레놀8시간이알서방정 (각인만 다름)
PAIR_SIZE = 320       # 각인이 잘 보이도록 이 둘만 크게 다시 가름
if torch.cuda.is_available():
    DEV = "cuda"
elif torch.backends.mps.is_available():
    DEV = "mps"
else:
    DEV = "cpu"

print(f"Using device: {DEV}", flush=True)
CMAP = pd.read_csv("splits/class_map.csv", encoding="utf-8-sig")
CAT2Y = dict(zip(CMAP.category_id, CMAP.yolo_id))
Y2CAT = dict(zip(CMAP.yolo_id, CMAP.category_id))
NC = len(CMAP)


def seed_all(s):
    random.seed(s), np.random.seed(s), torch.manual_seed(s)


def crop(img, x1, y1, x2, y2):
    """img: RGB ndarray. 박스 주변 PAD만큼 넓혀 자름."""
    w, h = x2 - x1, y2 - y1
    H, W = img.shape[:2]
    x1, y1 = max(0, int(x1 - w * PAD)), max(0, int(y1 - h * PAD))
    x2, y2 = min(W, int(x2 + w * PAD)), min(H, int(y2 + h * PAD))
    return Image.fromarray(img[y1:y2, x1:x2])


def gt_crops():
    """정답 박스로 자른 알약 (image_id, PIL, yolo_id) 목록."""
    with open(f"{DATA}/coco_clean/annotations.json", encoding="utf-8") as f:
        d = json.load(f)
    files = {i["id"]: i["file_name"] for i in d["images"]}
    with open("splits/val_ids.txt", encoding="utf-8") as f:
        val = {int(x) for x in f.read().split()}
    out, cache = [], {}
    for a in d["annotations"]:
        iid = a["image_id"]
        if iid not in cache:
            split = "val" if iid in val else "train"
            cache[iid] = cv2.imread(f"{DATA}/yolo/images/{split}/{files[iid]}")[..., ::-1]
        x, y, w, h = a["bbox"]
        out.append((iid, crop(cache[iid], x, y, x + w, y + h), CAT2Y[a["category_id"]]))
    return out + (extra_crops() if EXTRA else []) + (aihub_crops() if AIHUB else [])


def extra_crops():
    """합성 데이터(예: DATA V3) train 알약. image_id=-1이라 cv·val 평가에는 안 들어가고 학습에만 쓰임."""
    with open(f"{EXTRA}/data/splits/train.json", encoding="utf-8") as f:
        d = json.load(f)
    files = {i["id"]: i["file_name"] for i in d["images"]}
    out, cur, img = [], None, None
    for a in sorted(d["annotations"], key=lambda a: a["image_id"]):  # 사진은 한 장씩만 메모리에
        if a["image_id"] != cur:
            cur = a["image_id"]
            img = cv2.imread(f"{EXTRA}/data/train_images/{files[cur]}")[..., ::-1]
        x, y, w, h = a["bbox"]
        out.append((-1, crop(img, x, y, x + w, y + h).copy(), CAT2Y[a["category_id"]]))
    print(f"합성 알약 {len(out)}개 추가")
    return out


def aihub_dirs(spec):
    """--aihub "a,b/K-012081" -> [K-xxxxxx 폴더 경로]. 쉼표로 여러 개, K- 폴더를 바로 줘도 됨."""
    out = []
    for root in spec.split(","):
        if os.path.basename(root.rstrip("/\\")).startswith("K-"):
            out.append(root)
        else:
            out += [os.path.join(root, d) for d in sorted(os.listdir(root))]
    return out


def add_aihub_classes(spec):
    """class_map 56종 뒤에 AI Hub 폴더의 K-코드를 새 종류 번호로 붙임 (이미 있는 종류는 그대로)."""
    global NC
    for d in aihub_dirs(spec):
        cat = int(os.path.basename(d.rstrip("/\\"))[2:])
        if cat not in CAT2Y:
            CAT2Y[cat], Y2CAT[NC] = NC, cat
            NC += 1


def aihub_crops():
    """AI Hub 단일 알약 crop. image_id=-1이라 학습에만 쓰임."""
    out = []
    for d in aihub_dirs(AIHUB):
        y = CAT2Y[int(os.path.basename(d.rstrip("/\\"))[2:])]
        for f in sorted(os.listdir(d)):
            out.append((-1, Image.open(os.path.join(d, f)).convert("RGB"), y))
    print(f"AI Hub 알약 {len(out)}개 추가 (종류 {NC}개)")
    return out


def make_tfs(size):
    return (T.Compose([T.Resize((size, size)), T.RandomRotation(180), T.RandomHorizontalFlip(),
                      T.RandomVerticalFlip(), T.ColorJitter(0.2, 0.2, 0.1, 0),  # 색조는 안 바꿈
                       T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
            T.Compose([T.Resize((size, size)), T.ToTensor(),
                       T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]))


TF_TRAIN, TF_EVAL = make_tfs(SIZE)


def train_models(items):
    return [train_cls(items, seed=42 + i) for i in range(N_MODELS)]


def train_cls(items, epochs=25, seed=42, nc=None, tf=None):
    """적은 종류도 자주 보도록 종류별 균형 샘플링."""
    seed_all(seed)
    nc, tf = nc or NC, tf or TF_TRAIN
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(m.fc.in_features, nc)
    m = m.to(DEV)
    labels = np.array([y for _, _, y in items])
    cnt = np.bincount(labels, minlength=nc)
    sampler = torch.utils.data.WeightedRandomSampler(1.0 / cnt[labels], len(items), replacement=True)
    data = [(tf, im, y) for _, im, y in items]
    loader = torch.utils.data.DataLoader(data, batch_size=32, sampler=sampler,
                                         collate_fn=lambda b: (torch.stack([tf(im) for tf, im, _ in b]),
                                                               torch.tensor([y for *_, y in b])))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * len(loader))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    import time

    print("\n===== ResNet18 Training =====", flush=True)
    print(f"Device: {DEV}", flush=True)
    print(f"Classes: {nc}", flush=True)
    print(f"Images: {len(items)}", flush=True)
    print(f"Epochs: {epochs}", flush=True)
    print(f"Batch size: 32", flush=True)
    print(f"Batches per epoch: {len(loader)}", flush=True)

    start = time.time()
    m.train()

    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (x, y) in enumerate(loader, 1):
            x, y = x.to(DEV), y.to(DEV)
            logits = m(x)
            loss = lossf(logits, y)

            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

            if i % 20 == 0 or i == len(loader):
                print(
                    f"Epoch {epoch+1:02d}/{epochs} | "
                    f"Batch {i}/{len(loader)} | "
                    f"Loss: {running_loss/total:.4f} | "
                    f"Acc: {100*correct/total:.2f}%",
                    flush=True
                )

        elapsed = time.time() - start
        eta = elapsed / (epoch + 1) * (epochs - epoch - 1)

        print(
            f"Epoch {epoch+1}/{epochs} completed | "
            f"Elapsed: {elapsed/60:.1f}m | "
            f"ETA: {eta/60:.1f}m",
            flush=True
        )

    print("Training completed!", flush=True)
    return m.eval()


@torch.no_grad()
def cls_probs(ms, pils, tf=None, nc=None):
    if not pils:
        return np.zeros((0, nc or NC))
    x = torch.stack([(tf or TF_EVAL)(p) for p in pils]).to(DEV)
    # 회전·뒤집기 4가지 평균 (TTA)
    p = sum(torch.softmax(m(torch.rot90(x, k, (2, 3))), 1) for m in ms for k in range(4)) / (4 * len(ms))
    return p.cpu().numpy()


def cv(args):
    items = gt_crops()
    ids = sorted({i for i, _, _ in items if i >= 0})  # 합성(-1)은 항상 학습 쪽
    with open(f"{DATA}/coco_clean/annotations.json", encoding="utf-8") as f:
        names = {im["id"]: im["file_name"] for im in json.load(f)["images"]}
    key = {i: i for i in ids}
    if args.group:  # 같은 조합의 다른 각도 사진이 학습/검증에 갈라지지 않게 조합 단위로 묶음
        key = {i: names[i].split("_")[0] for i in ids}
    err_dir = f"runs/cv_errors_{'group' if args.group else 'image'}"
    os.makedirs(err_dir, exist_ok=True)
    y2name = {**dict(zip(CMAP.yolo_id, CMAP.name)), **{y: f"K-{c:06d}" for y, c in Y2CAT.items() if y >= len(CMAP)}}
    units = sorted(set(key.values()))
    random.Random(42).shuffle(units)
    correct = seen_ok = seen_n = n = 0
    for k in range(5):
        hold_units = set(units[k::5])
        hold = {i for i in ids if key[i] in hold_units}
        train = [it for it in items if it[0] not in hold]
        m = train_models(train)
        test = [it for it in items if it[0] in hold]
        y = np.array([t[2] for t in test])
        pred = cls_probs(m, [im for _, im, _ in test]).argmax(1)
        ok = pred == y
        seen = np.isin(y, [t[2] for t in train])  # 학습에 한 번도 없던 종류는 맞힐 수 없음
        correct += ok.sum()
        n += len(test)
        seen_ok += ok[seen].sum()
        seen_n += seen.sum()
        print(f"fold {k}: 분류 정확도 {ok.mean():.3f} ({len(test)}알) | "
              f"학습에 있던 종류만 {ok[seen].mean():.3f} ({seen.sum()}알), 처음 보는 종류 {(~seen).sum()}알")
        for (iid, im, t), p in zip([t for t, o, s in zip(test, ok, seen) if s and not o],
                                   pred[seen & ~ok]):  # 학습에 있던 종류인데 틀린 알약만
            print(f"  오답: {names[iid]} | 정답 {y2name[t]} -> 예측 {y2name[p]}")
            im.save(f"{err_dir}/f{k}_{os.path.splitext(names[iid])[0]}_true{t}_pred{p}.png")
    print(f"5-fold 평균 분류 정확도 {correct / n:.3f} | 학습에 있던 종류만 {seen_ok / seen_n:.3f} "
          f"({'조합' if args.group else '사진'} 단위 분할)")


@torch.no_grad()
def detect(weights, paths, imgsz=960):
    """YOLO 원시 출력: 종류 무시 NMS 후 박스(원본 좌표), 위치 확신도, 종류별 점수."""
    net = YOLO(weights).model.to(DEV).eval()
    lb = LetterBox((imgsz, imgsz), auto=True, stride=32)
    for p in paths:
        im0 = cv2.imread(p)
        im = lb(image=im0)
        x = torch.from_numpy(im[..., ::-1].transpose(2, 0, 1).copy()).float().div(255)[None].to(DEV)
        y = net(x)
        y = (y[0] if isinstance(y, (list, tuple)) else y)[0]  # (4+nc, N)
        box, sc = ops.xywh2xyxy(y[:4].T), y[4:].T
        conf = sc.max(1).values
        keep = conf > 0.001
        box, sc, conf = box[keep], sc[keep], conf[keep]
        keep = torchvision.ops.nms(box, conf, 0.6)[:100]
        box = ops.scale_boxes(x.shape[2:], box[keep].clone(), im0.shape)
        yield p, im0[..., ::-1], box.cpu().numpy(), conf[keep].cpu().numpy(), sc[keep].cpu().numpy()


def rows_for(img_id, box, conf, ycls, pcls, mode):
    """mode: yolo1(기존과 같은 1순위만) / yolo3 / cls3 / mix3"""
    out = []
    for b, c, ys, ps in zip(box, conf, ycls, pcls):
        if mode == "yolo1":
            cand = [(int(ys.argmax()), float(ys.max()))]
        else:
            ys = np.pad(ys, (0, len(ps) - len(ys)))  # YOLO는 56종뿐 -> 새 종류 점수 0
            prob = {"yolo3": ys / ys.sum(), "cls3": ps, "mix3": 0.5 * ys / ys.sum() + 0.5 * ps}[mode]
            cand = [(int(k), float(c * prob[k])) for k in prob.argsort()[::-1][:TOPK]]
        for k, s in cand:
            out.append({"image_id": img_id, "category_id": Y2CAT[k], "bbox_x": b[0], "bbox_y": b[1],
                        "bbox_w": b[2] - b[0], "bbox_h": b[3] - b[1], "score": s})
    return out


MODES = ("yolo1", "yolo3", "cls3", "mix3")


def train_pair(items):
    """PAIR 두 종류만 PAIR_SIZE로 학습하는 2종 분류기."""
    a, b = CAT2Y[PAIR[0]], CAT2Y[PAIR[1]]
    sub = [(i, im, int(y == b)) for i, im, y in items if y in (a, b)]
    tr, ev = make_tfs(PAIR_SIZE)
    print(f"2종 분류기 학습: {PAIR[0]} {sum(y == 0 for *_, y in sub)}개, {PAIR[1]} {sum(y == 1 for *_, y in sub)}개")
    return [train_cls(sub, nc=2, tf=tr)], ev


def apply_pair(pcls, pils, pair):
    """두 종류 확률의 합은 그대로 두고, 둘 사이 비율만 2종 분류기로 다시 나눔."""
    ms, ev = pair
    a, b = CAT2Y[PAIR[0]], CAT2Y[PAIR[1]]
    q = cls_probs(ms, pils, ev, 2)
    s = pcls[:, a] + pcls[:, b]
    pcls[:, a], pcls[:, b] = s * q[:, 0], s * q[:, 1]
    return pcls


def run(weights, paths, name2id, m, pair=None):
    res = {k: [] for k in MODES}
    for p, rgb, box, conf, ycls in detect(weights, paths):
        pils = [crop(rgb, *b) for b in box]
        pcls = cls_probs(m, pils)
        if pair:
            pcls = apply_pair(pcls, pils, pair)
        for k in MODES:
            res[k] += rows_for(name2id(p), box, conf, ycls, pcls, k)
    out = {}
    for k, rows in res.items():
        df = pd.DataFrame(rows)
        df.insert(0, "annotation_id", range(1, len(df) + 1))
        out[k] = df
    return out


def val(args):
    with open("splits/val_ids.txt", encoding="utf-8") as f:
        val_ids = [int(x) for x in f.read().split()]
    items = [it for it in gt_crops() if it[0] not in set(val_ids)]  # val은 학습에서 뺌
    m = train_models(items)
    pair = train_pair(items) if args.pair else None
    with open(f"{DATA}/coco_clean/annotations.json", encoding="utf-8") as f:
        n2i = {im["file_name"]: im["id"] for im in json.load(f)["images"]}
    vdir = f"{DATA}/yolo/images/val"
    paths = [os.path.join(vdir, f) for f in sorted(os.listdir(vdir))]
    gt = load_gt(f"{DATA}/coco_clean")
    for k, df in run(args.yolo, paths, lambda p: n2i[os.path.basename(p)], m, pair).items():
        print(f"{k}: val mAP@[0.75:0.95] = {map_75_95(gt, df, val_ids):.4f} ({len(df)}줄)")


def test(args):
    items = gt_crops()
    m = train_models(items)  # 221장 전부로 학습
    pair = train_pair(items) if args.pair else None
    tdir = "data/test_images"
    paths = [os.path.join(tdir, f) for f in sorted(os.listdir(tdir))]
    os.makedirs("submissions", exist_ok=True)
    for k, df in run(args.yolo, paths, lambda p: int(os.path.splitext(os.path.basename(p))[0]), m, pair).items():
        if k == "yolo1":
            continue
        df.to_csv(f"submissions/{args.exp}_{k}.csv", index=False)
        print(f"submissions/{args.exp}_{k}.csv {len(df)}줄")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cv", "val", "test"])
    ap.add_argument("--yolo", default="runs/EXP-008/weights/best.pt")
    ap.add_argument("--exp", default="EXP-010")
    ap.add_argument("--data", default="data")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--extra", default=None)
    ap.add_argument("--aihub", default=None, help="AI Hub crop 폴더 (K-xxxxxx 하위 폴더). 쉼표로 여러 개, K- 폴더 하나만도 됨")
    ap.add_argument("--pair", action="store_true", help="써스펜/타이레놀ER만 PAIR_SIZE로 다시 가름 (--aihub 필요)")
    ap.add_argument("--group", action="store_true", help="cv를 조합(파일명 첫 _ 앞) 단위로 분할")
    a = ap.parse_args()
    DATA, SIZE, N_MODELS, EXTRA, AIHUB = a.data, a.size, a.n, a.extra, a.aihub
    if AIHUB:
        add_aihub_classes(AIHUB)
    TF_TRAIN, TF_EVAL = make_tfs(SIZE)
    {"cv": cv, "val": val, "test": test}[a.cmd](a)
