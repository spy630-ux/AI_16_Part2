# -*- coding: utf-8 -*-
"""EXP-203 알약 임베딩 (ResNet34 + Sub-center ArcFace) : 잘라 낸 알약 사진 -> 256차원 벡터 -> 2만 5천 종 사전 검색

원본: resnet34_-_arcface_-metric_learning_imbeding_model.py (Colab) 를 우리 데이터에 맞게 다시 짠 버전
 - 원본은 56종만 학습 -> 사전의 나머지 2만 5천 종은 한 번도 못 본 약이라 검색이 잘 안 됨
   -> 식약처 낱알 사진(pill_catalog, 약 2만 5천 종 x 앞/뒤) 전체 + 대회 사진에서 자른 알약을 함께 학습
   -> 클래스 = 품목코드(item_seq). 앞/뒤 모양이 달라서 클래스마다 중심 2개(sub-center k=2)
 - 원본에 빠져 있던 PillEmbedder / ArcFaceHead 정의 포함
 - 검증: 실제 val 34장에서 자른 알약 105개로 "사전 전체에서 1등이 정답인가"(top-1 / top-5)
     · 학습한 약      : 대회 사진으로도 학습한 15종
     · 사전으로만 본 약 : 대회 사진을 학습에서 뺀 8종 (식약처 사진만 봄 = 앱에서 만날 2만 5천 종과 같은 조건)
   best 는 두 top-1 의 평균으로 선택. val 사진은 학습에 쓰지 않음(시작할 때 겹침 검사)

실행 (프로젝트 폴더, Faster R-CNN 학습이 끝난 뒤 권장)
  python -u src/s03_models/train_embedder_v1.py --epochs 1        # 동작 확인
  python -u src/s03_models/train_embedder_v1.py                   # 학습 + 사전 만들기 + ONNX
  python -u src/s03_models/train_embedder_v1.py --dict            # 저장된 best 로 사전 / ONNX 만
결과: Desktop/pill_weights_embed/ best_pill_embedder_resnet34.pth, pill_dict_mean.npz, pill_embedder.onnx
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse, json, math, random, sys, time, functools
from PIL import Image  # noqa: F401  Windows 에서 cv2/torch 보다 먼저
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import torchvision
print = functools.partial(print, flush=True)

EXP = "EXP-203-25k"   # 25k 전체 학습 (실패 기록용), --only56 이면 EXP-203
ROOT = "data_v3_merged/data"
IMG_DIR = f"{ROOT}/train_images"
TRAIN_JSON = f"{ROOT}/splits/train_merged.json"
VAL_JSON = f"{ROOT}/splits/val_real.json"
CATALOG = "pill_catalog/catalog.json"
CACHE = "embed_cache"                       # 대회 사진에서 자른 알약 (처음 한 번 만듦)
SAVE_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights_embed")
BEST = os.path.join(SAVE_DIR, "best_pill_embedder_resnet34.pth")
IMG, DIM, PAD = 224, 256, 0.08              # 입력 크기 / 벡터 차원 / 박스 여백(앱과 같은 8%)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SEED = 42
# 대회 56종 category_id(dl_idx) -> 품목코드(item_seq). 대회 라벨 json 의 item_seq 에서 뽑음
CAT2SEQ = {33880: "201403839", 3351: "199101125", 29667: "201205253", 18357: "200600026", 22074: "200709390",
           35206: "201500365", 20014: "200611524", 21325: "200705992", 19232: "200605445", 16232: "200410085",
           20877: "200703803", 3483: "199102014", 25367: "200901817", 16688: "200500497", 31863: "201309347",
           3832: "199201807", 38162: "201600318", 20238: "200700907", 27733: "201005081", 28763: "201106367",
           13900: "200308324", 32310: "201310719", 16262: "200410326", 41768: "201702674", 31885: "201309418",
           36637: "201503658", 4543: "199400486", 16548: "200500251", 3544: "199102825", 27993: "201007672",
           22347: "200710758", 18147: "200511058", 24850: "200810688", 1900: "198700706", 29345: "201200417",
           25469: "200902349", 27777: "201005501", 12778: "200300416", 13395: "200301818", 2483: "198801531",
           3743: "199201106", 19607: "200607849", 33009: "201401963", 16551: "200500254", 33208: "201402463",
           34597: "201405223", 21771: "200708376", 27926: "201006967", 29451: "201201587", 19861: "200610660",
           12247: "200202889", 30308: "201208291", 25438: "200902214", 19552: "200607734", 22362: "200710817",
           12081: "200202194"}
# 대회 사진을 학습에서 빼는 8종 (val 에 2개 이상 있고 사전에 있는 약) -> "사전으로만 본 약" 성능 측정용
HOLDOUT = {16262, 18147, 19232, 25367, 29667, 36637, 41768, 13900}
ONLY56 = False


# ---------------- 모델 ----------------
class PillEmbedder(nn.Module):
    """ResNet34 -> 512 -> 256 (BN) -> L2 정규화"""
    def __init__(self, embedding_dim=DIM, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
        r = torchvision.models.resnet34(weights=w)
        r.fc = nn.Identity()
        self.backbone = r
        self.neck = nn.Sequential(nn.Dropout(0.1), nn.Linear(512, embedding_dim), nn.BatchNorm1d(embedding_dim))

    def forward(self, x):
        return F.normalize(self.neck(self.backbone(x)), dim=1)


class ArcFaceHead(nn.Module):
    """Sub-center ArcFace: 클래스마다 중심 k 개 중 가장 가까운 것 사용 (앞/뒤 모양이 다른 알약용)"""
    def __init__(self, embedding_dim=DIM, num_classes=1000, k=2, s=30.0, m=0.30):
        super().__init__()
        self.k, self.s, self.m, self.n = k, s, m, num_classes
        self.weight = nn.Parameter(torch.randn(num_classes * k, embedding_dim) * 0.01)

    def forward(self, emb, labels=None):
        cos = F.linear(emb, F.normalize(self.weight, dim=1)).view(-1, self.n, self.k).amax(2)
        if labels is None:
            return cos * self.s
        cos = cos.float().clamp(-1 + 1e-7, 1 - 1e-7)
        th = torch.acos(cos.gather(1, labels[:, None]))
        tgt = torch.cos((th + self.m).clamp(max=math.pi))
        return cos.scatter(1, labels[:, None], tgt) * self.s


# ---------------- 데이터 ----------------
def imread(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def train_tf():
    try:
        noise = A.GaussNoise(std_range=(0.01, 0.05), p=0.2)
    except TypeError:
        noise = A.GaussNoise(var_limit=(5.0, 30.0), p=0.2)
    return A.Compose([
        A.Affine(rotate=(-180, 180), scale=(0.85, 1.1), translate_percent=(-0.05, 0.05), border_mode=cv2.BORDER_REPLICATE, p=1.0),
        A.Perspective(scale=(0.02, 0.06), p=0.3),
        A.RandomResizedCrop(size=(IMG, IMG), scale=(0.75, 1.0), ratio=(0.8, 1.25)),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.02, p=0.7),
        A.RandomGamma(p=0.2),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5)], p=0.25),
        noise,
        A.ImageCompression(quality_range=(50, 95), p=0.3),
        A.Normalize(MEAN, STD), ToTensorV2()])


def eval_tf():
    return A.Compose([A.Resize(IMG, IMG), A.Normalize(MEAN, STD), ToTensorV2()])


class Crops(Dataset):
    def __init__(self, paths, labels, tf):
        self.p, self.y, self.tf = paths, labels, tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        im = imread(self.p[i])
        if im is None:
            im = np.zeros((IMG, IMG, 3), np.uint8)
        return self.tf(image=im)["image"], self.y[i]


def cut_boxes(js, tag):
    """COCO json 의 박스를 8% 여백으로 잘라 embed_cache/{tag}/ 에 저장 -> [(path, category_id, file_name)]"""
    d = json.load(open(js, encoding="utf-8"))
    out_dir = os.path.join(CACHE, tag); os.makedirs(out_dir, exist_ok=True)
    fn = {i["id"]: i["file_name"] for i in d["images"]}
    by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    res, made = [], 0
    for iid, anns in by.items():
        im = None
        for a in anns:
            p = os.path.join(out_dir, f"{a['id']}_{a['category_id']}.jpg")
            if not os.path.exists(p):
                if im is None:
                    im = cv2.imdecode(np.fromfile(os.path.join(IMG_DIR, fn[iid]), np.uint8), cv2.IMREAD_COLOR)
                x, y, w, h = a["bbox"]
                H, W = im.shape[:2]
                x1, y1 = max(0, int(x - w * PAD)), max(0, int(y - h * PAD))
                x2, y2 = min(W, int(x + w * (1 + PAD))), min(H, int(y + h * (1 + PAD)))
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                cv2.imencode(".jpg", im[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(p); made += 1
            res.append((p, a["category_id"], fn[iid]))
    print(f"  {tag}: 알약 {len(res)}개 (새로 자름 {made})")
    return res


def load_all():
    cat = json.load(open(CATALOG, encoding="utf-8"))
    cat = [c for c in cat if os.path.exists(c["img_path"])]
    if ONLY56:
        want = set(CAT2SEQ.values()); cat = [c for c in cat if c["code"] in want]
    names = {c["code"]: c["name"] for c in cat}
    tr = cut_boxes(TRAIN_JSON, "train")
    va = cut_boxes(VAL_JSON, "val")
    # 누수 검사: 같은 원본 사진이 train / val 양쪽에 있으면 중단
    both = {f for _, _, f in tr} & {f for _, _, f in va}
    assert not both, f"train 과 val 이 같은 사진 {len(both)}장을 공유합니다: {sorted(both)[:3]}"
    vnames = {c["id"]: c["name"] for c in json.load(open(VAL_JSON, encoding="utf-8"))["categories"]}
    for c, s in CAT2SEQ.items():
        names.setdefault(s, vnames.get(c, s))
    codes = sorted(names)
    cid = {s: i for i, s in enumerate(codes)}
    # 학습: 식약처 사진 전체 + 대회 크롭(HOLDOUT 8종 제외)
    tp = [c["img_path"] for c in cat]; ty = [cid[c["code"]] for c in cat]
    real = [(p, c) for p, c, _ in tr if c not in HOLDOUT and c in CAT2SEQ]
    tp += [p for p, _ in real]; ty += [cid[CAT2SEQ[c]] for _, c in real]
    # 사전(갤러리): 식약처 사진. 식약처 사진이 없는 대회 약(5종)은 train 크롭 4장으로 대신
    in_cat = {c["code"] for c in cat}
    gp = [c["img_path"] for c in cat]; gc = [c["code"] for c in cat]; gs = [c["side"] for c in cat]
    for c, s in CAT2SEQ.items():
        if s not in in_cat:
            ps = [p for p, cc, _ in tr if cc == c][:4]
            gp += ps; gc += [s] * len(ps); gs += ["real"] * len(ps)
    if ONLY56:                                   # 56종 사전에는 대회 train 크롭도 넣음 (제출 때와 같게)
        rnd = random.Random(0); by = {}
        for p, c, _ in tr:
            if c in CAT2SEQ and CAT2SEQ[c] in in_cat:
                by.setdefault(c, []).append(p)
        for c, ps in sorted(by.items()):
            ps = rnd.sample(ps, min(40, len(ps)))
            gp += ps; gc += [CAT2SEQ[c]] * len(ps); gs += ["real"] * len(ps)
    vq = [(p, CAT2SEQ[c], c in HOLDOUT) for p, c, _ in va if c in CAT2SEQ]
    print(f"클래스 {len(codes)}개 | 학습 사진 {len(tp)}장 (식약처 {len(cat)} + 대회 크롭 {len(real)}) | "
          f"사전 {len(gp)}장 | val 질의 {len(vq)}개 (학습한 약 {sum(not h for *_, h in vq)}, 사전으로만 본 약 {sum(h for *_, h in vq)})")
    return dict(codes=codes, cid=cid, names=names, tp=tp, ty=ty, gp=gp, gc=gc, gs=gs, vq=vq)


# ---------------- 벡터 추출 / 검색 평가 ----------------
@torch.no_grad()
def embed(model, paths, dev, workers, bs=128, tf=None):
    dl = DataLoader(Crops(paths, [0] * len(paths), tf or eval_tf()), batch_size=bs, num_workers=workers)
    model.eval(); out = []
    for x, _ in dl:
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(x.to(dev, non_blocking=True)).float().cpu())
    return F.normalize(torch.cat(out), dim=1) if out else torch.zeros(0, DIM)


def retrieval(qv, q_codes, q_hold, gv, g_codes):
    """질의 벡터마다 품목별 최고 유사도로 순위 -> top-1 / top-5 (학습한 약 / 사전으로만 본 약)"""
    codes = sorted(set(g_codes)); ci = {c: i for i, c in enumerate(codes)}
    gi = torch.tensor([ci[c] for c in g_codes])
    sim = qv @ gv.T                                                  # (Q, G)
    best = torch.full((len(qv), len(codes)), -2.0).scatter_reduce(1, gi.expand(len(qv), -1), sim, "amax")
    rank = best.argsort(1, descending=True)[:, :5]
    r = {}
    for name, sel in (("학습한 약", [not h for h in q_hold]), ("사전으로만 본 약", q_hold)):
        idx = [i for i, s in enumerate(sel) if s]
        if not idx:
            r[name] = (float("nan"), float("nan")); continue
        t1 = np.mean([codes[rank[i, 0]] == q_codes[i] for i in idx])
        t5 = np.mean([q_codes[i] in [codes[j] for j in rank[i]] for i in idx])
        r[name] = (t1, t5)
    return r


def evaluate(model, D, dev, workers):
    gv = embed(model, D["gp"], dev, workers)
    qv = embed(model, [p for p, _, _ in D["vq"]], dev, workers)
    return retrieval(qv, [c for _, c, _ in D["vq"]], [h for *_, h in D["vq"]], gv, D["gc"]), gv


# ---------------- 학습 ----------------
@torch.no_grad()
def imprint(model, head, D, dev, workers):
    """헤드 중심을 각 약 사진의 벡터로 초기화 (i 번째 사진 -> 중심 i % k). 사진이 없는 중심은 다른 중심 복사"""
    t0 = time.time()
    v = embed(model, D["tp"], dev, workers)
    n, k = head.n, head.k
    W = torch.zeros(n, k, DIM); cnt = torch.zeros(n, k)
    seen = {}
    for i, y in enumerate(D["ty"]):
        j = seen.get(y, 0); seen[y] = j + 1
        W[y, j % k] += v[i]; cnt[y, j % k] += 1
    for j in range(k):
        empty = cnt[:, j] == 0
        W[empty, j] = W[empty, (j + 1) % k]
    W = F.normalize(W + 1e-3 * torch.randn_like(W), dim=2)
    head.weight.copy_(W.view(n * k, DIM).to(head.weight.device))
    print(f"헤드 초기화(imprinting) {len(v)}장 -> 중심 {n * k}개 | {(time.time() - t0) / 60:.1f}분")


def train(a):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"{EXP} | 장치 {dev} | 데이터 준비 중")
    D = load_all()
    ds = Crops(D["tp"], D["ty"], train_tf())
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    model = PillEmbedder(DIM, pretrained=True).to(dev)
    head = ArcFaceHead(DIM, len(D["codes"])).to(dev)
    imprint(model, head, D, dev, a.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    opt_h = torch.optim.SGD(head.parameters(), lr=a.head_lr, momentum=0.9)
    steps = a.epochs * len(dl); warm = min(len(dl), steps // 10 + 1)
    lr_f = lambda s: (s + 1) / warm if s < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_f)
    sch_h = torch.optim.lr_scheduler.LambdaLR(opt_h, lr_f)
    M, m_warm, gstep = head.m, 2 * len(dl), 0
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    best, t0 = -1.0, time.time()
    print(f"학습 시작 | 에폭 {a.epochs} | 배치 {a.batch} | 에폭당 {len(dl)}스텝")
    for ep in range(1, a.epochs + 1):
        model.train(); head.train(); tot, n, hit = 0.0, 0, 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                e = model(x)
            logits = head(e.float(), y)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True); opt_h.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.step(opt_h); scaler.update()
            sch.step(); sch_h.step(); gstep += 1; head.m = M * min(1.0, gstep / m_warm)
            tot += loss.item(); n += 1; hit += (logits.argmax(1) == y).sum().item()
            if n % 100 == 0:
                print(f"  ep {ep:02d} 진행 {n}/{len(dl)} | loss {tot / n:.3f} | 학습 정답률 {hit / (n * a.batch):.3f} | {(time.time() - t0) / 60:.1f}분")
        r, _ = evaluate(model, D, dev, a.workers)
        (s1, s5), (h1, h5) = r["학습한 약"], r["사전으로만 본 약"]
        score = np.nanmean([s1, h1]); flag = ""
        if score >= best:   # 같은 점수면 늦은 에폭 (val 이 일찍 1.0 에 닿는 경우)
            best = score; flag = "  >>> best 저장"
            torch.save(model.state_dict(), BEST)
            torch.save({"head": head.state_dict(), "codes": D["codes"], "epoch": ep, "score": score}, BEST.replace(".pth", "_head.pth"))
        print(f"ep {ep:02d}/{a.epochs} | loss {tot / max(n, 1):.3f} | 학습한 약 top1 {s1:.3f} top5 {s5:.3f} | "
              f"사전으로만 본 약 top1 {h1:.3f} top5 {h5:.3f}{flag} | {(time.time() - t0) / 60:.1f}분")
    print(f"\n{EXP} 완료 | best (두 top-1 평균) {best:.3f} | {BEST} | {(time.time() - t0) / 60:.0f}분")
    return D


# ---------------- 사전 만들기 + ONNX ----------------
def views10():
    base = [A.Resize(IMG, IMG), A.Normalize(MEAN, STD), ToTensorV2()]
    v = [A.Compose([A.Affine(rotate=(g, g), border_mode=cv2.BORDER_REPLICATE, p=1.0)] + base) for g in range(0, 360, 45)]
    v.append(A.Compose([A.Perspective(scale=(0.06, 0.06), p=1.0)] + base))
    v.append(A.Compose([A.RandomBrightnessContrast(brightness_limit=(0.18, 0.18), contrast_limit=(0.18, 0.18), p=1.0)] + base))
    return v


def build_dict(a, D=None):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = D or load_all()
    model = PillEmbedder(DIM, pretrained=False).to(dev)
    model.load_state_dict(torch.load(BEST, map_location=dev)); model.eval()
    t0 = time.time()
    g1 = embed(model, D["gp"], dev, a.workers)                                 # 1장 1벡터
    print(f"사전 벡터 1시점 {len(g1)}개 | {(time.time() - t0) / 60:.1f}분")
    vs = [embed(model, D["gp"], dev, a.workers, tf=t) for t in views10()]       # 10시점
    g10 = torch.stack(vs, 1)                                                   # (G, 10, D)
    gm = F.normalize(g10.mean(1), dim=1)                                       # 10시점 평균
    print(f"사전 벡터 10시점 완료 | {(time.time() - t0) / 60:.1f}분")
    qv = embed(model, [p for p, _, _ in D["vq"]], dev, a.workers)
    qc, qh = [c for _, c, _ in D["vq"]], [h for *_, h in D["vq"]]
    rep = {"1시점": retrieval(qv, qc, qh, g1, D["gc"]),
           "10시점 평균": retrieval(qv, qc, qh, gm, D["gc"]),
           "10시점 전부": retrieval(qv, qc, qh, g10.reshape(-1, DIM), [c for c in D["gc"] for _ in range(10)])}
    print("\n사전 방식 비교 (val 질의 → 사전 전체 검색)")
    for k, r in rep.items():
        (s1, s5), (h1, h5) = r["학습한 약"], r["사전으로만 본 약"]
        print(f"  {k:8s} | 학습한 약 top1 {s1:.3f} top5 {s5:.3f} | 사전으로만 본 약 top1 {h1:.3f} top5 {h5:.3f}")
    names = np.array([D["names"].get(c, c) for c in D["gc"]])
    common = dict(codes=np.array(D["gc"]), names=names, sides=np.array(D["gs"]))
    p1 = os.path.join(SAVE_DIR, "pill_dict_mean.npz")
    np.savez_compressed(p1, vectors=gm.numpy().astype(np.float16), **common)
    p10 = os.path.join(SAVE_DIR, "pill_dict_10view.npz")
    np.savez_compressed(p10, vectors=g10.reshape(-1, DIM).numpy().astype(np.float16),
                        **{k: np.repeat(v, 10) for k, v in common.items()})
    print(f"\n사전 저장\n  {p1} ({os.path.getsize(p1) / 1e6:.1f}MB)\n  {p10} ({os.path.getsize(p10) / 1e6:.1f}MB)")
    export_onnx(model.cpu())


def export_onnx(model):
    import onnxruntime as ort
    out = os.path.join(SAVE_DIR, "pill_embedder.onnx")
    x = torch.randn(2, 3, IMG, IMG)
    torch.onnx.export(model, x, out, opset_version=17, dynamo=False, input_names=["pill_crops"], output_names=["embeddings"],
                      dynamic_axes={"pill_crops": {0: "n"}, "embeddings": {0: "n"}})
    s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    diff = np.abs(s.run(None, {"pill_crops": x.numpy()})[0] - ref).max()
    print(f"ONNX 저장 {out} ({os.path.getsize(out) / 1e6:.1f}MB) | PyTorch 와 최대 차이 {diff:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=0.05, help="ArcFace 헤드 SGD 학습률")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dict", action="store_true", help="학습 없이 저장된 best 로 사전 / ONNX 만")
    ap.add_argument("--only56", action="store_true", help="대회 56종만 학습 (제출용, EXP-203)")
    a = ap.parse_args()
    if a.only56:
        ONLY56, HOLDOUT, EXP = True, set(), "EXP-203"
        SAVE_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights_embed56")
        BEST = os.path.join(SAVE_DIR, "best_pill_embedder_resnet34.pth")
    D = None if a.dict else train(a)
    build_dict(a, D)
