"""Grad-CAM / Saliency: 분류기가 알약의 어디를 보고 판단했는지.
1) test에서 EXP-062 -> EXP-066으로 종류가 바뀐 박스: 조합 데이터 없는 분류기(base) vs 넣은 분류기(combo)
2) val 정답 crop: Grad-CAM 무게가 알약 박스 안에 얼마나 있는지 (base, combo, 라벨 섞은 모델)
사용: python gradcam.py <repo> <base.pt> <combo.pt> <EXP-062.csv> <EXP-066.csv> <out_dir> [permuted.pt]"""
import os, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT, BASE, COMBO, C62, C66, OUT = sys.argv[1:7]
PERM = sys.argv[7] if len(sys.argv) > 7 else None
OUT = Path(OUT)
os.chdir(ROOT)
sys.path.insert(1, str(Path(__file__).parents[2] / "s03_models"))
import pill_cls as p

p.DATA, p.SIZE = "data", 224
p.TF_TRAIN, p.TF_EVAL = p.make_tfs(224)
p.add_aihub_classes("data/ood18_crops_color,data/combo_crops")
plt.rcParams["font.family"] = "Malgun Gothic"
OUT.mkdir(parents=True, exist_ok=True)

OOD = {4378: "타이레놀정500mg", 5094: "삼남건조수산화알루미늄겔정", 5886: "타이레놀8시간이알서방정", 6192: "삐콤씨에프정",
       6563: "조인스정", 10221: "쎄로켈정100mg", 10224: "넥시움정40mg", 12420: "자이프렉사정2.5mg", 18110: "란스톤엘에프디티정",
       21026: "펠루비정", 22627: "메가파워정", 23203: "쿠에타핀정25mg", 23223: "비타비백정", 27653: "세비카정10/40mg",
       29871: "렉사프로정15mg", 31705: "낙소졸정500/20mg", 33878: "브린텔릭스정20mg", 44199: "케이캡정50mg"}
NAME = {**dict(zip(p.CMAP.category_id, p.CMAP.name)), **OOD}
INNER = p.PAD / (1 + 2 * p.PAD)  # crop 안에서 박스가 시작하는 비율 (가장자리에서 안 잘렸을 때)


def name(y):
    c = p.Y2CAT[y]
    return NAME.get(c, f"K-{c:06d}")[:12]


def load(w):
    m = torchvision.models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, p.NC)
    m.load_state_dict(torch.load(w, map_location="cpu"))
    return m.to(p.DEV).eval()


def explain(m, pils):
    """예측 종류에 대한 Grad-CAM(7x7 -> 224)과 saliency, 예측, 확률."""
    feat = {}

    def hook(_, __, o):
        o.retain_grad()
        feat["a"] = o

    h = m.layer4.register_forward_hook(hook)
    x = torch.stack([p.TF_EVAL(im) for im in pils]).to(p.DEV).requires_grad_(True)
    out = m(x)
    h.remove()
    pred = out.argmax(1)
    out.gather(1, pred[:, None]).sum().backward()
    a = feat["a"]
    cam = torch.relu((a.grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = nn.functional.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.flatten(1).max(1)[0][:, None, None] + 1e-8)
    sal = x.grad.abs().amax(1)
    sal = (sal / (sal.flatten(1).quantile(0.99, 1)[:, None, None] + 1e-8)).clamp(0, 1)
    prob = torch.softmax(out, 1).gather(1, pred[:, None])[:, 0]
    return cam.detach().cpu().numpy(), sal.cpu().numpy(), pred.cpu().numpy(), prob.detach().cpu().numpy()


def overlay(pil, heat):
    im = np.asarray(pil.resize((224, 224))).astype(np.float32) / 255
    return np.clip(0.55 * im + 0.45 * plt.cm.jet(heat)[..., :3], 0, 1)


def top1(csv):
    d = pd.read_csv(csv)
    d["key"] = list(zip(d.image_id, *(d[c].round(1) for c in ["bbox_x", "bbox_y", "bbox_w", "bbox_h"])))
    return d.sort_values("score", ascending=False).drop_duplicates("key").set_index("key")


def changed_examples(n=8):
    a, b = top1(C62), top1(C66)
    j = a[["category_id"]].join(b[["category_id", "score", "image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]], rsuffix="_66", how="inner")
    j = j[(j.category_id != j.category_id_66) & (j.score >= 0.5)].sort_values("score", ascending=False)
    print("박스", len(j.index), "/", len(a.index.intersection(b.index)), "개가 062 -> 066 종류 바뀜(확신 0.5 이상)")
    j = j.drop_duplicates("category_id_66").head(n)
    out, cache = [], {}
    for _, r in j.iterrows():
        iid = int(r.image_id)
        if iid not in cache:
            cache[iid] = cv2.imread(f"data/test_images/{iid}.png")[..., ::-1]
        out.append((iid, p.crop(cache[iid], r.bbox_x, r.bbox_y, r.bbox_x + r.bbox_w, r.bbox_y + r.bbox_h)))
    return out


def figure_changed(models):
    ex = changed_examples()
    pils = [im for _, im in ex]
    res = {k: explain(m, pils) for k, m in models.items()}
    cols = [("base", "cam", "조합 데이터 없음 Grad-CAM"), ("combo", "cam", "EXP-066 Grad-CAM"), ("combo", "sal", "EXP-066 Saliency")]
    fig, ax = plt.subplots(len(ex), 4, figsize=(12, 3 * len(ex)))
    for i, (iid, pil) in enumerate(ex):
        ax[i, 0].imshow(pil.resize((224, 224)))
        ax[i, 0].set_title(f"test {iid}", fontsize=9)
        for k, (mk, kind, title) in enumerate(cols, 1):
            cam, sal, pred, prob = res[mk]
            ax[i, k].imshow(overlay(pil, cam[i] if kind == "cam" else sal[i]))
            ax[i, k].set_title(f"{title}\n{name(pred[i])} {prob[i]:.2f}", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_changed.jpg", dpi=90)
    plt.close(fig)


def inside_ratio(cam):
    """crop 가운데 박스 영역에 들어간 Grad-CAM 무게 비율."""
    s, e = int(224 * INNER), int(224 * (1 - INNER))
    return cam[:, s:e, s:e].sum((1, 2)) / (cam.sum((1, 2)) + 1e-8)


def val_stats(models):
    val_ids = {int(x) for x in open("splits/val_ids.txt", encoding="utf-8").read().split()}
    val = [(im, y) for i, im, y in p.gt_crops() if i in val_ids]  # p.AIHUB=None이라 대회 crop만
    rows, keep = ["model,val_crops,top1,inside_box_mass,uniform_baseline"], {}
    base_rate = (1 - 2 * INNER) ** 2
    for k, m in models.items():
        cams, preds = [], []
        for i in range(0, len(val), 32):
            cam, _, pred, _ = explain(m, [im for im, _ in val[i:i + 32]])
            cams.append(cam), preds.append(pred)
        cam, pred = np.concatenate(cams), np.concatenate(preds)
        y = np.array([y for _, y in val])
        r = inside_ratio(cam)
        keep[k] = cam
        rows.append(f"{k},{len(val)},{(pred == y).mean():.4f},{r.mean():.4f},{base_rate:.4f}")
        print(rows[-1], flush=True)
    (OUT / "gradcam_val.csv").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
    idx = np.linspace(0, len(val) - 1, 6).astype(int)
    fig, ax = plt.subplots(len(idx), len(models) + 1, figsize=(3 * (len(models) + 1), 3 * len(idx)))
    for i, j in enumerate(idx):
        ax[i, 0].imshow(val[j][0].resize((224, 224)))
        ax[i, 0].set_title(f"정답 {name(val[j][1])}", fontsize=9)
        for k, key in enumerate(models, 1):
            ax[i, k].imshow(overlay(val[j][0], keep[key][j]))
            ax[i, k].set_title(key, fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_val.jpg", dpi=90)
    plt.close(fig)


models = {"base": load(BASE), "combo": load(COMBO)}
figure_changed(models)
if PERM:
    models["permuted"] = load(PERM)
val_stats(models)
