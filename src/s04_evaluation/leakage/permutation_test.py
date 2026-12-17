"""Label Permutation Test: 학습 crop의 라벨을 무작위로 섞어 EXP-066과 똑같이 학습한 뒤 val로 평가.
라벨이 엉터리면 찍기 수준으로 떨어져야 정상. 높게 남으면 라벨 말고 다른 단서(누수)로 맞히는 것.
사용: python permutation_test.py <repo> <038 best.pt> <resnet18_base.pt> <resnet18_combo.pt> <out_dir>"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torchvision

ROOT, W1, BASE, COMBO, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])
os.chdir(ROOT)
sys.path.insert(1, str(Path(__file__).parents[2] / "s03_models"))
import pill_cls as p

p.DATA, p.SIZE, p.N_MODELS, p.EXTRA = "data", 224, 1, None
p.TF_TRAIN, p.TF_EVAL = p.make_tfs(224)
p.MODES = ("cls3",)
p.AIHUB = "data/ood18_crops_color,data/combo_crops"
p.add_aihub_classes(p.AIHUB)
OUT.mkdir(parents=True, exist_ok=True)

val_ids = {int(x) for x in open("splits/val_ids.txt", encoding="utf-8").read().split()}
n2i = {im["file_name"]: im["id"] for im in json.load(open("data/coco_clean/annotations.json", encoding="utf-8"))["images"]}
vdir = "data/yolo/images/val"
vpaths = [os.path.join(vdir, f) for f in sorted(os.listdir(vdir))]
gt = p.load_gt("data/coco_clean")

items = p.gt_crops()
val = [(im, y) for i, im, y in items if i in val_ids]
train = [it for it in items if it[0] not in val_ids]
labels = np.array([y for *_, y in train])
perm = np.random.default_rng(0).permutation(labels)
print("train crop", len(train), "val crop", len(val), "종류", p.NC, "섞인 뒤 라벨 그대로인 비율 %.3f" % (perm == labels).mean(), flush=True)


def load(w):
    m = torchvision.models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, p.NC)
    m.load_state_dict(torch.load(w, map_location="cpu"))
    return m.to(p.DEV).eval()


def evaluate(name, m):
    probs = np.concatenate([p.cls_probs([m], [im for im, _ in val[i:i + 64]]) for i in range(0, len(val), 64)])
    y = np.array([y for _, y in val])
    top1, top3 = (probs.argmax(1) == y).mean(), (np.argsort(-probs, 1)[:, :3] == y[:, None]).any(1).mean()
    with torch.inference_mode():
        mp = p.map_75_95(gt, p.run(W1, vpaths, lambda x: n2i[os.path.basename(x)], [m])["cls3"], sorted(val_ids))
    row = f"{name},{top1:.4f},{top3:.4f},{mp:.4f}"
    print(row, flush=True)
    return row


rows = ["model,val_top1,val_top3,val_mAP75_95"]
rows.append(evaluate("base(ood18)", load(BASE)))
rows.append(evaluate("combo(EXP-066)", load(COMBO)))
t = time.perf_counter()
m = p.train_cls([(i, im, int(y)) for (i, im, _), y in zip(train, perm)], epochs=6, seed=42)
print("permuted train min %.1f" % ((time.perf_counter() - t) / 60), flush=True)
torch.save(m.state_dict(), OUT / "resnet18_permuted.pt")
rows.append(evaluate("permuted(라벨 섞음)", m))
rows.append(f"chance(1/{p.NC}),{1 / p.NC:.4f},{3 / p.NC:.4f},-")
(OUT / "permutation_test.csv").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
print("\n".join(rows))
