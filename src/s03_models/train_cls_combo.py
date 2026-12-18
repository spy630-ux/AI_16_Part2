"""EXP-066: 분류기 학습에 AI Hub 조합 crop(data/combo_crops) 추가. val로 기존(ood18만)과 비교 후 test CSV.
탐지기 038 박스로 뽑은 test CSV를 s05_inference/ens_cls.py로 EXP-062 박스에 붙이면(가중치 1) EXP-066.
사용: python train_cls_combo.py <repo> <038 best.pt> <out_dir>"""
import json, os, sys, time
from pathlib import Path
import torch

ROOT, W1, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
os.chdir(ROOT)
sys.path.insert(1, str(Path(__file__).parent))
import pill_cls as p

p.DATA, p.SIZE, p.N_MODELS, p.EXTRA = "data", 224, 1, None
p.TF_TRAIN, p.TF_EVAL = p.make_tfs(224)
p.MODES = ("cls3",)
OUT.mkdir(exist_ok=True)

val_ids = {int(x) for x in open("splits/val_ids.txt", encoding="utf-8").read().split()}
n2i = {im["file_name"]: im["id"] for im in json.load(open("data/coco_clean/annotations.json", encoding="utf-8"))["images"]}
vdir = "data/yolo/images/val"
vpaths = [os.path.join(vdir, f) for f in sorted(os.listdir(vdir))]
gt = p.load_gt("data/coco_clean")
tpaths = sorted(str(f) for f in (ROOT / "data/test_images").iterdir() if f.stem.isdigit())
assert len(tpaths) == 842

RUNS = [("base", "data/ood18_crops_color", 25), ("combo", "data/ood18_crops_color,data/combo_crops", 6)]
if len(sys.argv) > 4:  # leave-combo-out: python train_cls_combo.py <repo> <038 best.pt> <out_dir> data/combo_crops_lco
    RUNS = [("combo_lco", "data/ood18_crops_color," + sys.argv[4], 6)]
for name, spec, ep in RUNS:
    p.AIHUB = spec
    p.add_aihub_classes(spec)
    items = [it for it in p.gt_crops() if it[0] not in val_ids]
    t = time.perf_counter()
    m = p.train_cls(items, epochs=ep, seed=42)
    torch.save(m.state_dict(), OUT / f"resnet18_{name}.pt")
    print(name, "train min %.1f" % ((time.perf_counter() - t) / 60), flush=True)
    with torch.inference_mode():
        df = p.run(W1, vpaths, lambda x: n2i[os.path.basename(x)], [m])["cls3"]
        print(name, "val mAP75-95 %.4f" % p.map_75_95(gt, df, sorted(val_ids)), flush=True)
        if name.startswith("combo"):
            p.run(W1, tpaths, lambda x: int(Path(x).stem), [m])["cls3"].to_csv(OUT / f"EXP-066_base_cls3{name[5:]}.csv", index=False)
            print("test 저장", flush=True)
