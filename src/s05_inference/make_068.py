"""EXP-068: combo로 미세조정한 탐지기 + combo 분류기.
박스는 좌우 뒤집기 TTA로 평균한 뒤, val에서 잰 테두리 치우침만큼 보정한다.
사용: python make_068.py <repo> <det.pt> <cls.pt> <out.csv>   (경로는 절대경로로)"""
import os, sys
from pathlib import Path

REPO, DET, CLS, OUTF = sys.argv[1:5]
CROPS = sys.argv[5] if len(sys.argv) > 5 else "data/combo_crops"  # leave-combo-out: data/combo_crops_lco
SRC = Path(__file__).parents[1]
sys.argv = [sys.argv[0], REPO, "out_boxens"]  # box_ens(stress)가 import 때 sys.argv를 읽음
sys.path[1:1] = [str(SRC / "s04_evaluation/robustness"), str(SRC / "s03_models")]
import cv2, numpy as np, torch, torch.nn as nn, torchvision
from ultralytics import YOLO
import box_ens as B

os.chdir(REPO)
import pill_cls as p

COLS = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]
p.DATA, p.SIZE, p.N_MODELS, p.EXTRA = "data", 224, 1, None
p.TF_TRAIN, p.TF_EVAL = p.make_tfs(224)
p.MODES = ("cls3",)
p.AIHUB = "data/ood18_crops_color," + CROPS
p.add_aihub_classes(p.AIHUB)
sd = torch.load(CLS, map_location="cpu")
m = torchvision.models.resnet18()
m.fc = nn.Linear(m.fc.in_features, sd["fc.weight"].shape[0])
m.load_state_dict(sd)
m = m.to(p.DEV).eval()

det = YOLO(DET)
val = B.load_val()
vims = [i for i, _ in val]
o = np.median(B.edge_diffs(val, B.fuse(B.predict(det, vims), [B.predict(det, vims, flip=1)])), 0)
print("치우침", o.round(2))

tdir = Path("data/test_images")
tpaths = sorted(str(f) for f in tdir.iterdir() if f.stem.isdigit())
assert len(tpaths) == 842
with torch.inference_mode():
    df = p.run(DET, tpaths, lambda x: int(Path(x).stem), [m])["cls3"]
df[COLS] = df[COLS].astype(float)
for iid in sorted(df.image_id.unique()):
    rows = df.index[df.image_id == iid]
    boxes, inv = np.unique(df.loc[rows, COLS].to_numpy(), axis=0, return_inverse=True)  # cls3: 같은 박스가 3줄
    fl = B.predict(det, [cv2.imread(str(tdir / f"{iid}.png"))], flip=1)
    fused = B.fuse([np.c_[boxes, np.ones(len(boxes))]], [fl])[0][:, :4]
    df.loc[rows, COLS] = B.shift(fused, o)[inv.ravel()]
df.to_csv(OUTF, index=False)
print("저장", len(df), df.image_id.nunique())
