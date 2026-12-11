# -*- coding: utf-8 -*-
"""EXP-202 Faster R-CNN MobileNetV3-Large FPN (알약 위치만 찾는 1클래스 검출기)
원본: faster_r_cnnv3_large_mobile.py (Colab) 를 DATA_V3 / 팀 평가 기준에 맞게 고친 버전

고친 점
 1. 모델 생성 오류: fasterrcnn_mobilenet_v3_large_fpn(rpn_anchor_generator=...) 은
    "got multiple values for keyword argument 'rpn_anchor_generator'" 로 바로 멈춤
    -> 사전학습 모델을 만든 뒤 앵커와 RPN 헤드만 교체. 앵커 수는 3단 모두 6개로 통일
 2. 데이터: 폴더별 json(.jpg) 대신 DATA_V3 COCO(train_merged.json / val_real.json, png, bbox xywh) 로드
 3. 증강: 180도 자유 회전 / 원근 / 렌즈 왜곡은 박스를 헐겁게 만들어 mAP75-95 를 깎음
    -> 뒤집기 + 90도 회전 + 15도 이내 회전(ellipse 방식, 원형 알약 박스가 덜 커짐) + 색 / 노이즈
 4. 최고 가중치 기준: recall@IoU0.5 대신 실제 val 34장 mAP75-95(클래스 무관, 팀 src/evaluate.py) 로 선택
    합성 val 499장 점수도 매 에폭 함께 출력(참고용). train 과 val 파일이 겹치면 시작 전에 중단
 5. 평가 / 변환 시 점수 하한 0.05 (앱에서 0.70 을 따로 적용), ONNX 는 PyTorch 와 결과 비교까지 확인

실행 (프로젝트 폴더 C:\\Users\\redsi\\AI_16_Part2_new 에서)
  python src/s03_models/train_frcnn_v3.py             # 학습 + 평가 + ONNX
  python src/s03_models/train_frcnn_v3.py --export    # 저장된 best 로 ONNX 만
"""
import argparse, json, os, sys, time, functools
print = functools.partial(print, flush=True)  # tee 로 저장해도 바로 출력
from PIL import Image  # noqa: F401  Windows에서 cv2/torch 보다 먼저 불러야 DLL 충돌이 없음
import cv2, numpy as np, pandas as pd, torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.rpn import RPNHead
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

sys.path[:0] = ["src", "src/s04_evaluation"]   # PR #37 이후 evaluate.py 는 src/s04_evaluation/ 로 이동
from evaluate import map_75_95  # 팀 평가 함수 (pycocotools)

EXP = "EXP-202"
ROOT = "data_v3_merged/data"
IMG_DIR = f"{ROOT}/train_images"
TRAIN_JSON = f"{ROOT}/splits/train_merged.json"
VAL_JSON = f"{ROOT}/splits/val_real.json"
VAL_SYN_JSON = f"{ROOT}/splits/val_syn.json"  # 합성 val 499장 (참고용, 없으면 건너뜀)
SAVE_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights_frcnn")
BEST = os.path.join(SAVE_DIR, "best_frcnn_map.pth")
MIN_SIZE, MAX_SIZE = 640, 800
SEED = 42


# ---------------- 데이터 ----------------
def load_coco(path):
    d = json.load(open(path, encoding="utf-8"))
    by = {i["id"]: [] for i in d["images"]}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        if w > 1 and h > 1:
            by[a["image_id"]].append([x, y, x + w, y + h])  # xywh -> xyxy
    items = [(i["file_name"], by[i["id"]]) for i in d["images"] if by[i["id"]]]
    return d, items


def get_transforms(train):
    if not train:
        return A.Compose([A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0), ToTensorV2()],
                         bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]))
    try:
        noise = A.GaussNoise(std_range=(0.01, 0.04), p=0.25)
    except TypeError:
        noise = A.GaussNoise(var_limit=(5.0, 20.0), p=0.25)
    try:
        rot = A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, rotate_method="ellipse", p=0.4)
    except TypeError:
        rot = A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.4)
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        rot,
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02, p=0.5),
        noise,
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.4))


class PillDet(Dataset):
    def __init__(self, items, train):
        self.items, self.tf = items, get_transforms(train)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fn, boxes = self.items[i]
        img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        b = np.array(boxes, dtype=np.float32)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        t = self.tf(image=img, bboxes=b.tolist(), labels=[1] * len(b))
        bb = torch.as_tensor(t["bboxes"], dtype=torch.float32).reshape(-1, 4)
        return t["image"], {"boxes": bb, "labels": torch.ones(len(bb), dtype=torch.int64)}


def collate(batch):
    batch = [x for x in batch if len(x[1]["boxes"]) > 0]
    return tuple(zip(*batch)) if batch else ([], [])


# ---------------- 모델 ----------------
def build_pill_detector(pretrained=True, score_thresh=0.05):
    w = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=w, weights_backbone=None, min_size=MIN_SIZE, max_size=MAX_SIZE,
                                          box_nms_thresh=0.5, box_score_thresh=score_thresh, box_detections_per_img=15)
    # 3단 피처맵 모두 앵커 6개(크기 2 x 비율 3). RPN 헤드는 앵커 수가 같아야 함
    ag = AnchorGenerator(sizes=((16, 32), (64, 128), (256, 512)), aspect_ratios=((0.5, 1.0, 2.0),) * 3)
    m.rpn.anchor_generator = ag
    m.rpn.head = RPNHead(m.backbone.out_channels, ag.num_anchors_per_location()[0])
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


# ---------------- 평가 (val mAP75-95, 클래스 무관) ----------------
@torch.no_grad()
def evaluate(model, gt, dev):
    model.eval()
    g = json.loads(json.dumps(gt))
    for a in g["annotations"]:
        a["category_id"] = 1
    g["categories"] = [{"id": 1, "name": "pill"}]
    rows = []
    for info in g["images"]:
        img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, info["file_name"])), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(dev)
        p = model([x])[0]
        for b, s in zip(p["boxes"].cpu().tolist(), p["scores"].cpu().tolist()):
            rows.append([len(rows) + 1, info["id"], 1, b[0], b[1], b[2] - b[0], b[3] - b[1], s])
    pred = pd.DataFrame(rows, columns=["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
    return map_75_95(g, pred), pred


# ---------------- 학습 ----------------
def train(epochs=60, batch=4, lr=5e-4, patience=15):
    torch.manual_seed(SEED); np.random.seed(SEED)
    os.makedirs(SAVE_DIR, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, tr = load_coco(TRAIN_JSON)
    gt, _ = load_coco(VAL_JSON)
    gs = None
    if os.path.exists(VAL_SYN_JSON):
        gs, _ = load_coco(VAL_SYN_JSON)
        miss = [i["file_name"] for i in gs["images"] if not os.path.exists(os.path.join(IMG_DIR, i["file_name"]))]
        if miss:
            print(f"합성 val 이미지 {len(miss)}장이 없어 합성 val 평가는 건너뜁니다 (src/add_valsyn.py 실행)"); gs = None
    # 누수 검사: train 과 val 파일이 겹치면 중단
    tn = {f for f, _ in tr}
    for name, g in (("실제 val", gt), ("합성 val", gs)):
        if g is not None:
            dup = tn & {i["file_name"] for i in g["images"]}
            assert not dup, f"train 과 {name} 가 {len(dup)}장 겹칩니다: {sorted(dup)[:3]}"
    print(f"{EXP} | 장치 {dev} | train {len(tr)}장 | 실제 val {len(gt['images'])}장 | 합성 val {len(gs['images']) if gs else 0}장 | 저장 {SAVE_DIR}")
    dl = DataLoader(PillDet(tr, True), batch_size=batch, shuffle=True, collate_fn=collate, num_workers=0)
    model = build_pill_detector(True).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    warm = 3
    sch = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs - warm, eta_min=1e-6)], milestones=[warm])
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(1, epochs + 1):
        model.train(); tot, n = 0.0, 0
        for imgs, tg in dl:
            if not imgs:
                continue
            imgs = [i.to(dev) for i in imgs]
            tg = [{k: v.to(dev) for k, v in t.items()} for t in tg]
            loss = sum(model(imgs, tg).values())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            tot += loss.item(); n += 1
            if n % 100 == 0:
                print(f"  ep {ep:02d} 진행 {n}/{len(dl)} | loss {tot / n:.4f} | {(time.time() - t0) / 60:.1f}분")
        sch.step()
        m, _ = evaluate(model, gt, dev)
        ms = evaluate(model, gs, dev)[0] if gs is not None else float("nan")
        flag = ""
        if m > best:
            best, bad = m, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_map75_95": m, "val_syn_map75_95": ms}, BEST)
            flag = "  >>> best 저장"
        else:
            bad += 1
        print(f"ep {ep:02d}/{epochs} | lr {opt.param_groups[0]['lr']:.6f} | loss {tot / max(n, 1):.4f} | 실제 val {m:.4f} | 합성 val {ms:.4f}{flag} | {(time.time() - t0) / 60:.1f}분")
        if bad >= patience:
            print(f"{patience}에폭 동안 개선 없음 -> 종료"); break
    print(f"\n{EXP} 완료 | best val mAP75-95(클래스 무관) {best:.4f} | {BEST} | 학습 {(time.time() - t0) / 60:.0f}분")
    return BEST


# ---------------- ONNX ----------------
def export(path=BEST):
    import onnxruntime as ort
    m = build_pill_detector(False)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    out = os.path.join(SAVE_DIR, "pill_detector_frcnn.onnx")
    x = torch.rand(3, 640, 640)
    torch.onnx.export(m, ([x],), out, opset_version=17, do_constant_folding=True, dynamo=False,
                      input_names=["image"], output_names=["boxes", "labels", "scores"],
                      dynamic_axes={"image": {1: "h", 2: "w"}, "boxes": {0: "n"}, "labels": {0: "n"}, "scores": {0: "n"}})
    # 실제 val 사진 한 장으로 PyTorch 와 비교
    gt, _ = load_coco(VAL_JSON)
    img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, gt["images"][0]["file_name"])), cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(img).permute(2, 0, 1).float().div(255)
    with torch.no_grad():
        ref = m([t])[0]
    s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    b, l, sc = s.run(None, {"image": t.numpy()})
    k = sc >= 0.5; kr = ref["scores"].numpy() >= 0.5
    diff = np.abs(b[k] - ref["boxes"].numpy()[kr]).max() if k.sum() == kr.sum() and k.any() else float("nan")
    print(f"ONNX 저장 {out} ({os.path.getsize(out) / 1e6:.1f}MB) | 박스 수 onnx {k.sum()} / torch {kr.sum()} | 최대 좌표 차 {diff:.3f}px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    if not a.export:
        train(a.epochs, a.batch)
    export()
