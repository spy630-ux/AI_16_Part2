"""탐지기(EXP-038, class-agnostic) 어려운 상황 테스트.
val 34장에 조건(조명·흐림·노이즈·압축·축소·회전·기울기·가림)을 입히고, 알약을 지운 빈 사진과
V4 합성 사진(새 배치, 겹침)까지 조건별 AP와 오탐을 잰다.
사용: python stress.py <repo> <best.pt> <out_dir>
"""
import contextlib, io, json, sys, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

REPO, W, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
CONF = 0.25  # 재현율·오탐을 셀 때 쓰는 확신도 기준 (ultralytics 기본값)
rng = np.random.default_rng(42)


def load_val():
    d = json.load(open(REPO / "data/splits/val.json", encoding="utf-8"))
    boxes = {i["id"]: [] for i in d["images"]}
    for a in d["annotations"]:
        boxes[a["image_id"]].append(a["bbox"])
    return [(cv2.imread(str(REPO / "data/train_images" / i["file_name"])), np.array(boxes[i["id"]], float))
            for i in d["images"]]


def load_v4():
    z = zipfile.ZipFile(REPO / "data/dataset_74_combo_v1.zip")
    d = json.loads(z.read("val_74.json"))
    boxes = {i["id"]: [] for i in d["images"]}
    for a in d["annotations"]:
        boxes[a["image_id"]].append(a["bbox"])
    out = []
    for i in d["images"]:
        if not i["file_name"].endswith(".jpg"):  # png는 대회 원본이라 제외, 합성 jpg만
            continue
        buf = np.frombuffer(z.read("images/val/" + i["file_name"]), np.uint8)
        out.append((cv2.imdecode(buf, cv2.IMREAD_COLOR), np.array(boxes[i["id"]], float)))
    return out


def bg_color(im):
    e = np.concatenate([im[:20].reshape(-1, 3), im[-20:].reshape(-1, 3)])
    return np.median(e, 0).astype(np.uint8)


# ---- 조건 함수: (img, boxes[x,y,w,h]) -> (img, boxes) ----
def light(f):
    return lambda im, b: (np.clip(im.astype(np.float32) * f, 0, 255).astype(np.uint8), b)


def warm(im, b):  # 베이지 조명 (AI Hub 사진 색)
    return np.clip(im.astype(np.float32) * [0.80, 1.0, 1.12], 0, 255).astype(np.uint8), b


def blur(im, b):
    return cv2.GaussianBlur(im, (11, 11), 0), b


def noise(im, b):
    return np.clip(im + rng.normal(0, 20, im.shape), 0, 255).astype(np.uint8), b


def jpeg(im, b):
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 10])[1], 1), b


def small(s):
    def f(im, b):
        h, w = im.shape[:2]
        c = np.full_like(im, bg_color(im))
        r = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ox, oy = (w - r.shape[1]) // 2, (h - r.shape[0]) // 2
        c[oy:oy + r.shape[0], ox:ox + r.shape[1]] = r
        return c, np.c_[b[:, 0] * s + ox, b[:, 1] * s + oy, b[:, 2] * s, b[:, 3] * s]
    return f


def rot90(im, b):  # 시계 방향 90도, 박스 정확히 변환
    h = im.shape[0]
    return np.ascontiguousarray(np.rot90(im, -1)), np.c_[h - b[:, 1] - b[:, 3], b[:, 0], b[:, 3], b[:, 2]]


def tilt(im, b):  # 카메라가 위로 기울어진 원근 (위쪽 폭 25% 좁힘). 박스는 꼭짓점 변환 후 외접 사각형이라 AP50 위주로 봄
    h, w = im.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[w * .125, 0], [w * .875, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(im, M, (w, h), borderValue=tuple(int(x) for x in bg_color(im)))
    nb = []
    for x, y, bw, bh in b:
        p = cv2.perspectiveTransform(np.float32([[[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]]]), M)[0]
        nb.append([p[:, 0].min(), p[:, 1].min(), np.ptp(p[:, 0]), np.ptp(p[:, 1])])
    return out, np.array(nb)


def occlude(frac):  # 알약마다 한쪽을 frac만큼 회색 판으로 가림. 정답 박스는 보이는 부분
    def f(im, b):
        im, nb = im.copy(), []
        for x, y, bw, bh in b.astype(int):
            side = rng.integers(4)
            cw, ch = int(bw * frac), int(bh * frac)
            if side == 0: im[y:y + bh, x:x + cw] = (128, 128, 128); nb.append([x + cw, y, bw - cw, bh])
            elif side == 1: im[y:y + bh, x + bw - cw:x + bw] = (128, 128, 128); nb.append([x, y, bw - cw, bh])
            elif side == 2: im[y:y + ch, x:x + bw] = (128, 128, 128); nb.append([x, y + ch, bw, bh - ch])
            else: im[y + bh - ch:y + bh, x:x + bw] = (128, 128, 128); nb.append([x, y, bw, bh - ch])
        return im, np.array(nb, float)  # 정답 = 보이는 부분 (COCO 방식)
    return f


def overlap(frac):  # 알약마다 타원 모양 복제본을 옆에 붙여 frac만큼 겹치게 함. 정답 = 두 알약 박스(가려진 쪽은 전체 박스)
    def f(im, b):
        im, nb = im.copy(), list(b)
        H, W = im.shape[:2]
        for x, y, bw, bh in b.astype(int):
            patch = im[y:y + bh, x:x + bw].copy()
            m = np.zeros((bh, bw), np.uint8)
            cv2.ellipse(m, (bw // 2, bh // 2), (bw // 2 - 2, bh // 2 - 2), 0, 0, 360, 255, -1)
            nx = x + int(bw * (1 - frac)) if x + int(bw * (2 - frac)) < W else x - int(bw * (1 - frac))
            if nx < 0 or nx + bw > W:
                continue
            roi = im[y:y + bh, nx:nx + bw]
            roi[m > 0] = patch[m > 0]
            nb.append([nx, y, bw, bh])
        return im, np.array(nb, float)
    return f


def empty(im, b):  # 알약 자리를 주변 배경으로 메운 빈 사진
    m = np.zeros(im.shape[:2], np.uint8)
    for x, y, bw, bh in b.astype(int):
        m[max(y - 15, 0):y + bh + 15, max(x - 15, 0):x + bw + 15] = 255
    return cv2.inpaint(im, m, 9, cv2.INPAINT_TELEA), np.zeros((0, 4))


CONDS = {
    "원본": lambda im, b: (im, b), "어둡게 x0.5": light(0.5), "밝게 x1.5": light(1.5), "베이지 조명": warm,
    "흐림 (블러 11)": blur, "노이즈 σ20": noise, "JPEG 품질 10": jpeg,
    "작게 1/2": small(0.5), "작게 1/3": small(1 / 3), "작게 1/4": small(0.25),
    "회전 90°": rot90, "카메라 기울기 (원근)": tilt, "가림 30%": occlude(0.3), "가림 50%": occlude(0.5), "겹침 20%": overlap(0.2), "겹침 40%": overlap(0.4),
    "빈 사진 (알약 지움)": empty,
}


def iou_xywh(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
    y2 = np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return i / (a[:, None, 2] * a[:, None, 3] + b[None, :, 2] * b[None, :, 3] - i)


def evaluate(items, preds):
    """items: [(img, gt)], preds: [Nx5 x,y,w,h,score]. COCO AP(class-agnostic) + conf 0.25 재현율·오탐."""
    imgs, anns, dets = [], [], []
    for k, ((im, gt), p) in enumerate(zip(items, preds), 1):
        imgs.append({"id": k, "width": im.shape[1], "height": im.shape[0]})
        anns += [{"id": len(anns) + j + 1, "image_id": k, "category_id": 1, "bbox": list(map(float, g)),
                  "area": float(g[2] * g[3]), "iscrowd": 0} for j, g in enumerate(gt)]
        dets += [{"image_id": k, "category_id": 1, "bbox": list(map(float, d[:4])), "score": float(d[4])} for d in p]
    n_gt = len(anns)
    tp = fp = 0
    for (_, gt), p in zip(items, preds):
        p = p[p[:, 4] >= CONF]
        if len(gt) and len(p):
            m = iou_xywh(gt, p[:, :4]) >= 0.5
            hit = m.any(1).sum()
        else:
            hit = 0
        tp += hit
        fp += len(p) - min(len(p), hit)
    res = {"사진": len(items), "알약": n_gt, f"재현율@{CONF}": tp / n_gt if n_gt else np.nan,
           "오탐/장": fp / len(items)}
    if n_gt:
        with contextlib.redirect_stdout(io.StringIO()):
            g = COCO(); g.dataset = {"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "pill"}]}
            g.createIndex()
            ev = COCOeval(g, g.loadRes(dets) if dets else COCO(), "bbox")
            ev.params.iouThrs = np.round(np.arange(0.5, 0.951, 0.05), 2)
            ev.evaluate(); ev.accumulate()
        pr = ev.eval["precision"][:, :, 0, 0, -1]  # [iou, recall]
        ap = [pr[i][pr[i] > -1].mean() for i in range(10)]
        res.update({"AP50": ap[0], "AP75": ap[5], "AP75-95 (대회)": np.mean(ap[5:]), "AP95": ap[9]})
    return res


def predict(model, ims):
    out = []
    for k in range(0, len(ims), 16):  # 리스트를 통째로 주면 한 배치로 올라가 GPU가 넘침
        for r in model.predict(ims[k:k + 16], imgsz=960, conf=0.001, iou=0.6, max_det=50, verbose=False):
            b = r.boxes.xyxy.cpu().numpy()
            out.append(np.c_[b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], r.boxes.conf.cpu().numpy()])
    return out


def main():
    model = YOLO(W)
    val, v4 = load_val(), load_v4()
    rows, samples = [], {}
    for name, f in CONDS.items():
        items = [f(im, b) for im, b in val]
        rows.append({"조건": name, **evaluate(items, predict(model, [i for i, _ in items]))})
        samples[name] = items[0]
        print(rows[-1], flush=True)
    # V4 합성: 전체 / 알약끼리 겹친 사진만
    over = [(im, b) for im, b in v4 if len(b) > 1 and (np.triu(iou_xywh(b, b), 1) > 0).any()]
    for name, items in [("V4 합성 (새 배치)", v4), ("V4 합성 중 겹친 사진", over)]:
        if items:
            rows.append({"조건": name, **evaluate(items, predict(model, [i for i, _ in items]))})
            samples[name] = items[0]
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stress_results.csv", index=False, encoding="utf-8-sig")
    # 조건별 예시 그림 (첫 사진 + 예측 박스)
    tiles = []
    for name, (im, gt) in samples.items():
        p = predict(model, [im])[0]
        v = im.copy()
        for x, y, w, h in gt.astype(int):
            cv2.rectangle(v, (x, y), (x + w, y + h), (0, 200, 0), 4)
        for x, y, w, h, s in p[p[:, 4] >= CONF]:
            cv2.rectangle(v, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 3)
        tiles.append((name, cv2.resize(v, (240, int(240 * v.shape[0] / v.shape[1])))))
    H = max(t.shape[0] for _, t in tiles)
    canvas = [np.pad(t, ((0, H - t.shape[0]), (2, 2), (0, 0)), constant_values=255) for _, t in tiles]
    rows_img = [np.hstack(canvas[i:i + 6] + [np.full_like(canvas[0], 255)] * (6 - len(canvas[i:i + 6])))
                for i in range(0, len(canvas), 6)]
    cv2.imwrite(str(OUT / "stress_examples.jpg"), np.vstack(rows_img))
    (OUT / "stress_examples_order.txt").write_text("\n".join(n for n, _ in tiles), encoding="utf-8")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
