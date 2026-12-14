"""정답(초록)과 예측(파랑, score>=0.3) 박스를 한 장에 그리고, 원본 크기 1/2로 저장한다.
사용법 (저장소 루트에서):
    python -X utf8 src/s04_evaluation/overlay.py 정답.json 예측.json 이미지폴더 저장폴더 파일명1 [파일명2 ...]
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = [("C:/Windows/Fonts/malgunbd.ttf", 0), ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1)]  # (경로, ttc index)
GREEN, BLUE = (0, 200, 90), (40, 120, 255)

gt_path, pred_path, img_dir, out_dir, *files = sys.argv[1:]
gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
preds = json.loads(Path(pred_path).read_text(encoding="utf-8"))
ids = {im["file_name"]: im["id"] for im in gt["images"]}
cats = {c["id"]: c["name"] for c in gt["categories"]}
Path(out_dir).mkdir(parents=True, exist_ok=True)
font = ImageFont.load_default()
for path, idx in FONTS:  # 한글 라벨용: Windows 맑은 고딕 → Linux Noto CJK 순서
    try:
        font = ImageFont.truetype(path, 26, index=idx)
        break
    except OSError:
        continue


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / (a[2] * a[3] + b[2] * b[3] - ix * iy)


for fn in files:
    iid = ids[fn]
    im = Image.open(Path(img_dir) / fn).convert("RGB")
    d = ImageDraw.Draw(im)
    gts = [a for a in gt["annotations"] if a["image_id"] == iid]
    for a in gts:
        x, y, w, h = a["bbox"]
        d.rectangle([x, y, x + w, y + h], outline=GREEN, width=4)
        d.text((x + 4, y + h + 4), "GT " + cats[a["category_id"]][:10], fill=GREEN, font=font)
    for p in preds:
        if p["image_id"] != iid or p["score"] < 0.3:
            continue
        x, y, w, h = p["bbox"]
        best = max((iou(p["bbox"], a["bbox"]) for a in gts), default=0)
        d.rectangle([x, y, x + w, y + h], outline=BLUE, width=3)
        d.text((x + 4, y - 32), f"P {cats[p['category_id']][:8]} IoU {best:.2f}", fill=BLUE, font=font)
    im.resize((im.width // 2, im.height // 2)).save(Path(out_dir) / fn.replace(".png", "_overlay.jpg"), quality=90)
    print("saved", fn)
