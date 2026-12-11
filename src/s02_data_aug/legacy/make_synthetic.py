import os
import json
import random
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def create_synthetic_dataset(num_syn=800, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    img_dir = "data/raw/images"
    train_json = "data/splits/train.json"
    out_json = "data/splits/train_syn.json"

    with open(train_json, encoding="utf-8") as f:
        coco = json.load(f)

    images = {im["id"]: im for im in coco["images"]}
    anns_by_img = {im_id: [] for im_id in images}
    for ann in coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    # 1. 원본 이미지에서 알약 조각(스티커) 추출 + 배경 캔버스 생성
    pill_bank = []   # (crop_img, alpha_mask, category_id)
    bg_canvases = [] # 알약 자리를 주변 배경색으로 지운 깨끗한 배경 판
    cat_counts = Counter()

    print("원본 187장에서 알약 조각 및 배경 판 추출 중...")
    for img_id, im_info in images.items():
        path = os.path.join(img_dir, im_info["file_name"])
        orig = Image.open(path).convert("RGB")
        w_img, h_img = orig.size
        bg = orig.copy()
        draw_bg = ImageDraw.Draw(bg)

        # 이미지 가장자리 평균 색상으로 배경 채우기용 컬러 계산
        arr = np.array(orig)
        border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
        bg_color = tuple(np.median(border_pixels, axis=0).astype(int))

        for ann in anns_by_img[img_id]:
            x, y, w, h = map(int, ann["bbox"])
            if w <= 5 or h <= 5:
                continue

            # 여유 패딩 살짝 포함하여 알약 오려내기
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w_img, x + w), min(h_img, y + h)
            crop = orig.crop((x1, y1, x2, y2))

            # 테두리가 네모나게 티 나지 않도록 부드러운 타원형 마스크 생성
            mask = Image.new("L", crop.size, 0)
            draw_m = ImageDraw.Draw(mask)
            draw_m.ellipse([2, 2, crop.size[0] - 2, crop.size[1] - 2], fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(radius=3))

            pill_bank.append((crop, mask, ann["category_id"]))
            cat_counts[ann["category_id"]] += 1

            # 배경 판에서 해당 알약 자리 지우기
            draw_bg.rectangle([max(0, x1 - 5), max(0, y1 - 5), min(w_img, x2 + 5), min(h_img, y2 + 5)], fill=bg_color)

        bg_canvases.append(bg.filter(ImageFilter.GaussianBlur(radius=2)))

    # 희귀 클래스(등장 횟수가 적은 알약)가 더 자주 뽑히도록 역빈도 가중치 계산
    weights = [1.0 / (cat_counts[cid] ** 0.7) for _, _, cid in pill_bank]

    # 2. 합성 이미지 생성 및 라벨 자동 기록
    new_images = list(coco["images"])
    new_annotations = list(coco["annotations"])
    next_img_id = max(im["id"] for im in new_images) + 1
    next_ann_id = max(a["id"] for a in new_annotations) + 1

    print(f"합성 이미지 {num_syn}장 생성 시작...")
    for i in range(num_syn):
        canvas = random.choice(bg_canvases).copy()
        w_c, h_c = canvas.size

        # 한 장에 3~4개 알약 무작위 배치
        n_pills = random.choice([3, 4, 4])
        chosen = random.choices(pill_bank, weights=weights, k=n_pills)
        placed_boxes = []

        for crop, mask, cid in chosen:
            # 0~360도 무작위 회전 및 미세 크기 변화(0.92~1.08배)
            angle = random.uniform(0, 360)
            scale = random.uniform(0.92, 1.08)
            nw, nh = max(10, int(crop.width * scale)), max(10, int(crop.height * scale))
            c_rot = crop.resize((nw, nh), Image.BILINEAR).rotate(angle, expand=True, resample=Image.BILINEAR)
            m_rot = mask.resize((nw, nh), Image.BILINEAR).rotate(angle, expand=True, resample=Image.BILINEAR)

            pw, ph = c_rot.size
            if pw >= w_c - 20 or ph >= h_c - 20:
                continue

            # 다른 알약과 겹치지 않는 빈 좌표 찾기 (최대 30번 시도)
            for _ in range(30):
                px = random.randint(10, w_c - pw - 10)
                py = random.randint(10, h_c - ph - 10)
                cand = [px, py, px + pw, py + ph]

                overlap = False
                for bx1, by1, bx2, by2 in placed_boxes:
                    if not (cand[2] < bx1 - 10 or cand[0] > bx2 + 10 or cand[3] < by1 - 10 or cand[1] > by2 + 10):
                        overlap = True
                        break

                if not overlap:
                    canvas.paste(c_rot, (px, py), m_rot)
                    placed_boxes.append(cand)
                    new_annotations.append({
                        "id": next_ann_id,
                        "image_id": next_img_id,
                        "category_id": cid,
                        "bbox": [px, py, pw, ph],
                        "area": pw * ph,
                        "iscrowd": 0
                    })
                    next_ann_id += 1
                    break

        syn_fname = f"syn_{i:04d}.png"
        canvas.save(os.path.join(img_dir, syn_fname))
        new_images.append({
            "id": next_img_id,
            "file_name": syn_fname,
            "width": w_c,
            "height": h_c
        })
        next_img_id += 1

    out_data = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": coco["categories"]
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False)

    print(f"완료! 원본 187장 + 합성 {num_syn}장 = 총 {len(new_images)}장 저장됨 ({out_json})")

if __name__ == "__main__":
    create_synthetic_dataset(num_syn=800)
