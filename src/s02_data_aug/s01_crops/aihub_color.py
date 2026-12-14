"""AI Hub crop 일부 종류의 알약 색을 대회 사진 색에 맞춤 (EXP-023).

AI Hub는 조명 때문에 흰 알약이 베이지·주황으로 찍힌 사진이 많습니다.
알약 가운데 색(중앙값)이 목표 색이 되도록 RGB 채널별로 곱해 줍니다. 나머지 종류는 그대로 복사합니다.
  - 타이레놀 2종(흰 장방형): 목표 = train 써스펜정(같은 흰 장방형) 알약 가운데 색
  - 쿠에타핀 Q25(주황 원형): 목표 = AI Hub Q25 중 밝은 조명(0_1, 0_2) 사진의 가운데 색

인쇄가 한 면에만 있는 알약(PRINTED_ONLY)은 인쇄 없는 면 사진을 뺍니다.

사용법: python src/s02_data_aug/s01_crops/aihub_color.py data/ood18_crops data/ood18_crops_color
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np
from PIL import Image

WHITE_REF = 13395            # 써스펜8시간이알서방정 (train)
TO_WHITE = ["K-004378", "K-005886", "K-013395"]   # 타이레놀정500, 타이레놀8시간이알서방정, 써스펜(56종 보강)
Q25 = "K-023203"
Q25_BRIGHT = ("0_1_", "0_2_")  # 파일명 두 번째 칸 이후: 밝은 조명 조건
# 한 면에만 인쇄가 있는 흰 원형 알약: 민무늬 면은 흰 알약 전부를 빨아들여서 뺌 (EXP-024에서 자이프렉사 1순위 107박스, 예상 약 8)
PRINTED_ONLY = ["K-012420"]   # 자이프렉사정 2.5mg (LILLY 4112)
INK_MIN = 0.02                # 가운데 영역에서 어두운 글자 픽셀 비율. 인쇄 면 0.05~0.13, 민무늬 면 0~0.002


def center_color(rgb):
    """crop 가운데 50% 영역의 채널별 중앙값."""
    h, w = rgb.shape[:2]
    c = rgb[h // 4:h * 3 // 4, w // 4:w * 3 // 4].reshape(-1, 3)
    return np.median(c, 0).astype(np.float32)


def recolor(rgb, target):
    gain = target / np.maximum(center_color(rgb), 1)
    return np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def white_target():
    with open("data/coco_clean/annotations.json", encoding="utf-8") as f:
        d = json.load(f)
    files = {i["id"]: i["file_name"] for i in d["images"]}
    cols = []
    for a in d["annotations"]:
        if a["category_id"] != WHITE_REF:
            continue
        name = files[a["image_id"]]
        split = "val" if os.path.exists(f"data/yolo/images/val/{name}") else "train"
        x, y, w, h = map(int, a["bbox"])
        cols.append(center_color(cv2.imread(f"data/yolo/images/{split}/{name}")[y:y + h, x:x + w, ::-1]))
    return np.median(cols, 0)


def ink_ratio(rgb):
    """가운데 50% 영역에서 중앙 밝기의 70%보다 어두운 픽셀 비율 (인쇄 글자)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    c = g[h // 4:h * 3 // 4, w // 4:w * 3 // 4]
    return float((c < np.median(c) * 0.7).mean())


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def main(src, dst):
    shutil.copytree(src, dst)
    q_dir = os.path.join(src, Q25)
    q_files = os.listdir(q_dir)
    targets = {k: white_target() for k in TO_WHITE}
    targets[Q25] = np.median([center_color(load(os.path.join(q_dir, f))) for f in q_files
                              if f.split("_", 1)[1].startswith(Q25_BRIGHT)], 0)
    for k, t in targets.items():
        for f in os.listdir(os.path.join(src, k)):
            Image.fromarray(recolor(load(os.path.join(src, k, f)), t)).save(os.path.join(dst, k, f))
        print(f"{k}: 목표 RGB {t.round().astype(int).tolist()}")
    for k in PRINTED_ONLY:
        plain = [f for f in os.listdir(os.path.join(dst, k)) if ink_ratio(load(os.path.join(dst, k, f))) < INK_MIN]
        for f in plain:
            os.remove(os.path.join(dst, k, f))
        print(f"{k}: 인쇄 없는 면 {len(plain)}장 뺌")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
