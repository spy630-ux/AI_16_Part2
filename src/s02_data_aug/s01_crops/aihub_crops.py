"""AI Hub 단일 경구약제(TS 사진 + TL 라벨)에서 원하는 K-코드 알약만 잘라 저장.

    python src/s02_data_aug/s01_crops/aihub_crops.py --ts "<원천데이터 폴더>" --tl data/aihub_labels --out data/ood18_crops

원본 사진(장당 ~1MB)은 풀지 않고 zip에서 바로 읽어, 박스 부분만 작게 저장한다.
결과: {out}/K-xxxxxx/*.png  -> pill_cls.py --aihub {out} 로 학습에 추가.
"""
import argparse
import glob
import json
import os
import zipfile

import cv2
import numpy as np

# experiments/ood_test_pills.md 에서 확정한 56종 밖 알약
OOD = "027653 005094 004378 010221 044199 029871 033878 023223 023203 006192 006563 021026 018110 022627 010224 031705 012420 005886".split()
PAD = 0.08          # pill_cls.crop 과 같은 여백
ROT_STEP = 3        # 회전 18가지 중 3개마다 1개 (학습 때 RandomRotation 으로 채움)


def keep(name):
    """K-xxxxxx_0_2_0_0_75_000_200 -> 회전값(000~340)이 ROT_STEP 간격일 때만."""
    rot = int(os.path.basename(name).split("_")[6])
    return (rot // 20) % ROT_STEP == 0


def boxes_from_labels(tl_dir, codes=OOD):
    """{K-코드/파일명.png: bbox} (TL zip 의 json 만 읽음)"""
    out = {}
    for z in glob.glob(os.path.join(tl_dir, "*.zip")):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            k = os.path.basename(n)[2:8]
            if n.endswith(".json") and k in codes and keep(n):
                d = json.loads(zf.read(n))
                png = f"K-{k}/" + os.path.basename(n)[:-5] + ".png"
                out[png] = d["annotations"][0]["bbox"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", required=True)
    ap.add_argument("--tl", default="data/aihub_labels")
    ap.add_argument("--out", default="data/ood18_crops")
    ap.add_argument("--codes", default=",".join(OOD), help="쉼표로 구분한 6자리 K-코드 (기본: 56종 밖 18종)")
    a = ap.parse_args()

    boxes = boxes_from_labels(a.tl, set(a.codes.split(",")))
    print(f"라벨에서 고른 사진 {len(boxes)}장")
    done = 0
    for z in sorted(glob.glob(os.path.join(a.ts, "*.zip"))):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            if n not in boxes:
                continue
            dst = os.path.join(a.out, n)
            if os.path.exists(dst):
                done += 1
                continue
            img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
            x, y, w, h = boxes[n]
            H, W = img.shape[:2]
            x1, y1 = max(0, int(x - w * PAD)), max(0, int(y - h * PAD))
            x2, y2 = min(W, int(x + w + w * PAD)), min(H, int(y + h + h * PAD))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            cv2.imwrite(dst, img[y1:y2, x1:x2])
            done += 1
        print(os.path.basename(z), f"누적 {done}장")
    print(f"완료: {done}장 -> {a.out}")


if __name__ == "__main__":
    assert keep("K-1_0_0_0_0_60_060_200.json") and not keep("K-1_0_0_0_0_60_020_200.json")
    main()
