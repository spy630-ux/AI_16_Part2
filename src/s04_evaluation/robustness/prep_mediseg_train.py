"""DATA-V2(data/yolo) + MEDISEG 일부로 탐지기 학습 데이터 만들기.
- MEDISEG 원본 사진 단위로 나눠 학습 1000장, 나머지는 시험용
- 알약을 지운 빈 사진은 뺌: 지운 자리 얼룩 + 가장자리에 걸친 알약(라벨 없음)이 남아 알약을 배경으로 배울 위험
- 박스는 MEDISEG가 대회 라벨보다 빡빡해서 중심 기준 1.15배로 키움 (EXP-038 예측/정답 비율 1.15)
- val은 대회 val 34장 그대로 (best epoch 고르는 기준을 baseline과 같게)
사용: python -I prep_mediseg_train.py <repo> <mediseg_x> <out>
"""
import json, random, re, shutil, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np

REPO, X, OUT = map(Path, sys.argv[1:4])
N_POS, GROW, SEED = 1000, 1.15, 42


def key(fn):
    return re.sub(r"_(jpg|jpeg|png)\.rf\..*", "", fn, flags=re.I)


def yolo_line(b, w, h):
    x, y, bw, bh = b
    cx, cy, bw, bh = x + bw / 2, y + bh / 2, bw * GROW, bh * GROW
    x1, y1, x2, y2 = max(cx - bw / 2, 0), max(cy - bh / 2, 0), min(cx + bw / 2, w), min(cy + bh / 2, h)
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"



def main():
    d = json.load(open(X / "MEDISEG/32pills/annotations.json", encoding="utf-8"))
    anns = defaultdict(list)
    for a in d["annotations"]:
        anns[a["image_id"]].append(a)
    groups = defaultdict(list)
    for im in d["images"]:
        if anns[im["id"]]:
            groups[key(im["file_name"])].append(im)
    keys = sorted(groups); random.Random(SEED).shuffle(keys)
    pos, test = keys[:N_POS], keys[N_POS:]

    for sub in ["images/train", "labels/train", "images/val", "labels/val"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for sub in ["train", "val"]:  # DATA-V2 그대로 복사
        for f in (REPO / "data/yolo/images" / sub).iterdir():
            shutil.copy2(f, OUT / "images" / sub / f.name)
        for f in (REPO / "data/yolo/labels" / sub).iterdir():
            (OUT / "labels" / sub / f.name).write_text(
                "".join("0" + l[l.index(" "):] + "\n" for l in f.read_text().splitlines() if l.strip()))
    src = X / "MEDISEG/32pills/images"
    for k in pos:
        im = groups[k][0]  # 증강 복사본 중 하나만
        shutil.copy2(src / im["file_name"], OUT / f"images/train/ms_{k}.jpg")
        (OUT / f"labels/train/ms_{k}.txt").write_text(
            "\n".join(yolo_line(a["bbox"], im["width"], im["height"]) for a in anns[im["id"]]) + "\n")
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: pill\n", encoding="utf-8")
    json.dump({"train_keys": pos, "test_keys": test}, open(OUT / "split.json", "w", encoding="utf-8"))
    print("train imgs", len(list((OUT / "images/train").iterdir())), "pos", len(pos), "test bases", len(test))
    assert not set(pos) & set(test)


if __name__ == "__main__":
    main()
