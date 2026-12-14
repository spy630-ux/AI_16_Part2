"""업무 006: AI Hub 단일 crop의 출처·매핑·중복 검수.

    python -X utf8 src/s02_data_aug/s03_quality_control/aihub_source_audit.py \
        --crops data/ood18_crops_color,data/aihub_crops56 --tl data/aihub_labels \
        --coco data/coco_clean/annotations.json --out experiments/aihub_data_audit

crop 파일 하나마다 TL 라벨 json을 찾아 K-코드·앞뒷면·조명·배경·카메라 각도를 읽고,
폴더 이름과 라벨의 K-코드가 맞는지, 같은 사진이 두 번 들어갔는지(md5), 다른 약끼리
거의 같은 사진이 있는지(dHash) 검사한다. 무작위 표본 30장의 검수용 그림도 만든다.

출력 (--out):
  class_mapping.csv   종류별 K-코드, Kaggle category_id, 이름, 각인, 원천 파일, 장수, 라벨 불일치 수
  crops_meta.csv      crop 1장당 한 줄 (라벨 정보 + 촬영 그룹)
  duplicates.csv      md5 같은 쌍 + 다른 약끼리 dHash 거리 <= NEAR 인 쌍
  sample_qc.csv / sample_qc.png   표본 30장
"""
import argparse
import csv
import hashlib
import json
import os
import random
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

NEAR = 10         # dHash(256비트) 해밍 거리 이 값 이하면 '거의 같은 사진'
N_SAMPLE = 30
FIELDS = ["drug_dir", "back_color", "light_color", "camera_la", "camera_lo", "size", "dl_mapping_code",
          "dl_name", "print_front", "print_back", "drug_shape", "color_class1", "leng_long", "leng_short",
          "dl_company", "di_etc_otc_code"]


def crop_dirs(spec):
    out = []
    for root in spec.split(","):
        out += [os.path.join(root, d) for d in sorted(os.listdir(root)) if d.startswith("K-")]
    return out


def label_index(tl_dir, codes):
    """{json 파일명: (zip 경로, zip 안 이름)} - 필요한 K-코드만."""
    idx = {}
    for z in sorted(os.listdir(tl_dir)):
        if not z.endswith(".zip"):
            continue
        p = os.path.join(tl_dir, z)
        for n in zipfile.ZipFile(p).namelist():
            b = os.path.basename(n)
            if b.endswith(".json") and b[:8] in codes:
                idx[b] = (p, n)
    return idx


def dhash(path, n=16):
    """n x n 차이 해시 (bool 배열). 8x8은 검은 배경 위 작은 알약을 거의 다 같게 봐서 16x16을 씀."""
    a = np.asarray(Image.open(path).convert("L").resize((n + 1, n)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def near_pairs(hashes, keys, classes):
    """다른 종류끼리 해밍 거리 <= NEAR 인 쌍."""
    h = np.array(hashes, dtype=np.float32)
    d = h @ (1 - h).T + (1 - h) @ h.T  # ponytail: n^2 행렬, crop 수만 장까지는 충분
    out = []
    for i, j in zip(*np.nonzero(np.triu(d <= NEAR, 1))):
        if classes[i] != classes[j]:
            out.append(("near", keys[i], keys[j], int(d[i, j])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--tl", required=True)
    ap.add_argument("--coco", required=True, help="대회 train 라벨 (56종 이름)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train_names = {c["id"]: c["name"] for c in json.load(open(a.coco, encoding="utf-8"))["categories"]}
    dirs = crop_dirs(a.crops)
    idx = label_index(a.tl, {os.path.basename(d) for d in dirs})
    zips = {}

    rows, md5s, hashes, keys, classes = [], defaultdict(list), [], [], []
    for d in dirs:
        k = os.path.basename(d)
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            key = f"{os.path.basename(os.path.dirname(d))}/{k}/{f}"
            r = {"set": os.path.basename(os.path.dirname(d)), "folder": k, "file": f}
            hit = idx.get(f[:-4] + ".json")
            if hit:
                zf = zips.setdefault(hit[0], zipfile.ZipFile(hit[0]))
                im = json.loads(zf.read(hit[1]))["images"][0]
                r.update({c: im.get(c, "") for c in FIELDS})
                r["source_zip"] = os.path.basename(hit[0]).replace("TL_", "TS_").replace("VL_", "VS_")
            r["label_found"] = bool(hit)
            r["code_ok"] = bool(hit) and r["dl_mapping_code"] == k
            # 회전만 다른 사진은 같은 촬영 그룹 -> train/holdout을 나눌 때 함께 움직여야 함
            p_ = f[:-4].split("_")
            r["shot_group"] = "_".join(p_[:6])
            with open(p, "rb") as fh:
                md5s[hashlib.md5(fh.read()).hexdigest()].append(key)
            hashes.append(dhash(p)), keys.append(key), classes.append(k)
            rows.append(r)

    cols = ["set", "folder", "file", "label_found", "code_ok", "shot_group", "source_zip"] + FIELDS
    with open(f"{a.out}/crops_meta.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader(), w.writerows(rows)

    dup = [("md5", *v[:2], 0) for v in md5s.values() if len(v) > 1] + near_pairs(hashes, keys, classes)
    with open(f"{a.out}/duplicates.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "a", "b", "hamming"]), w.writerows(dup)

    by = defaultdict(list)
    for r in rows:
        by[(r["set"], r["folder"])].append(r)
    with open(f"{a.out}/class_mapping.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "K_code", "kaggle_category_id", "in_train_56", "name_ai_hub", "name_train",
                    "print_front", "print_back", "shape", "color", "size_mm", "source_zip", "n_crops",
                    "n_shot_groups", "front/back", "label_missing", "code_mismatch"])
        for (s, k), rs in sorted(by.items()):
            r0 = next((r for r in rs if r["label_found"]), rs[0])
            cid = int(k[2:])
            dirs_ = Counter(r.get("drug_dir", "") for r in rs)
            w.writerow([s, k, cid, cid in train_names, r0.get("dl_name", ""), train_names.get(cid, ""),
                        r0.get("print_front", ""), r0.get("print_back", ""), r0.get("drug_shape", ""),
                        r0.get("color_class1", ""), f'{r0.get("leng_long", "")}x{r0.get("leng_short", "")}',
                        "/".join(sorted({r.get("source_zip", "") for r in rs})), len(rs),
                        len({r["shot_group"] for r in rs}), "/".join(f"{x}{n}" for x, n in sorted(dirs_.items())),
                        sum(not r["label_found"] for r in rs), sum(r["label_found"] and not r["code_ok"] for r in rs)])

    random.seed(42)
    smp = random.sample(rows, N_SAMPLE)
    with open(f"{a.out}/sample_qc.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, ["no"] + cols, extrasaction="ignore")
        w.writeheader(), w.writerows({"no": i + 1, **r} for i, r in enumerate(smp))
    cell = 200
    sheet = Image.new("RGB", (cell * 6, (cell + 20) * 5), "white")
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(smp):
        root = next(x for x in a.crops.split(",") if os.path.basename(x.rstrip("/\\")) == r["set"])
        im = Image.open(os.path.join(root, r["folder"], r["file"])).convert("RGB")
        im.thumbnail((cell, cell))
        x, y = (i % 6) * cell, (i // 6) * (cell + 20)
        sheet.paste(im, (x, y))
        dr.text((x + 2, y + cell + 2), f'{i + 1} {r["folder"]} {"F" if r.get("drug_dir") == "앞면" else "B"}', fill="black")
    sheet.save(f"{a.out}/sample_qc.png")

    print(f"crop {len(rows)}장, 종류 {len(by)}개 | 라벨 못 찾음 {sum(not r['label_found'] for r in rows)} | "
          f"K-코드 불일치 {sum(r['label_found'] and not r['code_ok'] for r in rows)} | "
          f"md5 중복 {sum(d[0] == 'md5' for d in dup)}쌍 | 다른 약끼리 거의 같은 사진 {sum(d[0] == 'near' for d in dup)}쌍")


if __name__ == "__main__":
    main()
