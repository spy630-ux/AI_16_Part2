"""Stage 8A: read-only audit of DATA-V2 and the paired V3 pilot.

Run at the project root in the existing SAM environment:
    python audit_pill_v3_training.py

No GPU, no SAM inference, no training, no original-file writes.
The report is an integrity gate, NOT a competition-rule approval.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.s02_data_aug.common.make_pill_synthetic_pilot_v1_1 import (
    load_inputs, require, read_json, digest, local_path, transform, overlaps,
)
from src.s02_data_aug.common.make_pill_synthetic_pilot_v3 import improve_matte, shadow_layer


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, key, expected):
    out = {r[key]: r for r in rows}
    require(len(rows) == len(out) == expected, f"Unexpected count or duplicate {key}")
    return out


def check_pair(train, val, v1, v3, p1, p3):
    """Verify every V3 annotation and all invariant fields against V1."""
    require(v3["categories"] == v1["categories"] == train["categories"],
            "Category metadata mismatch")
    im1 = index(v1["images"], "id", 20)
    im3 = index(v3["images"], "id", 20)
    a1 = index(v1["annotations"], "id", 67)
    a3 = index(v3["annotations"], "id", 67)
    pp1 = index(p1, "annotation_id", 67)
    pp3 = index(p3, "annotation_id", 67)
    require(set(a1) == set(pp1) and set(a3) == set(pp3), "Annotation/provenance ID mismatch")
    real_ids = {i["id"] for d in (train, val) for i in d["images"]}
    real_aids = {a["id"] for d in (train, val) for a in d["annotations"]}
    require(not set(im3) & (real_ids | set(im1)), "V3 image ID collision")
    require(not set(a3) & (real_aids | set(a1)), "V3 annotation ID collision")
    require({p["v1_annotation_id"] for p in p3} == set(a1),
            "V3 does not map one-to-one onto V1 annotations")
    require(len({p["crop_id"] for p in p3}) == len({p["source_sha256"] for p in p3}) == 67,
            "Repeated crop/source SHA")
    refs = {i["id"]: i for i in train["images"]}
    cats = {c["id"] for c in train["categories"]}
    groups = defaultdict(list)
    refs_to_v3 = {}
    for p in p3:
        a = a3[p["annotation_id"]]
        old = a1[p["v1_annotation_id"]]
        prior = pp1[old["id"]]
        require(p["variant"] == "paired_v3" and p["decision"] == "APPROVE_PILOT_ONLY",
                "Unexpected provenance variant/review")
        require(p["v1_image_id"] == old["image_id"] == prior["image_id"], "V1 image mismatch")
        for k in ("crop_id", "category_id", "source_sha256", "rgba_pixel_sha256",
                  "reference_train_image_id", "reference_train_file", "bbox",
                  "angle_deg", "target_longest_side", "decision"):
            require(p[k] == prior[k], f"Changed V1 provenance field: {k}")
        for k in ("image_id", "category_id", "bbox"):
            require(p[k] == a[k], f"V3 annotation mismatch: {k}")
        for k in ("category_id", "bbox", "area", "iscrowd"):
            require(a[k] == old[k], f"V3 changed V1 annotation: {k}")
        require(a["image_id"] in im3 and a["category_id"] in cats, "Unknown image/category")
        x, y, w, h = a["bbox"]
        require(all(math.isfinite(v) for v in (x,y,w,h)) and
                0 <= x < x+w <= 976 and 0 <= y < y+h <= 1280 and
                a["area"] == w*h and a["iscrowd"] == 0, "Invalid bbox")
        ref = refs[p["reference_train_image_id"]]
        require(ref["file_name"] == p["reference_train_file"], "Reference is not verified TRAIN")
        require(refs_to_v3.setdefault(old["image_id"], a["image_id"]) == a["image_id"],
                "V1 image split across V3 images")
        groups[a["image_id"]].append(p)
    require(len(refs_to_v3) == len(set(refs_to_v3.values())) == 20, "V1/V3 image pairing mismatch")
    require(set(groups) == set(im3) and Counter(map(len, groups.values())) == {3:13,4:7},
            "Unexpected object distribution")
    require(len({a["category_id"] for a in a3.values()}) == 47, "Expected 47 classes")
    for iid, group in groups.items():
        require(len({p["reference_train_image_id"] for p in group}) == 1, "Mixed reference")
        require(len({p["category_id"] for p in group}) == len(group), "Repeated class in image")
        boxes = [p["bbox"] for p in group]
        require(not any(overlaps(a,b,0) for j,a in enumerate(boxes) for b in boxes[j+1:]),
                "Overlapping synthetic boxes")
        require((im3[iid]["width"],im3[iid]["height"]) == (976,1280), "Unexpected image size")
    return im3, groups


def verify_image(path, size):
    with Image.open(path) as im:
        require(im.size == size, f"Image dimensions mismatch: {path.name}")
        im.load()
    return digest(path)


def audit(root):
    train,val,_,_,pool,maskdir = load_inputs(root)
    mask_byid = {r["crop_id"]:(r,im) for values in pool.values() for r,im,_ in values}
    split = root/"data"/"splits"
    real_dir = root/"data"/"train_images"
    syn = root/"external_data"/"synthetic"
    v1,v3 = syn/"pilot_v1",syn/"pilot_v3"
    state = read_json(v3/"run_status.json")
    splits = {s:digest(split/f"{s}.json") for s in ("train","val")}
    require(state["status"] == "SYNTHETIC_V3_COMPLETE_VISUAL_QC_REQUIRED" and
            (state["images"],state["objects"],state["classes_used"]) == (20,67,47) and
            state["train_val_sha256"] == splits and
            state["review_sha256"] == digest(maskdir/"mask_visual_qc_sam_v2_review.csv") and
            state["same_67_crops_and_boxes"] is True and state["training_approved"] is False,
            "V3 run status mismatch")
    j1,j3 = read_json(v1/"annotations.json"),read_json(v3/"annotations.json")
    im3,groups = check_pair(train,val,j1,j3,lines(v1/"provenance.jsonl"),lines(v3/"provenance.jsonl"))
    v2 = syn/"pilot_v2"/"annotations.json"
    if v2.is_file():
        j2 = read_json(v2)
        require(not set(im3)&{i["id"] for i in j2["images"]}, "V2/V3 image ID collision")
        require(not {a["id"] for a in j3["annotations"]}&{a["id"] for a in j2["annotations"]},
                "V2/V3 annotation ID collision")
    qc = index(table(v3/"background_qc.csv"),"file_name",20)
    require(set(qc) == {i["file_name"] for i in im3.values()}, "QC filenames mismatch")
    expected_names = {f"synth_v3_{n:03}.png" for n in range(1,21)}
    require(set(qc) == expected_names and
            {p.name for p in (v3/"images").glob("*.png")} == expected_names,
            "Missing/extra V3 images")
    # Verify bytes and decoded dimensions of all real images, without changing files.
    real_hashes = {}
    for name, data in (("train",train),("val",val)):
        real_hashes[name] = {}
        for i in data["images"]:
            path = local_path(real_dir,i["file_name"])
            real_hashes[name][i["file_name"]] = verify_image(path,(i["width"],i["height"]))
        print(f"Verified {name}: {len(real_hashes[name])} real images",flush=True)
    th,vh = map(lambda s:set(real_hashes[s].values()),("train","val"))
    require(not th&vh, "Exact image bytes duplicated across TRAIN/VAL")
    hashes = {}
    for iid,i in sorted(im3.items(),key=lambda t:t[1]["file_name"]):
        name = i["file_name"]
        q = qc[name]
        group = groups[iid]
        require(int(q["reference_train_image_id"]) == group[0]["reference_train_image_id"] and
                q["reference_train_file"] == group[0]["reference_train_file"] and
                int(q["source_mask_copy_pixels"]) == int(q["interior_copy_pixels"]) == 0 and
                int(q["fit_samples"]) >= 1000, "QC gate failed")
        direction = np.array([float(q["shadow_dx"]),float(q["shadow_dy"])])
        strength = float(q["shadow_strength"])
        require(np.isfinite(direction).all() and .06 <= strength <= .32 and
                (np.linalg.norm(direction) < 1e-8 or abs(np.linalg.norm(direction)-1)<1e-6),
                "Invalid shadow parameters")
        patches = []
        for p in group:
            r,im = mask_byid[p["crop_id"]]
            require(all(r[k] == p[k] for k in ("category_id","source_sha256","rgba_pixel_sha256")),
                    "V3 mask identity mismatch")
            require(p["source_sha256"] not in th|vh, "External crop source duplicates real image bytes")
            patch = improve_matte(transform(im,p["target_longest_side"],p["angle_deg"]))
            x,y,w,h = p["bbox"]
            require(patch.size == (w,h) and patch.getchannel("A").getbbox() == (0,0,w,h),
                    "Transformed patch and bbox mismatch")
            patches.append((patch,p["bbox"]))
        # Independently recompose the saved clean plate using recorded transforms.
        plate = v3/"backgrounds"/f"clean_plate_{name[-7:-4]}.png"
        with Image.open(plate) as f:
            canvas = f.convert("RGBA")
        require(canvas.size == (976,1280), "Clean plate dimensions mismatch")
        canvas.alpha_composite(shadow_layer(canvas.size,patches,direction,strength))
        for patch,(x,y,w,h) in patches:
            canvas.alpha_composite(patch,(x,y))
        path = local_path(v3/"images",name)
        with Image.open(path) as f:
            observed = f.convert("RGB")
        require(observed.size == canvas.size and observed.tobytes() == canvas.convert("RGB").tobytes(),
                f"Composite pixels do not match authenticated masks, placement and plate: {name}")
        hashes[name] = digest(path)
        require(hashes[name] not in th|vh, "Synthetic image duplicates real image bytes")
        print(f"Verified {name}: {len(group)} objects, exact recomposition",flush=True)
    require(len(set(hashes.values())) == 20, "Duplicate V3 image bytes")
    require(splits == {s:digest(split/f"{s}.json") for s in ("train","val")}, "Split changed during audit")
    return {
        "status":"V3_INTEGRITY_PASS_RULES_CONFIRMATION_REQUIRED",
        "baseline":{"images":196,"objects":660},
        "augmented":{"images":216,"objects":727},
        "validation":{"images":34,"objects":105},
        "synthetic":{"images":20,"objects":67,"classes":47,"exact_recompositions":20},
        "train_val_sha256":splits,
        "v3_metadata_sha256":{name:digest(v3/name) for name in
            ("annotations.json","provenance.jsonl","background_qc.csv","run_status.json")},
        "review_sha256":state["review_sha256"],
        "real_image_sha256":real_hashes,
        "v3_image_sha256":hashes,
        "training_approved":False,
        "rules_confirmation_required":True,
        "note":"Integrity gate only; external data and SAM/pretrained weight eligibility must be confirmed before training.",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd())
    args = ap.parse_args()
    root = args.root.resolve()
    out = root/"external_data"/"synthetic"/"training_preflight_v3.json"
    require(not out.exists(),f"Existing report: {out}; preserve it before rerunning")
    result = audit(root)
    # Write only on complete success, never overwrite an original input.
    with out.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print("V3 INTEGRITY PASS (rules confirmation still required)")
    print(out)


if __name__ == "__main__":
    main()
