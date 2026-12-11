"""대회 지표 mAP@[0.75:0.95] 평가와 제출 파일 검사.

사용법
  # val 예측 평가 (예측 CSV는 제출 파일과 같은 형식, image_id는 annotation JSON의 images.id)
  python src/s04_evaluation/evaluate.py val --pred preds_val.csv [--images val_images.txt]

  # 제출 파일 형식 검사
  python src/s04_evaluation/evaluate.py check --sub submissions/sub.csv

  # 평가 코드 자체 점검
  python src/s04_evaluation/evaluate.py selftest
"""
import argparse
import contextlib
import glob
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

COLUMNS = ["annotation_id", "image_id", "category_id",
           "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"]
IOU_THRS = np.linspace(0.75, 0.95, 5)  # 0.75, 0.80, 0.85, 0.90, 0.95
MAX_PILLS = 4


def load_gt(ann_dir="data/train_annotations"):
    """알약 1개당 1개인 JSON들을 이미지 단위로 합쳐 COCO 형식 dict로 반환."""
    images, annotations, categories = {}, [], {}
    for path in glob.glob(os.path.join(ann_dir, "**", "*.json"), recursive=True):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        for im in d["images"]:
            images[im["id"]] = {"id": im["id"], "file_name": im["file_name"],
                                "width": im["width"], "height": im["height"]}
        for c in d["categories"]:
            categories[c["id"]] = {"id": c["id"], "name": c["name"]}
        for a in d["annotations"]:
            annotations.append({"image_id": a["image_id"], "category_id": a["category_id"],
                                "bbox": a["bbox"], "area": a["bbox"][2] * a["bbox"][3],
                                "iscrowd": 0})
    if not images:
        raise FileNotFoundError(f"annotation JSON이 없습니다: {ann_dir}")
    for i, a in enumerate(annotations, 1):
        a["id"] = i
    return {"images": list(images.values()), "annotations": annotations,
            "categories": list(categories.values())}


def map_75_95(gt, pred, image_ids=None):
    """mAP@[0.75:0.95]. GT에 없는 클래스는 평균에서 제외 (대회 규칙과 동일)."""
    if image_ids is not None:
        keep = set(image_ids)
        gt = {**gt, "images": [i for i in gt["images"] if i["id"] in keep],
              "annotations": [a for a in gt["annotations"] if a["image_id"] in keep]}
        pred = pred[pred["image_id"].isin(keep)]
    if pred.empty:
        return 0.0
    dets = [{"image_id": int(r.image_id), "category_id": int(r.category_id),
             "bbox": [float(r.bbox_x), float(r.bbox_y), float(r.bbox_w), float(r.bbox_h)],
             "score": float(r.score)} for r in pred.itertuples()]
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools 로그 숨김
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes(dets), "bbox")
        ev.params.imgIds = [i["id"] for i in gt["images"]]
        ev.params.iouThrs = IOU_THRS
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, -1]  # 전체 면적, maxDets=100
    return float(p[p > -1].mean()) if (p > -1).any() else 0.0


def check_submission(sub, test_dir="data/test_images", category_ids=()):
    """제출 CSV의 형식 오류를 문자열 리스트로 반환 (비어 있으면 통과)."""
    errors = []
    if list(sub.columns) != COLUMNS:
        return [f"컬럼이 다릅니다: {list(sub.columns)} (기대: {COLUMNS})"]
    if sub.isna().any().any():
        errors.append("빈 값이 있습니다")
    if sub["annotation_id"].duplicated().any():
        errors.append("annotation_id가 중복됩니다")
    if not sub["score"].between(0, 1).all():
        errors.append("score가 0~1 범위를 벗어납니다")
    if ((sub["bbox_w"] <= 0) | (sub["bbox_h"] <= 0)).any():
        errors.append("bbox_w 또는 bbox_h가 0 이하입니다 (x,y,w,h 형식인지 확인)")
    if (sub[["bbox_x", "bbox_y"]] < 0).any().any():
        errors.append("bbox_x 또는 bbox_y가 음수입니다")
    if category_ids:
        bad = set(sub["category_id"]) - set(category_ids)
        if bad:
            errors.append(f"train에 없는 category_id {sorted(bad)[:5]} "
                          "(YOLO 순번 0,1,2…가 아니라 원래 알약 번호여야 합니다)")
    test_ids = {int(os.path.splitext(f)[0]) for f in os.listdir(test_dir) if f.endswith(".png")}
    missing = test_ids - set(sub["image_id"])
    if missing:
        errors.append(f"예측이 없는 test 이미지 {len(missing)}장 (예: {sorted(missing)[:5]})")
    extra = set(sub["image_id"]) - test_ids
    if extra:
        errors.append(f"test에 없는 image_id {len(extra)}개 (예: {sorted(extra)[:5]})")
    return errors


def selftest(gt):
    """정답을 그대로 내면 1.0, 박스를 밀면 점수가 떨어져야 한다."""
    rows = [{"image_id": a["image_id"], "category_id": a["category_id"],
             "bbox_x": a["bbox"][0], "bbox_y": a["bbox"][1], "bbox_w": a["bbox"][2],
             "bbox_h": a["bbox"][3], "score": 1.0} for a in gt["annotations"]]
    perfect = pd.DataFrame(rows)
    assert abs(map_75_95(gt, perfect) - 1.0) < 1e-9
    shifted = perfect.assign(bbox_x=perfect["bbox_x"] + perfect["bbox_w"] * 0.1)  # IoU 약 0.82
    s = map_75_95(gt, shifted)
    assert 0 < s < 1, s
    assert map_75_95(gt, perfect.assign(category_id=-1)) == 0.0  # 클래스가 틀리면 0
    print(f"selftest 통과: 정답 1.000 / 박스 10% 이동 {s:.3f} / 클래스 오답 0.000")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val", "check", "selftest"])
    ap.add_argument("--ann", default="data/train_annotations")
    ap.add_argument("--pred", help="val 예측 CSV")
    ap.add_argument("--images", help="평가할 image_id 목록 txt (한 줄에 하나)")
    ap.add_argument("--sub", help="제출 CSV")
    ap.add_argument("--test", default="data/test_images")
    args = ap.parse_args()

    gt = load_gt(args.ann)
    if args.mode == "selftest":
        selftest(gt)
    elif args.mode == "val":
        ids = None
        if args.images:
            with open(args.images, encoding="utf-8") as f:
                ids = [int(x) for x in f.read().split()]
        print(f"mAP@[0.75:0.95] = {map_75_95(gt, pd.read_csv(args.pred), ids):.4f}")
    else:
        sub = pd.read_csv(args.sub, skipinitialspace=True)
        errors = check_submission(sub, args.test, [c["id"] for c in gt["categories"]])
        per_image = sub.groupby("image_id").size()
        print(f"{len(sub)}줄, 이미지 {sub['image_id'].nunique()}장, "
              f"이미지당 박스 최대 {per_image.max()}개 (알약은 최대 {MAX_PILLS}개)")
        print("\n".join(f"❌ {e}" for e in errors) or "✅ 형식 검사 통과")
        sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
