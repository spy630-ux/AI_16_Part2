"""EXP-010 cls3 제출 파일 후처리 (학습 없음, CPU).
  EXP-017 dedup: 한 사진 안에서 확실한 박스(위치 확신도 >= 0.3)끼리 같은 종류가 겹치면, 상위 3개 후보 안에서 겹치지 않게 다시 배정
  EXP-018 size : train 박스 크기(긴 변·짧은 변) 범위를 벗어나는 종류는 확률을 깎음
  python src/s05_inference/cls_postproc.py
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SRC = "submissions/EXP-010_cls3.csv"
ANN = "data/v1_backup/coco_clean/annotations.json"  # EXP-010 분류기가 학습한 V1 전체
CONF_MIN = 0.3  # 중복 검사 대상: 이보다 확실한 박스만 (진짜 알약)
SIZE_TOL = 1.10  # train 크기 범위 바깥 허용 폭 (종류별 범위 폭 중앙값 1.08)
SIZE_PENALTY = 0.05  # 크기가 안 맞는 종류의 확률에 곱함 (0이면 아예 제외)


def load_boxes(path):
    d = pd.read_csv(path)
    d["box"] = d[["bbox_x", "bbox_y", "bbox_w", "bbox_h"]].round(2).astype(str).agg("_".join, axis=1)
    return d


def reorder(g, first):
    """박스의 후보 줄 순서를 바꾸되 점수 묶음은 유지: first 종류가 가장 높은 점수를 받음."""
    order = [first] + [c for c in g.sort_values("score", ascending=False).category_id if c != first]
    scores = sorted(g.score, reverse=True)
    return g.set_index("category_id").loc[order].reset_index().assign(score=scores)


def dedup(d):
    out, changed = [], 0
    for _, img in d.groupby("image_id", sort=False):
        boxes = [g for _, g in img.groupby("box", sort=False)]
        sure = [i for i, g in enumerate(boxes) if g.score.sum() >= CONF_MIN]
        tops = [boxes[i].loc[boxes[i].score.idxmax(), "category_id"] for i in sure]
        if len(set(tops)) < len(tops):
            classes = sorted({c for i in sure for c in boxes[i].category_id})
            cost = np.full((len(sure), len(classes)), 20.0)  # 후보에 없는 종류는 사실상 금지
            for r, i in enumerate(sure):
                g = boxes[i]
                for c, s in zip(g.category_id, g.score / g.score.sum()):
                    cost[r, classes.index(c)] = -np.log(max(s, 1e-9))
            rows, cols = linear_sum_assignment(cost)
            for r, k in zip(rows, cols):
                i = sure[r]
                if classes[k] != tops[r]:
                    boxes[i] = reorder(boxes[i], classes[k])
                    changed += 1
        out += boxes
    return pd.concat(out), changed


def size_ranges():
    a = json.load(open(ANN, encoding="utf-8"))
    r = pd.DataFrame([{"cid": x["category_id"], "L": max(x["bbox"][2:]), "S": min(x["bbox"][2:])} for x in a["annotations"]])
    return r.groupby("cid").agg(Lmin=("L", "min"), Lmax=("L", "max"), Smin=("S", "min"), Smax=("S", "max"))


def size_fix(d):
    rg = size_ranges()
    L, S = d[["bbox_w", "bbox_h"]].max(axis=1), d[["bbox_w", "bbox_h"]].min(axis=1)
    r = rg.loc[d.category_id].reset_index(drop=True).set_index(d.index)
    ok = (L >= r.Lmin / SIZE_TOL) & (L <= r.Lmax * SIZE_TOL) & (S >= r.Smin / SIZE_TOL) & (S <= r.Smax * SIZE_TOL)
    d = d.assign(new=d.score * np.where(ok, 1.0, SIZE_PENALTY))
    tot = d.groupby(["image_id", "box"]).score.transform("sum")
    d["new"] = d.new / d.groupby(["image_id", "box"]).new.transform("sum") * tot  # 박스 위치 확신도는 그대로
    before = d.loc[d.groupby(["image_id", "box"]).score.idxmax()].set_index(["image_id", "box"]).category_id
    after = d.loc[d.groupby(["image_id", "box"]).new.idxmax()].set_index(["image_id", "box"]).category_id
    sure = d.groupby(["image_id", "box"]).score.sum() >= CONF_MIN
    changed = int(((before != after) & sure).sum())
    return d.assign(score=d.new).drop(columns="new"), changed, int((~ok).sum())


def save(d, path):
    d = d.drop(columns="box").reset_index(drop=True)
    d["annotation_id"] = range(1, len(d) + 1)
    d.to_csv(path, index=False)


def main():
    d = load_boxes(SRC)
    dd, n1 = dedup(d)
    save(dd, "submissions/EXP-017_dedup.csv")
    print(f"EXP-017 dedup: 1순위 종류가 바뀐 확실한 박스 {n1}개")
    ds, n2, n_bad = size_fix(d)
    save(ds, "submissions/EXP-018_size.csv")
    print(f"EXP-018 size : 크기 안 맞는 후보 줄 {n_bad}개, 1순위 종류가 바뀐 확실한 박스 {n2}개")


if __name__ == "__main__":
    main()
