"""leave-combo-out: 평가(val, test)에 나오는 조합과 같거나 약 1개만 다른 조합 사진을 AI Hub 조합 데이터에서 뺀다.
AI Hub는 한 트레이에서 알약을 하나씩 바꿔 찍어서, 완전히 같은 조합이 없어도 '1개만 다른' 사진이 같은 트레이다.
test 조합은 조합 데이터를 안 쓴 EXP-062의 예측으로 정한다 (s04_evaluation/leakage/meta_match.py의 eval_combos.csv).
사용: python make_lco.py <data/combo/train_combo.txt> <data/combo_crops> <eval_combos.csv>
결과: data/combo/train_combo_lco.txt, data/combo_crops_lco/ (남은 사진의 crop만, 하드링크)"""
import os, sys
from pathlib import Path
import pandas as pd


def kset(name): return frozenset(Path(name).name.split('_')[0][2:].split('-'))


def near(s, evals):
    """eval 조합 중 s와 같거나 1개만 다른 것이 있으면 True"""
    return any(len(e) == len(s) and len(e & s) >= len(s) - 1 for e in evals)


def main():
    combo_txt, crops, eval_csv = sys.argv[1:4]
    evals = {frozenset(c.split('-')) for c in pd.read_csv(eval_csv)['조합']}
    lines = [l.strip() for l in open(combo_txt, encoding='utf-8') if l.strip()]
    keep = [l for l in lines if not near(kset(l), evals)]
    out_txt = Path(combo_txt).with_name('train_combo_lco.txt')
    out_txt.write_text('\n'.join(keep) + '\n', encoding='utf-8')
    kept = {Path(l).stem for l in keep}
    src, dst = Path(crops), Path(crops).with_name(Path(crops).name + '_lco')
    n = 0
    for d in sorted(src.iterdir()):
        (dst / d.name).mkdir(parents=True, exist_ok=True)  # 빈 폴더도 남겨 분류기 클래스 순서를 유지
        for f in d.iterdir():
            if f.stem.rsplit('_', 1)[0] in kept:
                t = dst / d.name / f.name
                if not t.exists():
                    os.link(f, t)
                n += 1
    print(f'조합 사진 {len(lines)} -> {len(keep)} (뺌 {len(lines) - len(keep)}), crop {n}')
    assert not any(near(kset(l), evals) for l in keep)


if __name__ == '__main__':
    main()
