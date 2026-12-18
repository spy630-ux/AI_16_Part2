"""파일명·메타데이터 대조: 대회 train/val/test와 AI Hub 조합 사진의 조합 번호·촬영 조건이 겹치는지.
AI Hub 파일명 = K-코드 조합(조합 번호) + 촬영 조건(앞뒷면·배경·조명·카메라 위도/경도·크기).
test는 파일명이 1.png처럼 번호뿐이고 PNG 안에도 촬영 정보가 없어서, 조합 데이터를 안 쓴 모델(EXP-062)의
예측 1순위 약 목록을 조합 번호 대신 쓴다 (분석용, 학습에는 안 씀).
사용: python meta_match.py <train_base.txt> <val 폴더> <train_combo.txt> <EXP-062_cls3.csv> <out_dir>
결과: meta_match.csv (split별 겹침 수), eval_combos.csv (평가에 나오는 조합 목록 -> leave-combo-out에 씀)"""
import sys
from pathlib import Path
import pandas as pd

SCORE_MIN = 0.3  # test 예측에서 약으로 셀 최소 확신


def kset(name): return frozenset(int(k) for k in Path(name).name.split('_')[0][2:].split('-'))
def shot(name): return Path(name).stem.split('_', 1)[1]


def test_sets(csv):
    d = pd.read_csv(csv)
    box = ['image_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h']
    top1 = d.sort_values('score', ascending=False).drop_duplicates(box)
    top1 = top1[top1.score >= SCORE_MIN]
    return {f'{i}.png': frozenset(g.category_id) for i, g in top1.groupby('image_id')}


def match(refs, combo, use_shot):
    """refs: {이름: 조합}, combo: [(이름, 조합, 촬영조건)]"""
    by_set = {}
    for n, s, sh in combo:
        by_set.setdefault(s, []).append(sh)
    rows = []
    for r, s in refs.items():
        same = by_set.get(s, [])
        near = sum(len(s & c) == len(s) - 1 and len(c) == len(s) for c in by_set)  # 1개만 다른 조합
        rows.append(dict(대회=r, 약수=len(s), 같은조합_사진수=len(same),
                         같은조합_같은촬영=(shot(r) in same) if use_shot else None, 하나만다른조합수=near))
    return pd.DataFrame(rows)


def main():
    base_txt, val_dir, combo_txt, csv062, out = sys.argv[1:6]
    read = lambda f: [l.strip() for l in open(f, encoding='utf-8') if l.strip()]
    combo = [(Path(p).name, kset(p), shot(p)) for p in read(combo_txt)]
    names = {n for n, _, _ in combo}
    splits = {'train': {Path(p).name: kset(p) for p in read(base_txt)},
              'val': {p.name: kset(p) for p in Path(val_dir).glob('*.png')},
              'test(062 예측)': test_sets(csv062)}
    Path(out).mkdir(parents=True, exist_ok=True)
    summary, evals = [], []
    for sp, refs in splits.items():
        m = match(refs, combo, sp != 'test(062 예측)')
        m.insert(0, 'split', sp)
        same_name = sum(r in names for r in refs)
        summary.append(dict(split=sp, 사진수=len(refs), 파일명_완전일치=same_name,
                            같은조합있음=int((m.같은조합_사진수 > 0).sum()),
                            같은조합_같은촬영=int(m.같은조합_같은촬영.fillna(False).sum()),
                            하나만다른조합있음=int((m.하나만다른조합수 > 0).sum())))
        if sp != 'train':
            evals += [(sp, r, '-'.join(f'{k:06d}' for k in sorted(s))) for r, s in refs.items()]
    s = pd.DataFrame(summary)
    s.to_csv(f'{out}/meta_match.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(evals, columns=['split', '대회', '조합']).to_csv(f'{out}/eval_combos.csv', index=False, encoding='utf-8-sig')
    print(s.to_string(index=False))


if __name__ == '__main__':
    main()
