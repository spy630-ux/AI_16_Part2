"""COCO(알약 1개당 JSON 1개) → YOLO 변환 + 조합 단위 train/val 분할."""
import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

# 원본 라벨 오타 수동 수정 (이미지로 직접 확인한 것만): (file_name, category_id) → [x, y, w, h]
BBOX_FIXES = {
    ('K-003351-016262-018357_0_2_0_2_75_000_200.png', 18357): [567, 625, 311, 315],  # 원본 x=6567 (이미지 너비 976 초과)
    # 중복 박스: 다른 알약 좌표가 복사돼 있던 것을 이미지 보고 다시 그림 (src/s01_data/label_restore.py, 2026-12-09)
    ('K-001900-016548-019607-033009_0_2_0_2_70_000_200.png', 16548): [99, 866, 236, 230],  # V2.1: 같은 약 원본 평균 크기로 보정
    ('K-003351-020238-031863_0_2_0_2_70_000_200.png', 20238): [586, 287, 219, 223],
    # 75도 사진만 트윈스타(27733)·아토젯(35206) 라벨이 뒤바뀜 (70/90도에선 337 알약 = 아토젯) -> 박스 맞바꿈 (2026-12-11)
    ('K-003483-025367-027733-035206_0_2_0_2_75_000_200.png', 27733): [87, 726, 321, 283],
    ('K-003483-025367-027733-035206_0_2_0_2_75_000_200.png', 35206): [565, 119, 257, 380],
    # 일양하이트린(3351) 박스가 HT 알약 왼쪽 빈 바닥에 그려짐 (원본 [185, 249, 188, 183]) (2026-12-11)
    ('K-003351-020014-020238_0_2_0_2_90_000_200.png', 3351): [387, 247, 186, 185],
}

# 라벨 누락 복구: 사진엔 있는데 박스가 없던 알약 (src/s01_data/label_restore.py, 2026-12-09). val 조합 2장은 val 유지를 위해 보류
BBOX_ADDS = {
    ('K-003351-013900-021325_0_2_0_2_70_000_200.png', 3351): [384, 834, 185, 191],
    ('K-003351-013900-036637_0_2_0_2_70_000_200.png', 3351): [428, 866, 189, 191],
    ('K-003351-020014-022074_0_2_0_2_90_000_200.png', 20014): [46, 712, 347, 335],  # V2.1: 원본 평균 크기로 보정
    ('K-003351-021325-032310_0_2_0_2_90_000_200.png', 32310): [577, 814, 372, 254],
    ('K-003351-033880-038162_0_2_0_2_75_000_200.png', 33880): [67, 593, 293, 429],
    ('K-003351-035206-041768_0_2_0_2_70_000_200.png', 3351): [453, 876, 186, 187],  # V2.1: 원본 평균 크기로 보정
    ('K-003544-004543-012247-016548_0_2_0_2_90_000_200.png', 4543): [632, 189, 206, 208],
}


def load_annotations(ann_dir):
    """이미지별로 흩어진 JSON을 모으기"""
    images, names, item_seqs = {}, {}, {}
    for f in sorted(ann_dir.rglob('*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        img = d['images'][0]
        rec = images.setdefault(img['file_name'], {'id': img['id'], 'w': img['width'], 'h': img['height'], 'boxes': []})
        names.update({c['id']: c['name'] for c in d['categories']})
        for a in d['annotations']:  # JSON 1개 = 알약 1개라 images의 item_seq가 그 알약의 품목기준코드
            assert item_seqs.setdefault(a['category_id'], str(img['item_seq'])) == str(img['item_seq']), f'item_seq 불일치: {f}'
        rec['boxes'] += [(a['category_id'], *BBOX_FIXES.get((img['file_name'], a['category_id']), a['bbox']))
                         for a in d['annotations']]
    for (fn, cid), bbox in BBOX_ADDS.items():
        images[fn]['boxes'].append((cid, *bbox))
    return images, names, item_seqs


def combo_of(file_name):
    return file_name.split('_')[0]  # K-003351-013900-021325


def expected_codes(file_name):
    return {int(c) for c in combo_of(file_name).split('-')[1:]}


def split_combos(images, val_ratio, seed):
    """조합 단위로 val을 뽑되, 모든 val 클래스가 train에 최소 1개 조합 이상 남도록
    (조합 1개에만 나오는 클래스는 자동으로 train에 고정)"""
    combo_imgs, combo_cls = defaultdict(list), defaultdict(set)
    for fn, rec in images.items():
        combo_imgs[combo_of(fn)].append(fn)
        combo_cls[combo_of(fn)] |= {b[0] for b in rec['boxes']}

    train_combos_per_cls = defaultdict(int)
    for cs in combo_cls.values():
        for c in cs:
            train_combos_per_cls[c] += 1

    candidates = sorted(combo_imgs)
    random.Random(seed).shuffle(candidates)
    target, val = round(len(images) * val_ratio), set()
    for combo in candidates:
        if sum(len(combo_imgs[c]) for c in val) >= target:
            break
        if all(train_combos_per_cls[c] >= 2 for c in combo_cls[combo]):
            val.add(combo)
            for c in combo_cls[combo]:
                train_combos_per_cls[c] -= 1

    split = {fn: ('val' if combo_of(fn) in val else 'train') for fn in images}
    return split


def to_yolo_line(yolo_id, x, y, w, h, img_w, img_h):
    return f'{yolo_id} {(x + w / 2) / img_w:.6f} {(y + h / 2) / img_h:.6f} {w / img_w:.6f} {h / img_h:.6f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--splits', default='splits')
    ap.add_argument('--val-ratio', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    data, splits_dir = Path(args.data), Path(args.splits)
    images, names, item_seqs = load_annotations(data / 'train_annotations')

    # 1) 라벨 누락 이미지 제외: 파일명의 약 코드와 박스 클래스가 다르면 제외
    excluded = {}
    for fn, rec in images.items():
        got = {b[0] for b in rec['boxes']}
        if got != expected_codes(fn) or len(rec['boxes']) != len(got):
            excluded[fn] = f'missing={sorted(expected_codes(fn) - got)} extra={sorted(got - expected_codes(fn))} n_box={len(rec["boxes"])}'
        elif any(x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > rec['w'] or y + h > rec['h'] for _, x, y, w, h in rec['boxes']):
            excluded[fn] = 'bbox out of image'
        elif len({tuple(b[1:]) for b in rec['boxes']}) < len(rec['boxes']):
            excluded[fn] = 'duplicate bbox (다른 클래스에 같은 좌표 복사됨)'
        elif not (data / 'train_images' / fn).exists():
            excluded[fn] = 'image file not found'
    kept = {fn: rec for fn, rec in images.items() if fn not in excluded}
    assert len({r['id'] for r in images.values()}) == len(images), '같은 image id를 쓰는 이미지가 있다'

    # 2) 클래스 매핑: category_id 오름차순으로 0부터
    class_ids = sorted(names)
    to_yolo = {cid: i for i, cid in enumerate(class_ids)}

    # 3) 분할
    split = split_combos(kept, args.val_ratio, args.seed)
    train_cls = {b[0] for fn, rec in kept.items() if split[fn] == 'train' for b in rec['boxes']}
    val_cls = {b[0] for fn, rec in kept.items() if split[fn] == 'val' for b in rec['boxes']}
    assert val_cls <= train_cls, f'train에 없는 val 클래스: {val_cls - train_cls}'
    assert len({combo_of(fn) for fn in split if split[fn] == 'val'} & {combo_of(fn) for fn in split if split[fn] == 'train'}) == 0

    # 4) YOLO 라벨 + 이미지 복사
    out = data / 'yolo'
    if out.exists():
        shutil.rmtree(out)  # 이전 결과가 섞이지 않게 매번 생성
    for fn, rec in kept.items():
        s = split[fn]
        (out / 'images' / s).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / s).mkdir(parents=True, exist_ok=True)
        shutil.copy2(data / 'train_images' / fn, out / 'images' / s / fn)
        lines = [to_yolo_line(to_yolo[cid], x, y, w, h, rec['w'], rec['h']) for cid, x, y, w, h in rec['boxes']]
        (out / 'labels' / s / f'{Path(fn).stem}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

        # YOLO 좌표를 다시 픽셀로 바꿨을 때 원본과 0.01px 이내
        for line, (_, x, y, w, h) in zip(lines, rec['boxes']):
            _, cx, cy, nw, nh = map(float, line.split())
            back = ((cx - nw / 2) * rec['w'], (cy - nh / 2) * rec['h'], nw * rec['w'], nh * rec['h'])
            assert all(abs(a - b) < 0.01 for a, b in zip(back, (x, y, w, h))), f'좌표 변환 오차: {fn}'
            assert all(0 <= v <= 1 for v in (cx, cy, nw, nh)), f'0~1 범위 밖: {fn}'

    names_yaml = '\n'.join(f'  {to_yolo[cid]}: "{names[cid]}"' for cid in class_ids)
    (out / 'data.yaml').write_text(
        f'path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names_yaml}\n', encoding='utf-8')

    # 평가용(src/s04_evaluation/evaluate.py) 정제 COCO: --ann data/coco_clean --images splits/val_ids.txt
    coco_dir = data / 'coco_clean'
    if coco_dir.exists():
        shutil.rmtree(coco_dir)  # evaluate.py가 폴더 안 JSON을 전부 합치므로 annotations.json 하나만 남긴다
    coco_dir.mkdir()
    anns = [{'id': i, 'image_id': rec['id'], 'category_id': cid, 'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0}
            for i, (rec, (cid, x, y, w, h)) in enumerate(((r, b) for r in kept.values() for b in r['boxes']), 1)]
    coco = {'images': [{'id': r['id'], 'file_name': fn, 'width': r['w'], 'height': r['h']} for fn, r in kept.items()],
            'annotations': anns, 'categories': [{'id': cid, 'name': names[cid]} for cid in class_ids]}
    (coco_dir / 'annotations.json').write_text(json.dumps(coco, ensure_ascii=False), encoding='utf-8')

    # 5) 팀 공유용 파일
    splits_dir.mkdir(exist_ok=True)
    with open(splits_dir / 'class_map.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['yolo_id', 'ssd_label', 'category_id', 'item_seq', 'name'])  # ssd_label: 0번이 배경이라 yolo_id + 1
        w.writerows((to_yolo[cid], to_yolo[cid] + 1, cid, item_seqs[cid], names[cid]) for cid in class_ids)
    for s in ('train', 'val'):
        (splits_dir / f'{s}.txt').write_text('\n'.join(sorted(fn for fn in split if split[fn] == s)) + '\n', encoding='utf-8')
    (splits_dir / 'val_ids.txt').write_text('\n'.join(str(kept[fn]['id']) for fn in sorted(kept) if split[fn] == 'val') + '\n', encoding='utf-8')
    (splits_dir / 'excluded.txt').write_text('\n'.join(f'{fn}\t{why}' for fn, why in sorted(excluded.items())) + '\n', encoding='utf-8')

    n_train = sum(v == 'train' for v in split.values())
    print(f'클래스 {len(class_ids)}종 | 전체 {len(images)}장 → 제외 {len(excluded)}장 | train {n_train}장 / val {len(split) - n_train}장')
    print(f'val 조합 {len({combo_of(fn) for fn in split if split[fn] == "val"})}개, val 클래스 {len(val_cls)}종 (모두 train에 있음)')
    print(f'저장: {out}/, {splits_dir}/')


if __name__ == '__main__':
    main()
