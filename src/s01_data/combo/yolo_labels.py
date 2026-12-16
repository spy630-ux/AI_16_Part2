"""combo.json -> 탐지기용 YOLO 라벨(클래스 구분 없음) + 학습 목록 train_combo.txt.
파일명의 K-코드 수와 박스 수가 다른 사진은 뺀다 (빠진 박스가 있으면 탐지기에 '알약 아님'을 가르치게 됨).
usage: python -I yolo_labels.py <repo>
"""
import collections, json, os, sys

D = os.path.join(sys.argv[1], 'data', 'combo')
d = json.load(open(os.path.join(D, 'combo.json'), encoding='utf-8'))
by = collections.defaultdict(list)
for a in d['annotations']:
    by[a['image_id']].append(a)
os.makedirs(os.path.join(D, 'labels'), exist_ok=True)
lst, bad = [], 0
for im in d['images']:
    codes = im['file_name'].split('_')[0].split('-')[1:]  # K-000250-000573-... -> 알약 4개
    anns = by[im['id']]
    if len(anns) != len(codes):
        bad += 1
        continue
    W, H = im['width'], im['height']
    with open(os.path.join(D, 'labels', im['file_name'][:-4] + '.txt'), 'w') as f:
        for a in anns:
            x, y, w, h = a['bbox']
            f.write(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
    lst.append(os.path.abspath(os.path.join(D, 'images', im['file_name'])).replace('\\', '/'))
open(os.path.join(D, 'train_combo.txt'), 'w', encoding='utf-8').write('\n'.join(lst) + '\n')
print('쓴 사진', len(lst), '박스 수 안 맞아 뺀 사진', bad)
