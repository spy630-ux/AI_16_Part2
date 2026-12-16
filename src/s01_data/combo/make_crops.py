"""combo.json의 74종 박스를 PAD 0.08로 잘라 data/combo_crops/K-xxxxxx/*.png 로 저장 (pill_cls --aihub 형식).
usage: python -I make_crops.py <repo> [skip.txt]   skip.txt: 빼야 할 조합 사진 파일명 (test와 겹침)
"""
import json, os, sys
import cv2, numpy as np

R = sys.argv[1]
skip = set(open(sys.argv[2], encoding='utf-8').read().split()) if len(sys.argv) > 2 else set()
PAD = 0.08  # pill_cls.crop과 같은 값
ours = {int(l.split(',')[2]) for l in open(f'{R}/splits/class_map.csv', encoding='utf-8-sig').read().splitlines()[1:]}
ours |= {int(k[2:]) for k in os.listdir(f'{R}/data/ood18_crops_color')}
d = json.load(open(f'{R}/data/combo/combo.json', encoding='utf-8'))
files = {i['id']: i['file_name'] for i in d['images']}
out = f'{R}/data/combo_crops'
n, bad, cur, img = 0, 0, None, None
for a in sorted(d['annotations'], key=lambda a: a['image_id']):
    c, fn = a['category_id'], files[a['image_id']]
    if c not in ours or fn in skip:
        continue
    if a['image_id'] != cur:
        cur, img = a['image_id'], cv2.imdecode(np.fromfile(f'{R}/data/combo/images/{fn}', np.uint8), cv2.IMREAD_COLOR)  # 한글 경로
    H, W = img.shape[:2]
    x, y, w, h = a['bbox']
    x1, y1 = max(0, int(x - w * PAD)), max(0, int(y - h * PAD))
    x2, y2 = min(W, int(x + w + w * PAD)), min(H, int(y + h + h * PAD))
    if x2 - x1 < 8 or y2 - y1 < 8:  # 사진 밖 박스
        bad += 1
        continue
    os.makedirs(f'{out}/K-{c:06d}', exist_ok=True)
    cv2.imencode('.png', img[y1:y2, x1:x2])[1].tofile(f'{out}/K-{c:06d}/{fn[:-4]}_{a["id"]}.png')
    n += 1
print('crop', n, '버린 박스', bad, '종류', len(os.listdir(out)))
