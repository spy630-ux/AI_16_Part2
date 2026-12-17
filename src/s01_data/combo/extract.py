"""AI Hub 조합(TS/TL 1,3~8) -> data/combo/images + data/combo/combo.json (COCO, category_id = K-코드 숫자).
usage: python -I extract.py <01.데이터 폴더> <repo>
TS_2/TL_2(대회 금지)는 이름에 '_2_'가 있으면 멈춘다. _index.png(목록용 사진)는 버린다.
"""
import json, os, sys, zipfile

src, repo = sys.argv[1:3]
lab_dir = os.path.join(src, '1.Training', '라벨링데이터', '경구약제조합 5000종')
img_dir = os.path.join(src, '1.Training', '원천데이터', '경구약제조합 5000종')
out = os.path.join(repo, 'data', 'combo')
os.makedirs(os.path.join(out, 'images'), exist_ok=True)

images, anns, empty, bad = {}, [], 0, 0
for z in sorted(os.listdir(lab_dir)):
    assert '_2_' not in z, f'금지 파일: {z}'
    zf = zipfile.ZipFile(os.path.join(lab_dir, z))
    for n in zf.namelist():
        if not n.endswith('.json'):
            continue
        try:
            d = json.loads(zf.read(n))
        except ValueError:
            bad += 1
            continue
        im = d['images'][0]
        fn = os.path.basename(im['file_name'])
        if fn not in images:
            images[fn] = {'id': len(images) + 1, 'file_name': fn, 'width': im['width'], 'height': im['height'], 'src': z}
        cat = int(im['drug_N'].split('-')[1])
        for a in d['annotations']:
            if len(a.get('bbox') or []) != 4:
                empty += 1
                continue
            x, y, w, h = a['bbox']
            if w > 0 and h > 0:
                anns.append({'id': len(anns) + 1, 'image_id': images[fn]['id'], 'category_id': cat,
                             'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0})

done = 0
for z in sorted(os.listdir(img_dir)):
    assert '_2_' not in z, f'금지 파일: {z}'
    zf = zipfile.ZipFile(os.path.join(img_dir, z))
    for i in zf.infolist():
        fn = os.path.basename(i.filename)
        if fn in images:
            dst = os.path.join(out, 'images', fn)
            if not os.path.exists(dst):
                with open(dst, 'wb') as f:
                    f.write(zf.read(i))
            done += 1
    print(z, '누적', done, flush=True)

have = set(os.listdir(os.path.join(out, 'images')))
keep = {v['id'] for k, v in images.items() if k in have}
coco = {'images': [v for v in images.values() if v['id'] in keep],
        'annotations': [a for a in anns if a['image_id'] in keep],
        'categories': [{'id': c, 'name': f'K-{c:06d}'} for c in sorted({a['category_id'] for a in anns})]}
json.dump(coco, open(os.path.join(out, 'combo.json'), 'w', encoding='utf-8'), ensure_ascii=False)
print('사진', len(coco['images']), '박스', len(coco['annotations']), '라벨만 있고 사진 없음', len(images) - len(keep), '빈 박스', empty, '깨진 json', bad)
