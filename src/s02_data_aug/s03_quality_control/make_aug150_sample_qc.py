"""Read-only sampling of a completed AUG150 recovery. Requires Pillow only."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def select(images, anns, provenance, events, classes, seed):
    """Match fallback attempts conservatively by source-ID multiset.

    An event can belong to a rejected background attempt, and source groups
    can recur. Include every matching final Val image, never guess an ID.
    """
    by_group = defaultdict(set)
    for iid, rows in provenance.items():
        if rows[0]['split'] == 'val':
            by_group[tuple(sorted(str(r['source_id']) for r in rows))].add(iid)
    risk, missing = set(), []
    for n, event in enumerate(events, 1):
        key = tuple(sorted(str(v) for v in event['source_ids']))
        hits = by_group.get(key, set())
        if not hits:
            missing.append(n)
        risk.update(hits)
    require(not missing, f'Unmatched fallback event(s): {missing}')
    rng = random.Random(seed)
    selected = {}
    for iid in sorted(risk):
        selected[iid] = 'fallback_candidate'
    for split, count in [('train', 100), ('val', 50)]:
        ids = sorted(i for i, im in images.items() if im['split'] == split)
        candidates = [i for i in ids if i not in selected]
        require(len(candidates) >= count, f'Not enough {split} images')
        for iid in rng.sample(candidates, count):
            selected[iid] = 'random'
        covered = {a['category_id'] for i in selected if images[i]['split'] == split for a in anns[i]}
        while classes - covered:
            remaining = [i for i in ids if i not in selected]
            best = max(remaining, key=lambda i: len({a['category_id'] for a in anns[i]} - covered))
            new = {a['category_id'] for a in anns[best]} - covered
            require(new, f'Class coverage impossible in {split}')
            selected[best] = 'class_coverage'
            covered.update(new)
    return selected, risk


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('external_data/synthetic/full_v3_aug150_resume_v1'))
    ap.add_argument('--output', type=Path, default=Path('aug150_sample_qc'))
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    src, out = args.source.resolve(), args.output.resolve()
    require(src != out and not out.exists(), 'Output already exists; choose a new --output')
    status = read_json(src/'run_status.json')
    require(status['status']=='AUG150_SYNTHETIC_COMPLETE_VISUAL_QC_REQUIRED', 'Expected completed AUG150')
    images, anns, provenance = {}, defaultdict(list), defaultdict(list)
    classes = None
    for split, ni, no, quota in [('train',1996,6720,120),('val',499,1680,30)]:
        data=read_json(src/'data/splits'/f'{split}.json')
        cats={c['id'] for c in data['categories']}
        if classes is None: classes=cats
        require(cats==classes and len(cats)==56, 'Class mismatch')
        require(len(data['images'])==ni and len(data['annotations'])==no, f'{split} count mismatch')
        require(Counter(a['category_id'] for a in data['annotations'])==Counter({c:quota for c in cats}), f'{split} quota mismatch')
        ids={i['id'] for i in data['images']}
        require(len(ids)==ni and not ids.intersection(images), 'Duplicate image IDs')
        for im in data['images']: images[im['id']]={**im,'split':split}
        for a in data['annotations']:
            require(a['image_id'] in ids,'Annotation split mismatch')
            anns[a['image_id']].append(a)
    with (src/'provenance.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            p=json.loads(line); iid=p['image_id']
            require(iid in images and p['split']==images[iid]['split'], 'Provenance split mismatch')
            provenance[iid].append(p)
    for iid in images:
        require(len(anns[iid])==len(provenance[iid]) and len(anns[iid]) in (3,4),'Provenance count mismatch')
        require(Counter(a['id'] for a in anns[iid])==Counter(p['annotation_id'] for p in provenance[iid]),'Provenance ID mismatch')
    events=read_json(src/'val_fallback_events.json')
    require(len(events)==status['val_fallback_placements'],'Fallback count mismatch')
    selected,risk=select(images,anns,provenance,events,classes,args.seed)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; page_counts={}
    # Separate the priority group, then random/coverage Train and Val.
    batches=[('priority',sorted(risk)),('train',sorted(i for i in selected if images[i]['split']=='train')),('val',sorted(i for i in selected if images[i]['split']=='val' and i not in risk))]
    for label, ids in batches:
        page_counts[label]=(len(ids)+5)//6
        for offset in range(0,len(ids),6):
            name=f'{label}_{offset//6+1:03d}.jpg'; chunk=ids[offset:offset+6]
            sheet=Image.new('RGB',(1000,410*len(chunk)+35),'#e5e5e5'); draw=ImageDraw.Draw(sheet)
            draw.text((10,10),f'{name} | ORIGINAL (left) / BBOX (right)',fill='black')
            for j,iid in enumerate(chunk):
                rec=images[iid]; folder=src/'data/train_images'; filename=rec['file_name']
                p=(folder/filename).resolve(); require(p.is_relative_to(folder.resolve()),'Unsafe image path')
                with Image.open(p) as f:
                    require(f.size==(rec['width'],rec['height']),'Image size mismatch'); raw=f.convert('RGB')
                overlay=raw.copy(); pen=ImageDraw.Draw(overlay)
                for a in anns[iid]:
                    x,y,w,h=a['bbox']; require(0<=x<x+w<=raw.width and 0<=y<y+h<=raw.height,'Invalid bbox')
                    pen.rectangle((x,y,x+w-1,y+h-1),outline='lime',width=max(3,raw.width//300))
                for k,img in enumerate((raw,overlay)):
                    thumb=ImageOps.contain(img,(490,375)); left=k*500+(500-thumb.width)//2; top=35+j*410
                    sheet.paste(thumb,(left,top))
                    if k==1:
                        for a in anns[iid]:
                            x,y,_,_=a['bbox']
                            draw.text((left+int(x*thumb.width/raw.width)+2,top+int(y*thumb.height/raw.height)+2),str(a['category_id']),fill='white',stroke_width=2,stroke_fill='black')
                draw.text((10,35+j*410+378),f'{filename} | {selected[iid]} | classes: '+', '.join(str(a['category_id']) for a in anns[iid]),fill='black')
                rows.append({'page':name,'row':j+1,'file_name':filename,'image_id':iid,'split':rec['split'],'sample_type':selected[iid],'classes':';'.join(str(a['category_id']) for a in anns[iid]),'decision':'PENDING','reason':''})
            sheet.save(out/name,quality=93,subsampling=0)
    with (out/'sample_review.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result={'status':'SAMPLE_QC_REQUIRED','seed':args.seed,'sample_images':len(rows),'fallback_events':len(events),'fallback_candidate_images':len(risk),'random_train':100,'random_val':50,'coverage_extra':sum(v=='class_coverage' for v in selected.values()),'class_coverage_each_split':56,'pages':page_counts,'training_approved':False,'output':str(out)}
    (out/'sample_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
