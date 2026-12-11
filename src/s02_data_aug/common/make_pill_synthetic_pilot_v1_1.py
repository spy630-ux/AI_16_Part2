"""Stage 7: 20-image, 67-object synthetic pilot. Run from repository root.

Requires numpy, Pillow, scipy (already installed in .venv_pill_sam).
Only APPROVE masks from the contact-sheet pilot review are eligible. No training
approval is conferred. No original image, annotation, split or mask is modified.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def write_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pixel_hash(im):
    return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()


def local_path(base, name):
    p = (base / name).resolve()
    require(p.is_relative_to(base.resolve()), f'Unsafe input path: {name}')
    return p


def load_inputs(root):
    split = root/'data/splits'
    train, val = (read_json(split/f'{s}.json') for s in ('train','val'))
    require((len(train['images']), len(train['annotations']), len(val['images']), len(val['annotations'])) == (196,660,34,105), 'Not expected DATA-V2 split')
    # Canonical JSON hashes of verified DATA-V2 files. The current validation
    # file differs from the earlier copy only in annotation IDs, not labels.
    expected = {
        'train': '8c359ad436cea4c7632e113aa052019e7f2e912f4623fd23a0bea71c36c6518d',
        'val': '5180cf97cdbacaddf987f4be6025dbc014c4f1c6a571a5c34509794fc61d55e5',
    }
    for s, obj in [('train',train),('val',val)]:
        actual = hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')).hexdigest()
        require(actual == expected[s], f'{s} DATA-V2 checksum mismatch: {actual}')
    ti, vi = ({i['id'] for i in x['images']} for x in (train,val))
    require(len(ti)==196 and len(vi)==34 and not ti & vi, 'Overlapping/duplicate image IDs')
    tn, vn = ({i['file_name'].lower() for i in x['images']} for x in (train,val))
    require(len(tn)==196 and len(vn)==34 and not tn & vn, 'Overlapping/duplicate filenames')
    require(not {n.split('_')[0] for n in tn} & {n.split('_')[0] for n in vn}, 'Overlapping train/val combinations')
    categories = {int(c['id']) for c in train['categories']}
    require(len(categories)==56 and categories=={int(c['id']) for c in val['categories']}, 'Category mismatch')
    # DATA-V2 annotation IDs are unique within each split, not across splits.
    for obj, ids in ((train,ti),(val,vi)):
        require(len({a['id'] for a in obj['annotations']})==len(obj['annotations']) and all(a['image_id'] in ids for a in obj['annotations']), 'Invalid annotation IDs within split')
    anns, sizes = defaultdict(list), defaultdict(list)
    for im in train['images']:
        require((im['width'],im['height'])==(976,1280),'Unexpected image dimensions')
    for a in train['annotations']:
        x,y,w,h = a['bbox']; c = int(a['category_id'])
        require(a['image_id'] in ti and c in categories and 0<=x<x+w<=976 and 0<=y<y+h<=1280,'Invalid train annotation')
        anns[a['image_id']].append(a)
        sizes[c].append(max(w,h))
    require(Counter(len(anns[i]) for i in ti)=={3:124,4:72},'Unexpected train object count distribution')
    maskdir = root/'external_data/crops/target40_sample_v1_sam_all_v2'
    manifest = [json.loads(line) for line in (maskdir/'mask_manifest.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    with (maskdir/'mask_visual_qc_sam_v2_review.csv').open(encoding='utf-8-sig',newline='') as f:
        review = list(csv.DictReader(f))
    require(len(manifest)==len(review)==162,'Expected 162 reviewed masks')
    byid = {r['crop_id']:r for r in manifest}
    require(len(byid)==162 and {r['crop_id'] for r in review}==set(byid) and len({r['crop_id'] for r in review})==162,'Review and manifest mismatch')
    require(Counter(r['decision'] for r in review)=={'APPROVE':136,'CONDITIONAL':22,'HOLD':4},'Unexpected review decisions')
    pool = defaultdict(list)
    for q in review:
        r = byid[q['crop_id']]; c=int(r['category_id'])
        require(c in categories and c==int(q['category_id']) and q['rgba_pixel_sha256']==r['rgba_pixel_sha256'] and q['review_scope']=='CONTACT_SHEET_PILOT_ONLY_NOT_TRAINING_APPROVAL','Review provenance mismatch')
        if q['decision']!='APPROVE': continue
        require(r['source_split']=='train' and r['status'] in ('REVIEW_PRIORITY','PENDING_QC') and r['image_archive'] in {f'TS_{i}_조합.zip' for i in (1,3,4,6,8)} and r['label_archive'] in {f'TL_{i}_조합.zip' for i in (1,3,4,5,6,7,8)}, 'Unexpected source')
        with Image.open(local_path(maskdir,r['mask_path'])) as f: im=f.convert('RGBA')
        require(pixel_hash(im)==r['rgba_pixel_sha256'],f'RGBA changed: {r["crop_id"]}')
        alpha=im.getchannel('A'); box=alpha.getbbox()
        require(box is not None and set(np.unique(np.asarray(alpha)))=={0,255},f'Invalid binary mask: {r["crop_id"]}')
        pool[c].append((r,im.crop(box),'Visually similar' in q['notes']))
    require(sum(map(len,pool.values()))==136 and len(pool)==47,'Unexpected approved pool')
    return train,val,anns,sizes,pool,maskdir


def choose_groups(pool,sizes,rng):
    # Broad class coverage before repeats; rare classes win ties. No crop is reused.
    groups=[]; used=Counter(); sources=set(); plan=[3]*13+[4]*7; rng.shuffle(plan)
    for n in plan:
        group=[]; cats=set()
        for _ in range(n):
            candidates=[c for c in pool if c not in cats and any(r['source_sha256'] not in sources for r,_,_ in pool[c])]
            require(candidates,'Insufficient independent crop sources')
            c=min(candidates,key=lambda c:(used[c],len(sizes[c]),rng.random()))
            choices=[v for v in pool[c] if v[0]['source_sha256'] not in sources]
            item=min(choices,key=lambda v:(v[2],rng.random()))
            pool[c].remove(item); sources.add(item[0]['source_sha256']); cats.add(c); used[c]+=1
            group.append(item)
        groups.append(group)
    return groups


def transform(im, length, angle):
    # Pillow uses premultiplied alpha for RGBA resampling. Keep aspect and imprint.
    scale=length/max(im.size)
    im=im.resize(tuple(max(1,round(v*scale)) for v in im.size),Image.Resampling.LANCZOS)
    im=im.rotate(angle,Image.Resampling.BICUBIC,expand=True)
    # Suppress near-invisible interpolation ringing before bounding-box creation.
    im.putalpha(im.getchannel('A').point(lambda v: v if v>=12 else 0))
    box=im.getchannel('A').getbbox(); require(box is not None,'Empty transformed mask')
    im=im.crop(box)
    return im


def overlaps(a,b,gap=12):
    x,y,w,h=a; X,Y,W,H=b
    return x<X+W+gap and X<x+w+gap and y<Y+H+gap and Y<y+h+gap


def layout(group, templates, anns, sizes, rng):
    # Fit class-specific size to real train layouts; never clip or overlap.
    for attempt in range(400):
        template=rng.choice(templates)
        slots=sorted(anns[template['id']],key=lambda a:max(a['bbox'][2:]),reverse=True)
        patches=[]
        for r,im,_ in group:
            med=float(np.median(sizes[int(r['category_id'])])); length=med*rng.uniform(.90,1.10); angle=rng.uniform(-18,18)
            patch=transform(im,length,angle); patches.append((r,patch,angle,length))
        patches.sort(key=lambda p:max(p[1].size),reverse=True)
        placed=[]; bounds=[]; W,H=template['width'],template['height']
        for (r,im,angle,length),s in zip(patches,slots):
            x,y,w,h=s['bbox']; pw,ph=im.size
            cx=x+w/2+rng.uniform(-24,24); cy=y+h/2+rng.uniform(-30,30)
            left,top=round(cx-pw/2),round(cy-ph/2); box=(left,top,pw,ph)
            if not (12<=left and 12<=top and left+pw<=W-12 and top+ph<=H-12) or any(overlaps(box,b) for b in bounds): break
            bounds.append(box); placed.append((r,im,angle,length,box))
        if len(placed)==len(group): return template,placed
    raise ValueError('No safe placement for group; pilot stopped without training approval')


def background(im, annotations, rng):
    # Estimate only background statistics from real TRAIN pixels outside expanded
    # annotation boxes. No source image patches or source pills are copied.
    a=np.asarray(im.convert('RGB'),dtype=np.float32); H,W=a.shape[:2]
    yy,xx=np.mgrid[0:H:8,0:W:8]; keep=np.ones(yy.shape,bool)
    for item in annotations:
        x,y,w,h=item['bbox']; pad=max(28,.12*max(w,h))
        keep &= ~((xx>=x-pad)&(xx<=x+w+pad)&(yy>=y-pad)&(yy<=y+h+pad))
    require(keep.sum()>1000,'Insufficient safe background pixels')
    def features(x,y):
        return np.stack((np.ones_like(x),x,y,x*x,x*y,y*y),axis=-1)
    X=features(xx[keep]/W*2-1,yy[keep]/H*2-1); Y=a[yy[keep],xx[keep]]
    good=np.ones(len(Y),bool)
    for _ in range(4):
        coef=np.linalg.lstsq(X[good],Y[good],rcond=None)[0]
        res=Y-X@coef; d=np.linalg.norm(res,axis=1); lim=max(8, float(np.quantile(d[good],.90)))
        new=d<=lim
        if new.sum()<1000: break
        good=new
    coef=np.linalg.lstsq(X[good],Y[good],rcond=None)[0]
    residual=Y[good]-X[good]@coef; sigma=float(np.clip(np.median(np.abs(residual))*1.4826,0.5,7))
    gy,gx=np.mgrid[0:H,0:W]; model=features(gx/W*2-1,gy/H*2-1)@coef
    # Limit extrapolation and introduce mild neutral texture, without copying pixels.
    low,high=np.quantile(Y[good],[.01,.99],axis=0)
    model=np.clip(model,low-5,high+5)
    noise=rng.normal(0,sigma,(H,W,1)); model+=noise
    return Image.fromarray(np.uint8(np.clip(model,0,255)),'RGB'),sigma


def contact_sheet(path, tiles):
    tw,th=264,360; canvas=Image.new('RGB',(tw*3,th*len(tiles)), '#dadada'); d=ImageDraw.Draw(canvas)
    for row,(ref,synthetic,overlay,label) in enumerate(tiles):
        for col,(im,name) in enumerate(zip((ref,synthetic,overlay),('TRAIN reference','Synthetic','BBox / class ID'))):
            t=ImageOps.contain(im,(tw-12,th-32)); x=col*tw+(tw-t.width)//2; y=row*th+3
            canvas.paste(t,(x,y)); d.text((col*tw+6,row*th+th-28),name,fill='black')
        d.text((6,row*th+th-14),label,fill='black')
    canvas.save(path,quality=93)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    root=args.root.resolve(); rng=random.Random(args.seed); nrng=np.random.default_rng(args.seed)
    split=root/'data/splits'; original={s:digest(split/f'{s}.json') for s in ('train','val')}
    train,val,anns,sizes,pool,maskdir=load_inputs(root)
    groups=choose_groups(pool,sizes,rng); out=root/'external_data/synthetic/pilot_v1'
    require(not out.exists(),f'Output already exists: {out}; do not overwrite')
    (out/'images').mkdir(parents=True); (out/'contact_sheets').mkdir()
    write_json(out/'run_status.json',{'status':'IN_PROGRESS_NOT_APPROVED','training_approved':False})
    templates={n:[i for i in train['images'] if len(anns[i['id']])==n] for n in (3,4)}
    next_image=max(i['id'] for i in train['images']+val['images'])+1
    next_ann=max(a['id'] for a in train['annotations']+val['annotations'])+1
    images=[]; annotations=[]; provenance=[]; tiles=[]; counts=Counter()
    for idx,group in enumerate(groups,1):
        ref,placed=layout(group,templates[len(group)],anns,sizes,rng); W,H=ref['width'],ref['height']
        with Image.open(local_path(root/'data/train_images',ref['file_name'])) as f: original_im=f.convert('RGB')
        require(original_im.size==(W,H),'Reference image size mismatch')
        bg,sigma=background(original_im,anns[ref['id']],nrng); synthetic=bg.convert('RGBA')
        # Subtle local contact shadows; a heuristic, subject to visual QC.
        shadow=Image.new('L',(W,H),0)
        for r,im,angle,length,(x,y,w,h) in placed:
            a=im.getchannel('A').point(lambda v:round(v*.17)); shadow.paste(a,(x+3,y+5))
        shadow=shadow.filter(ImageFilter.GaussianBlur(4)); shade=Image.new('RGBA',(W,H),(0,0,0,0)); shade.putalpha(shadow); synthetic.alpha_composite(shade)
        iid=next_image+idx-1; name=f'synth_pilot_{idx:03}.png'; images.append({'id':iid,'file_name':name,'width':W,'height':H})
        for r,im,angle,length,(x,y,w,h) in placed:
            synthetic.alpha_composite(im,(x,y)); c=int(r['category_id']); counts[c]+=1
            # COCO object detection bbox covers all non-zero transformed alpha.
            a=im.getchannel('A'); require(a.getbbox()==(0,0,w,h),'Non-tight transformed alpha bbox')
            aid=next_ann+len(annotations); annotations.append({'id':aid,'image_id':iid,'category_id':c,'bbox':[x,y,w,h],'area':w*h,'iscrowd':0})
            provenance.append({'annotation_id':aid,'image_id':iid,'category_id':c,'crop_id':r['crop_id'],'source_sha256':r['source_sha256'],'rgba_pixel_sha256':r['rgba_pixel_sha256'],'reference_train_image_id':ref['id'],'reference_train_file':ref['file_name'],'angle_deg':angle,'target_longest_side':length,'bbox':[x,y,w,h],'decision':'APPROVE_PILOT_ONLY'})
        synthetic=synthetic.convert('RGB'); synthetic.save(out/'images'/name)
        overlay=synthetic.copy(); d=ImageDraw.Draw(overlay)
        for a in annotations[-len(group):]:
            x,y,w,h=a['bbox']; d.rectangle((x,y,x+w-1,y+h-1),outline='#00ff00',width=3); d.text((x+4,y+4),str(a['category_id']),fill='white',stroke_width=2,stroke_fill='black')
        tiles.append((original_im,synthetic,overlay,f'{idx:03} | {len(group)} objects | ref {ref["id"]}'))
        if len(tiles)==4:
            contact_sheet(out/'contact_sheets'/f'page_{(idx+3)//4:03}.jpg',tiles); tiles=[]
        print(f'SYNTH {idx:02}/20: {len(group)} objects | train reference {ref["id"]} | noise={sigma:.2f}',flush=True)
    require(len(images)==20 and len(annotations)==67 and len({r['crop_id'] for r in provenance})==67 and len({r['source_sha256'] for r in provenance})==67,'Unexpected pilot counts')
    require(Counter(Counter(a['image_id'] for a in annotations).values())=={3:13,4:7},'Unexpected layout distribution')
    require(original=={s:digest(split/f'{s}.json') for s in ('train','val')},'Original splits changed')
    write_json(out/'annotations.json',{'images':images,'annotations':annotations,'categories':train['categories']})
    with (out/'provenance.jsonl').open('w',encoding='utf-8') as f:
        for r in provenance: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (out/'class_coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['category_id','original_train','pilot_added']); writer.writerows((c,len(sizes[c]),counts[c]) for c in sorted(sizes))
    status={'status':'SYNTHETIC_PILOT_COMPLETE_VISUAL_QC_REQUIRED','images':20,'objects':67,'images_with_3':13,'images_with_4':7,'classes_used':len(counts),'unique_crop_ids':67,'unique_external_source_images':67,'approved_mask_pool':136,'seed':args.seed,'train_val_unchanged':True,'train_val_sha256':original,'review_sha256':digest(maskdir/'mask_visual_qc_sam_v2_review.csv'),'training_approved':False,'output':str(out.relative_to(root))}
    write_json(out/'run_status.json',status); print(json.dumps(status,indent=2)); print('PILOT COMPLETE (visual QC required)')


if __name__=='__main__':
    main()
