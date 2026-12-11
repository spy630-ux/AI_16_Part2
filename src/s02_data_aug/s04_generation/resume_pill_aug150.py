"""Recover completed AUG150 train output, regenerate validation only.

The interrupted run is read-only. Replay original train geometry to recover
exact source/background identities, comparing every annotation. Reuse the PNG
bytes via hard links (or copies). New validation has a bounded grid fallback.
Run beside the existing make_pill_synthetic_aug150.py and its dependencies.
"""
import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import src.s02_data_aug.s04_generation.make_pill_synthetic_aug150 as old
from src.s02_data_aug.common.make_pill_synthetic_pilot_v1_1 import transform

fallback_events=[]


def val_layout(group, templates, anns, sizes, rng):
    try:
        return old_layout(group,templates,anns,sizes,rng)
    except ValueError as e:
        if 'No safe placement' not in str(e): raise
    # Still use a validation reference only. Independent, nonoverlapping cells
    # keep aspect ratio/ink intact. Only shrink when a real-sized patch cannot fit.
    ref=rng.choice(templates); W,H=ref['width'],ref['height']; n=len(group)
    centers=[(.27,.26),(.73,.26),(.27,.74),(.73,.74)] if n==4 else [(.5,.25),(.27,.73),(.73,.73)]
    rng.shuffle(centers); placed=[];scales=[]
    for (r,im,_),(cx,cy) in zip(group,centers):
        length=float(np.median(sizes[int(r['category_id'])]))*rng.uniform(.90,1.10)
        angle=rng.uniform(-18,18); patch=transform(im,length,angle)
        fit=min(1.,(W*.40-24)/patch.width,(H*.40-24)/patch.height)
        if fit<1:
            length*=fit*.98;patch=transform(im,length,angle)
        x=round(cx*W-patch.width/2);y=round(cy*H-patch.height/2);box=(x,y,patch.width,patch.height)
        old.require(12<=x and 12<=y and x+patch.width<=W-12 and y+patch.height<=H-12 and not any(old.overlaps(box,p[4]) for p in placed),'Unsafe fallback placement')
        placed.append((r,patch,angle,length,box));scales.append(fit)
    fallback_events.append({'reference_id':ref['id'],'source_ids':[r['id'] for r,_,_ in group],'scale_factors':scales})
    print(f'VAL FALLBACK: safe grid, {n} objects, min scale={min(scales):.3f}',flush=True)
    return ref,placed


old_layout=old.layout


def recover_train(root, previous, out, groups, coco, pool, cache, seed, iid, aid, real_hashes):
    saved=old.read_json(previous/'data/splits/train.json'); images=saved['images']; annotations=saved['annotations']
    old.require(len(images)==len(groups)==1996 and len(annotations)==6720 and saved['categories']==coco['categories'],'Incomplete or incompatible previous train')
    old.require(len({i['id'] for i in images})==1996 and len({a['id'] for a in annotations})==6720,'Duplicate saved IDs')
    old.require(Counter(a['category_id'] for a in annotations)==Counter({c['id']:120 for c in coco['categories']}),'Previous train quota mismatch')
    anns=defaultdict(list);sizes=defaultdict(list)
    for a in coco['annotations']:
        anns[a['image_id']].append(a);sizes[a['category_id']].append(max(a['bbox'][2:]))
    for (s,c),rs in pool.items():
        if s=='train' and not sizes[c]:sizes[c]=[max(cache[r['id']].size) for r in rs]
    templates={n:[i for i in coco['images'] if len(anns[i['id']])==n] for n in (3,4)}
    saved_anns=defaultdict(list)
    for a in annotations:saved_anns[a['image_id']].append(a)
    rng=random.Random(seed);bad=set();use=Counter();checked={};prov=[];bgqc=[]
    # Background safety checks in reconstruct_background are deterministic and
    # precede random grain generation; cache the validity per original ref.
    # Replaying the original layout RNG restores the exact source reference.
    for idx,(group,image) in enumerate(zip(groups,images),1):
        loaded=[(r,cache[r['id']],False) for r in group]
        for attempt in range(20):
            avail=[i for i in templates[len(group)] if i['id'] not in bad]
            old.require(avail,'No original train background')
            m=min(use[i['id']] for i in avail);least=[i for i in avail if use[i['id']]<=m+1]
            try:ref,placed=old_layout(loaded,least,anns,sizes,rng)
            except ValueError:ref,placed=old_layout(loaded,avail,anns,sizes,rng)
            rid=ref['id']
            if rid not in checked:
                p=old.local_path(root/'data/train_images',ref['file_name']);h=old.digest(p)
                old.require(h==real_hashes[ref['file_name']],'Original train background changed')
                with Image.open(p) as f:original=f.convert('RGB')
                try:
                    _,field,metrics=old.reconstruct_background(original,anns[rid],np.random.default_rng(seed+idx*100+attempt));old.estimate_shadow(original,field,anns[rid])
                    checked[rid]=(h,metrics)
                except ValueError:
                    bad.add(rid);continue
            h,metrics=checked[rid];break
        else:raise ValueError('Train replay background retry limit')
        use[rid]+=1;name=f'aug150_train_{idx:04d}.png';image_id=iid+idx-1
        old.require(image['id']==image_id and image['file_name']==name,'Train image order mismatch')
        expected=saved_anns[image_id];old.require(len(expected)==len(group)==len(placed),'Train placement count mismatch')
        for (r,patch,angle,length,box),a in zip(placed,expected):
            old.require(a['id']==aid+len(prov) and a['bbox']==list(box) and a['category_id']==r['category_id'] and a['area']==box[2]*box[3],f'Train replay mismatch: {name}; do not fabricate provenance')
            prov.append({'split':'train','annotation_id':a['id'],'image_id':image_id,'category_id':r['category_id'],'source_id':r['id'],'source_sha256':r['source_sha256'],'source_group':r['family'],'background_sha256':h,'background_image_id':rid,'bbox':a['bbox'],'angle':angle,'length':length})
        source=old.local_path(previous/'data/train_images',name)
        with Image.open(source) as f:
            old.require(f.mode=='RGB' and f.size==(image['width'],image['height']),'Previous image size or mode mismatch');f.load();ph=old.pixels(f)
        dest=out/'data/train_images'/name
        try:os.link(source,dest)
        except OSError:shutil.copyfile(source,dest)
        bgqc.append({'file_name':name,'split':'train','background_sha256':h,'image_pixel_sha256':ph,'source_mask_copy_pixels':metrics['source_mask_copy_pixels'],'interior_copy_pixels':metrics['interior_copy_pixels'],'visual_qc':'PENDING'})
        if idx%50==0 or idx==len(groups):print(f'RECOVER TRAIN {idx}/{len(groups)} (no image regeneration)',flush=True)
    old.require(len(prov)==len(annotations)==6720,'Train recovery count mismatch')
    shutil.copyfile(previous/'data/splits/train.json',out/'data/splits/train.json')
    for p in sorted((previous/'contact_sheets').glob('train_*.jpg')):shutil.copyfile(p,out/'contact_sheets'/p.name)
    return images,annotations,prov,bgqc


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--run-id',default='resume_v1');args=p.parse_args()
    root=Path.cwd();old.require(args.run_id.isascii() and args.run_id.replace('_','').replace('-','').isalnum(),'Bad run ID')
    previous=args.previous.resolve();old.require(old.read_json(previous/'run_status.json')['status']=='IN_PROGRESS_NOT_APPROVED','Expected interrupted run')
    paths=[root/old.REVIEW,*[root/p for p in old.RESERVES]]
    train,val,_,_,_,approved,base,maskdir,hashes=old.inputs(root,old.QC_DIR,paths[0],paths[1:])
    fixed,real,hash_groups=old.real_inventory(root,train,val)
    actual={r['id']:r for r in old.external_inventory(root,maskdir,approved,paths,hash_groups)+real}
    pool,cache,st,families=old.load_pool(root,args.plan,args.review,base,maskdir,actual)
    old.require(all(fixed.get(g,s)==s for g,s in families.items()) and st['input_hashes']==hashes,'Input or split changed')
    classes=sorted(c['id'] for c in train['categories']);seed=st['seed'];groups={s:old.group_schedule(pool,s,classes,seed+(s=='val')) for s in old.QUOTAS}
    out=root/'external_data/synthetic'/f'full_v3_aug150_{args.run_id}';out.mkdir(parents=True,exist_ok=False)
    for sub in ('data/train_images','data/splits','data/coco_clean','splits','contact_sheets'):(out/sub).mkdir(parents=True,exist_ok=False)
    old.write_json(out/'run_status.json',{'status':'IN_PROGRESS_NOT_APPROVED','training_approved':False})
    real_hashes=old.read_json(root/'external_data/synthetic/training_preflight_v3.json')['real_image_sha256']
    iid=max(i['id'] for d in (train,val) for i in d['images'])+1;aid=max(a['id'] for d in (train,val) for a in d['annotations'])+1
    ti,ta,tp,tb=recover_train(root,previous,out,groups['train'],train,pool,cache,seed,iid,aid,real_hashes['train'])
    old.write_json(out/'train_recovery_status.json',{'status':'RECOVERED_GEOMETRY_MATCH','images':len(ti),'objects':len(ta),'previous':str(previous),'train_json_sha256':old.digest(out/'data/splits/train.json')})
    # Save recovered provenance before validation starts for future recovery.
    with (out/'train_provenance.jsonl').open('x',encoding='utf-8') as f:
        for r in tp:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    old.write_csv(out/'train_background_qc.csv',tb)
    old.layout=val_layout
    vi,va,vp,vb=old.generate_split(root,out,'val',groups['val'],val,pool,cache,seed+1,iid+len(ti),aid+len(ta),real_hashes['val'])
    all_p=tp+vp;all_b=tb+vb;all_i=ti+vi;all_a=ta+va
    seen={s:{r[k] for r in all_p if r['split']==s for k in ('source_sha256','background_sha256')} for s in old.QUOTAS};old.require(not seen['train']&seen['val'],'Cross-role source leakage')
    pix={s:{r['image_pixel_sha256'] for r in all_b if r['split']==s} for s in old.QUOTAS};old.require(not pix['train']&pix['val'],'Cross-split output pixel duplication')
    old.require(len({i['id'] for i in all_i})==len(all_i)==2495 and len({a['id'] for a in all_a})==len(all_a)==8400,'Output ID/count mismatch')
    old.require(all(int(r['source_mask_copy_pixels'])==int(r['interior_copy_pixels'])==0 for r in all_b),'Forbidden background pixel copies')
    for s,ims in [('train',ti),('val',vi)]:
        (out/'splits'/f'{s}.txt').write_text(''.join(i['file_name']+'\n' for i in ims),encoding='utf-8')
    (out/'splits/val_ids.txt').write_text(''.join(str(i['id'])+'\n' for i in vi),encoding='utf-8')
    shutil.copyfile(root/'splits/class_map.csv',out/'splits/class_map.csv')
    old.write_json(out/'data/coco_clean/annotations.json',{'images':all_i,'annotations':all_a,'categories':train['categories']})
    old.write_csv(out/'synthetic_visual_qc.csv',[{'file_name':i['file_name'],'image_id':i['id'],'decision':'PENDING','reason':''} for i in all_i])
    with (out/'provenance.jsonl').open('x',encoding='utf-8') as f:
        for r in all_p:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    old.write_csv(out/'background_qc.csv',all_b);old.write_json(out/'val_fallback_events.json',fallback_events)
    old.require(old.digest(root/'data/splits/train.json')==old.TRAIN_HASH and old.digest(root/'data/splits/val.json')==old.VAL_HASH,'Original split changed')
    result={'status':'AUG150_SYNTHETIC_COMPLETE_VISUAL_QC_REQUIRED','train_images':len(ti),'train_objects':len(ta),'val_images':len(vi),'val_objects':len(va),'total_objects':len(all_a),'train_reused':True,'val_fallback_placements':len(fallback_events),'source_hash_overlap':0,'training_approved':False,'output':str(out)}
    old.write_json(out/'run_status.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError) as e:print('AUG150 RESUME BLOCKED:',e,file=sys.stderr);sys.exit(1)
