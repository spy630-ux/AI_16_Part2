"""DATA V3 AUG150 stage 2. Generate 120 train / 30 val objects per class.

Run prepare_pill_aug150.py --prepare first. Supply the completed additional
mask review (if needed). Original real benchmark is not merged into the new
exact-quota synthetic split. No automatic training approval or upload.
"""
import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.s02_data_aug.s04_generation.prepare_pill_aug150 import (QUOTAS, REVIEW, RESERVES, PREFLIGHT_SHA,
                                 real_inventory, external_inventory)
from src.s02_data_aug.s04_generation.make_pill_synthetic_full_v3 import inputs, QC_DIR, TRAIN_HASH, VAL_HASH
from src.s02_data_aug.s03_quality_control.prepare_full_mask_qc import (require, digest, pixels, read_json, jsonl,
                                  csv_rows, read_mask, write_csv, write_json)
from src.s02_data_aug.common.make_pill_synthetic_pilot_v1_1 import local_path, layout, overlaps
from src.s02_data_aug.common.make_pill_synthetic_pilot_v3 import (reconstruct_background, estimate_shadow,
                                         improve_matte, shadow_layer)


def load_pool(root, plan, review, base, maskdir, actual):
    st=read_json(plan/'run_status.json'); rows=jsonl(plan/'planned_sources.jsonl')
    require(st['plan_sha256']==digest(plan/'planned_sources.jsonl'),'Plan changed')
    require(len(rows)==len({r['id'] for r in rows}),'Duplicate planned source')
    additional={r['id']:r for r in rows if r['kind']!='APPROVED'}
    decisions={}
    if additional:
        require(review is not None,'Additional mask review is required')
        template=plan/'additional_mask_review.csv'
        require(st.get('additional_review_template_sha256')==digest(template),'Additional QC template changed')
        original={r['id']:r for r in csv_rows(template)}
        submitted=csv_rows(review);decisions={r['id']:r for r in submitted}
        require(len(submitted)==len(decisions)==len(original)==len(additional) and set(decisions)==set(original)==set(additional),'QC population mismatch')
        for i,r in decisions.items():
            require(all(r[k]==original[i][k] for k in ('crop_id','category_id','split','page','rgba_pixel_sha256')),'QC identity/hash changed: '+i)
            require(r['decision'] in ('APPROVE','HOLD','CONDITIONAL') and r['reason'].strip(),'Incomplete QC: '+i)
            require(original[i]['decision']!='HOLD' or r['decision']=='HOLD','Failed SAM mask cannot be approved')
    pool=defaultdict(list); families={}; source_hashes={}; cache={}
    for r in rows:
        i=r['id']; s=r['split']; require(s in QUOTAS,'Bad split')
        independent=actual[i].copy(); independent.pop('split',None)
        require(independent=={k:v for k,v in r.items() if k!='split'},'Plan source identity differs: '+i)
        require(families.setdefault(tuple(r['family']),s)==s and source_hashes.setdefault(r['source_sha256'],s)==s,'Source leakage in plan')
        if r['kind']=='APPROVED':
            _,im=read_mask(base,maskdir,r['mask_record'])
        elif decisions[i]['decision']=='APPROVE':
            with Image.open(plan/'rgba'/f'{i}.png') as f:
                require(f.mode=='RGBA','Expected RGBA'); im=f.copy()
            require(pixels(im)==decisions[i]['rgba_pixel_sha256'],'New mask changed: '+i)
            require(im.getchannel('A').getbbox() is not None,'Empty mask')
        else:continue
        box=im.getchannel('A').getbbox(); require(box is not None,'Empty matte')
        cache[i]=im.crop(box);pool[s,r['category_id']].append(r)
    return pool,cache,st,families


def group_schedule(pool,split,classes,seed):
    rng=random.Random(seed); quota=QUOTAS[split]; total=quota*len(classes)
    n4=min(range(total//4+1),key=lambda n:abs(n/(max(1,(total-n)//3))-.367) if (total-4*n)%3==0 else float('inf'))
    require((total-4*n4)%3==0,'Invalid object schedule')
    lengths=[4]*n4+[3]*((total-4*n4)//3);rng.shuffle(lengths)
    pending={c:quota for c in classes};cycles={};used=Counter();groups=[]
    for n in lengths:
        cats=sorted((c for c in classes if pending[c]),key=lambda c:(-pending[c],rng.random()))[:n]
        require(len(cats)==n,'Class schedule failure');group=[]
        for c in cats:
            require(pool[split,c],f'No approved mask: {split}/{c}')
            if not cycles.get(c):
                cycles[c]=list(pool[split,c]);rng.shuffle(cycles[c]);cycles[c].sort(key=lambda r:used[r['id']],reverse=True)
            r=cycles[c].pop();used[r['id']]+=1;group.append(r);pending[c]-=1
        groups.append(group)
    require(not any(pending.values()) and sum(map(len,groups))==total,'Output quota mismatch')
    return groups


def generate_split(root,out,split,groups,coco,pool,cache,seed,next_i,next_a,real_hashes):
    rng=random.Random(seed);anns=defaultdict(list);sizes=defaultdict(list)
    for a in coco['annotations']:
        anns[a['image_id']].append(a);sizes[a['category_id']].append(max(a['bbox'][2:]))
    for (s,c),rs in pool.items():
        if s==split and not sizes[c]:
            sizes[c]=[max(cache[r['id']].size) for r in rs]
    templates={n:[i for i in coco['images'] if len(anns[i['id']])==n] for n in (3,4)}
    require(all(templates.values()),f'No same-split background layout: {split}')
    images=[]; annotations=[]; provenance=[]; bgqc=[];bad=set();use=Counter();tiles=[]
    for idx,group in enumerate(groups,1):
        loaded=[(r,cache[r['id']],False) for r in group]
        for attempt in range(20):
            avail=[i for i in templates[len(group)] if i['id'] not in bad]
            require(avail,f'No usable {split} background')
            m=min(use[i['id']] for i in avail);least=[i for i in avail if use[i['id']]<=m+1]
            try:ref,placed=layout(loaded,least,anns,sizes,rng)
            except ValueError:ref,placed=layout(loaded,avail,anns,sizes,rng)
            p=local_path(root/'data/train_images',ref['file_name']);h=digest(p)
            require(h==real_hashes[ref['file_name']],'Background source changed')
            with Image.open(p) as f:original=f.convert('RGB')
            try:
                bg,field,metrics=reconstruct_background(original,anns[ref['id']],np.random.default_rng(seed+idx*100+attempt))
                direction,strength,_,_=estimate_shadow(original,field,anns[ref['id']]);break
            except ValueError as e:
                bad.add(ref['id']);print(f'SKIP {split} background {ref["id"]}: {e}',flush=True)
        else:raise ValueError('Background retry limit')
        use[ref['id']]+=1; iid=next_i+idx-1; name=f'aug150_{split}_{idx:04d}.png'
        matte=[];boxes=[]
        for r,patch,angle,length,box in placed:
            refined=improve_matte(patch);x,y,w,hb=box
            require(refined.getchannel('A').getbbox()==(0,0,w,hb) and 0<=x<x+w<=bg.width and 0<=y<y+hb<=bg.height and not any(overlaps(box,b,0) for b in boxes),'Invalid bbox')
            boxes.append(box);matte.append((r,refined,angle,length,box))
        require(len(matte)==len(group),'Missing placement')
        composite=bg.convert('RGBA');composite.alpha_composite(shadow_layer(bg.size,[(im,b) for _,im,_,_,b in matte],direction,strength))
        for r,patch,angle,length,(x,y,w,hb) in matte:
            composite.alpha_composite(patch,(x,y));aid=next_a+len(annotations)
            a={'id':aid,'image_id':iid,'category_id':r['category_id'],'bbox':[x,y,w,hb],'area':w*hb,'iscrowd':0};annotations.append(a)
            provenance.append({'split':split,'annotation_id':aid,'image_id':iid,'category_id':r['category_id'],'source_id':r['id'],'source_sha256':r['source_sha256'],'source_group':r['family'],'background_sha256':h,'background_image_id':ref['id'],'bbox':a['bbox'],'angle':angle,'length':length})
        im=composite.convert('RGB');im.save(out/'data/train_images'/name)
        with Image.open(out/'data/train_images'/name) as f:require(pixels(f)==pixels(im),'Output image write verification failed')
        images.append({'id':iid,'file_name':name,'width':im.width,'height':im.height})
        bgqc.append({'file_name':name,'split':split,'background_sha256':h,'image_pixel_sha256':pixels(im),'source_mask_copy_pixels':metrics['source_mask_copy_pixels'],'interior_copy_pixels':metrics['interior_copy_pixels'],'visual_qc':'PENDING'})
        overlay=im.copy();draw=ImageDraw.Draw(overlay)
        for a in annotations[-len(group):]:
            x,y,w,hb=a['bbox'];draw.rectangle((x,y,x+w-1,y+hb-1),outline='#00ff00',width=3);draw.text((x+3,y+3),str(a['category_id']),fill='white',stroke_width=2,stroke_fill='black')
        tiles.append((im,overlay,name))
        if len(tiles)==8 or idx==len(groups):
            sheet=Image.new('RGB',(600,400*len(tiles)),'#ddd');d=ImageDraw.Draw(sheet)
            for j,(raw,over,label) in enumerate(tiles):
                for k,t in enumerate((raw,over)):sheet.paste(ImageOps.contain(t,(290,370)),(k*300,j*400))
                d.text((3,j*400+375),label,fill='black')
            sheet.save(out/'contact_sheets'/f'{split}_{(idx+7)//8:04d}.jpg',quality=92);tiles=[]
        print(f'SYNTH {split} {idx}/{len(groups)} objects={len(annotations)}',flush=True)
    counts=Counter(a['category_id'] for a in annotations)
    require(len(counts)==56 and set(counts.values())=={QUOTAS[split]},'Bad final counts')
    write_json(out/'data/splits'/f'{split}.json',{'images':images,'annotations':annotations,'categories':coco['categories']})
    return images,annotations,provenance,bgqc


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--review',type=Path);ap.add_argument('--run-id',default='v1');ap.add_argument('--generate',action='store_true');args=ap.parse_args()
    root=Path.cwd(); require(args.run_id.isascii() and args.run_id.replace('_','').replace('-','').isalnum(),'Invalid run ID')
    paths=[root/REVIEW,*[root/p for p in RESERVES]]
    train,val,_,_,_,approved,base,maskdir,hashes=inputs(root,QC_DIR,paths[0],paths[1:])
    fixed,real,hash_groups=real_inventory(root,train,val)
    actual={r['id']:r for r in external_inventory(root,maskdir,approved,paths,hash_groups)+real}
    pool,cache,st,families=load_pool(root,args.plan,args.review,base,maskdir,actual)
    require(all(fixed.get(g,s)==s for g,s in families.items()),'Original group split violated')
    require(st['input_hashes']==hashes,'Old input hashes changed')
    classes=sorted(c['id'] for c in train['categories']);seed=st['seed']
    groups={s:group_schedule(pool,s,classes,seed+(s=='val')) for s in QUOTAS}
    print(json.dumps({'status':'AUG150_GENERATION_PLAN_PASS','image_counts':{s:len(g) for s,g in groups.items()},'object_counts':{s:sum(map(len,g)) for s,g in groups.items()},'approved_masks':{s:sum(len(pool[s,c]) for c in classes) for s in QUOTAS},'training_approved':False},indent=2),flush=True)
    if not args.generate:return
    out=root/'external_data'/'synthetic'/f'full_v3_aug150_{args.run_id}'
    out.mkdir(parents=True,exist_ok=False)
    for sub in ('data/train_images','data/splits','data/coco_clean','splits','contact_sheets'):(out/sub).mkdir(parents=True,exist_ok=False)
    write_json(out/'run_status.json',{'status':'IN_PROGRESS_NOT_APPROVED','training_approved':False})
    pre=read_json(root/'external_data/synthetic/training_preflight_v3.json'); real_hashes=pre['real_image_sha256']
    iid=max(i['id'] for d in (train,val) for i in d['images'])+1;aid=max(a['id'] for d in (train,val) for a in d['annotations'])+1
    all_prov=[];all_bg=[];stats={};all_images=[];all_annotations=[]
    for s,coco in [('train',train),('val',val)]:
        i,a,p,b=generate_split(root,out,s,groups[s],coco,pool,cache,seed+(s=='val'),iid,aid,real_hashes[s]);iid+=len(i);aid+=len(a);all_prov.extend(p);all_bg.extend(b);all_images.extend(i);all_annotations.extend(a);stats[s]={'images':len(i),'objects':len(a),'classes':56,'unique_source_images':len({r['source_sha256'] for r in p})}
        (out/'splits'/f'{s}.txt').write_text(''.join(x['file_name']+'\n' for x in i),encoding='utf-8')
        if s=='val':(out/'splits/val_ids.txt').write_text(''.join(str(x['id'])+'\n' for x in i),encoding='utf-8')
    for k in ('source_sha256','background_sha256'):
        seen={s:{r[k] for r in all_prov if r['split']==s} for s in QUOTAS};require(not seen['train']&seen['val'],f'Cross-split {k}')
    # Check source and background together, not just each role separately.
    seen={s:{r[k] for r in all_prov if r['split']==s for k in ('source_sha256','background_sha256')} for s in QUOTAS};require(not seen['train']&seen['val'],'Cross-role source leakage')
    pix={s:{r['image_pixel_sha256'] for r in all_bg if r['split']==s} for s in QUOTAS}; require(not pix['train']&pix['val'],'Duplicate output pixels across splits')
    require(len({i['id'] for i in all_images})==len(all_images) and len({a['id'] for a in all_annotations})==len(all_annotations)==8400,'Output IDs/counts mismatch')
    require(all(int(r['source_mask_copy_pixels'])==int(r['interior_copy_pixels'])==0 for r in all_bg),'Background contains forbidden pixel copy')
    shutil.copyfile(root/'splits/class_map.csv',out/'splits/class_map.csv')
    write_json(out/'data/coco_clean/annotations.json',{'images':all_images,'annotations':all_annotations,'categories':train['categories']})
    write_csv(out/'synthetic_visual_qc.csv',[{'file_name':i['file_name'],'image_id':i['id'],'decision':'PENDING','reason':''} for i in all_images])
    with (out/'provenance.jsonl').open('x',encoding='utf-8') as f:
        for r in all_prov:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write_csv(out/'background_qc.csv',all_bg)
    require(digest(root/'data/splits/train.json')==TRAIN_HASH and digest(root/'data/splits/val.json')==VAL_HASH,'Original split changed')
    require(st['plan_sha256']==digest(args.plan/'planned_sources.jsonl'),'Plan changed during generation')
    result={'status':'AUG150_SYNTHETIC_COMPLETE_VISUAL_QC_REQUIRED','split_stats':stats,'total_objects':8400,'original_real_data_included':False,'original_train_val_unchanged':True,'source_hash_overlap':0,'plan_sha256':st['plan_sha256'],'old_input_hashes':hashes,'additional_review_sha256':digest(args.review) if args.review else None,'training_approved':False,'output':str(out)}
    write_json(out/'run_status.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError) as e:print('AUG150 BLOCKED:',e,file=sys.stderr);sys.exit(1)
