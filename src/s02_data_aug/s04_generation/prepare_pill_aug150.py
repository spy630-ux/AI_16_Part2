"""DATA V3 AUG150 stage 1: source-group split and targeted mask preparation.

Run in the existing Windows project root beside the V3 scripts. 120/30 are
synthetic output quotas, NOT counts of unique original specimens. The fixed
real train/val groups remain isolated. Existing approved masks are reused;
only a small number of missing/low-diversity masks need additional review.
No dataset is generated or training approved by this stage.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.s02_data_aug.s04_generation.make_pill_synthetic_full_v3 import (inputs, QC_DIR, TRAIN_HASH, VAL_HASH,
                                        index_unique)
from src.s02_data_aug.s03_quality_control.prepare_full_mask_qc import (digest, pixels, read_json, jsonl, csv_rows,
                                  read_mask, require, write_csv, write_json,
                                  CHECKPOINT_SHA)
from src.s02_data_aug.s01_crops.prepare_pill_crops import family, xyxy, crop_rectangle
from src.s02_data_aug.common.make_pill_synthetic_pilot_v1_1 import local_path

PREFLIGHT_SHA = 'f6e245f0deb4dd9249875d94dbd067d098f6dc8c52a1e8f291eea9f58896e217'
REVIEW = 'antigravity_mask_review_completed.csv'
RESERVES = ('antigravity_reserve_review_16688_fixed.csv',
            'antigravity_reserve_review_extra.csv')
QUOTAS = {'train':120, 'val':30}


def real_inventory(root, train, val):
    preflight = root/'external_data/synthetic/training_preflight_v3.json'
    require(digest(preflight) == PREFLIGHT_SHA, 'Prior real-image preflight hash mismatch')
    reference = read_json(preflight)['real_image_sha256']
    fixed, rows, hash_groups = {}, [], {}
    for split, coco in [('train', train), ('val', val)]:
        anns = defaultdict(list)
        for a in coco['annotations']:
            anns[a['image_id']].append(a)
        for im in coco['images']:
            name = im['file_name']
            fam = family(Path(name).stem.casefold())
            require(fixed.setdefault(fam, split) == split, 'Original combination crosses split')
            h = reference[split][name]
            require(hash_groups.setdefault(h, fam) == fam, 'Real hash / group ambiguity')
            objs = anns[im['id']]
            boxes = [xyxy(a, im['width'], im['height']) for a in objs]
            for j,a in enumerate(objs):
                rect = crop_rectangle(boxes[j], boxes[:j]+boxes[j+1:], im['width'], im['height'])
                if rect is None:
                    continue
                rows.append({'id':f'real_{a["id"]}', 'kind':'REAL_PENDING', 'category_id':a['category_id'],
                    'family':list(fam), 'source_sha256':h, 'source_name':name,
                    'source_file':name, 'source_image_id':im['id'], 'source_annotation_id':a['id'],
                    'source_split':split, 'bbox':a['bbox'], 'rect':list(rect),
                    'width':im['width'], 'height':im['height']})
    return fixed, rows, hash_groups


def allocate(rows, fixed, classes, seed=42):
    """Binary assignment of combination groups. Exact output quotas are later
    filled by within-split augmentation. Optimize independent mask diversity
    and approximate 80:20 source balance, not a false exact source ratio."""
    groups = sorted({tuple(r['family']) for r in rows})
    class_ix = {c:i for i,c in enumerate(classes)}
    gi = {g:i for i,g in enumerate(groups)}
    n, k = len(groups), len(classes)
    total = np.zeros((k,n)); approved = np.zeros((k,n))
    for r in rows:
        i,j = class_ix[r['category_id']],gi[tuple(r['family'])]
        total[i,j] += 1
        approved[i,j] += r['kind']=='APPROVED'
    # x=1 for validation; d is absolute deviation from 20% of each class.
    # Additional soft penalties prefer already-approved masks on both sides.
    width = n + 3*k
    A = lil_matrix((5*k,width)); lo = np.full(5*k,-np.inf); hi = np.full(5*k,np.inf)
    cost = np.zeros(width)
    lower = np.zeros(width); upper = np.full(width,np.inf); upper[:n]=1
    integral = np.zeros(width); integral[:n]=1
    for g,s in fixed.items():
        if g in gi:
            lower[gi[g]]=upper[gi[g]]=int(s=='val')
    for i,c in enumerate(classes):
        a,b = total[i],approved[i]; cnt=a.sum(); ap=b.sum()
        A[5*i,:n]=a; lo[5*i]=1; hi[5*i]=cnt-1
        A[5*i+1,:n]=a; A[5*i+1,n+i]=-1; hi[5*i+1]=.2*cnt
        A[5*i+2,:n]=-a; A[5*i+2,n+i]=-1; hi[5*i+2]=-.2*cnt
        A[5*i+3,:n]=b; A[5*i+3,n+k+i]=1; lo[5*i+3]=min(5,ap*.2)
        A[5*i+4,:n]=-b; A[5*i+4,n+2*k+i]=1; lo[5*i+4]=min(12,ap*.8)-ap
        cost[n+i]=1/max(cnt,1)
        cost[n+k+i]=cost[n+2*k+i]=4/max(ap,1)
    result=milp(cost,integrality=integral,bounds=Bounds(lower,upper),
        constraints=LinearConstraint(A.tocsr(),lo,hi),options={'time_limit':60})
    require(result.x is not None, f'Group assignment unavailable: {result.message}')
    assign={g:('val' if result.x[i]>.5 else 'train') for g,i in gi.items()}
    require(all(assign.get(g,s)==s for g,s in fixed.items()), 'Fixed group changed')
    for r in rows:
        r['split']=assign[tuple(r['family'])]
    coverage=Counter((r['split'],r['category_id']) for r in rows)
    require(all(coverage[s,c]>0 for s in QUOTAS for c in classes), 'Missing class in group split')
    for field in ('source_sha256','family'):
        pairs=defaultdict(set)
        for r in rows: pairs[tuple(r[field]) if field=='family' else r[field]].add(r['split'])
        require(all(len(s)==1 for s in pairs.values()),f'{field} crosses split')
    return assign, result.message


def external_inventory(root, maskdir, approved, review_paths, hash_groups):
    decisions={}
    for path in review_paths:
        for r in csv_rows(path):
            require(r['crop_id'] not in decisions,'Duplicate QC decision')
            decisions[r['crop_id']]=r['decision']
    approved_ids={r['crop_id'] for r in approved}
    rows=[]
    for r in jsonl(maskdir/'mask_manifest.jsonl'):
        ident=r['crop_id']
        if r['status']=='MASK_FAILED' or decisions.get(ident) in ('HOLD','CONDITIONAL','PENDING'):
            continue
        require(r['source_split']=='train','Unexpected external input split')
        fam=tuple(r['combination_proxy'])
        require(fam==family(r['source_name']),'External family mismatch')
        h=r['source_sha256']
        require(hash_groups.setdefault(h,fam)==fam,'Hash / family mismatch')
        rows.append({'id':ident,'kind':'APPROVED' if ident in approved_ids else 'RESERVE_PENDING',
            'category_id':r['category_id'],'family':list(fam),'source_sha256':h,'source_name':r['source_name'],
            'mask_record':r})
    require(sum(r['kind']=='APPROVED' for r in rows)==len(approved_ids),'Approved inventory mismatch')
    return rows


def choose(rows, classes, min_train, min_val, seed):
    rng=random.Random(seed); chosen=[]; coverage=[]
    for split in QUOTAS:
        for c in classes:
            available=[r for r in rows if r['split']==split and r['category_id']==c]
            old=[r for r in available if r['kind']=='APPROVED']; chosen.extend(old)
            pending=[r for r in available if r['kind']!='APPROVED']; rng.shuffle(pending)
            min_count=min_train if split=='train' else min_val
            # Choose distinct sources before duplicates; prefer existing SAM masks.
            seen={r['source_sha256'] for r in old}; added=[]
            while pending and len(seen)<min_count:
                pending.sort(key=lambda r:(r['source_sha256'] in seen,r['kind']!='RESERVE_PENDING'))
                r=pending.pop(0)
                if r['source_sha256'] in seen: continue
                seen.add(r['source_sha256']); added.append(r)
            require(old or added,f'No available mask for {split}/{c}')
            chosen.extend(added)
            coverage.append({'split':split,'category_id':c,'output_objects':QUOTAS[split],
                'available_candidates':len(available),'approved_masks':len(old),
                'additional_review':len(added),'planned_distinct_source_images':len(seen),
                'soft_diversity_goal':min_count,'soft_goal_shortfall':max(0,min_count-len(seen)),
                'avg_uses_per_planned_mask':round(QUOTAS[split]/(len(old)+len(added)),2)})
    return chosen,coverage


def prepare_reviews(root,out,chosen,base,maskdir,device):
    pending=[r for r in chosen if r['kind']!='APPROVED']; results=[]
    (out/'rgba').mkdir(); (out/'crops').mkdir(); (out/'contact_sheets').mkdir()
    predictor=None; torch=None
    if any(r['kind']=='REAL_PENDING' for r in pending):
        from src.s02_data_aug.s02_masks.prepare_pill_masks_sam_v2 import segment_sam, CHECKPOINT
        import torch
        from segment_anything import SamPredictor,sam_model_registry
        checkpoint=root/CHECKPOINT
        require(digest(checkpoint)==CHECKPOINT_SHA,'SAM checkpoint mismatch')
        require(device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
        model=sam_model_registry['vit_b'](checkpoint=str(checkpoint)); model.to(device=device);model.eval()
        predictor=SamPredictor(model)
    tiles=[]
    for i,r in enumerate(pending,1):
        ident=r['id']; alpha=None
        if r['kind']=='RESERVE_PENDING':
            crop,rgba=read_mask(base,maskdir,r['mask_record']); alpha=rgba.getchannel('A')
        else:
            p=local_path(root/'data/train_images',r['source_file'])
            require(digest(p)==r['source_sha256'],'Real source image bytes changed: '+ident)
            with Image.open(p) as im:
                require(im.size==(r['width'],r['height']),'Real image size mismatch')
                crop=im.convert('RGB').crop(r['rect'])
            x,y,w,h=r['bbox']; l,t,_,_=r['rect']
            with torch.inference_mode(): alpha,_=segment_sam(predictor,crop,[x-l,y-t,w,h])
        crop.save(out/'crops'/f'{ident}.png')
        page=f'page_{(i-1)//8+1:03d}.jpg'
        state={'id':ident,'crop_id':ident,'split':r['split'],'category_id':r['category_id'],
            'page':page,'decision':'PENDING' if alpha is not None else 'HOLD',
            'reason':'' if alpha is not None else 'SAM_FAILED','rgba_pixel_sha256':''}
        if alpha is not None:
            rgba=crop.copy();rgba.putalpha(alpha);rgba.save(out/'rgba'/f'{ident}.png')
            state['rgba_pixel_sha256']=pixels(rgba)
            pics=[crop]
            for color in ('white','#202020'):
                bg=Image.new('RGBA',rgba.size,color);bg.alpha_composite(rgba);pics.append(bg.convert('RGB'))
            pics.append(alpha.convert('RGB'))
        else: pics=[crop]+[Image.new('RGB',crop.size,'#cccccc')]*3
        tiles.append((pics,f'{ident} | {r["split"]} | {r["category_id"]} | {state["decision"]}'))
        results.append(state)
        if len(tiles)==8 or i==len(pending):
            sheet=Image.new('RGB',(1000,200*len(tiles)),'#dddddd'); draw=ImageDraw.Draw(sheet)
            for k,(pics,label) in enumerate(tiles):
                for j,im in enumerate(pics):
                    thumb=ImageOps.contain(im,(240,168));sheet.paste(thumb,(j*250+(250-thumb.width)//2,k*200));
                draw.text((5,k*200+174),label,fill='black')
            sheet.save(out/'contact_sheets'/page,quality=94);tiles=[]
        print(f'ADDITIONAL MASK {i}/{len(pending)} {ident}: {state["decision"]}',flush=True)
    if results:write_csv(out/'additional_mask_review.csv',results)
    return results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-id',default='v1');ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--prepare',action='store_true',help='Also create only targeted additional masks/QC sheets')
    ap.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    ap.add_argument('--min-train-masks',type=int,default=12,help='Soft independent-source preference, not a quota')
    ap.add_argument('--min-val-masks',type=int,default=5,help='Soft independent-source preference, not a quota')
    args=ap.parse_args(); root=Path.cwd()
    require(args.run_id.isascii() and args.run_id.replace('_','').replace('-','').isalnum(),'Invalid run id')
    require(1<=args.min_train_masks<=120 and 1<=args.min_val_masks<=30,'Invalid diversity preference')
    paths=[root/REVIEW,*[root/p for p in RESERVES]]
    train,val,_,_,_,approved,base,maskdir,hashes=inputs(root,QC_DIR,paths[0],paths[1:])
    classes=sorted(c['id'] for c in train['categories'])
    fixed,real,hash_groups=real_inventory(root,train,val)
    rows=external_inventory(root,maskdir,approved,paths,hash_groups)+real
    require(len({r['id'] for r in rows})==len(rows),'Duplicate source ID')
    assign,solver=allocate(rows,fixed,classes,args.seed)
    chosen,coverage=choose(rows,classes,args.min_train_masks,args.min_val_masks,args.seed)
    out=root/'external_data'/'aug150'/f'plan_{args.run_id}';out.mkdir(parents=True,exist_ok=False)
    with (out/'planned_sources.jsonl').open('x',encoding='utf-8') as f:
        for r in chosen:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    write_csv(out/'class_split_coverage.csv',coverage)
    write_json(out/'group_assignment.json',[{'family':list(g),'split':s} for g,s in sorted(assign.items())])
    summary={'status':'AUG150_SOURCE_PLAN_COMPLETE_NOT_TRAINING_APPROVAL','target_objects':8400,
        'train_target':6720,'val_target':1680,'classes':56,'seed':args.seed,
        'original_split_preserved':True,'source_group_overlap':0,'solver':solver,
        'selected_by_kind':dict(Counter(r['kind'] for r in chosen)),
        'selected_by_split':dict(Counter(r['split'] for r in chosen)),
        'soft_diversity_shortfalls':[r for r in coverage if r['soft_goal_shortfall']],
        'plan_sha256':digest(out/'planned_sources.jsonl'),'input_hashes':hashes,
        'training_approved':False,'synthetic_generated':False,'output':str(out)}
    write_json(out/'run_status.json',summary)
    if args.prepare:
        result=prepare_reviews(root,out,chosen,base,maskdir,args.device)
        summary['additional_mask_decisions']=dict(Counter(r['decision'] for r in result))
        if result:summary['additional_review_template_sha256']=digest(out/'additional_mask_review.csv')
        summary['status']='AUG150_ADDITIONAL_MASK_QC_REQUIRED' if result else 'AUG150_SOURCE_PLAN_COMPLETE_NOT_TRAINING_APPROVAL'
        write_json(out/'run_status.json',summary)
    require(digest(root/'data/splits/train.json')==TRAIN_HASH and digest(root/'data/splits/val.json')==VAL_HASH,'Original split changed')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError) as e:
        print('AUG150 BLOCKED:',e,file=sys.stderr);sys.exit(1)

