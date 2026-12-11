"""DATA-V3 full synthesis, gated on complete individual mask QC.

Requires existing prepare_full_mask_qc.py, make_pill_synthetic_pilot_v1_1.py,
make_pill_synthetic_pilot_v3.py, numpy, Pillow, scipy. Run from project root.
Default mode is planning only. --generate writes an isolated synthetic dataset.
No original data is modified and no training approval is conferred.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.s02_data_aug.s03_quality_control.prepare_full_mask_qc import (SOURCE, MASKS, SOURCE_SHA, CHECKPOINT_SHA,
    FAILED, by_id, csv_rows, digest, jsonl, pixels, read_json, read_mask,
    require, write_csv, write_json)
from src.s02_data_aug.common.make_pill_synthetic_pilot_v1_1 import local_path, layout, overlaps
from src.s02_data_aug.common.make_pill_synthetic_pilot_v3 import reconstruct_background, estimate_shadow, improve_matte, shadow_layer

QC_DIR = 'mask_qc_20261210_152420_720898'
SELECTION_SHA = 'ca4aff2072bec23a69372d28b3c4a8cf334faa7acc6bec6547c1fb4bf6878553'
TRAIN_HASH = '389126d0c8be336b8c68f163457cc41135b5c11224dc0e0ee6707aa601701d46'
VAL_HASH = 'a75b80473a11c63b3dbdf2144926616a48d38e1c446ce21fe7eb0ccdc3317577'
DECISIONS = {'APPROVE','CONDITIONAL','HOLD','PENDING'}


def index_unique(rows):
    index={r['crop_id']:r for r in rows}; require(len(index)==len(rows),'Duplicate review crop ID'); return index


def load_reviews(selection, reserves, review_path, reserve_paths, masks):
    review=index_unique(csv_rows(review_path)); require(set(review)==set(selection),'Round 1 CSV missing or extra IDs')
    def validate(q,r):
        require(int(q['category_id'])==r['category_id'] and q['decision'] in DECISIONS and str(q.get('reason') or '').strip(),'Invalid decision/class/reason: '+r['crop_id'])
        require(r['status']!='MASK_FAILED' and r['mask_path'] is not None,'Failed mask in QC: '+r['crop_id'])
        if q.get('rgba_pixel_sha256'):
            require(q['rgba_pixel_sha256']==r['rgba_pixel_sha256'],'Review mask hash mismatch: '+r['crop_id'])
    for ident,q in review.items():
        r=masks[ident]; s=selection[ident]; validate(q,r)
        require(q['page']==s['page'],'Review page mismatch: '+ident)
    require(all(q['decision']!='PENDING' for q in review.values()),'Round 1 QC incomplete (PENDING)')
    for path in reserve_paths:
        for ident,q in index_unique(csv_rows(path)).items():
            require(ident in reserves and ident not in review,'Reserve crop unexpected or duplicate: '+ident)
            r=masks[ident]; validate(q,r)
            require(q.get('rgba_pixel_sha256')==r['rgba_pixel_sha256'] and str(q.get('page') or '').strip(),'Reserve review needs exact mask hash and visual evidence: '+ident)
            review[ident]=q
    return review


def inputs(root, qc_dir, review_path, reserve_paths):
    base=root/'external_data/crops'/SOURCE; maskdir=base.parent/MASKS; qc=maskdir/qc_dir
    source=base/'crop_manifest.jsonl'; manifest=maskdir/'mask_manifest.jsonl'; selection_path=qc/'mask_qc_selection.csv'
    require(digest(source)==SOURCE_SHA and digest(selection_path)==SELECTION_SHA,'Frozen crop or selection changed')
    summary=read_json(qc/'qc_summary.json'); require(summary['status']=='MASK_QC_SHEETS_COMPLETE_VISUAL_REVIEW_REQUIRED' and summary['mask_manifest_sha256']==digest(manifest) and summary['selection_sha256']==SELECTION_SHA and summary['round1_selected']==2024 and summary['pages']==169,'QC summary mismatch')
    cropstatus=read_json(base/'run_status.json'); maskstatus=read_json(maskdir/'run_status.json')
    require(cropstatus['source_archive_bytes_rechecked'] and cropstatus['source_labels_rechecked'] and cropstatus['source_crop_pixels_rechecked'] and cropstatus['approved_crops']==3264 and cropstatus['filtered_manifest_sha256']==SOURCE_SHA,'Crop freeze incomplete')
    require(maskstatus['status']=='SAM_MASK_COMPLETE_VISUAL_QC_REQUIRED' and maskstatus['checkpoint_sha256']==CHECKPOINT_SHA and maskstatus['mask_candidates']==3262,'SAM state mismatch')
    crops=by_id(jsonl(source),3264); masks=by_id(jsonl(manifest),3264)
    require(set(crops)==set(masks) and {i for i,r in masks.items() if r['status']=='MASK_FAILED'}==FAILED,'Crop/mask identity mismatch')
    selection=by_id(csv_rows(selection_path),2024); reserves=by_id(csv_rows(qc/'unselected_reserve.csv'),1238)
    require(not set(selection)&set(reserves) and set(selection)|set(reserves)==set(masks)-FAILED,'Review population mismatch')
    for i,s in {**selection,**reserves}.items():
        r=masks[i]; require(int(s['category_id'])==r['category_id'] and s['rgba_pixel_sha256']==r['rgba_pixel_sha256'] and s['status']==r['status'],'Selection/mask mismatch: '+i)
        require(r['source_split']=='train' and r['checkpoint_sha256']==CHECKPOINT_SHA and all(r[k]==v for k,v in crops[i].items() if k!='mask_status'),'Source provenance mismatch: '+i)
    review_paths=[review_path,*reserve_paths]; review_hashes={str(p.resolve()):digest(p) for p in review_paths}
    require(len(review_hashes)==len(review_paths),'Duplicated review file')
    review=load_reviews(selection,reserves,review_path,reserve_paths,masks)
    require(all(digest(Path(p))==h for p,h in review_hashes.items()),'Review changed during loading')
    split=root/'data/splits'; splits={'train':TRAIN_HASH,'val':VAL_HASH}
    require(all(digest(split/f'{s}.json')==h for s,h in splits.items()),'DATA-V2 train/val split changed')
    train,val=(read_json(split/f'{s}.json') for s in ('train','val'))
    require((len(train['images']),len(train['annotations']),len(val['images']),len(val['annotations']))==(196,660,34,105),'Invalid DATA-V2 counts')
    require(not {i['id'] for i in train['images']}&{i['id'] for i in val['images']},'Train/val image ID overlap')
    anns=defaultdict(list); sizes=defaultdict(list); categories={c['id'] for c in train['categories']}
    for a in train['annotations']:
        anns[a['image_id']].append(a); sizes[a['category_id']].append(max(a['bbox'][2:]))
    require(len(categories)==56 and set(sizes)==categories and Counter(map(len,anns.values()))=={3:124,4:72} and all((i['width'],i['height'])==(976,1280) for i in train['images']),'Train layout/class mismatch')
    needs={c:max(0,40-len(sizes[c])) for c in sorted(categories)}
    require(sum(needs.values())==1666 and sum(n>0 for n in needs.values())==54,'Target mismatch')
    coverage=Counter(masks[i]['category_id'] for i,q in review.items() if q['decision']=='APPROVE')
    shortage={c:n-coverage[c] for c,n in needs.items() if coverage[c]<n}
    print('APPROVED COUNTS:',dict(sorted(coverage.items())),flush=True)
    require(not shortage,f'Approved mask shortage by class: {shortage}; review additional reserve masks first')
    approved=[masks[i] for i,q in review.items() if q['decision']=='APPROVE' and needs[masks[i]['category_id']]>0]
    hashes={'source_manifest_sha256':SOURCE_SHA,'mask_manifest_sha256':digest(manifest),'selection_sha256':SELECTION_SHA,'review_sha256':review_hashes,'train_val_sha256':splits}
    return train,val,anns,sizes,needs,approved,base,maskdir,hashes


def independent_selection(approved,needs,seed):
    """Bipartite max-flow: exact per-class deficits, each source image at most once."""
    rng=random.Random(seed); cats=[c for c,n in sorted(needs.items()) if n]; candidates=defaultdict(list)
    for r in approved: candidates[r['category_id'],r['source_sha256']].append(r)
    sources=sorted({s for c,s in candidates}); rng.shuffle(sources)
    # Prefer sources with a normal-QC candidate; max-flow still enforces feasibility.
    normal={s for (c,s),rows in candidates.items() if any(r['status']=='PENDING_QC' for r in rows)}
    sources.sort(key=lambda s:s not in normal)
    catnode={c:i+1 for i,c in enumerate(cats)}; srcnode={s:i+1+len(cats) for i,s in enumerate(sources)}; sink=1+len(cats)+len(sources)
    x=[]; y=[]; cap=[]
    def edge(a,b,n): x.append(a); y.append(b); cap.append(n)
    for c in cats: edge(0,catnode[c],needs[c])
    for (c,s) in sorted(candidates): edge(catnode[c],srcnode[s],1)
    for s in sources: edge(srcnode[s],sink,1)
    graph=csr_matrix((np.asarray(cap,dtype=np.int64),(x,y)),shape=(sink+1,sink+1)); result=maximum_flow(graph,0,sink)
    require(result.flow_value==sum(needs.values()),f'Cannot meet quotas using unique source images: {result.flow_value}/{sum(needs.values())}. Review more reserves; do not silently reuse sources.')
    node_src={v:k for k,v in srcnode.items()}; flow=result.flow.tocsr(); selected=[]
    for c in cats:
        row=flow.getrow(catnode[c]); pairs=[node_src[v] for v,n in zip(row.indices,row.data) if n==1 and v in node_src]
        require(len(pairs)==needs[c],f'Wrong flow class quota: {c}')
        families=set()
        for s in pairs:
            choices=candidates[c,s]; r=min(choices,key=lambda a:(a['status']!='PENDING_QC',tuple(a['combination_proxy']) in families,len(a.get('flags',[])),a['crop_id']))
            selected.append(r); families.add(tuple(r['combination_proxy']))
    require(len(selected)==1666 and len({r['crop_id'] for r in selected})==len({r['source_sha256'] for r in selected})==1666,'Nonunique object/source selection')
    return selected


def groups_for(selected,seed):
    rng=random.Random(seed); pool=defaultdict(list)
    for r in selected: pool[r['category_id']].append(r)
    for group in pool.values(): rng.shuffle(group)
    # 314 x 3 + 181 x 4 = 1666; approximates real 124:72 image distribution.
    sizes=[4]*181+[3]*314; rng.shuffle(sizes); groups=[]
    for n in sizes:
        cats=sorted((c for c,v in pool.items() if v),key=lambda c:(-len(pool[c]),rng.random()))[:n]
        require(len(cats)==n,'Could not build distinct-class layout')
        groups.append([pool[c].pop() for c in cats])
    require(not any(pool.values()) and len(groups)==495,'Group allocation mismatch')
    return groups


def make_sheet(path, tiles):
    tw,th=300,400; canvas=Image.new('RGB',(tw*4,th*len(tiles)),'#ddd'); d=ImageDraw.Draw(canvas)
    for i,(ref,bg,synthetic,overlay,label) in enumerate(tiles):
        for j,(im,title) in enumerate(zip((ref,bg,synthetic,overlay),('TRAIN reference','Clean plate','Synthetic','BBox / class'))):
            t=ImageOps.contain(im,(tw-12,th-34));canvas.paste(t,(j*tw+(tw-t.width)//2,i*th+3));d.text((j*tw+5,i*th+th-28),title,fill='black')
        d.text((5,i*th+th-12),label,fill='black')
    canvas.save(path,quality=94,subsampling=0)


def generate(root,out,groups,train,val,anns,sizes,needs,base,maskdir,hashes,seed,smoke):
    require(not out.exists(),'Output exists; use a new run ID')
    for sub in ('images','backgrounds','contact_sheets'): (out/sub).mkdir(parents=True,exist_ok=False)
    write_json(out/'run_status.json',{'status':'IN_PROGRESS_NOT_APPROVED','training_approved':False})
    rng=random.Random(seed); templates={n:[i for i in train['images'] if len(anns[i['id']])==n] for n in (3,4)}
    image_ids=[i['id'] for d in (train,val) for i in d['images']]; ann_ids=[a['id'] for d in (train,val) for a in d['annotations']]
    # Existing synthetic outputs are alternative datasets, not merge inputs.
    for path in sorted(out.parent.glob('*/annotations.json')):
        d=read_json(path); image_ids.extend(i['id'] for i in d['images']); ann_ids.extend(a['id'] for a in d['annotations'])
    next_img=max(image_ids)+1; next_ann=max(ann_ids)+1; use=Counter(); bad_refs=set()
    images=[]; annotations=[]; provenance=[]; bgqc=[]; tiles=[]; counts=Counter()
    for idx,group in enumerate(groups,1):
        loaded=[]
        for r in group:
            _,im=read_mask(base,maskdir,r); require(im is not None,'Approved mask missing'); loaded.append((r,im.crop(im.getchannel('A').getbbox()),False))
        # Reuse train layouts sparingly, keep each new clean plate independently reconstructed.
        for attempt in range(20):
            avail=[i for i in templates[len(group)] if i['id'] not in bad_refs]
            require(bool(avail),'No usable train reference templates')
            m=min(use[i['id']] for i in avail); least=[i for i in avail if use[i['id']]<=m+1]
            try: ref,placed=layout(loaded,least,anns,sizes,rng)
            except ValueError: ref,placed=layout(loaded,avail,anns,sizes,rng)
            p=local_path(root/'data/train_images',ref['file_name'])
            with Image.open(p) as f: original=f.convert('RGB')
            require(original.size==(976,1280),'Train reference size changed')
            try:
                bg,field,metrics=reconstruct_background(original,anns[ref['id']],np.random.default_rng(seed+idx*100+attempt)); direction,strength,confidence,reliable=estimate_shadow(original,field,anns[ref['id']])
                break
            except ValueError as e:
                bad_refs.add(ref['id']); print(f'SKIP unsuitable background reference {ref["id"]}: {e}',flush=True)
        else: raise ValueError('Unable to construct safe background after retries')
        use[ref['id']]+=1; iid=next_img+idx-1; name=f'synth_full_v3_{idx:04d}.png'; bgname=f'clean_plate_{idx:04d}.png'
        matte=[]; boxes=[]
        for r,patch,angle,length,box in placed:
            refined=improve_matte(patch); x,y,w,h=box
            require(refined.getchannel('A').getbbox()==(0,0,w,h) and 0<=x<x+w<=976 and 0<=y<y+h<=1280 and not any(overlaps(box,b,0) for b in boxes),'Invalid transformed mask/bbox')
            boxes.append(box); matte.append((r,refined,angle,length,box))
        require(len(matte)==len(group),'Missing placement')
        composite=bg.convert('RGBA'); composite.alpha_composite(shadow_layer(bg.size,[(im,box) for _,im,_,_,box in matte],direction,strength))
        for r,im,angle,length,(x,y,w,h) in matte:
            composite.alpha_composite(im,(x,y)); c=r['category_id']; counts[c]+=1; aid=next_ann+len(annotations)
            a={'id':aid,'image_id':iid,'category_id':c,'bbox':[x,y,w,h],'area':w*h,'iscrowd':0}; annotations.append(a)
            provenance.append({'annotation_id':aid,'image_id':iid,'category_id':c,'crop_id':r['crop_id'],'source_sha256':r['source_sha256'],'source_name':r['source_name'],'image_archive':r['image_archive'],'image_member':r['image_member'],'label_archive':r['label_archive'],'label_member':r['label_member'],'crop_pixel_sha256':r['crop_pixel_sha256'],'rgba_pixel_sha256':r['rgba_pixel_sha256'],'reference_train_image_id':ref['id'],'reference_train_file':ref['file_name'],'angle_deg':angle,'target_longest_side':length,'bbox':[x,y,w,h],'decision':'APPROVE_MASK_ONLY','variant':'full_v3'})
        synthetic=composite.convert('RGB'); bg.save(out/'backgrounds'/bgname); synthetic.save(out/'images'/name)
        for path,im in ((out/'images'/name,synthetic),(out/'backgrounds'/bgname,bg)):
            with Image.open(path) as f: require(f.mode=='RGB' and f.size==(976,1280) and pixels(f)==pixels(im),'Output image verification failed')
        images.append({'id':iid,'file_name':name,'width':976,'height':1280})
        overlay=synthetic.copy(); draw=ImageDraw.Draw(overlay)
        for a in annotations[-len(group):]:
            x,y,w,h=a['bbox'];draw.rectangle((x,y,x+w-1,y+h-1),outline='#00ff00',width=3);draw.text((x+3,y+3),str(a['category_id']),fill='white',stroke_width=2,stroke_fill='black')
        bgqc.append({'file_name':name,'background_file':bgname,'reference_train_image_id':ref['id'],'reference_train_file':ref['file_name'],'reference_train_file_sha256':digest(p),'synthetic_pixel_sha256':pixels(synthetic),'background_pixel_sha256':pixels(bg),**metrics,'shadow_dx':float(direction[0]),'shadow_dy':float(direction[1]),'shadow_strength':strength,'shadow_confidence':confidence,'direction_reliable':reliable,'visual_qc':'PENDING'})
        tiles.append((original,bg,synthetic,overlay,f'{idx:04d} | {len(group)} objects | ref {ref["id"]}'))
        if len(tiles)==4 or idx==len(groups): make_sheet(out/'contact_sheets'/f'page_{(idx+3)//4:03d}.jpg',tiles);tiles=[]
        print(f'SYNTH {idx}/{len(groups)} | objects={len(annotations)} | reference={ref["id"]}',flush=True)
    expected=Counter(r['category_id'] for g in groups for r in g)
    require(counts==expected and len(annotations)==len(provenance)==sum(expected.values()) and len({p['crop_id'] for p in provenance})==len({p['source_sha256'] for p in provenance})==len(provenance),'Output count or source mismatch')
    if not smoke: require(len(images)==495 and len(annotations)==1666 and all(counts[c]==n for c,n in needs.items()),'Final target mismatch')
    require(all(digest(root/f'data/splits/{s}.json')==h for s,h in hashes['train_val_sha256'].items()),'Original split changed')
    require(digest(base/'crop_manifest.jsonl')==SOURCE_SHA and digest(maskdir/'mask_manifest.jsonl')==hashes['mask_manifest_sha256'] and all(digest(Path(p))==h for p,h in hashes['review_sha256'].items()),'Source or review changed')
    write_json(out/'annotations.json',{'images':images,'annotations':annotations,'categories':train['categories']})
    with (out/'provenance.jsonl').open('x',encoding='utf-8') as f:
        for p in provenance: f.write(json.dumps(p,ensure_ascii=False)+'\n')
    write_csv(out/'background_qc.csv',bgqc)
    write_csv(out/'synthetic_visual_qc.csv',[{'file_name':i['file_name'],'image_id':i['id'],'decision':'PENDING','reason':''} for i in images])
    write_csv(out/'class_coverage.csv',[{'category_id':c,'original_train':len(sizes[c]),'target_added':n,'synthetic_added':counts[c],'combined_objects':len(sizes[c])+counts[c]} for c,n in sorted(needs.items())])
    status={'status':'SYNTHETIC_FULL_V3_COMPLETE_VISUAL_QC_REQUIRED' if not smoke else 'SYNTHETIC_SMOKE_COMPLETE_VISUAL_QC_REQUIRED','images':len(images),'objects':len(annotations),'classes_used':len(counts),'images_with_3':sum(len(g)==3 for g in groups),'images_with_4':sum(len(g)==4 for g in groups),'unique_crop_ids':len(provenance),'unique_source_images':len(provenance),'seed':seed,'smoke':smoke,'train_val_unchanged':True,**hashes,'training_approved':False,'synthetic_visual_qc_performed':False,'do_not_merge_pilot_variants':True,'output':str(out)}
    write_json(out/'run_status.json',status);print(json.dumps(status,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--qc-dir',default=QC_DIR); p.add_argument('--review',type=Path,required=True); p.add_argument('--reserve-review',type=Path,action='append',default=[]); p.add_argument('--seed',type=int,default=42); p.add_argument('--run-id',default='v1'); p.add_argument('--generate',action='store_true'); p.add_argument('--smoke',type=int,default=0,help='Generate only first N groups, independently of full output'); args=p.parse_args()
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,64}',args.qc_dir) and re.fullmatch(r'[A-Za-z0-9_-]{1,32}',args.run_id) and 0<=args.smoke<=20,'Invalid options')
    root=args.root.resolve(); train,val,anns,sizes,needs,approved,base,maskdir,hashes=inputs(root,args.qc_dir,args.review,args.reserve_review)
    selected=independent_selection(approved,needs,args.seed); groups=groups_for(selected,args.seed)
    print(json.dumps({'status':'PLAN_PASS_NOT_TRAINING_APPROVAL','approved_pool':len(approved),'selected_objects':len(selected),'unique_source_images':len({r['source_sha256'] for r in selected}),'images':len(groups),'objects_by_class':dict(Counter(r['category_id'] for r in selected)),'images_with_3':314,'images_with_4':181},indent=2),flush=True)
    if not args.generate: return
    if args.smoke: groups=groups[:args.smoke]
    out=root/'external_data/synthetic'/f'{"smoke" if args.smoke else "full"}_v3_{args.run_id}'
    generate(root,out,groups,train,val,anns,sizes,needs,base,maskdir,hashes,args.seed,bool(args.smoke))


if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print(f'SYNTHESIS BLOCKED: {exc}',file=sys.stderr);sys.exit(1)
