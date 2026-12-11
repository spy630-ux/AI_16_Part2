"""Stage 5B v2: SAM ViT-B box-guided pill masks. Local inference only.

Default: 24 deliberately varied failure cases from target40_sample_v1.
Use --all only after visual QC. No automatic training approval.
Keep this file beside prepare_pill_masks.py (shared QC helpers).
"""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageOps
# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.s02_data_aug.s02_masks.prepare_pill_masks import ROOT, ALLOWED, SPECIAL, require, sha_pixels, extent, save_json, contact_sheets

CHECKPOINT = Path('external_data/models/sam_vit_b_01ec64.pth')
PILOT_CLASSES = (1900,2483,3544,3832,16688,19861,22074,25469,27777,27993,31885,33009)


def repair_internal_holes(mask):
    """Restore small enclosed holes; never close an opening to the background.

    Use 8-connected background so diagonal connections are also preserved.
    Limits are conservative QC heuristics, not validated accuracy thresholds.
    """
    mask = np.asarray(mask, dtype=bool)
    enclosed = ndi.binary_fill_holes(mask, structure=np.ones((3,3),bool)) & ~mask
    labels, n = ndi.label(enclosed, structure=np.ones((3,3),bool))
    sizes = np.bincount(labels.ravel(), minlength=n+1)
    sizes[0] = 0
    area = int(mask.sum())
    eligible = (sizes > 0) & (sizes <= max(1, int(area*.03)))
    repair = eligible[labels]
    if int(repair.sum()) > max(1, int(area*.05)):
        repair = np.zeros_like(mask)
    filled = int(repair.sum())
    remaining = int(enclosed.sum()) - filled
    return mask | repair, {'internal_hole_pixels':int(enclosed.sum()),
                           'internal_hole_count':int(n),
                           'internal_hole_pixels_filled':filled,
                           'internal_hole_pixels_remaining':remaining}


def select_rows(rows, all_rows):
    if all_rows:
        return rows
    selected=[]
    for cid in PILOT_CLASSES:
        found=[r for r in rows if r['category_id']==cid]
        require(len(found)>=2,f'Expected at least 2 pilot crops for class {cid}')
        selected.extend(found[:2])
    return selected


def prompts(bbox, w, h):
    x,y,bw,bh=map(float,bbox)
    require(all(math.isfinite(v) for v in (x,y,bw,bh)) and 0<=x<x+bw<=w and 0<=y<y+bh<=h,'Invalid bbox')
    box=np.array([x,y,x+bw,y+bh],dtype=np.float32)
    points=[[x+bw/2,y+bh/2]]; labels=[1]
    # Negative points only in known exterior of annotated bbox; no points on
    # the crop edge when the pill bbox is flush with that edge.
    for px,py in [(x/2,y+bh/2),((x+bw+w)/2,y+bh/2),
                  (x+bw/2,y/2),(x+bw/2,(y+bh+h)/2)]:
        if 0<=px<w and 0<=py<h and (px<x-1 or px>x+bw+1 or py<y-1 or py>y+bh+1):
            points.append([px,py]); labels.append(0)
    return box,np.array(points,dtype=np.float32),np.array(labels,dtype=np.int32)


def metrics(mask, bbox, score):
    x,y,bw,bh=map(float,bbox)
    h,w=mask.shape
    area=int(mask.sum())
    if not area:
        return None
    box=extent(mask); l,t,r,b=box
    inside=mask[max(0,math.floor(y)):min(h,math.ceil(y+bh)),max(0,math.floor(x)):min(w,math.ceil(x+bw))].sum()
    outside=1-float(inside)/area
    rw,rh=(r-l)/bw,(b-t)/bh
    fill=area/(bw*bh)
    center=bool(mask[min(h-1,int(y+bh/2)),min(w-1,int(x+bw/2))])
    components,n=ndi.label(mask)
    sizes=np.bincount(components.ravel()); sizes[0]=0
    largest=float(sizes.max()/area)
    if not center or not (.20<=fill<=1.15 and .55<=rw<=1.25 and .55<=rh<=1.25) or outside>.15 or largest<.90:
        return None
    rank=float(score)-2.5*outside-.45*(abs(rw-1)+abs(rh-1))-.8*(1-largest)-.50*max(0,fill-.90)
    flags=[]
    if score<.80: flags.append('model_score_review')
    if outside>.025: flags.append('outside_bbox_review')
    if min(rw,rh)<.85 or max(rw,rh)>1.08: flags.append('extent_review')
    if fill<.38 or fill>.92: flags.append('area_review')
    if largest<.98: flags.append('disconnected_pixels')
    if mask[0,:].any() or mask[-1,:].any() or mask[:,0].any() or mask[:,-1].any(): flags.append('crop_edge_review')
    return dict(ranking_score=rank,predicted_iou=float(score),mask_bbox_xyxy=list(box),
                extent_ratio=[rw,rh],foreground_fraction=fill,outside_bbox_fraction=outside,largest_component_fraction=largest,flags=flags)


def segment_sam(predictor, im, bbox):
    box,points,labels=prompts(bbox,*im.size)
    predictor.set_image(np.asarray(im))
    candidates=[]
    for method,coords,labs in [('box',None,None),('box_points',points,labels)]:
        masks,scores,_=predictor.predict(point_coords=coords,point_labels=labs,box=box,multimask_output=True)
        for mask,score in zip(masks,scores):
            m=metrics(mask.astype(bool),bbox,score)
            if m is not None:
                candidates.append((m['ranking_score'],mask.astype(bool),{**m,'prompt':method}))
    if not candidates:
        return None,{'reason':'no_plausible_sam_mask','flags':['manual_review_required']}
    _,best,m=max(candidates,key=lambda r:r[0])
    # Preserve the predicted shape. Do not force oval or BBox clipping. Only
    # remove a tiny disconnected minority, record any such action.
    labeled,n=ndi.label(best)
    sizes=np.bincount(labeled.ravel());sizes[0]=0
    if n>1 and m['largest_component_fraction']>=.98:
        best=labeled==int(sizes.argmax())
        m['flags'].append('tiny_islands_removed')
        m['mask_bbox_xyxy']=list(extent(best))
    if len(candidates)>1:
        runner=sorted(candidates,key=lambda r:r[0],reverse=True)[1][1]
        agreement=float((best&runner).sum()/max(1,(best|runner).sum()))
        m['runner_up_mask_iou']=agreement
        if agreement<.85:m['flags'].append('prompt_disagreement_review')
    # Repair alpha only; the original RGB pixels (including ink) are restored.
    repaired, hole_info = repair_internal_holes(best)
    if hole_info['internal_hole_pixels_filled']:
        final = metrics(repaired,bbox,m['predicted_iou'])
        if final is None or extent(repaired)!=extent(best):
            hole_info['internal_hole_pixels_remaining']=hole_info['internal_hole_pixels']
            hole_info['internal_hole_pixels_filled']=0
            m['flags'].append('hole_repair_geometry_review')
        else:
            m['pre_hole_repair_metrics']={k:m[k] for k in ('foreground_fraction','outside_bbox_fraction','largest_component_fraction')}
            m['mask_selection_ranking_score']=m['ranking_score']
            m['flags']=list(dict.fromkeys(m['flags']+final['flags']+['internal_holes_filled']))
            for k,v in final.items():
                if k!='flags':m[k]=v
            best=repaired
    if hole_info['internal_hole_pixels_remaining']:
        m['flags'].append('internal_holes_review')
    m.update(hole_info)
    return Image.fromarray(best.astype(np.uint8)*255),m


def composite(path,color):
    with Image.open(path) as f: rgba=f.convert('RGBA')
    bg=Image.new('RGBA',rgba.size,color);bg.alpha_composite(rgba)
    return bg.convert('RGB')


def comparison(out,source,rows,v1,old_label='V1 white'):
    dest=out/'comparison';dest.mkdir()
    for start in range(0,len(rows),8):
        page=Image.new('RGB',(780,8*166),'#dddddd');draw=ImageDraw.Draw(page)
        for j,r in enumerate(rows[start:start+8]):
            ident=r['crop_id']; y=j*166
            with Image.open(source/r['crop_path']) as f: orig=f.convert('RGB')
            old=v1/'rgba'/f'{ident}.png';new=out/r['mask_path'] if r['mask_path'] else None
            blank=Image.new('RGB',orig.size,'#bbbbbb')
            pics=[orig,composite(old,'white') if old.is_file() else blank,
                  composite(new,'white') if new else blank,composite(new,'#202020') if new else blank]
            for k,img in enumerate(pics):
                tile=ImageOps.contain(img,(170,132),Image.Resampling.LANCZOS)
                page.paste(tile,(k*195+(195-tile.width)//2,y+4))
                draw.text((k*195+6,y+138),('Original',old_label,'SAM v2 white','SAM v2 dark')[k],fill='black')
            draw.text((6,y+151),f"{ident} | {r['status']} | {','.join(r['flags'])[:88]}",fill='black')
        page.save(dest/f'page_{start//8+1:03}.jpg',quality=94)


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='target40_sample_v1')
    p.add_argument('--run-id',default='v2')
    p.add_argument('--checkpoint',type=Path,default=CHECKPOINT)
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    p.add_argument('--all',action='store_true')
    args=p.parse_args()
    for s in (args.source,args.run_id):require(re.fullmatch(r'[A-Za-z0-9_-]{1,64}',s) is not None,'Invalid folder name')
    source=ROOT/args.source
    status=json.loads((source/'run_status.json').read_text(encoding='utf-8'))
    require(status['status']=='CROP_COMPLETE_VISUAL_QC_REQUIRED' and status['training_approved'] is False,'Invalid crop source')
    rows=[json.loads(s) for s in (source/'crop_manifest.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    require(len(rows)==status['extracted_crops'] and len({r['crop_id'] for r in rows})==len(rows),'Crop count mismatch')
    rows=select_rows(rows,args.all)
    require(args.checkpoint.is_file(),f'Missing official ViT-B checkpoint: {args.checkpoint}')
    checkpoint_hash=file_hash(args.checkpoint)
    import torch
    from segment_anything import SamPredictor,sam_model_registry
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    require(device!='cuda' or torch.cuda.is_available(),'CUDA not available in this PyTorch environment')
    print(f'SAM ViT-B | device={device} | crops={len(rows)}',flush=True)
    model=sam_model_registry['vit_b'](checkpoint=str(args.checkpoint));model.to(device=device);model.eval()
    predictor=SamPredictor(model)
    out=ROOT/f'{args.source}_sam_{"all" if args.all else "pilot"}_{args.run_id}'
    out.mkdir(exist_ok=False)
    for folder in ('rgba','contact_sheets'):(out/folder).mkdir()
    save_json(out/'run_status.json',{'status':'INCOMPLETE_DO_NOT_USE'})
    records=[];counts=Counter()
    for i,r in enumerate(rows,1):
        cid=r['category_id'];ident=r['crop_id']
        require(r['source_split']=='train' and r['image_archive'] in ALLOWED and r['qc_status']=='PENDING','Invalid provenance')
        require(re.fullmatch(r'c\d+_\d+',ident) and r['crop_path']==f'images/{ident}.png','Invalid crop path')
        with Image.open(source/r['crop_path']) as f:im=f.convert('RGB')
        require(im.size==(r['crop_width'],r['crop_height']) and sha_pixels(im)==r['crop_pixel_sha256'],'Crop changed')
        with torch.inference_mode():alpha,m=segment_sam(predictor,im,r['bbox_crop_xywh'])
        flags=m.get('flags',[]).copy()
        if cid in SPECIAL:flags.append(SPECIAL[cid])
        result={**r,'mask_path':None,'status':'MASK_FAILED' if alpha is None else 'REVIEW_PRIORITY' if flags else 'PENDING_QC',
                'mask_metrics':m,'flags':flags,'qc_status':'PENDING','mask_status':'FAILED' if alpha is None else 'CANDIDATE_ONLY',
                'segmentation_model':'SAM ViT-B','mask_postprocess':'small_enclosed_holes_v2','checkpoint_sha256':checkpoint_hash}
        if alpha is not None:
            im.putalpha(alpha);path=f'rgba/{ident}.png';im.save(out/path);result['mask_path']=path;result['rgba_pixel_sha256']=sha_pixels(im)
        records.append(result);counts[result['status']]+=1
        print(f'SAM {i}/{len(rows)} {ident}: {result["status"]}',flush=True)
    with (out/'mask_manifest.jsonl').open('w',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (out/'mask_visual_qc.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['crop_id','category_id','status','flags','decision','notes'])
        for r in records:writer.writerow([r['crop_id'],r['category_id'],r['status'],';'.join(r['flags']),'PENDING',''])
    contact_sheets(out,source,records)
    previous=ROOT/f'{args.source}_sam_pilot_v1'
    if not args.all and previous.is_dir() and previous!=out:
        comparison(out,source,records,previous,'SAM v1 white')
    else:
        comparison(out,source,records,ROOT/f'{args.source}_masks_v1')
    report={'status':'SAM_MASK_COMPLETE_VISUAL_QC_REQUIRED','mode':'all' if args.all else 'pilot','source':str(source),'input_crops':len(rows),
            'mask_candidates':len(rows)-counts['MASK_FAILED'],'failed':counts['MASK_FAILED'],'priority_review':counts['REVIEW_PRIORITY'],
            'pending_qc':counts['PENDING_QC'],'device':device,'checkpoint_sha256':checkpoint_hash,
            'hole_repaired':sum(r['mask_metrics'].get('internal_hole_pixels_filled',0)>0 for r in records),
            'holes_remaining':sum(r['mask_metrics'].get('internal_hole_pixels_remaining',0)>0 for r in records),
            'approved':0,'training_approved':False,'output':str(out)}
    save_json(out/'run_status.json',report);print(json.dumps(report,ensure_ascii=False,indent=2));print('SAM MASK COMPLETE (visual QC required)',flush=True)


if __name__=='__main__':main()
