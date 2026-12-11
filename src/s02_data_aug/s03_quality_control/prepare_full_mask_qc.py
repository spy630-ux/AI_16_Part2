"""DATA-V3 full SAM V2 integrity audit + class-balanced visual-QC shortlist.

Run from the repository root: python prepare_full_mask_qc.py
Only creates a new review folder. Never changes original crops/masks/decisions.
All selected masks still require individual visual approval; unselected = pending.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

SOURCE = 'target40_full_v1_qc1'
MASKS = SOURCE + '_sam_all_v2'
SOURCE_SHA = 'e6c4e9374f1709e73958f08463a554ecbbb93d7ce627fe222ad3f6e366403bf3'
CHECKPOINT_SHA = 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'
EXPECTED = {'PENDING_QC':1838,'REVIEW_PRIORITY':1424,'MASK_FAILED':2}
FAILED = {'c16688_0007','c16688_0015'}


def require(ok, message):
    if not ok: raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(im):
    return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def by_id(rows, expected):
    d={r['crop_id']:r for r in rows}
    require(len(rows)==len(d)==expected,'Row count or duplicate crop ID')
    return d


def read_mask(base, maskdir, r):
    ident=r['crop_id']; require(re.fullmatch(r'c\d+_\d{4,}',ident) and r['crop_path']==f'images/{ident}.png','Unsafe crop path')
    p=base/r['crop_path']; require(p.is_file() and not p.is_symlink(),f'Missing/unsafe crop: {ident}')
    with Image.open(p) as f:
        require(f.format=='PNG' and f.mode=='RGB' and f.size==(r['crop_width'],r['crop_height']),'Crop format/size: '+ident)
        orig=f.copy()
    require(pixels(orig)==r['crop_pixel_sha256'],'Crop pixel hash mismatch: '+ident)
    if r['status']=='MASK_FAILED':
        require(r['mask_path'] is None and r['mask_status']=='FAILED' and not (maskdir/f'rgba/{ident}.png').exists(),'Failed mask has output: '+ident)
        return orig,None
    require(r['mask_path']==f'rgba/{ident}.png' and r['mask_status']=='CANDIDATE_ONLY','Invalid mask path/status: '+ident)
    p=maskdir/r['mask_path']; require(p.is_file() and not p.is_symlink(),'Missing/unsafe mask: '+ident)
    with Image.open(p) as f:
        require(f.format=='PNG' and f.mode=='RGBA' and f.size==orig.size,'RGBA format/size: '+ident)
        rgba=f.copy()
    require(pixels(rgba)==r['rgba_pixel_sha256'] and pixels(rgba.convert('RGB'))==r['crop_pixel_sha256'],'RGBA/RGB pixel hash mismatch: '+ident)
    alpha=rgba.getchannel('A'); hist=alpha.histogram(); box=alpha.getbbox()
    require(hist[0]>0 and hist[255]>0 and sum(hist[1:255])==0 and box is not None,'Invalid binary alpha: '+ident)
    require(tuple(r['mask_metrics']['mask_bbox_xyxy'])==box,'Mask extent differs from manifest: '+ident)
    return orig,rgba


def load_and_audit(root):
    base=root/'external_data/crops'/SOURCE; maskdir=base.parent/MASKS
    cp=base/'crop_manifest.jsonl'; mp=maskdir/'mask_manifest.jsonl'
    require(digest(cp)==SOURCE_SHA,'Approved crop manifest changed')
    cstatus=read_json(base/'run_status.json'); status=read_json(maskdir/'run_status.json')
    require(cstatus['approved_crops']==3264 and cstatus['filtered_manifest_sha256']==SOURCE_SHA and cstatus['training_approved'] is False,'Bad crop approval state')
    require(cstatus['source_archive_bytes_rechecked'] and cstatus['source_labels_rechecked'] and cstatus['source_crop_pixels_rechecked'],'Source checks incomplete')
    ledgerpath=base/'crop_qc_final.csv'; require(digest(ledgerpath)==cstatus['qc_ledger_sha256'],'Crop QC ledger changed')
    ledger=by_id(csv_rows(ledgerpath),3283)
    for name,h in cstatus['train_val_sha256'].items():
        require(digest(root/f'data/splits/{name}.json')==h,f'{name} split changed')
    require(status['status']=='SAM_MASK_COMPLETE_VISUAL_QC_REQUIRED' and status['input_crops']==3264 and status['mask_candidates']==3262 and status['device']=='cuda' and status['checkpoint_sha256']==CHECKPOINT_SHA and status['training_approved'] is False and status['approved']==0,'Unexpected SAM run state')
    require((status['pending_qc'],status['priority_review'],status['failed'])==(1838,1424,2),'SAM status count mismatch')
    crops=by_id(jsonl(cp),3264); rows=jsonl(mp); masks=by_id(rows,3264)
    require(set(crops)==set(masks)=={i for i,q in ledger.items() if q['decision']=='APPROVE'},'Crop approval / mask ID mismatch')
    require(Counter(r['status'] for r in rows)==EXPECTED and {r['crop_id'] for r in rows if r['status']=='MASK_FAILED'}==FAILED,'SAM counts or failed IDs differ')
    pending=by_id(csv_rows(maskdir/'mask_visual_qc.csv'),3264); require(set(pending)==set(masks),'QC template ID mismatch')
    for i,r in enumerate(rows,1):
        ident=r['crop_id']; orig=crops[ident]; q=pending[ident]
        require(all(r[k]==v for k,v in orig.items() if k!='mask_status'),'Mask/crop provenance mismatch: '+ident)
        require(int(ledger[ident]['category_id'])==r['category_id'] and ledger[ident]['crop_pixel_sha256']==r['crop_pixel_sha256'],'Crop ledger mismatch: '+ident)
        require(r['checkpoint_sha256']==CHECKPOINT_SHA and r['segmentation_model']=='SAM ViT-B' and r['mask_postprocess']=='small_enclosed_holes_v2' and r['qc_status']=='PENDING','Wrong model/provenance: '+ident)
        require(q['decision']=='PENDING' and int(q['category_id'])==r['category_id'] and q['status']==r['status'] and q['flags']==';'.join(r['flags']),'QC CSV mismatch: '+ident)
        read_mask(base,maskdir,r)
        if i%200==0 or i==len(rows): print(f'INTEGRITY {i}/{len(rows)}',flush=True)
    actual={p.name for p in (maskdir/'rgba').iterdir() if p.is_file() and p.suffix.lower()=='.png'}
    require(actual=={f'{i}.png' for i in masks if i not in FAILED},'Unexpected RGBA file set')
    cov=csv_rows(base/'class_crop_coverage.csv'); needs={int(q['category_id']):int(q['deficit']) for q in cov}
    require(len(cov)==len(needs)==56 and sum(needs.values())==1666 and sum(n>0 for n in needs.values())==54,'Target coverage mismatch')
    train=read_json(root/'data/splits/train.json'); counts=Counter(a['category_id'] for a in train['annotations'])
    require(len(counts)==56 and sum(counts.values())==660 and set(needs)==set(counts) and all(n==max(0,40-counts[c]) for c,n in needs.items()),'Class deficit is not from verified train')
    hashes={'crop_manifest_sha256':digest(cp),'mask_manifest_sha256':digest(mp),'crop_qc_ledger_sha256':digest(ledgerpath),'mask_run_status_sha256':digest(maskdir/'run_status.json'),'train_val_sha256':cstatus['train_val_sha256']}
    return base,maskdir,rows,needs,hashes


def rank(r):
    m=r['mask_metrics']; flags=set(r['flags'])
    # These are prioritization heuristics only, not validated mask quality scores.
    critical=flags & {'crop_edge_review','internal_holes_review','hole_repair_geometry_review','prompt_disagreement_review','disconnected_pixels','outside_bbox_review'}
    return (len(critical),int(m.get('internal_hole_pixels_remaining',0)>0),len(flags),-float(m.get('ranking_score',-999)),r['crop_id'])


def diverse_order(rows, families, sources):
    remaining=sorted(rows,key=rank); ordered=[]
    # Within status, prefer unused source and combination; rank within that group.
    while remaining:
        i=min(range(len(remaining)),key=lambda j:(remaining[j]['source_sha256'] in sources,tuple(remaining[j]['combination_proxy']) in families,rank(remaining[j])))
        r=remaining.pop(i); ordered.append(r); families.add(tuple(r['combination_proxy'])); sources.add(r['source_sha256'])
    return ordered


def select(rows, needs, reserve):
    groups=defaultdict(list)
    for r in rows:
        if r['status']!='MASK_FAILED': groups[r['category_id']].append(r)
    selected=[]; residual=[]; coverage=[]
    for c,d in sorted(needs.items()):
        a=[r for r in groups[c] if r['status']=='PENDING_QC']; b=[r for r in groups[c] if r['status']=='REVIEW_PRIORITY']; families=set(); sources=set()
        order=diverse_order(a,families,sources)+diverse_order(b,families,sources)
        n=min(len(order),math.ceil(d*(1+reserve))) if d else 0
        require(len(order)>=d,f'No feasible candidate pool for class {c}')
        pick=order[:n]; selected+=pick; residual+=order[n:]
        coverage.append({'category_id':c,'required':d,'pending_qc':len(a),'priority_review':len(b),'round1_selected':n,'round1_priority':sum(r['status']=='REVIEW_PRIORITY' for r in pick),'reserve_unselected':len(order)-n,'approved':0})
    require(len(selected)+len(residual)==3262 and len({r['crop_id'] for r in selected+residual})==3262,'Selection identity mismatch')
    return selected,residual,coverage


def font(size):
    for name in ('arial.ttf','DejaVuSans.ttf'):
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default()


def render(base,maskdir,items,path,page):
    # 12 candidates, four aligned panels each. No status/flags shown to reviewer.
    # Images remain unmodified and the exact checksums stay in the selection CSV.
    tw,th,pw,ph=920,252,220,204
    canvas=Image.new('RGB',(2*tw,55+math.ceil(len(items)/2)*th),'#e9e9e9'); draw=ImageDraw.Draw(canvas)
    draw.text((15,12),f'DATA-V3 SAM MASK QC | PAGE {page:03d} | {len(items)} crops',font=font(27),fill='black')
    for j,r in enumerate(items):
        x=(j%2)*tw; y=55+(j//2)*th; orig,rgba=read_mask(base,maskdir,r)
        white=Image.new('RGBA',rgba.size,'white'); white.alpha_composite(rgba)
        dark=Image.new('RGBA',rgba.size,'#202020'); dark.alpha_composite(rgba)
        draw.rectangle((x+3,y+3,x+tw-4,y+th-4),fill='white',outline='#999999')
        for k,(name,im) in enumerate(zip(('Original','White','Dark','Alpha'),(orig,white.convert('RGB'),dark.convert('RGB'),rgba.getchannel('A').convert('RGB')))):
            thumb=ImageOps.contain(im,(pw-8,ph-10),Image.Resampling.LANCZOS)
            xx=x+5+k*(pw+6); canvas.paste(thumb,(xx+(pw-thumb.width)//2,y+23+(ph-thumb.height)//2)); draw.text((xx+5,y+6),name,font=font(17),fill='black')
        draw.text((x+10,y+th-25),f'{r["crop_id"]} | class {r["category_id"]}',font=font(20),fill='black')
    canvas.save(path,quality=95,subsampling=0)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--reserve',type=float,default=.20); p.add_argument('--audit-only',action='store_true'); args=p.parse_args()
    require(math.isfinite(args.reserve) and 0<=args.reserve<=.5,'Reserve must be 0 to 0.5')
    base,maskdir,rows,needs,hashes=load_and_audit(args.root.resolve()); selected,remaining,coverage=select(rows,needs,args.reserve)
    output=maskdir/f'mask_qc_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'; output.mkdir(exist_ok=False)
    write_json(output/'qc_summary.json',{'status':'INCOMPLETE_DO_NOT_USE','training_approved':False})
    write_csv(output/'class_mask_coverage.csv',coverage)
    # Shuffle across classes to avoid anchoring, with explicit page mapping.
    random.Random(42).shuffle(selected)
    records=[]; page_count=0
    if not args.audit_only:
        for start in range(0,len(selected),12):
            page_no=start//12+1; batch=selected[start:start+12]; folder=output/'contact_sheets'/f'batch_{(page_no-1)//10+1:02d}'; folder.mkdir(parents=True,exist_ok=True)
            name=f'mask_qc_page_{page_no:03d}.jpg'; render(base,maskdir,batch,folder/name,page_no); page_count+=1
            for r in batch:
                records.append({'page':name,'crop_id':r['crop_id'],'category_id':r['category_id'],'rgba_pixel_sha256':r['rgba_pixel_sha256'],'status':r['status'],'flags':';'.join(r['flags']),'decision':'PENDING','reason':''})
            if page_no%10==0 or start+12>=len(selected): print(f'SHEETS {page_no}/{math.ceil(len(selected)/12)}',flush=True)
        write_csv(output/'mask_qc_selection.csv',records)
        write_csv(output/'gemini_mask_review_template.csv',[{k:r[k] for k in ('page','crop_id','category_id','decision','reason')} for r in records])
    write_csv(output/'unselected_reserve.csv',[{'crop_id':r['crop_id'],'category_id':r['category_id'],'rgba_pixel_sha256':r['rgba_pixel_sha256'],'status':r['status'],'flags':';'.join(r['flags']),'decision':'PENDING'} for r in remaining])
    # All manifest and split inputs must remain unchanged throughout review generation.
    require(digest(base/'crop_manifest.jsonl')==hashes['crop_manifest_sha256'] and digest(maskdir/'mask_manifest.jsonl')==hashes['mask_manifest_sha256'],'Input changed during generation')
    summary={'status':'MASK_INTEGRITY_PASS_VISUAL_QC_REQUIRED' if args.audit_only else 'MASK_QC_SHEETS_COMPLETE_VISUAL_REVIEW_REQUIRED',**hashes,'input_crops':3264,'mask_candidates':3262,'failed_ids':sorted(FAILED),'required_objects':sum(needs.values()),'classes_needing_augmentation':54,'classes_with_candidate_shortfall':0,'classes_needing_priority_review':sum(q['required']>q['pending_qc'] for q in coverage),'minimum_priority_needed':sum(max(0,q['required']-q['pending_qc']) for q in coverage),'reserve_fraction':args.reserve,'round1_selected':len(selected),'round1_priority':sum(r['status']=='REVIEW_PRIORITY' for r in selected),'unselected_reserve':len(remaining),'class_counts':dict(Counter(r['category_id'] for r in selected)),'pages':page_count,'selection_sha256':digest(output/'mask_qc_selection.csv') if records else None,'visual_qc_performed':False,'approved':0,'training_approved':False,'output':str(output)}
    write_json(output/'qc_summary.json',summary); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print(f'MASK QC FAILED: {exc}',file=sys.stderr); sys.exit(1)
