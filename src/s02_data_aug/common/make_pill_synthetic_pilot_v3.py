"""Paired V3 pilot: model the interior globally; retain only safe, connected
photographic rim pixels; synthesize calibrated texture and contact shadows.
Requires V1.1 script
beside this file and completed pilot_v1. CPU only; no training approval.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFilter, ImageOps
# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.s02_data_aug.common.make_pill_synthetic_pilot_v1_1 import (
    load_inputs, require, read_json, write_json, digest, local_path, transform,
    overlaps,
)


def rect_mask(shape, box, pad):
    h,w=shape; x,y,bw,bh=box
    out=np.zeros(shape,bool)
    out[max(0,math.floor(y-pad)):min(h,math.ceil(y+bh+pad)),
        max(0,math.floor(x-pad)):min(w,math.ceil(x+bw+pad))]=True
    return out


def reconstruct_background(reference, anns, rng):
    """No local hole filling and no interior pixel transfer. A single robust
    quadratic models the mat; only bright border-connected rim components
    may transfer pixels, outside every expanded original annotation.
    """
    rgb=np.asarray(reference.convert('RGB'),dtype=np.float32); H,W=rgb.shape[:2]
    outer=np.zeros((H,W),bool)
    for a in anns:
        pad=max(64,round(.30*max(a['bbox'][2:])))
        outer |= rect_mask((H,W),a['bbox'],pad)
    known=~outer
    require(known.mean()>.15,'Insufficient unmasked TRAIN background')
    yy,xx=np.ogrid[:H,:W]
    edge=np.minimum(np.minimum(xx,W-1-xx),np.minimum(yy,H-1-yy))
    center=known & (edge>=.13*min(W,H))
    require(center.sum()>1000,'Insufficient safe mat interior')
    lum=rgb@np.array([.2126,.7152,.0722],dtype=np.float32)
    med=float(np.median(lum[center])); mad=float(1.4826*np.median(np.abs(lum[center]-med)))
    # Detect genuine bright corner/rim regions without using object pixels.
    # A connected component must reach the image border AND remain peripheral.
    peripheral=edge<=.18*min(W,H)
    bright=known & peripheral & (lum>med+max(24.,4.5*mad))
    labels,_=ndi.label(bright,structure=np.ones((3,3),int))
    border_ids=np.unique(np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1])))
    border_ids=border_ids[border_ids!=0]
    rim=np.isin(labels,border_ids)
    # Reject isolated tiny speckles; component area is measured in pixels.
    if rim.any():
        areas=np.bincount(labels.ravel())
        rim &= areas[labels]>=max(32,int(.00004*H*W))
    rim_distance=ndi.distance_transform_edt(~rim) if rim.any() else np.full((H,W),np.inf)
    # Exclude potential rim glow and all original object/shadow regions.
    safe=known & (rim_distance>32) & (edge>=.035*min(W,H))
    safe &= (lum<med+max(18.,3.5*mad)) & (lum>med-max(25.,4.5*mad))
    gy,gx=np.mgrid[0:H:8,0:W:8]; keep=safe[gy,gx]
    require(keep.sum()>=1000,'Too little safe background for global fit')
    def features(x,y):
        return np.stack((np.ones_like(x),x,y,x*x,x*y,y*y),axis=-1)
    X=features(gx[keep]/max(1,W-1)*2-1,gy[keep]/max(1,H-1)*2-1)
    Y=rgb[gy[keep],gx[keep]]
    good=np.ones(len(Y),bool)
    for _ in range(5):
        coef=np.linalg.lstsq(X[good],Y[good],rcond=None)[0]
        residual=np.linalg.norm(Y-X@coef,axis=1)
        threshold=max(6.,float(np.quantile(residual[good],.90)))
        new=residual<=threshold
        if new.sum()<1000: break
        good=new
    coef=np.linalg.lstsq(X[good],Y[good],rcond=None)[0]
    require(np.linalg.matrix_rank(X[good])==6,'Degenerate global background fit')
    x=np.linspace(-1,1,W,dtype=np.float32)[None,:]
    y=np.linspace(-1,1,H,dtype=np.float32)[:,None]
    field=(coef[0]+x[:,:,None]*coef[1]+y[:,:,None]*coef[2]+x[:,:,None]**2*coef[3]+
           (x*y)[:,:,None]*coef[4]+y[:,:,None]**2*coef[5]).astype(np.float32)
    lo,hi=np.quantile(Y[good],[.01,.99],axis=0)
    field=np.clip(field,lo-5,hi+5).astype(np.float32)
    # Only *statistics* of high-frequency texture are transferred.
    texture_safe=ndi.distance_transform_edt(safe)>8
    require(texture_safe.sum()>1000,'Insufficient texture samples')
    residual=rgb-ndi.gaussian_filter(rgb,(2,2,0),mode='reflect')
    values=residual[texture_safe][::8]; center_res=np.median(values,axis=0)
    sigma=np.clip(1.4826*np.median(np.abs(values-center_res),axis=0),.35,8.0)
    shared=rng.standard_normal((H,W),dtype=np.float32)
    grain=shared[:,:,None]*.85+rng.standard_normal((H,W,3),dtype=np.float32)*.35
    coarse=ndi.gaussian_filter(shared,1.1); coarse/=max(.1,float(coarse.std()))
    grain=grain*.85+coarse[:,:,None]*.25
    fill=np.clip(field+grain*sigma,0,255)
    # Feather only the peripheral rim, never a hole around an original pill.
    blend=np.clip(1-rim_distance/12,0,1)
    blend=blend*blend*(3-2*blend)
    # Smooth fade at the safety-mask boundary; zero inside exclusion zone.
    guard=np.clip(ndi.distance_transform_edt(known)/12,0,1)
    blend*=guard*guard*(3-2*guard)
    blend*=known & peripheral
    copied=blend>0
    require(not (copied&outer).any(),'Original object region must never be copied')
    require(not (copied&~peripheral).any(),'Interior pixels must never be copied')
    result=np.uint8(np.clip(rgb*blend[:,:,None]+fill*(1-blend[:,:,None]),0,255))
    return Image.fromarray(result,'RGB'),field,{
        'excluded_source_fraction':float(outer.mean()),
        'safe_fit_fraction':float(safe.mean()),
        'fit_samples':int(good.sum()),
        'rim_copy_fraction':float(copied.mean()),
        'rim_detected':bool(rim.any()),
        'source_mask_copy_pixels':int((copied&outer).sum()),
        'interior_copy_pixels':int((copied&~peripheral).sum()),
        'grain_sigma_rgb':sigma.tolist(),
        'retained_clean_fraction':float(known.mean()),
    }


def estimate_shadow(reference, field, anns):
    """Heuristic direction/strength from darker background just outside
    source boxes. No learned relighting; reject weak/noisy direction estimates.
    """
    a=np.asarray(reference.convert('RGB'),dtype=np.float32); H,W=a.shape[:2]
    dark=(field-a).mean(axis=2); yy,xx=np.mgrid[:H,:W]
    vector=np.zeros(2); total=0.; strengths=[]
    for i,ann in enumerate(anns):
        x,y,w,h=ann['bbox']; band=rect_mask((H,W),ann['bbox'],max(13,round(.12*max(w,h)))) & ~rect_mask((H,W),ann['bbox'],3)
        for j,other in enumerate(anns):
            if i!=j: band &= ~rect_mask((H,W),other['bbox'],12)
        select=band & (dark>5) & (dark<75)
        if select.sum()<30: continue
        weights=np.clip(dark[select]-4,0,45); cx=x+w/2; cy=y+h/2
        vector += [float(np.sum(weights*(xx[select]-cx)/max(w,1))),float(np.sum(weights*(yy[select]-cy)/max(h,1)))]
        total+=float(weights.sum()); strengths.extend(dark[select][::8].tolist())
    confidence=float(np.linalg.norm(vector)/max(1,total)); norm=float(np.linalg.norm(vector)); reliable=norm>0 and confidence>=.10 and len(strengths)>=40
    direction=vector/norm if reliable else np.array([0.,0.])
    strength=float(np.clip(np.median(strengths)/max(50,float(np.median(field))) if strengths else .07,.06,.32))
    if not reliable: strength=min(.10,strength)
    return direction,strength,confidence,bool(reliable)


def improve_matte(patch):
    """Feather only the outermost pixels; never erode the interior or rewrite
    imprint pixels. Edge RGB is gently pulled toward nearby interior color.
    Keep nonzero support so V1 and V3 bounding boxes remain comparable.
    """
    a=np.asarray(patch,dtype=np.uint8).copy(); alpha=a[:,:,3].astype(np.float32)/255
    support=alpha>0; padded=np.pad(support,1); dist=ndi.distance_transform_edt(padded)[1:-1,1:-1]
    interior=(dist>=3)&(alpha>=.98)
    if interior.any():
        _,ij=ndi.distance_transform_edt(~interior,return_indices=True)
        near=a[ij[0],ij[1],:3].astype(np.float32)
        weight=np.clip((2.2-dist)/2.2,0,.40)*support
        a[:,:,:3]=np.uint8(np.round(a[:,:,:3]*(1-weight[:,:,None])+near*weight[:,:,None]))
    # Reduce opacity at hard outer boundary, leave >2 px interior untouched.
    atten=np.where(dist<=1.45,.70,np.where(dist<=2,.90,1.0))
    a[:,:,3]=np.where(support,np.maximum(1,np.round(255*alpha*atten)),0).astype(np.uint8)
    return Image.fromarray(a,'RGBA')


def shadow_layer(size,patches,direction,strength):
    W,H=size; merged=np.zeros((H,W),np.float32)
    for im,(x,y,w,h) in patches:
        length=max(w,h); spread=max(2.5,min(12,length*.022)); shift=max(2,min(15,length*.028))
        dx,dy=np.round(direction*shift).astype(int)
        # Full-canvas layer safely handles near-border objects.
        layer=Image.new('L',size,0); layer.paste(im.getchannel('A'),(x+int(dx),y+int(dy)))
        wide=np.asarray(layer.filter(ImageFilter.GaussianBlur(spread)),dtype=np.float32)/255*strength
        contact=Image.new('L',size,0); contact.paste(im.getchannel('A'),(x,y))
        close=np.asarray(contact.filter(ImageFilter.GaussianBlur(max(1,spread*.35))),dtype=np.float32)/255*.055
        merged=1-(1-merged)*(1-wide)*(1-close)
    rgba=Image.new('RGBA',size,(0,0,0,0)); rgba.putalpha(Image.fromarray(np.uint8(np.clip(merged*255,0,255)),'L'));return rgba


def sheet(path, rows):
    tw,th=230,320; canvas=Image.new('RGB',(tw*5,th*len(rows)),'#ddd'); d=ImageDraw.Draw(canvas)
    for ri,(ref,bg,v1,v3,overlay,label) in enumerate(rows):
        for ci,(im,name) in enumerate(zip((ref,bg,v1,v3,overlay),('TRAIN reference','Clean plate','V1','V3','V3 BBox / class'))):
            im=ImageOps.contain(im,(tw-10,th-32));canvas.paste(im,(ci*tw+(tw-im.width)//2,ri*th+3));d.text((ci*tw+5,ri*th+th-27),name,fill='black')
        d.text((5,ri*th+th-14),label,fill='black')
    canvas.save(path,quality=94)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());args=ap.parse_args();root=args.root.resolve()
    split=root/'data/splits'; splits={s:digest(split/f'{s}.json') for s in ('train','val')}
    train,val,anns,sizes,pool,maskdir=load_inputs(root)
    masks={r['crop_id']:(r,im) for values in pool.values() for r,im,_ in values}
    v1=root/'external_data/synthetic/pilot_v1'; v3=root/'external_data/synthetic/pilot_v3'
    state=read_json(v1/'run_status.json'); prior=read_json(v1/'annotations.json')
    require(state['status']=='SYNTHETIC_PILOT_COMPLETE_VISUAL_QC_REQUIRED' and state['training_approved'] is False and state['train_val_sha256']==splits and state['review_sha256']==digest(maskdir/'mask_visual_qc_sam_v2_review.csv'),'V1 provenance/split/review changed')
    require(len(prior['images'])==20 and len(prior['annotations'])==67 and prior['categories']==train['categories'],'Unexpected V1 annotations')
    prov=[json.loads(line) for line in (v1/'provenance.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    require(len(prov)==67 and len({p['annotation_id'] for p in prov})==len({p['crop_id'] for p in prov})==len({p['source_sha256'] for p in prov})==67,'Invalid V1 provenance')
    pa={a['id']:a for a in prior['annotations']}; pi={i['id']:i for i in prior['images']}; refs={i['id']:i for i in train['images']}; byimage=defaultdict(list)
    require(len(pa)==67 and len(pi)==20 and not set(pi)&{i['id'] for i in train['images']+val['images']} and not set(pa)&{a['id'] for a in train['annotations']+val['annotations']},'V1 ID collision')
    for p in prov:
        a=pa[p['annotation_id']];r,im=masks[p['crop_id']]
        require(all(a[k]==p[k] for k in ('image_id','category_id','bbox')) and all(r[k]==p[k] for k in ('category_id','source_sha256','rgba_pixel_sha256')) and p['decision']=='APPROVE_PILOT_ONLY','V1 annotation / mask mismatch')
        ref=refs[p['reference_train_image_id']];require(ref['file_name']==p['reference_train_file'],'V1 reference mismatch')
        box=p['bbox'];x,y,w,h=box;require(0<=x<x+w<=976 and 0<=y<y+h<=1280 and a['area']==w*h,'V1 invalid bbox')
        patch=transform(im,p['target_longest_side'],p['angle_deg']);require(patch.size==(w,h),f'V1 transform changed: {p["crop_id"]}')
        patch=improve_matte(patch);require(patch.getchannel('A').getbbox()==(0,0,w,h),'V3 matte support changed')
        byimage[p['image_id']].append((p,patch))
    require(set(byimage)==set(pi) and Counter(map(len,byimage.values()))=={3:13,4:7},'Invalid V1 object distribution')
    for group in byimage.values():
        require(len({p['reference_train_image_id'] for p,_ in group})==1,'Multiple V1 references');boxes=[p['bbox'] for p,_ in group];require(not any(overlaps(a,b,0) for j,a in enumerate(boxes) for b in boxes[j+1:]),'V1 boxes overlap')
    require(not v3.exists(),f'Output exists: {v3}; preserve earlier result')
    for sub in ('images','backgrounds','contact_sheets'): (v3/sub).mkdir(parents=True,exist_ok=True)
    write_json(v3/'run_status.json',{'status':'IN_PROGRESS_NOT_APPROVED','training_approved':False})
    images=[];outanns=[];outprov=[];bgqc=[];tiles=[];counts=Counter()
    # Reserve the V2 ID range even when V2 is not installed. If it exists,
    # also check its actual IDs defensively. Variants are never merged.
    image_max=max(list(pi)+[i['id'] for i in train['images']+val['images']])+20
    ann_max=max(list(pa)+[a['id'] for a in train['annotations']+val['annotations']])+67
    v2_annotations=root/'external_data/synthetic/pilot_v2/annotations.json'
    if v2_annotations.is_file():
        old_v2=read_json(v2_annotations)
        image_max=max(image_max,*[i['id'] for i in old_v2['images']])
        ann_max=max(ann_max,*[a['id'] for a in old_v2['annotations']])
    next_image=image_max+1;next_ann=ann_max+1
    for n,old in enumerate(sorted(prior['images'],key=lambda i:i['file_name']),1):
        group=byimage[old['id']];ref=refs[group[0][0]['reference_train_image_id']];require(len(anns[ref['id']])==len(group),'Reference count mismatch')
        with Image.open(local_path(root/'data/train_images',ref['file_name'])) as f: original=f.convert('RGB')
        with Image.open(local_path(v1/'images',old['file_name'])) as f: oldimg=f.convert('RGB')
        require(original.size==oldimg.size==(976,1280),'Reference dimensions changed')
        bg,field,metrics=reconstruct_background(original,anns[ref['id']],np.random.default_rng(20261210+n));direction,strength,confidence,reliable=estimate_shadow(original,field,anns[ref['id']]);
        bg.save(v3/'backgrounds'/f'clean_plate_{n:03}.png');composite=bg.convert('RGBA');composite.alpha_composite(shadow_layer(bg.size,[(im,p['bbox']) for p,im in group],direction,strength))
        iid=next_image+n-1;name=f'synth_v3_{n:03}.png';images.append({'id':iid,'file_name':name,'width':976,'height':1280})
        for p,im in group:
            x,y,w,h=p['bbox'];composite.alpha_composite(im,(x,y));c=p['category_id'];counts[c]+=1;aid=next_ann+len(outanns)
            outanns.append({'id':aid,'image_id':iid,'category_id':c,'bbox':[x,y,w,h],'area':w*h,'iscrowd':0})
            outprov.append({**p,'v1_annotation_id':p['annotation_id'],'v1_image_id':p['image_id'],'annotation_id':aid,'image_id':iid,'bbox':[x,y,w,h],'variant':'paired_v3','decision':'APPROVE_PILOT_ONLY'})
        composite=composite.convert('RGB');composite.save(v3/'images'/name);overlay=composite.copy();draw=ImageDraw.Draw(overlay)
        for a in outanns[-len(group):]:
            x,y,w,h=a['bbox'];draw.rectangle((x,y,x+w-1,y+h-1),outline='#00ff00',width=3);draw.text((x+3,y+3),str(a['category_id']),fill='white',stroke_width=2,stroke_fill='black')
        bgqc.append({'file_name':name,'reference_train_image_id':ref['id'],'reference_train_file':ref['file_name'],**metrics,'shadow_dx':float(direction[0]),'shadow_dy':float(direction[1]),'shadow_strength':strength,'shadow_confidence':confidence,'direction_reliable':reliable,'visual_qc':'PENDING_CHECK_FOR_SOURCE_PILL_OR_SHADOW_RESIDUE'})
        tiles.append((original,bg,oldimg,composite,overlay,f'{n:03} | {len(group)} objects | ref {ref["id"]} | shadow confidence {confidence:.2f}'))
        if len(tiles)==4:sheet(v3/'contact_sheets'/f'page_{(n+3)//4:03}.jpg',tiles);tiles=[]
        print(f'V3 {n:02}/20 | {len(group)} objects | ref {ref["id"]} | safe fit={metrics["safe_fit_fraction"]:.2f} | rim={metrics["rim_copy_fraction"]:.3f} | shadow={strength:.2f}',flush=True)
    require(len(images)==20 and len(outanns)==67 and len(counts)==47,'Unexpected V3 counts')
    require(splits=={s:digest(split/f'{s}.json') for s in ('train','val')},'Original split changed')
    write_json(v3/'annotations.json',{'images':images,'annotations':outanns,'categories':train['categories']})
    with (v3/'provenance.jsonl').open('w',encoding='utf-8') as f:
        for p in outprov:f.write(json.dumps(p,ensure_ascii=False)+'\n')
    with (v3/'background_qc.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=bgqc[0].keys());wr.writeheader();wr.writerows(bgqc)
    with (v3/'class_coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['category_id','original_train','pilot_added']);wr.writerows((c,len(sizes[c]),counts[c]) for c in sorted(sizes))
    result={'status':'SYNTHETIC_V3_COMPLETE_VISUAL_QC_REQUIRED','images':20,'objects':67,'classes_used':47,'paired_with_v1':True,'same_67_crops_and_boxes':True,'train_val_unchanged':True,'train_val_sha256':splits,'review_sha256':state['review_sha256'],'training_approved':False,'background_qc_required':True,'do_not_merge_v1_v2_v3':True,'output':str(v3.relative_to(root))}
    write_json(v3/'run_status.json',result);print(json.dumps(result,indent=2));print('V3 COMPLETE (visual QC required; inspect clean plates for original pills/shadows)')


if __name__=='__main__':main()
