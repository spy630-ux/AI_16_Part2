"""Stage 5: local experimental pill alpha masks; all outputs need visual QC.

Dependencies: Pillow, NumPy, SciPy. Run from project root. No network, no
training, no source changes. Does not use validation or test images.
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

ROOT = Path('external_data/crops')
ALLOWED = {f'TS_{n}_조합.zip' for n in (1,3,4,6,8)}
SPECIAL = {2483:'dark_capsule',16688:'transparent_softgel',18357:'softgel',
           19232:'softgel',31885:'low_contrast_blue',32310:'softgel',22074:'low_contrast_or_blur'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha_pixels(im):
    return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()


def lab(rgb):
    # sRGB -> CIE Lab D65. Only the mask is calculated; RGB pixels unchanged.
    r = rgb.astype(np.float32) / 255
    r = np.where(r <= .04045, r/12.92, ((r+.055)/1.055)**2.4)
    xyz = r @ np.array([[.4124564,.2126729,.0193339], [.3575761,.7151522,.1191920], [.1804375,.0721750,.9503041]],dtype=np.float32)
    xyz /= np.array([.95047,1.,1.08883],dtype=np.float32)
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787*xyz+16/116)
    return np.stack((116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])),axis=-1)


def extent(mask):
    yy,xx=np.nonzero(mask)
    return (int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)) if len(xx) else None


def segment(im, bbox):
    w,h=im.size
    x,y,bw,bh=map(float,bbox)
    require(all(math.isfinite(v) for v in (x,y,bw,bh)) and 0<=x<x+bw<=w and 0<=y<y+bh<=h,'Invalid crop bbox')
    # Work on a bounded resolution; restore mask to original crop resolution.
    scale=min(1.,480/max(w,h))
    sw,sh=max(1,round(w*scale)),max(1,round(h*scale))
    if min(sw,sh)<12:
        return None,{'reason':'crop_too_small'}
    x,y,bw,bh=x*sw/w,y*sh/h,bw*sw/w,bh*sh/h
    px,py=np.meshgrid(np.arange(sw)+.5,np.arange(sh)+.5)
    inside=(px>=x)&(px<x+bw)&(py>=y)&(py<y+bh)
    # Reference the actual margin, away from the object whenever available.
    outside=~inside
    if outside.sum()<max(30,.025*sw*sh):
        return None,{'reason':'insufficient_background_margin'}
    a=lab(np.asarray(im.resize((sw,sh),Image.Resampling.LANCZOS)))
    bg=np.median(a[outside],axis=0)
    # Chromatic separation helps avoid copying blue-grey shadow pixels.
    delta=a-bg
    d=np.sqrt(.60*delta[...,0]**2+delta[...,1]**2+delta[...,2]**2)
    d=ndi.gaussian_filter(d,.7)
    noise=d[outside]
    p80=float(np.percentile(noise,80)); p95=float(np.percentile(noise,95))
    base=max(3.,p80+1.5)
    core=((px-(x+bw/2))/(max(1,bw)*.22))**2+((py-(y+bh/2))/(max(1,bh)*.22))**2<=1
    area_box=bw*bh
    best=None
    # Try several thresholds. Choose a connected object with plausible bbox
    # geometry; no forced oval, no invented pixels or automatic approval.
    for t in sorted({max(2.5,base*.65),base,base*1.25,max(base,p95+1),base*1.6,base*2.1}):
        seed=(d>=t)&inside
        seed=ndi.binary_closing(seed,iterations=max(1,min(3,round(min(bw,bh)*.012))))
        labels,n=ndi.label(seed)
        if not n:
            continue
        sizes=np.bincount(labels.ravel()); sizes[0]=0
        for k in np.argsort(sizes)[-3:]:
            if k==0 or not sizes[k]:
                continue
            m=ndi.binary_fill_holes(labels==k)
            box=extent(m)
            if box is None:
                continue
            mx,my,mr,mb=box
            rw,rh=(mr-mx)/bw,(mb-my)/bh
            fraction=float(m.sum()/area_box)
            center=float((m&core).sum()/max(1,core.sum()))
            if not (.25<=fraction<=.98 and .65<=rw<=1.08 and .65<=rh<=1.08 and center>=.6):
                continue
            # Geometry is only a heuristic. Small perimeter discontinuities
            # and deviation from label extent reduce the ranking.
            closeness=abs(1-rw)+abs(1-rh)
            border=float((m & ~inside).sum()/max(1,m.sum()))
            center_penalty=abs((mx+mr)/2-(x+bw/2))/bw+abs((my+mb)/2-(y+bh/2))/bh
            perimeter=int((m & ~ndi.binary_erosion(m)).sum())
            rough=perimeter/max(1,math.sqrt(float(m.sum())))
            score=2.3*closeness+2*center_penalty+2*(1-center)+5*border+.12*max(0,rough-5)+.35*abs(fraction-.70)
            if best is None or score<best[0]:
                best=(score,m,t,fraction,rw,rh,center)
    if best is None:
        return None,{'reason':'no_plausible_connected_mask','background_p95':round(p95,2)}
    score,m,t,fraction,rw,rh,center=best
    small=Image.fromarray(m.astype(np.uint8)*255)
    if small.size!=im.size:
        small=small.resize(im.size,Image.Resampling.LANCZOS)
    alpha=np.asarray(small).copy()
    # Clip any interpolation fringe outside the annotated bounding rectangle.
    # Exact original-resolution bbox is used, not the scaled working bbox.
    ox,oy,ow,oh=map(float,bbox)
    alpha[:max(0,math.floor(oy)),:]=0; alpha[min(h,math.ceil(oy+oh)):,:]=0
    alpha[:,:max(0,math.floor(ox))]=0; alpha[:,min(w,math.ceil(ox+ow)):]=0
    box=extent(alpha>=128)
    if box is None:
        return None,{'reason':'empty_mask'}
    flags=[]
    if min(rw,rh)<.85 or center<.9 or score>.65:
        flags.append('shape_or_extent_review')
    if fraction<.45 or fraction>.9:
        flags.append('area_review')
    if t<=p95:
        flags.append('weak_background_separation')
    if min(w,h)<64:
        flags.append('small_source_crop')
    return Image.fromarray(alpha),{'reason':'candidate_only','flags':flags,'foreground_fraction':round(fraction,4),
        'extent_ratio':[round(rw,3),round(rh,3)],'background_p95':round(p95,2),'threshold':round(t,2),'mask_bbox_xyxy':list(box)}


def tile(im, size=(170,132)):
    return ImageOps.contain(im,size,Image.Resampling.LANCZOS)


def contact_sheets(out, source, rows):
    # Each row: original, white composite, dark composite, mask.
    for start in range(0,len(rows),8):
        page=Image.new('RGB',(780,8*166),'#dddddd'); draw=ImageDraw.Draw(page)
        for j,r in enumerate(rows[start:start+8]):
            y=j*166
            with Image.open(source/r['crop_path']) as f:
                rgb=f.convert('RGB')
            pics=[rgb]
            if r['mask_path']:
                with Image.open(out/r['mask_path']) as f:
                    rgba=f.convert('RGBA')
                for color in ('white','#202020'):
                    bg=Image.new('RGBA',rgba.size,color); bg.alpha_composite(rgba); pics.append(bg.convert('RGB'))
                pics.append(rgba.getchannel('A').convert('RGB'))
            else:
                pics.extend([Image.new('RGB',rgb.size,'#aaaaaa')]*3)
            for i,pic in enumerate(pics):
                pic=tile(pic); page.paste(pic,(i*195+(195-pic.width)//2,y+4))
                draw.text((i*195+6,y+138),('Original','White','Dark','Alpha')[i],fill='black')
            draw.text((6,y+151),f"{r['crop_id']} | {r['status']} | {','.join(r['flags'])[:95]}",fill='black')
        page.save(out/'contact_sheets'/f'page_{start//8+1:03}.jpg',quality=94)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='target40_sample_v1')
    p.add_argument('--run-id',default='v1')
    args=p.parse_args()
    for s in (args.source,args.run_id):
        require(re.fullmatch(r'[A-Za-z0-9_-]{1,64}',s) is not None,'Invalid folder name')
    source=ROOT/args.source
    status=json.loads((source/'run_status.json').read_text(encoding='utf-8'))
    require(status['status']=='CROP_COMPLETE_VISUAL_QC_REQUIRED' and status['training_approved'] is False,'Invalid source crop status')
    rows=[json.loads(s) for s in (source/'crop_manifest.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    require(len(rows)==status['extracted_crops'] and len({r['crop_id'] for r in rows})==len(rows),'Crop count or identity mismatch')
    out=ROOT/f'{args.source}_masks_{args.run_id}'
    out.mkdir(exist_ok=False)
    for n in ('rgba','contact_sheets'):
        (out/n).mkdir()
    save_json(out/'run_status.json',{'status':'INCOMPLETE_DO_NOT_USE'})
    records=[]
    counts=Counter()
    for i,r in enumerate(rows,1):
        cid=r['category_id']; ident=r['crop_id']
        require(r['source_split']=='train' and r['image_archive'] in ALLOWED and r['qc_status']=='PENDING','Invalid source provenance')
        require(re.fullmatch(r'c\d+_\d+',ident) and r['crop_path']==f'images/{ident}.png','Invalid crop path')
        with Image.open(source/r['crop_path']) as f:
            im=f.convert('RGB')
        require(im.size==(r['crop_width'],r['crop_height']) and sha_pixels(im)==r['crop_pixel_sha256'],'Crop changed since extraction')
        alpha,metrics=segment(im,r['bbox_crop_xywh'])
        flags=metrics.get('flags',[]).copy()
        if cid in SPECIAL:
            flags.append(SPECIAL[cid])
        result={**r,'mask_path':None,'status':'MASK_FAILED' if alpha is None else 'REVIEW_PRIORITY' if flags else 'PENDING_QC',
                'mask_metrics':metrics,'flags':flags,'qc_status':'PENDING','mask_status':'FAILED' if alpha is None else 'CANDIDATE_ONLY'}
        if alpha is not None:
            im.putalpha(alpha)
            # Keep the source canvas and coordinates. No resizing of the RGB.
            path=f'rgba/{ident}.png'; im.save(out/path); result['mask_path']=path
            result['rgba_pixel_sha256']=sha_pixels(im)
        records.append(result); counts[result['status']]+=1
        if i%25==0 or i==len(rows):
            print(f'MASK {i}/{len(rows)} {dict(counts)}',flush=True)
    with (out/'mask_manifest.jsonl').open('w',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (out/'mask_visual_qc.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['crop_id','category_id','status','flags','decision','notes'])
        for r in records:writer.writerow([r['crop_id'],r['category_id'],r['status'],';'.join(r['flags']),'PENDING',''])
    contact_sheets(out,source,records)
    report={'status':'MASK_COMPLETE_VISUAL_QC_REQUIRED','source':str(source),'input_crops':len(rows),
            'mask_candidates':len(rows)-counts['MASK_FAILED'],'failed':counts['MASK_FAILED'],
            'priority_review':counts['REVIEW_PRIORITY'],'pending_qc':counts['PENDING_QC'],
            'approved':0,'training_approved':False,'output':str(out)}
    save_json(out/'run_status.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('MASK COMPLETE (visual QC required; not training data)',flush=True)


if __name__=='__main__':
    main()
