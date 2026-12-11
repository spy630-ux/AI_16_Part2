"""Targeted DATA-V3 class consistency QC after Gemini second review.
Run from project root. Requires Pillow and make_crop_second_qc_sheets.py.
Uses only train references and existing external source archives. No source edits.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
# Support direct CLI execution from the repository root and package imports.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.s02_data_aug.s03_quality_control.make_crop_second_qc_sheets import MANIFEST_SHA, font, read_crop, require

CLASSES = (3544, 16232, 16262, 20014, 30308, 32310)
SUSPECT = frozenset('c3544_0019 c16232_0009 c16262_0018 c16262_0036 c20014_0047 c30308_0001 c30308_0052 c32310_0016'.split())
HOLD = frozenset('c1900_0029 c3544_0019 c3544_0029 c18147_0052 c21325_0043 c21771_0049 c22347_0046 c32310_0022 c33009_0007 c16262_0018 c20014_0043 c3832_0010 c32310_0016 c20014_0047 c21325_0007 c16232_0009'.split())
CONDITIONAL = frozenset('c30308_0001 c16262_0036 c30308_0052 c20014_0007 c20014_0013'.split())


def select(rows):
    byid = {r['crop_id']: r for r in rows}
    require(len(rows)==len(byid)==3283 and len(HOLD)==16 and len(CONDITIONAL)==5
            and not HOLD & CONDITIONAL and (SUSPECT | HOLD | CONDITIONAL)<=set(byid), 'Unexpected input or review snapshot')
    hashes = {byid[c]['source_sha256'] for c in SUSPECT}
    groups = defaultdict(list)
    for r in rows:
        if r['source_sha256'] in hashes:
            groups[r['source_sha256']].append(r)
    chosen = [r for r in rows if r['category_id'] in CLASSES or
              (r['source_sha256'] in hashes and r['crop_id'] not in HOLD)]
    return chosen, groups


def write_csv(path, rows, fields):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def boxed_crop(im, box):
    x,y,w,h = map(float,box)
    require(all(math.isfinite(v) for v in (x,y,w,h)) and 0<=x<x+w<=im.width and 0<=y<y+h<=im.height, 'Invalid reference bbox')
    return im.crop((math.floor(x),math.floor(y),math.ceil(x+w),math.ceil(y+h)))


def train_refs(root, classes):
    train = json.loads((root/'data/splits/train.json').read_text(encoding='utf-8-sig'))

    expected_sha = '389126d0c8be336b8c68f163457cc41135b5c11224dc0e0ee6707aa601701d46'
    require(
        hashlib.sha256((root/'data/splits/train.json').read_bytes()).hexdigest() == expected_sha
        and len(train['images']) == 196
        and len(train['annotations']) == 660,
        'Train split mismatch'
    )

    ims = {i['id']:i for i in train['images']}
    cat = {c['id']:c['name'] for c in train['categories']}
    refs = defaultdict(list)
    base = (root/'data/train_images').resolve()

    for cid in sorted(classes):
        seen = set()
        for a in sorted(train['annotations'], key=lambda a:a['id']):
            if a['category_id'] != cid or a['image_id'] in seen:
                continue

            rec = ims[a['image_id']]
            p = (base/rec['file_name']).resolve()
            require(p.is_relative_to(base), 'Unsafe reference path')

            with Image.open(p) as raw:
                require(raw.size==(rec['width'],rec['height']), 'Train image size mismatch')
                crop = boxed_crop(raw.convert('RGB'),a['bbox'])

            refs[cid].append((f'Train {a["image_id"]} / ann {a["id"]}',crop))
            seen.add(a['image_id'])

            if len(refs[cid]) == 4:
                break

        require(refs[cid], f'No train reference for class {cid}')

    return refs, cat

def put(draw, canvas, im, x, y, w, h):
    thumb = ImageOps.contain(im,(w,h),Image.Resampling.LANCZOS)
    canvas.paste(thumb,(x+(w-thumb.width)//2,y+(h-thumb.height)//2))


def render_class(cid, refs, batch, path, page):
    tw, th, cols = 410, 360, 4
    top = 345
    canvas = Image.new('RGB',(tw*cols,top+math.ceil(len(batch)/cols)*th),'#eeeeee'); draw = ImageDraw.Draw(canvas)
    draw.text((12,10),f'CLASS {cid} | page {page:02d} | compare shapes / imprints',font=font(26),fill='black')
    draw.text((12,45),'TRAIN ANNOTATIONS (REFERENCE ONLY - not verified drug identity)',font=font(19),fill='#333333')
    for i,(label,im) in enumerate(refs):
        x=i*tw; draw.rectangle((x+5,73,x+tw-5,314),fill='#e0effa')
        put(draw,canvas,im,x+8,78,tw-16,205)
        draw.text((x+12,286),label,font=font(18),fill='black')
    draw.text((12,319),'EXTERNAL CROPS - review each candidate independently',font=font(18),fill='black')
    for j,(r,im) in enumerate(batch):
        x=(j%cols)*tw; y=top+(j//cols)*th
        draw.rectangle((x+4,y+4,x+tw-4,y+th-4),fill='white',outline='#aaaaaa')
        put(draw,canvas,im,x+8,y+9,tw-16,th-52)
        draw.text((x+12,y+th-39),f'{r["crop_id"]} | class {cid}',font=font(21),fill='black')
    canvas.save(path,'JPEG',quality=95,subsampling=0)


def source_evidence(root, groups, out):
    records = []
    with ExitStack() as stack:
        archives = {}
        def get(kind,name):
            require(re.fullmatch(r'(TS|TL)_\d+_조합\.zip',name), 'Invalid archive name')
            key = (kind,name)
            if key not in archives:
                archives[key] = stack.enter_context(zipfile.ZipFile(root/'external_data/archives'/kind/name))
            return archives[key]
        for n,(digest,rows) in enumerate(sorted(groups.items()),1):
            first=rows[0]; raw=get('images',first['image_archive']).read(first['image_member'])
            require(hashlib.sha256(raw).hexdigest()==digest,'Source hash mismatch')
            with Image.open(io.BytesIO(raw)) as f: im=f.convert('RGB')
            marked=im.copy(); d=ImageDraw.Draw(marked)
            for r in rows:
                require(r['image_archive']==first['image_archive'] and r['image_member']==first['image_member'],'Source group mismatch')
                x,y,w,h=r['source_bbox_xywh']; ident=r['crop_id']; rect=r['crop_rect_xyxy']
                crop=im.crop(tuple(rect)); require(hashlib.sha256(f'{crop.width}x{crop.height}:'.encode()+crop.tobytes()).hexdigest()==r['crop_pixel_sha256'],f'Original crop reconstruction mismatch: {ident}')
                label=json.loads(get('labels',r['label_archive']).read(r['label_member']))
                li,=label['images']; la,=label['annotations']
                require(int(li['drug_N'].split('-')[-1])==r['category_id'] and int(li['dl_mapping_code'].split('-')[-1])==r['category_id'] and int(li['item_seq'])==r['item_seq'] and tuple(map(float,la['bbox']))==tuple(map(float,r['source_bbox_xywh'])) and str(li['file_name']).casefold()==Path(r['image_member']).name.casefold(), f'Source label mismatch: {ident}')
                d.rectangle((x,y,x+w,y+h),outline='#ff2020',width=5)
                d.text((x,max(0,y-30)),ident,font=font(24),fill='#ffffff',stroke_width=2,stroke_fill='#000000')
                records.append({'source_sheet':f'source_{n:02d}.jpg','crop_id':ident,'category_id':r['category_id'],'source_name':r['source_name'],'source_sha256':digest,'source_label_matches_manifest':True,'source_crop_hash_matches':True})
            # Keep unmarked and marked source side-by-side.
            thumb=ImageOps.contain(im,(850,1100),Image.Resampling.LANCZOS)
            other=ImageOps.contain(marked,(850,1100),Image.Resampling.LANCZOS)
            canvas=Image.new('RGB',(1740,1160),'#eeeeee'); draw=ImageDraw.Draw(canvas)
            draw.text((12,10),f'SOURCE {n:02d} | original / annotated source (metadata may be wrong)',font=font(24),fill='black')
            canvas.paste(thumb,(12,50));canvas.paste(other,(880,50));canvas.save(out/f'source_{n:02d}.jpg','JPEG',quality=95,subsampling=0)
    return records


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path.cwd()); args=ap.parse_args()
    try:
        root=args.root.resolve(); base=root/'external_data/crops/target40_full_v1'
        raw=(base/'crop_manifest.jsonl').read_bytes(); require(hashlib.sha256(raw).hexdigest()==MANIFEST_SHA,'Manifest changed')
        rows=[json.loads(s) for s in raw.decode('utf-8-sig').splitlines() if s.strip()]; chosen,groups=select(rows)
        byclass=defaultdict(list)
        for r in chosen: byclass[r['category_id']].append(r)
        refs,names=train_refs(root, byclass)
        out=base/f'class_qc_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'; out.mkdir(exist_ok=False)
        (out/'class_sheets').mkdir(); (out/'source_sheets').mkdir()
        summary={'status':'INCOMPLETE_DO_NOT_USE','manifest_sha256':MANIFEST_SHA,'training_approved':False};(out/'class_qc_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        proof=source_evidence(root,groups,out/'source_sheets')
        records=[]; selection=[]
        for cid, candidates in sorted(byclass.items()):
            for start in range(0,len(candidates),12):
                page=start//12+1; name=f'class_{cid}_page_{page:02d}.jpg'; batch=candidates[start:start+12]
                render_class(cid,refs[cid],[(r,read_crop(base,r)) for r in batch],out/'class_sheets'/name,page)
                for r in batch:
                    ident=r['crop_id']; q={'page':name,'crop_id':ident,'category_id':cid,'decision':'PENDING','reason':''}; records.append(q)
                    selection.append({**q,'class_name':names[cid],'previous_decision':'HOLD' if ident in HOLD else 'CONDITIONAL' if ident in CONDITIONAL else 'APPROVE','crop_pixel_sha256':r['crop_pixel_sha256']})
            print(f'CLASS {cid}: {len(candidates)} crops',flush=True)
        write_csv(out/'gemini_class_review_template.csv',records,list(records[0])); write_csv(out/'class_qc_selection.csv',selection,list(selection[0])); write_csv(out/'source_evidence.csv',proof,list(proof[0]))
        summary.update(status='CLASS_QC_SHEETS_COMPLETE_VISUAL_REVIEW_REQUIRED',selected=len(records),class_counts={c:len(r) for c,r in byclass.items()},class_pages=len({r['page'] for r in records}),source_pages=len(groups),source_label_checks=len(proof),visual_qc_performed=False,output=str(out))
        (out/'class_qc_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(summary,indent=2,ensure_ascii=False));return 0
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as e:
        print(f'CLASS QC FAILED: {e}',file=sys.stderr);return 1


if __name__=='__main__': sys.exit(main())
