"""DATA-V3 stage 4: extract screened, padded pill crops for local visual QC.

Run from project root. Pillow only. No masks, synthesis, training, or changes
to DATA-V2. Default: up to 3 samples per class below 40. --full requests two
candidate crops per missing object, NOT final approved objects.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw, ImageOps

ROOT = Path('external_data')
SCREEN = ROOT / 'reports' / 'leakage_screen'
ALLOWED_IMAGES = {f'TS_{n}_조합.zip' for n in (1, 3, 4, 6, 8)}
ALLOWED_LABELS = {f'TL_{n}_조합.zip' for n in (1, 3, 4, 5, 6, 7, 8)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def family(name):
    m = re.fullmatch(r'k-([0-9-]+)_.+', name)
    require(m is not None, f'Invalid capture family: {name}')
    return tuple(sorted(map(int, m[1].split('-'))))


def xyxy(obj, w, h):
    x, y, bw, bh = map(float, obj['bbox'])
    require(all(math.isfinite(v) for v in (x,y,bw,bh)) and 0 <= x < x+bw <= w and 0 <= y < y+bh <= h, 'Invalid bbox')
    return x,y,x+bw,y+bh


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def crop_rectangle(box, neighbors, w, h):
    # Keep context for later segmentation; never knowingly include another bbox.
    for p in (.12, .08, .04, 0):
        x,y,r,b = box
        margin = p * max(r-x,b-y)
        rect = (max(0,math.floor(x-margin)), max(0,math.floor(y-margin)),
                min(w,math.ceil(r+margin)), min(h,math.ceil(b+margin)))
        if not any(intersects(rect,n) for n in neighbors):
            return rect
    return None


def load_inputs():
    for file in ('train.txt','val.txt','val_ids.txt','class_map.csv','excluded.txt'):
        require((Path('splits')/file).read_text(encoding='utf-8-sig') ==
                (Path('data/splits_check')/file).read_text(encoding='utf-8-sig'), f'DATA-V2 mismatch: {file}')
    classes = read_csv(Path('splits/class_map.csv'))
    cmap = {int(r['category_id']): r for r in classes}
    require(len(classes)==len(cmap)==56 and {int(r['yolo_id']) for r in classes}==set(range(56)), 'Invalid class map')
    counts = Counter()
    splits = {}
    for name, n_img, n_obj in [('train',196,660), ('val',34,105)]:
        coco = read_json(Path(f'data/splits/{name}.json'))
        expected = set(Path(f'splits/{name}.txt').read_text(encoding='utf-8-sig').splitlines())
        ids = {r['id'] for r in coco['images']}
        names = {r['file_name'] for r in coco['images']}
        require(len(coco['images'])==len(ids)==len(expected)==n_img and names==expected, f'Split names mismatch: {name}')
        require(len(coco['annotations'])==n_obj and {r['id'] for r in coco['categories']}==set(cmap), f'COCO mismatch: {name}')
        require(all(r['image_id'] in ids and r['category_id'] in cmap for r in coco['annotations']), f'Bad COCO references: {name}')
        if name=='train':
            counts.update(r['category_id'] for r in coco['annotations'])
        splits[name]=names
    require(not splits['train'] & splits['val'] and len(counts)==56, 'Invalid fixed split')
    summary = read_json(SCREEN/'screen_summary.json')
    require(summary['status']=='SCREEN_COMPLETE_VISUAL_QC_REQUIRED', 'Run leakage screening first')
    rows = [json.loads(s) for s in (SCREEN/'train_screened_candidates.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    require(len(rows)==summary['passed'] and len({r['source_name'] for r in rows})==len(rows) and len({r['sha256'] for r in rows})==len(rows), 'Screen manifest mismatch')
    all_counts, modes, available = Counter(), Counter(), Counter()
    pools = defaultdict(list)
    for r in rows:
        require(r['split']=='train' and r['image_archive'] in ALLOWED_IMAGES and r['mode'] in ('crop_candidate','direct_candidate') and r['leakage_screen']=='pass_visual_qc_required', 'Unexpected or prohibited screened source')
        require(PurePosixPath(r['image_member'].replace('\\','/')).stem.casefold()==r['source_name'], 'Source identity mismatch')
        require(re.fullmatch('[0-9a-f]{64}',r['sha256']) is not None, 'Invalid source hash')
        fam = family(r['source_name'])
        w,h = r['width'],r['height']
        require(isinstance(w,int) and isinstance(h,int) and w>0 and h>0, 'Invalid dimensions')
        objects = r['objects']
        require(Counter(fam)==Counter(o['category_id'] for o in objects), 'Object list mismatch')
        boxes = [xyxy(o,w,h) for o in objects]
        n_target=0
        modes[r['mode']]+=1
        for i,o in enumerate(objects):
            cid=o['category_id']
            require(o['label_archive'] in ALLOWED_LABELS and (o['width'],o['height'])==(w,h), 'Unexpected label archive or dimensions')
            if cid not in cmap:
                require(o['yolo_id'] is None, 'Unknown mapped class')
                continue
            require(o['yolo_id']==int(cmap[cid]['yolo_id']) and o['item_seq']==int(cmap[cid]['item_seq']), 'Class identity mismatch')
            all_counts[cid]+=1
            n_target+=1
            if r['mode']!='crop_candidate':
                continue
            available[cid]+=1
            rect=crop_rectangle(boxes[i], boxes[:i]+boxes[i+1:],w,h)
            if rect is not None:
                pools[cid].append((r,o,i,fam,rect))
        require(n_target>0 and (n_target==len(objects))==(r['mode']=='direct_candidate'), 'Candidate mode mismatch')
    coverage_rows=read_csv(SCREEN/'screened_class_coverage.csv')
    coverage={int(r['category_id']):int(r['screened_target_objects']) for r in coverage_rows}
    require(len(coverage_rows)==56 and set(coverage)==set(cmap) and all(all_counts[c]==coverage[c] for c in cmap), 'Coverage report mismatch')
    require(sum(all_counts.values())==summary['target_objects'] and len(all_counts)==summary['covered_classes'] and all(v==summary['counts'][k+'_pass'] for k,v in modes.items()), 'Screen summary mismatch')
    return cmap, counts, available, pools, summary


def ordered_candidates(items, rng):
    # One candidate per combination proxy before revisiting combinations.
    # A pill combination is only a proxy, not a verified capture-session ID.
    groups=defaultdict(list)
    for item in items:
        groups[item[3]].append(item)
    keys=sorted(groups)
    rng.shuffle(keys)
    queues=deque()
    for key in keys:
        rng.shuffle(groups[key])
        queues.append(deque(groups[key]))
    while queues:
        q=queues.popleft()
        yield q.popleft()
        if q:
            queues.append(q)


def extract(archives, row, rect):
    z=archives[row['image_archive']]
    info=z.getinfo(row['image_member'])
    require((info.CRC,info.file_size)==(row['crc32'],row['bytes']), 'Source archive changed')
    raw=z.read(info)
    require(hashlib.sha256(raw).hexdigest()==row['sha256'], 'Source hash changed since screening')
    with Image.open(io.BytesIO(raw)) as im:
        require(im.size==(row['width'],row['height']), 'Image dimensions changed')
        require(im.getexif().get(274,1)==1, 'Nontrivial EXIF orientation; bbox alignment not verified')
        return im.convert('RGB').crop(rect)


def sheets(out, records):
    # Raw crop + annotation outline on thumbnails only. PNG crops remain clean.
    per_page=24
    for start in range(0,len(records),per_page):
        page=Image.new('RGB',(4*250,6*220),'#e9e9e9')
        draw=ImageDraw.Draw(page)
        for j,r in enumerate(records[start:start+per_page]):
            x,y=(j%4)*250,(j//4)*220
            with Image.open(out/r['crop_path']) as crop:
                thumb=ImageOps.contain(crop,(236,176),Image.Resampling.LANCZOS)
                dx,dy=x+(250-thumb.width)//2,y+4
                page.paste(thumb,(dx,dy))
                bx,by,bw,bh=r['bbox_crop_xywh']
                sx,sy=thumb.width/crop.width,thumb.height/crop.height
                draw.rectangle((dx+bx*sx,dy+by*sy,dx+(bx+bw)*sx,dy+(by+bh)*sy),outline='#ff3030',width=2)
            draw.text((x+7,y+182),r['crop_id'],fill='black')
            draw.text((x+7,y+198),f"class {r['category_id']} / YOLO {r['yolo_id']}",fill='black')
        page.save(out/'contact_sheets'/f'page_{start//per_page+1:03}.jpg',quality=92)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',type=int,default=40,choices=(30,40))
    p.add_argument('--full',action='store_true',help='Candidate pool only; use after sample QC')
    p.add_argument('--sample-per-class',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--run-id',default='v1',help='New output suffix; never overwrites a previous run')
    args=p.parse_args()
    require(1<=args.sample_per_class<=10 and re.fullmatch(r'[A-Za-z0-9_-]{1,32}',args.run_id), 'Invalid options')
    for path in ROOT.rglob('*'):
        if path.is_file() and re.fullmatch(r'(?:TS|TL)_2_조합\.zip(?:\.part\d+)?',path.name,re.I):
            raise ValueError(f'Prohibited source present: {path}')
    cmap, original, available, pools, summary=load_inputs()
    mode='full' if args.full else 'sample'
    out=ROOT/'crops'/f'target{args.target}_{mode}_{args.run_id}'
    out.mkdir(parents=True,exist_ok=False)
    (out/'images').mkdir()
    (out/'contact_sheets').mkdir()
    write_json(out/'run_status.json',{'status':'INCOMPLETE_DO_NOT_USE','target':args.target,'mode':mode})
    rng=random.Random(args.seed)
    records, report=[],[]
    with ExitStack() as stack, (out/'crop_manifest.jsonl').open('w',encoding='utf-8') as mf:
        archives={name:stack.enter_context(zipfile.ZipFile(ROOT/'archives'/'images'/name)) for name in sorted(ALLOWED_IMAGES)}
        for cid in sorted(cmap,key=lambda c:int(cmap[c]['yolo_id'])):
            deficit=max(0,args.target-original[cid])
            quota=2*deficit if args.full else min(args.sample_per_class,deficit)
            selected=0
            seen_names, seen_pixels, used_families=set(),set(),set()
            for r,o,i,fam,rect in ordered_candidates(pools[cid],rng):
                if selected>=quota:
                    break
                if r['source_name'] in seen_names:
                    continue
                crop=extract(archives,r,rect)
                digest=hashlib.sha256(f'{crop.width}x{crop.height}:'.encode()+crop.tobytes()).hexdigest()
                if digest in seen_pixels:
                    continue
                seen_names.add(r['source_name']); seen_pixels.add(digest); used_families.add(fam)
                selected+=1
                crop_id=f'c{cid}_{selected:04d}'
                path=f'images/{crop_id}.png'
                crop.save(out/path)
                x,y,w,h=o['bbox']
                rec={'crop_id':crop_id,'crop_path':path,'category_id':cid,'yolo_id':o['yolo_id'],'item_seq':o['item_seq'],
                     'source_split':'train','source_name':r['source_name'],'source_sha256':r['sha256'],
                     'image_archive':r['image_archive'],'image_member':r['image_member'],'source_object_index':i,
                     'label_archive':o['label_archive'],'label_member':o['label_member'],'combination_proxy':list(fam),
                     'source_bbox_xywh':o['bbox'],'crop_rect_xyxy':list(rect),'bbox_crop_xywh':[x-rect[0],y-rect[1],w,h],
                     'crop_width':crop.width,'crop_height':crop.height,'crop_pixel_sha256':digest,
                     'qc_status':'PENDING','mask_status':'NOT_CREATED'}
                records.append(rec)
                mf.write(json.dumps(rec,ensure_ascii=False)+'\n')
            report.append({'category_id':cid,'name':cmap[cid]['name'],'original_objects':original[cid],
                           'target':args.target,'deficit':deficit,'crop_only_objects':available[cid],
                           'nonoverlap_candidates':len(pools[cid]),'distinct_candidate_combinations':len({x[3] for x in pools[cid]}),
                           'requested_crops':quota,'extracted':selected,'unique_combinations_selected':len(used_families),
                           'shortfall':max(0,quota-selected),'approved':0})
            if quota:
                print(f'CLASS {cid}: original={original[cid]} deficit={deficit} crops={selected}/{quota} combinations={len(used_families)}',flush=True)
    write_csv(out/'class_crop_coverage.csv',report,list(report[0]))
    write_csv(out/'visual_qc.csv',[{'crop_id':r['crop_id'],'category_id':r['category_id'],'decision':'PENDING','notes':''} for r in records],['crop_id','category_id','decision','notes'])
    sheets(out,records)
    result={'status':'CROP_COMPLETE_VISUAL_QC_REQUIRED','mode':mode,'target':args.target,'seed':args.seed,
            'source_screen_passed':summary['passed'],'classes_needing_augmentation':sum(r['deficit']>0 for r in report),
            'additional_objects_needed':sum(r['deficit'] for r in report),'requested_crops':sum(r['requested_crops'] for r in report),
            'extracted_crops':len(records),'classes_with_candidate_shortfall':sum(r['shortfall']>0 for r in report),
            'classes_with_crop_pool_below_deficit':sum(r['nonoverlap_candidates']<r['deficit'] for r in report),
            'approved_crops':0,'mask_created':False,'training_approved':False,'output':str(out)}
    write_json(out/'run_status.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print('CROP COMPLETE (visual QC required; not training data)',flush=True)


if __name__=='__main__':
    main()
