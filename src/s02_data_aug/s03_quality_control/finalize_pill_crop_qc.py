"""Freeze the reviewed DATA-V3 crop pool without modifying the original.

Run in the Windows project root with the existing .venv_pill_sam:
    python finalize_pill_crop_qc.py --class-review gemini_class_review_completed.csv

The first two review snapshots are the previously reconciled exception sets.
The third review CSV must be supplied and is checked against the actual manifest.
No mask or training approval is implied by this step.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

SOURCE = 'target40_full_v1'
DEST = 'target40_full_v1_qc1'
MANIFEST_SHA = '3548567f45f9b165246c75946a47706c8154fb299c6f2a82d5cba90297bc16de'
ROUND2_HOLD = set('c1900_0029 c3544_0019 c3544_0029 c18147_0052 c21325_0043 c21771_0049 c22347_0046 c32310_0022 c33009_0007 c16262_0018 c20014_0043 c3832_0010 c32310_0016 c20014_0047 c21325_0007 c16232_0009'.split())
ROUND2_CONDITIONAL = set('c30308_0001 c16262_0036 c30308_0052 c20014_0007 c20014_0013'.split())
ROUND3_HOLD = set('c3544_0019 c3544_0029 c16232_0009 c16262_0018 c20014_0047 c30308_0052 c32310_0016 c32310_0022'.split())
RELEASE_CLASS_ONLY = {'c30308_0001', 'c16262_0036'}
SUSPECT = {'c3544_0019', 'c16232_0009', 'c16262_0018', 'c16262_0036', 'c20014_0047', 'c30308_0001', 'c30308_0052', 'c32310_0016'}
CLASSES = {3544, 16232, 16262, 20014, 30308, 32310}
IMAGE_ARCHIVES = {f'TS_{n}_조합.zip' for n in (1,3,4,6,8)}
LABEL_ARCHIVES = {f'TL_{n}_조합.zip' for n in (1,3,4,5,6,7,8)}
SPLIT_SHA = {'train':'8c359ad436cea4c7632e113aa052019e7f2e912f4623fd23a0bea71c36c6518d',
             'val':'5180cf97cdbacaddf987f4be6025dbc014c4f1c6a571a5c34509794fc61d55e5'}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pixel_hash(im):
    return sha(f'{im.width}x{im.height}:'.encode() + im.tobytes())


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    require(bool(rows), f'Empty CSV: {path}')
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def expected_review(rows):
    byid = {r['crop_id']: r for r in rows}
    require(len(rows) == len(byid) == 3283, 'Expected 3283 unique crops')
    require((ROUND2_HOLD | ROUND2_CONDITIONAL | SUSPECT) <= set(byid), 'Prior QC snapshot does not match manifest')
    source_hashes = {byid[i]['source_sha256'] for i in SUSPECT}
    groups = defaultdict(list)
    for r in rows:
        if r['category_id'] in CLASSES or (r['source_sha256'] in source_hashes and r['crop_id'] not in ROUND2_HOLD):
            groups[r['category_id']].append(r)
    result = {r['crop_id']: (f'class_{c}_page_{i//12+1:02d}.jpg', c)
              for c, batch in groups.items() for i, r in enumerate(batch)}
    require(len(result) == 333, 'Unexpected class QC selection')
    return result


def plan(rows, review):
    expected = expected_review(rows)
    observed = {}
    for q in review:
        ident = q['crop_id']
        require(ident not in observed and ident in expected, f'Duplicate or unexpected review ID: {ident}')
        require((q['page'], int(q['category_id'])) == expected[ident], f'Review page/class mismatch: {ident}')
        require(q['decision'] in ('APPROVE', 'HOLD') and str(q.get('reason') or '').strip(), f'Incomplete review: {ident}')
        observed[ident] = q
    require(set(observed) == set(expected), 'Class review is incomplete')
    require({i for i,q in observed.items() if q['decision']=='HOLD'} == ROUND3_HOLD, 'Class review differs from verified snapshot')
    require(all(observed[i]['decision']=='APPROVE' for i in RELEASE_CLASS_ONLY), 'Class-only clearance missing')
    hold = ROUND2_HOLD | ROUND3_HOLD
    conditional = ROUND2_CONDITIONAL - hold - RELEASE_CLASS_ONLY
    ledger = []
    for r in rows:
        ident = r['crop_id']; q = observed.get(ident)
        previous = 'HOLD' if ident in ROUND2_HOLD else 'CONDITIONAL' if ident in ROUND2_CONDITIONAL else 'APPROVE'
        decision = 'HOLD' if ident in hold else 'CONDITIONAL' if ident in conditional else 'APPROVE'
        if ident in ROUND2_HOLD:
            reason = 'Prior HOLD retained; class-only approval cannot clear prior crop defect.'
        elif ident in ROUND3_HOLD:
            reason = 'New class review HOLD.'
        elif ident in conditional:
            reason = 'Prior geometry uncertainty remains; exclude from SAM.'
        elif ident in RELEASE_CLASS_ONLY:
            reason = 'Prior class-only concern cleared by targeted review.'
        else:
            reason = 'Retained prior reconciled APPROVE.'
        ledger.append({'crop_id':ident, 'category_id':r['category_id'], 'crop_pixel_sha256':r['crop_pixel_sha256'],
                       'round2_decision':previous, 'round3_decision':q['decision'] if q else 'NOT_SELECTED',
                       'round3_page':q['page'] if q else '', 'round3_reason':q['reason'] if q else '',
                       'decision':decision, 'reason':reason, 'scope':'CROP_CANDIDATE_ONLY_NOT_MASK_OR_TRAINING_APPROVAL'})
    require(Counter(q['decision'] for q in ledger)=={'APPROVE':3264,'HOLD':17,'CONDITIONAL':2}, 'Final QC counts mismatch')
    return ledger


def verify_sources(root, base, out, selected):
    groups = defaultdict(list)
    for r in selected:
        require(r['image_archive'] in IMAGE_ARCHIVES and r['label_archive'] in LABEL_ARCHIVES and r['source_split']=='train', 'Invalid source policy')
        groups[(r['image_archive'], r['image_member'])].append(r)
    count = 0
    with ExitStack() as stack:
        archives = {}
        def archive(kind, name):
            key = (kind,name)
            if key not in archives:
                archives[key] = stack.enter_context(zipfile.ZipFile(root/'external_data/archives'/kind/name))
            return archives[key]
        for (archive_name, member), records in sorted(groups.items()):
            raw = archive('images', archive_name).read(member)
            source_sha = sha(raw)
            with Image.open(io.BytesIO(raw)) as f:
                require(f.getexif().get(274,1)==1, f'Unverified orientation: {member}')
                original = f.convert('RGB')
            for r in records:
                ident = r['crop_id']; cid = r['category_id']
                require(re.fullmatch(rf'c{cid}_\d{{4,}}', ident) and r['crop_path']==f'images/{ident}.png', f'Unsafe path: {ident}')
                require(source_sha==r['source_sha256'], f'Source bytes changed: {ident}')
                label = json.loads(archive('labels',r['label_archive']).read(r['label_member']))
                li, = label['images']; la, = label['annotations']
                require(int(li['drug_N'].split('-')[-1])==cid and int(li['dl_mapping_code'].split('-')[-1])==cid and int(li['item_seq'])==r['item_seq'] and str(li['file_name']).casefold()==Path(member).name.casefold() and tuple(map(float,la['bbox']))==tuple(map(float,r['source_bbox_xywh'])), f'Label mismatch: {ident}')
                l,t,rr,b = r['crop_rect_xyxy']; x,y,w,h = map(float,r['source_bbox_xywh'])
                require(all(math.isfinite(v) for v in (x,y,w,h)) and all(isinstance(v,int) for v in (l,t,rr,b)) and 0<=l<rr<=original.width and 0<=t<b<=original.height and w>0 and h>0 and l<=x and t<=y and x+w<=rr and y+h<=b, f'Geometry mismatch: {ident}')
                require(tuple(map(float,r['bbox_crop_xywh']))==(x-l,y-t,w,h), f'Crop bbox mismatch: {ident}')
                recrop = original.crop((l,t,rr,b))
                path = base/r['crop_path']
                require(path.is_file() and not path.is_symlink(), f'Missing/unsafe crop: {ident}')
                with Image.open(path) as im:
                    require(im.format=='PNG' and im.mode=='RGB' and im.size==recrop.size==(r['crop_width'],r['crop_height']) and pixel_hash(im)==pixel_hash(recrop)==r['crop_pixel_sha256'], f'Crop pixels changed: {ident}')
                dest = out/r['crop_path']; shutil.copyfile(path,dest)
                with Image.open(dest) as im:
                    require(pixel_hash(im)==r['crop_pixel_sha256'], f'Copy verification failure: {ident}')
                count+=1
                if count%100==0 or count==len(selected):
                    print(f'SOURCE+LABEL+PIXELS {count}/{len(selected)}',flush=True)
    return count


def verify_splits(root, rows, coverage):
    splits = {}
    for name, expected in SPLIT_SHA.items():
        data = json.loads((root/f'data/splits/{name}.json').read_text(encoding='utf-8-sig'))
        require(sha(json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8'))==expected, f'{name} DATA-V2 checksum mismatch')
        splits[name]=data
    mapping_rows=csv_rows(root/'splits/class_map.csv')
    mapping={int(q['category_id']):int(q['yolo_id']) for q in mapping_rows}
    require(len(mapping_rows)==len(mapping)==56 and set(mapping.values())==set(range(56)), 'Invalid class map')
    require(all(mapping.get(r['category_id'])==r['yolo_id'] for r in rows),'Manifest class mapping changed')
    counts=Counter(a['category_id'] for a in splits['train']['annotations'])
    require(all(int(q['original_objects'])==counts[int(q['category_id'])] and int(q['deficit'])==max(0,40-counts[int(q['category_id'])]) for q in coverage),'Train class target mismatch')
    return {name:sha((root/f'data/splits/{name}.json').read_bytes()) for name in SPLIT_SHA}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--class-review',type=Path,required=True)
    p.add_argument('--plan-only',action='store_true',help='Check decisions without writing files or verifying archives')
    args=p.parse_args(); root=args.root.resolve(); base=root/'external_data/crops'/SOURCE; out=base.parent/DEST
    raw=(base/'crop_manifest.jsonl').read_bytes()
    require(sha(raw)==MANIFEST_SHA,'Original manifest changed')
    rows=[json.loads(s) for s in raw.decode('utf-8-sig').splitlines() if s.strip()]
    review_raw=args.class_review.read_bytes(); review=csv_rows(args.class_review)
    require(sha(args.class_review.read_bytes())==sha(review_raw),'Class CSV changed during read')
    ledger=plan(rows,review); approvals={q['crop_id'] for q in ledger if q['decision']=='APPROVE'}
    selected=[r for r in rows if r['crop_id'] in approvals]
    print('QC PLAN:',dict(Counter(q['decision'] for q in ledger)),flush=True)
    if args.plan_only: return
    status=json.loads((base/'run_status.json').read_text(encoding='utf-8-sig'))
    require(status['status']=='CROP_COMPLETE_VISUAL_QC_REQUIRED' and status['extracted_crops']==3283 and status['training_approved'] is False,'Unexpected original crop status')
    require(not out.exists(),f'Output already exists; not overwritten: {out}')
    counts=Counter(r['category_id'] for r in selected)
    coverage=csv_rows(base/'class_crop_coverage.csv'); byclass={int(q['category_id']):q for q in coverage}
    require(len(coverage)==len(byclass)==56 and sum(int(q['extracted']) for q in coverage)==3283 and sum(int(q['deficit']) for q in coverage)==1666,'Coverage snapshot mismatch')
    require(Counter(r['category_id'] for r in rows)==Counter({c:int(q['extracted']) for c,q in byclass.items() if int(q['extracted'])}),'Coverage/manifest mismatch')
    split_hashes=verify_splits(root,rows,coverage)
    out.mkdir(); (out/'images').mkdir()
    write_json(out/'run_status.json',{'status':'INCOMPLETE_DO_NOT_USE','training_approved':False})
    verified=verify_sources(root,base,out,selected)
    require(verified==len(selected)==3264,'Verified count mismatch')
    require(sha((base/'crop_manifest.jsonl').read_bytes())==MANIFEST_SHA,'Original manifest changed during verification')
    require(split_hashes==verify_splits(root,rows,coverage),'Original splits changed during verification')
    (out/'gemini_class_review_completed.csv').write_bytes(review_raw)
    write_csv(out/'crop_qc_final.csv',ledger)
    write_csv(out/'visual_qc.csv',[{'crop_id':r['crop_id'],'category_id':r['category_id'],'decision':'APPROVE','notes':'Crop only; mask QC pending'} for r in selected])
    with (out/'crop_manifest.jsonl').open('x',encoding='utf-8') as f:
        # Preserve legacy per-record PENDING required by SAM v2; crop approval is in the separate ledger.
        for r in selected: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    report=[]
    families=defaultdict(set)
    for r in selected: families[r['category_id']].add(tuple(r['combination_proxy']))
    for c,q in sorted(byclass.items()):
        n=counts[c]; deficit=int(q['deficit']); requested=int(q['requested_crops'])
        report.append({**q,'original_extracted':q['extracted'],'extracted':n,'approved':n,'unique_combinations_selected':len(families[c]),'shortfall':requested-n,'below_augmentation_deficit':max(0,deficit-n)})
    write_csv(out/'class_crop_coverage.csv',report)
    final={**status,'status':'CROP_COMPLETE_VISUAL_QC_REQUIRED','source':SOURCE,'extracted_crops':verified,'approved_crops':verified,'classes_with_candidate_shortfall':sum(q['shortfall']>0 for q in report),'classes_with_approved_pool_below_deficit':sum(q['below_augmentation_deficit']>0 for q in report),'original_manifest_sha256':MANIFEST_SHA,'filtered_manifest_sha256':sha((out/'crop_manifest.jsonl').read_bytes()),'class_review_sha256':sha(review_raw),'qc_ledger_sha256':sha((out/'crop_qc_final.csv').read_bytes()),'crop_visual_qc_decisions':dict(Counter(q['decision'] for q in ledger)),'train_val_sha256':split_hashes,'source_archive_bytes_rechecked':True,'source_labels_rechecked':True,'source_crop_pixels_rechecked':True,'mask_created':False,'training_approved':False,'output':str(out)}
    write_json(out/'run_status.json',final)
    print(json.dumps(final,ensure_ascii=False,indent=2),flush=True)
    print('CROP QC FREEZE COMPLETE; SAM MASK QC STILL REQUIRED',flush=True)


if __name__=='__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(f'QC FREEZE FAILED: {exc}',file=sys.stderr); sys.exit(1)
