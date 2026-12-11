"""DATA V3 — AUG150 final packager. Python 3.10+, Pillow.
Run from C:\\AI_Projects\\AI_16_Part2_DataAug. Default: read-only validation.
--build packages the standalone 1996/499 synthetic split; QC status is explicit.
Optional --sample-review records actual visual review; known issues block --build.
--draft permits local staging with known issues. Never approves training or uploads.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

SOURCE = 'external_data/synthetic/full_v3_aug150_resume_v1'

def need(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def js(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def json_bytes(x):
    return (json.dumps(x, ensure_ascii=False, indent=2)+'\n').encode('utf-8')

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def unique(items, field):
    out = {x[field]: x for x in items}
    need(len(out) == len(items), f'Duplicate {field}')
    return out

def safe_name(name):
    p = PurePosixPath(name)
    need(isinstance(name,str) and name and not p.is_absolute() and not any(x in ('.','..') for x in p.parts)
         and '\\' not in name and ':' not in name and p.as_posix()==name, f'Unsafe filename: {name}')
    return p

def img_path(folder, name, allow_basename=False):
    rel = safe_name(name)
    p = folder.joinpath(*rel.parts)
    if allow_basename and not p.is_file():
        p = folder / rel.name
    need(p.is_file() and p.resolve().is_relative_to(folder.resolve()), f'Missing/unsafe image: {p}')
    return p

def file_hashes(path, rec):
    with Image.open(path) as im:
        im.load()
        need(im.size == (rec['width'], rec['height']), f'Image dimension mismatch: {path}')
        im = im.convert('RGB')
        ph = hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
    return sha(path), ph

def inspect_coco(d, expected, name, quota=None):
    ii, aa, cc = [unique(d[k], 'id') for k in ('images','annotations','categories')]
    need((len(ii),len(aa),len(cc)) == (*expected,56), f'{name}: counts invalid')
    nn = unique(d['images'],'file_name')
    need(len({n.casefold() for n in nn})==len(nn), f'{name}: Windows filename collision')
    per = defaultdict(list)
    for i in ii.values():
        safe_name(i['file_name'])
        need(i['width']>0 and i['height']>0, f'{name}: invalid size')
    for a in aa.values():
        need(a['image_id'] in ii and a['category_id'] in cc, f'{name}: dangling annotation')
        im=ii[a['image_id']]; x,y,w,h=a['bbox']
        need(all(math.isfinite(v) for v in (x,y,w,h)) and x>=0 and y>=0 and w>0 and h>0
             and x+w<=im['width']+1e-6 and y+h<=im['height']+1e-6, f'{name}: invalid bbox {a["id"]}')
        if quota:
            need(a.get('area')==w*h and a.get('iscrowd')==0, f'{name}: synthetic area/crowd mismatch')
        per[a['image_id']].append(a)
    if quota:
        need(Counter(a['category_id'] for a in aa.values())==Counter({c:quota for c in cc}),f'{name}: class quota mismatch')
        need(all(len(per[i]) in (3,4) and len({a['category_id'] for a in per[i]})==len(per[i]) for i in ii), f'{name}: object layout mismatch')
    return ii,aa,cc,per

def sample_selection(images, by_image, prov, events, cats, seed=42):
    groups=defaultdict(set)
    for iid, pp in prov.items():
        if images[iid]['split']=='val':
            groups[tuple(sorted(str(r['source_id']) for r in pp))].add(iid)
    priority=set()
    for event in events:
        k=tuple(sorted(str(v) for v in event['source_ids']))
        need(groups.get(k), 'Unmatched fallback event')
        priority.update(groups[k])
    rng=random.Random(seed)
    chosen={i:'fallback_candidate' for i in sorted(priority)}
    for split,count in [('train',100),('val',50)]:
        ids=sorted(i for i in images if images[i]['split']==split)
        for i in rng.sample([i for i in ids if i not in chosen],count):
            chosen[i]='random'
        cover={a['category_id'] for i in chosen if images[i]['split']==split for a in by_image[i]}
        while cats-cover:
            i=max((i for i in ids if i not in chosen),key=lambda i:len({a['category_id'] for a in by_image[i]}-cover))
            more={a['category_id'] for a in by_image[i]}-cover
            need(more,'Sample class coverage failed')
            chosen[i]='class_coverage';cover.update(more)
    return chosen

def sample_qc(path, chosen, images, by_image):
    if path is None:
        return {'status':'PENDING','expected_sample_count':len(chosen),'reviewed':0}
    records=rows(path); idx=unique(records,'image_id')
    need(set(idx)=={str(i) for i in chosen}, 'Sample review missing, duplicate or unexpected image IDs')
    for sid,r in idx.items():
        i=int(sid);im=images[i]
        need(r['file_name']==im['file_name'] and r['split']==im['split'] and r['sample_type']==chosen[i]
             and r['classes']==';'.join(str(a['category_id']) for a in by_image[i]), f'Sample identity mismatch: {sid}')
        need(r['decision'] in ('APPROVE','HOLD','CONDITIONAL','PENDING'),f'Invalid sample decision: {sid}')
        if r['decision']!='PENDING':
            need(r['reason'].strip(), f'Missing review evidence/reason: {sid}')
    counts=Counter(r['decision'] for r in records)
    return {'status':'SAMPLE_APPROVED' if counts['APPROVE']==len(chosen) else 'PENDING_OR_ISSUES',
            'expected_sample_count':len(chosen),'reviewed':len(chosen)-counts['PENDING'],
            'decisions':dict(counts),'review_sha256':sha(path)}

def validate(root, src, review):
    status=js(src/'run_status.json')
    need(status['status']=='AUG150_SYNTHETIC_COMPLETE_VISUAL_QC_REQUIRED' and status['training_approved'] is False,'Unexpected generation status')
    need(status['source_hash_overlap']==0,'Source overlap recorded')
    data={k:js(src/'data/splits'/f'{k}.json') for k in ('train','val')}
    expectations={'train':((1996,6720),120),'val':((499,1680),30)}
    info={k:inspect_coco(d,expectations[k][0],k,expectations[k][1]) for k,d in data.items()}
    need(data['train']['categories']==data['val']['categories'],'Categories differ across splits')
    for field,ix in [('image ID',0),('annotation ID',1)]:
        all_ids=[x for v in info.values() for x in v[ix]]
        need(len(all_ids)==len(set(all_ids)),f'Cross-dataset {field} collision')
    names=[i['file_name'].casefold() for v in info.values() for i in v[0].values()]
    need(len(names)==len(set(names)),'Cross-dataset filename collision')
    combined=js(src/'data/coco_clean/annotations.json')
    for key in ('images','annotations'):
        need(combined[key]==data['train'][key]+data['val'][key],f'Synthetic merged {key} differs')
    need(combined['categories']==data['train']['categories'],'Merged categories differ')
    need((root/'splits/class_map.csv').read_bytes()==(src/'splits/class_map.csv').read_bytes(),'Class map differs')
    for s in ('train','val'):
        need((src/'splits'/f'{s}.txt').read_text(encoding='utf-8-sig').splitlines()==[i['file_name'] for i in data[s]['images']],f'{s} split list differs')
    need((src/'splits/val_ids.txt').read_text(encoding='utf-8-sig').splitlines()==[str(i['id']) for i in data['val']['images']],'Synthetic val IDs differ')
    images={i['id']:{**i,'split':s} for s in ('train','val') for i in data[s]['images']}
    by_image={i:aa for s in ('train','val') for i,aa in info[s][3].items()}
    ann={a['id']:a for s in ('train','val') for a in data[s]['annotations']}
    pp=[json.loads(l) for l in (src/'provenance.jsonl').read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    pi=unique(pp,'annotation_id'); need(set(pi)==set(ann),'Provenance annotation IDs differ')
    prov=defaultdict(list); source={s:set() for s in ('train','val')}; families={s:set() for s in ('train','val')}
    pre=js(root/'external_data/synthetic/training_preflight_v3.json')['real_image_sha256']
    real_hash={s:set(pre[s].values()) for s in ('train','val')}
    for aid,p in pi.items():
        a=ann[aid];iid=a['image_id'];s=images[iid]['split']
        need(p['split']==s and p['image_id']==iid and p['category_id']==a['category_id'] and p['bbox']==a['bbox'],'Provenance mismatch')
        for k in ('source_sha256','background_sha256'):
            h=p[k];need(len(h)==64 and all(c in '0123456789abcdef' for c in h),'Invalid provenance hash')
            source[s].add(h)
        need(p['background_sha256'] in real_hash[s],'Background outside corresponding real split')
        families[s].add(json.dumps(p['source_group'],sort_keys=True));prov[iid].append(p)
    need(not source['train'] & source['val'] and not families['train'] & families['val'],'Cross-split provenance overlap')
    need(not source['train'] & real_hash['val'] and not source['val'] & real_hash['train'],'Cross-role real/synthetic leakage')
    bg=unique(rows(src/'background_qc.csv'),'file_name')
    need(set(bg)=={i['file_name'] for i in images.values()},'Background QC population mismatch')
    full_qc=unique(rows(src/'synthetic_visual_qc.csv'),'file_name')
    need(set(full_qc)==set(bg),'Full visual QC population mismatch')
    for i in images.values():
        need(str(i['id'])==full_qc[i['file_name']]['image_id'],'Full visual QC identity mismatch')
        need(full_qc[i['file_name']]['decision'] in ('APPROVE','HOLD','CONDITIONAL','PENDING'),'Invalid full visual QC decision')
    events=js(src/'val_fallback_events.json')
    need(len(events)==status['val_fallback_placements']==11,'Fallback event count differs')
    chosen=sample_selection(images,by_image,prov,events,set(info['train'][2]))
    qc=sample_qc(review,chosen,images,by_image)
    files={k:{} for k in data}; pix={k:set() for k in data}; byte_hashes={}
    folder=src/'data/train_images'
    for key,d in data.items():
        for n,i in enumerate(d['images'],1):
            name=i['file_name'];p=img_path(folder,name); h,ph=file_hashes(p,i)
            b=bg[name]
            need(b['split']==key and b['image_pixel_sha256']==ph and int(b['source_mask_copy_pixels'])==int(b['interior_copy_pixels'])==0,
                 f'Synthetic pixel/background verification failed: {name}')
            need({r['background_sha256'] for r in prov[i['id']]}=={b['background_sha256']},f'Background provenance mismatch: {name}')
            files[key][name]=p;pix[key].add(ph);byte_hashes[p]=h
            if n%250==0: print(f'CHECK {key}: {n}/{len(d["images"])}',flush=True)
    need(not pix['train'] & pix['val'],'Synthetic cross-split duplication')
    synthetic_disk={p.relative_to(src/'data/train_images').as_posix() for p in (src/'data/train_images').rglob('*') if p.is_file()}
    need(synthetic_disk==set(files['train'])|set(files['val']),'Extra or missing synthetic image on disk')
    # Do not override existing non-approval in full QC.
    bad=[r for r in full_qc.values() if r['decision'] in ('HOLD','CONDITIONAL')]
    summary={'data_version':'DATA V3 — AUG150','integrity':'PASS','sample_qc':qc,
        'full_visual_qc_decisions':dict(Counter(r['decision'] for r in full_qc.values())),
        'known_full_qc_issues':len(bad),'training_approved':False,'upload_performed':False,
        'real_data_included':False,'legacy_benchmark_included':False,
        'total_images':2495,'total_objects':8400,
        'synthetic_train':{'images':1996,'objects':6720,'per_class':120},
        'synthetic_val':{'images':499,'objects':1680,'per_class':30},
        'classes':56,'source_hash_overlap':0,'fallback_events':len(events),
        'sample_priority_candidates':sum(v=='fallback_candidate' for v in chosen.values())}
    # Bind packaging to the verified metadata, not only to image files.
    metadata=[root/'splits/class_map.csv',
        root/'external_data/synthetic/training_preflight_v3.json',
        *[src/n for n in ('run_status.json','data/splits/train.json','data/splits/val.json',
            'data/coco_clean/annotations.json','splits/train.txt','splits/val.txt','splits/val_ids.txt',
            'splits/class_map.csv','provenance.jsonl','background_qc.csv','synthetic_visual_qc.csv',
            'val_fallback_events.json','train_recovery_status.json')]]
    if review is not None:metadata.append(review)
    byte_hashes.update({p:sha(p) for p in metadata})
    return data,files,byte_hashes,summary

def bundle(path, entries, known_hashes):
    # Entries are (archive-relative name, bytes or immutable source file).
    need(len({name.casefold() for name,_ in entries})==len(entries),'Archive name collision')
    sums=[]
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for name,value in entries:
            safe_name(name)
            if isinstance(value,Path):
                h=sha(value);need(h==known_hashes.get(value,h),f'Source changed during packaging: {value}')
                z.write(value,name)
                need(sha(value)==h,f'Source changed while writing: {value}')
            else:
                h=hashlib.sha256(value).hexdigest();z.writestr(name,value)
            sums.append(f'{h}  {name}')
        z.writestr('SHA256SUMS.txt','\n'.join(sums)+'\n')
    with zipfile.ZipFile(path) as z:
        need(len(z.namelist())==len(entries)+1,'Archive member count mismatch')
        for item in sums:
            want,name=item.split('  ',1)
            h=hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            need(h.hexdigest()==want,f'ZIP SHA-256 mismatch: {name}')
    return sha(path)

def merged(a,b):
    return {**a,'images':a['images']+b['images'],'annotations':a['annotations']+b['annotations']}

def filelist(d, field='file_name'):
    return ''.join(str(i[field])+'\n' for i in d['images']).encode('utf-8')

def package(root,src,out,review,data,files,hashes,summary,draft):
    # No overwrite, and no changes to source. Commit completed output folder only.
    need(not out.exists(),'Output directory already exists; choose a new --output')
    staging=out.with_name(out.name+'.incomplete')
    need(not staging.exists(),'Incomplete staging already exists; inspect it first')
    need(all(sha(p)==h for p,h in hashes.items() if p.suffix.lower() not in ('.png','.jpg','.jpeg')),
         'Verified metadata changed before packaging')
    staging.mkdir(parents=True)
    tag='_DRAFT' if draft else ''
    sample_approved=summary['sample_qc']['status']=='SAMPLE_APPROVED'
    summary={**summary,'package_status':('DRAFT_LOCAL_ONLY' if draft else
        'PACKAGED_SAMPLE_QC_APPROVED' if sample_approved else 'PACKAGED_INTEGRITY_PASS_VISUAL_QC_PENDING'),
        'visual_qc_scope':'sample only; not full-image approval','competition_rules_approval':'NOT_VERIFIED'}
    entries=[(n,src/n) for n in ('data/splits/train.json','data/splits/val.json',
        'data/coco_clean/annotations.json','splits/train.txt','splits/val.txt',
        'splits/val_ids.txt','splits/class_map.csv')]
    entries.append(('package_status.json',json_bytes(summary)))
    for key in ('train','val'):
        entries.extend((f'data/train_images/{n}',p) for n,p in files[key].items())
    for n in ('run_status.json','provenance.jsonl','background_qc.csv','synthetic_visual_qc.csv','val_fallback_events.json','train_recovery_status.json'):
        p=src/n;need(p.is_file(),f'Missing audit file: {n}');entries.append(('audit/'+n,p))
    if review is not None:entries.append(('audit/sample_review.csv',review))
    categories=data['train']['categories']
    counts={s:Counter(a['category_id'] for a in data[s]['annotations']) for s in ('train','val')}
    entries.append(('audit/class_distribution.csv',('category_id,train_objects,val_objects,total_objects\n'+
        ''.join(f'{c["id"]},{counts["train"][c["id"]]},{counts["val"][c["id"]]},{counts["train"][c["id"]]+counts["val"][c["id"]]}\n' for c in sorted(categories,key=lambda c:c['id']))).encode('utf-8')))
    entries.append(('README.txt',(
        'DATA V3 — AUG150 / standalone synthetic dataset\n'
        'Extract into an empty project-compatible data root; do not overwrite DATA V2.\n'
        'data/train_images contains both splits; membership is defined by the COCO split JSON files.\n'
        'Train: 1996 images / 6720 objects (120 per class).\n'
        'Validation: 499 images / 1680 objects (30 per class).\n'
        'Total: 2495 images / 8400 objects / 56 classes.\n'
        'No DATA V2 real images or legacy 34-image benchmark are included.\n'
        'For training, use only data/splits/train.json; evaluate using data/splits/val.json.\n'
        'No automatic training approval; competition rules and external-data permissions remain separate.\n'
        f'Status: {summary["package_status"]}\n'
    ).encode('utf-8')))
    name=f'DATA_V3_AUG150{tag}.zip'
    print('PACK',name,flush=True);p=staging/name
    checks={name:{'sha256':bundle(p,entries,hashes),'size_bytes':p.stat().st_size}}
    (staging/'package_report.json').write_bytes(json_bytes({**summary,'archives':checks}))
    (staging/'SHA256SUMS.txt').write_text(''.join(f'{v["sha256"]}  {n}\n' for n,v in checks.items()),encoding='utf-8')
    need(all(sha(p)==h for p,h in hashes.items() if p.suffix.lower() not in ('.png','.jpg','.jpeg')),
         'Verified metadata changed during packaging')
    need(not out.exists(),'Output appeared during build')
    staging.rename(out)
    print(json.dumps({**summary,'archives':checks,'output':str(out)},indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--source',type=Path)
    ap.add_argument('--sample-review',type=Path,help='Completed sample_review.csv (not auto-approved)')
    ap.add_argument('--output',type=Path)
    action=ap.add_mutually_exclusive_group()
    action.add_argument('--build',action='store_true');action.add_argument('--draft',action='store_true')
    args=ap.parse_args();root=args.root.resolve();src=(args.source or root/SOURCE).resolve()
    default_review=root/'aug150_sample_qc/sample_review.csv'
    review=args.sample_review.resolve() if args.sample_review else (default_review if default_review.is_file() else None)
    out=(args.output or root/'deliverables'/('DATA_V3_AUG150_DRAFT' if args.draft else 'DATA_V3_AUG150')).resolve()
    data,files,hashes,summary=validate(root,src,review)
    print(json.dumps(summary,indent=2),flush=True)
    if args.build:
        known=summary['sample_qc'].get('decisions',{})
        need(summary['known_full_qc_issues']==0 and not (known.get('HOLD',0) or known.get('CONDITIONAL',0)),
             'Packaging blocked: known visual issues; resolve them or use --draft for local staging')
    if args.build or args.draft:
        package(root,src,out,review,data,files,hashes,summary,args.draft)

if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError,TypeError,zipfile.BadZipFile) as exc:
        print('PACKAGING BLOCKED:',exc,file=sys.stderr);sys.exit(1)
