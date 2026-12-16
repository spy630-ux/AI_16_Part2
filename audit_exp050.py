"""Read-only EXP-050 audit; run from repository root. Standard library only."""
import csv, hashlib, json, platform, subprocess, sys, math
from pathlib import Path
from decimal import Decimal
from collections import Counter
ROOT=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
COMMIT='27b39b4da1996f6ba698af79a6577e4da28ace29'
BOX=['bbox_x','bbox_y','bbox_w','bbox_h']; FIX=['annotation_id','image_id','category_id','score']; COLS=FIX[:3]+BOX+FIX[3:]
paths=['runs/EXP-038-CLASS-AGNOSTIC-V2/weights/best.pt','runs/EXP-043-AP95-FINETUNE/weights/epoch15.pt','runs/EXP-050/resnet18_74cls.pt','runs/EXP-050/class_map.json','runs/EXP-050/training_summary.json','src/s03_models/final_ensemble.py','src/s03_models/pill_cls.py','src/s03_models/box_fusion.py','submissions/EXP-050A_cls3.csv','submissions/EXP-050B_cls3.csv','splits/val.txt','val_ids.txt']
def cmd(*args):
    p=subprocess.run(args,cwd=ROOT,capture_output=True,text=True); return {'returncode':p.returncode,'stdout':p.stdout.strip(),'stderr':p.stderr.strip()}
def artifact(rel):
    p=ROOT/rel
    if not p.is_file(): return {'path':rel,'status':'missing'}
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return {'path':rel,'status':'present','bytes':p.stat().st_size,'sha256':h.hexdigest()}
def read(rel):
    with (ROOT/rel).open(newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        if r.fieldnames!=COLS: raise ValueError(f'{rel}: unexpected header {r.fieldnames}')
        rows=[]
        for raw in r:
            if None in raw or any(raw[c] is None for c in COLS): raise ValueError('invalid row width')
            row={c:Decimal(raw[c]) for c in COLS}
            if not all(v.is_finite() for v in row.values()): raise ValueError('nonfinite value')
            if any(row[c]!=row[c].to_integral_value() for c in FIX[:3]): raise ValueError('noninteger ID')
            if not (0<=row['score']<=1 and row[BOX[0]]>=0 and row[BOX[1]]>=0 and row[BOX[2]]>0 and row[BOX[3]]>0): raise ValueError('invalid box or score')
            rows.append(row)
    ids=[r['annotation_id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate annotation ID')
    return rows

def compare(a,b):
    by={r['annotation_id']:r for r in b}; same_ids=set(by)=={r['annotation_id'] for r in a}
    out={'rows_A':len(a),'rows_B':len(b),'images_A':len({r['image_id'] for r in a}),'images_B':len({r['image_id'] for r in b}),'same_image_set':{r['image_id'] for r in a}=={r['image_id'] for r in b},'same_annotation_set':same_ids,'same_row_order':[r['annotation_id'] for r in a]==[r['annotation_id'] for r in b]}
    if not same_ids: return out
    pairs=[(r,by[r['annotation_id']]) for r in a]
    out['fixed_column_mismatches']={c:sum(x[c]!=y[c] for x,y in pairs) for c in FIX}
    out['changed_rows']=sum(any(x[c]!=y[c] for c in BOX) for x,y in pairs)
    out['changed_by_coordinate']={c:sum(x[c]!=y[c] for x,y in pairs) for c in BOX}
    out['max_abs_delta']={c:str(max((abs(x[c]-y[c]) for x,y in pairs),default=0)) for c in BOX}
    groups={}
    for x,y in pairs:
        key=(x['image_id'],*(x[c] for c in BOX)); groups.setdefault(key,set()).add(tuple(y[c] for c in BOX))
    out['unique_A_boxes']=len(groups); out['inconsistent_triplet_groups']=sum(len(v)!=1 for v in groups.values()); out['changed_unique_A_boxes']=sum(any(z!=k[1:] for z in v) for k,v in groups.items())
    out['expected_counts_match']=len(a)==len(b)==17028 and out['images_A']==out['images_B']==842
    out['controlled_comparison_pass']=out['expected_counts_match'] and out['same_image_set'] and out['same_row_order'] and not any(out['fixed_column_mismatches'].values()) and not out['inconsistent_triplet_groups'] and out['changed_rows']>0
    return out
if __name__=='__main__':
    report={'root':str(ROOT),'expected_commit':COMMIT,'head':cmd('git','rev-parse','HEAD'),'git_status':cmd('git','status','--porcelain'),'python':sys.version,'platform':platform.platform(),'pip_freeze':cmd(sys.executable,'-m','pip','freeze'),'artifacts':[artifact(p) for p in paths]}
    try: report['csv_comparison']=compare(read(paths[8]),read(paths[9]))
    except Exception as e: report['csv_comparison']={'status':'blocked','reason':str(e)}
    print(json.dumps(report,ensure_ascii=False,indent=2))
