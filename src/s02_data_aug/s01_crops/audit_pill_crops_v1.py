"""Read-only integrity audit for DATA-V3 crop candidates (Python + Pillow).

Run from project root: python audit_pill_crops_v1.py
Reports are new folders; no crops, manifest, QC decisions, or splits are edited.
Exit 0 = no blocking integrity errors; 1 = blockers; 2 = setup/report failure.
PASS is NOT visual QC, mask QC, leakage re-screening, or training approval.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageStat


ALLOWED_IMAGES = {f'TS_{n}_조합.zip' for n in (1, 3, 4, 6, 8)}
ALLOWED_LABELS = {f'TL_{n}_조합.zip' for n in (1, 3, 4, 5, 6, 7, 8)}
SHA = re.compile(r'[0-9a-f]{64}')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def vector(v, n):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError('wrong coordinate count')
    out = tuple(float(x) for x in v)
    if not all(math.isfinite(x) for x in out):
        raise ValueError('nonfinite coordinates')
    return out


def audit(base, expected, project_root):
    base = base.resolve()
    manifest = base / 'crop_manifest.jsonl'
    image_dir = base / 'images'
    if not manifest.is_file() or not image_dir.is_dir():
        raise OSError(f'Missing manifest or images directory: {base}')
    issues, rows = [], []
    by_id, actual_counts, decisions = {}, Counter(), Counter()
    pixels, sources = {}, {}
    expected_names, decoded = set(), 0

    def issue(level, code, ident='', category='', detail=''):
        issues.append(dict(severity=level, code=code, crop_id=ident,
                           category_id=category, detail=str(detail)))

    raw = manifest.read_bytes()
    manifest_hash = hashlib.sha256(raw).hexdigest()
    for line_no, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if not isinstance(r, dict):
                raise ValueError('record is not an object')
            rows.append(r)
        except (ValueError, TypeError) as e:
            issue('BLOCK', 'BAD_MANIFEST_ROW', detail=f'line {line_no}: {e}')
    if expected is not None and len(rows) != expected:
        issue('BLOCK', 'MANIFEST_COUNT', detail=f'expected={expected}, actual={len(rows)}')
    if not rows:
        issue('BLOCK', 'EMPTY_MANIFEST')

    cmap = None
    map_path = project_root / 'splits' / 'class_map.csv'
    if map_path.is_file():
        try:
            map_rows = csv_rows(map_path)
            cmap = {int(r['category_id']): int(r['yolo_id']) for r in map_rows}
            if len(cmap) != len(map_rows) or len(set(cmap.values())) != len(cmap):
                issue('BLOCK', 'CLASS_MAP_DUPLICATE')
        except (ValueError, KeyError, TypeError, OSError) as e:
            issue('BLOCK', 'CLASS_MAP_UNREADABLE', detail=e)

    for index, r in enumerate(rows, 1):
        ident = str(r.get('crop_id', ''))
        cid = r.get('category_id', '')
        def flag(code, detail='', level='BLOCK'):
            issue(level, code, ident, cid, detail)

        try:
            if not isinstance(cid, int) or isinstance(cid, bool):
                raise ValueError('category_id is not an integer')
            if not re.fullmatch(rf'c{cid}_[0-9]{{4,}}', ident):
                raise ValueError('invalid crop ID or category mismatch')
            if ident in by_id:
                flag('DUPLICATE_CROP_ID')
            by_id[ident] = cid
            actual_counts[cid] += 1
            name = ident + '.png'
            expected_names.add(name)
            if r.get('crop_path') != 'images/' + name:
                flag('BAD_CROP_PATH', r.get('crop_path'))
            if not isinstance(r.get('yolo_id'), int) or isinstance(r.get('yolo_id'), bool):
                flag('BAD_YOLO_ID')
            elif cmap is not None and cmap.get(cid) != r['yolo_id']:
                flag('CLASS_MAP_MISMATCH')
            if (r.get('source_split') != 'train' or r.get('image_archive') not in ALLOWED_IMAGES
                    or r.get('label_archive') not in ALLOWED_LABELS):
                flag('BAD_SOURCE_PROVENANCE')
            if not SHA.fullmatch(str(r.get('source_sha256', ''))):
                flag('BAD_SOURCE_HASH_FORMAT')
            if not SHA.fullmatch(str(r.get('crop_pixel_sha256', ''))):
                flag('BAD_PIXEL_HASH_FORMAT')
            if not r.get('source_name') or not r.get('image_member') or not r.get('label_member'):
                flag('MISSING_SOURCE_REFERENCE')
            key = (cid, r.get('source_name'))
            if key in sources:
                flag('DUPLICATE_SOURCE_IN_CLASS', sources[key])
            sources[key] = ident
        except (ValueError, TypeError, KeyError) as e:
            flag('INVALID_RECORD', e)
            continue

        geom_ok = False
        try:
            w, h = r['crop_width'], r['crop_height']
            if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in (w, h)):
                raise ValueError('invalid crop size')
            x, y, bw, bh = vector(r['bbox_crop_xywh'], 4)
            sx, sy, sw, sh = vector(r['source_bbox_xywh'], 4)
            l, t, right, bottom = vector(r['crop_rect_xyxy'], 4)
            eps = 1e-6
            if not (bw > 0 and bh > 0 and x >= -eps and y >= -eps
                    and x+bw <= w+eps and y+bh <= h+eps):
                flag('BBOX_OUTSIDE_CROP', r['bbox_crop_xywh'])
            elif (l < 0 or t < 0 or sx < 0 or sy < 0 or
                  not all(v.is_integer() for v in (l, t, right, bottom)) or
                  abs(right-l-w)>eps or abs(bottom-t-h)>eps or
                  any(abs(a-b)>eps for a,b in zip((x,y,bw,bh),(sx-l,sy-t,sw,sh)))):
                flag('BBOX_TRANSFORM_MISMATCH')
            else:
                geom_ok = True
                if min(x, y, w-x-bw, h-y-bh) <= 1:
                    flag('BBOX_NEAR_CROP_EDGE', 'margin <= 1 px; inspect silhouette', 'REVIEW')
                if min(bw, bh) < 16:
                    flag('TINY_BBOX', 'short side < 16 px', 'REVIEW')
        except (KeyError, ValueError, TypeError, OverflowError) as e:
            flag('INVALID_GEOMETRY', e)

        path = image_dir / name
        if not path.is_file():
            flag('MISSING_IMAGE')
        elif path.is_symlink():
            flag('UNEXPECTED_SYMLINK')
        else:
            try:
                with Image.open(path) as im:
                    if im.format != 'PNG':
                        flag('WRONG_IMAGE_FORMAT', im.format)
                    im.verify()
                with Image.open(path) as im:
                    im.load()
                    decoded += 1
                    if im.mode != 'RGB':
                        flag('WRONG_IMAGE_MODE', im.mode)
                    if im.size != (r.get('crop_width'), r.get('crop_height')):
                        flag('IMAGE_SIZE_MISMATCH', f'actual={im.size}')
                    # Exact algorithm used by prepare_pill_crops.py / SAM v2.
                    digest = hashlib.sha256(f'{im.width}x{im.height}:'.encode() + im.tobytes()).hexdigest()
                    if digest != r.get('crop_pixel_sha256'):
                        flag('PIXEL_HASH_MISMATCH', digest)
                    if digest in pixels:
                        other_id, other_cid = pixels[digest]
                        flag('DUPLICATE_PIXELS' if cid == other_cid else 'CROSS_CLASS_IDENTICAL_PIXELS', other_id)
                    else:
                        pixels[digest] = (ident, cid)
                    if geom_ok and im.size == (w, h):
                        roi = im.crop((max(0, math.floor(x)), max(0, math.floor(y)),
                                       min(w, math.ceil(x+bw)), min(h, math.ceil(y+bh))))
                        if ImageStat.Stat(roi.convert('L')).stddev[0] < 4:
                            flag('LOW_BBOX_CONTRAST', 'grayscale stddev < 4; heuristic only', 'REVIEW')
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
                flag('IMAGE_DECODE_ERROR', e)
        if index % 250 == 0 or index == len(rows):
            print(f'Checked {index}/{len(rows)}', flush=True)

    png_names = {p.name for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() == '.png'}
    for name in sorted(png_names - expected_names):
        issue('BLOCK', 'UNLISTED_IMAGE', detail=name)

    try:
        qc = csv_rows(base / 'visual_qc.csv')
        seen = set()
        for r in qc:
            ident = r['crop_id']
            cid = int(r['category_id'])
            decisions[r['decision']] += 1
            if ident in seen or by_id.get(ident) != cid:
                issue('BLOCK', 'QC_ID_OR_CLASS_MISMATCH', ident, cid)
            seen.add(ident)
        if seen != set(by_id):
            issue('BLOCK', 'QC_COVERAGE_MISMATCH', detail=f'missing={len(set(by_id)-seen)}, extra={len(seen-set(by_id))}')
    except (OSError, ValueError, KeyError, TypeError) as e:
        issue('BLOCK', 'QC_CSV_INVALID', detail=e)

    coverage_totals = Counter()
    try:
        coverage = csv_rows(base / 'class_crop_coverage.csv')
        seen = set()
        for r in coverage:
            cid = int(r['category_id'])
            n = int(r['extracted'])
            req, gap = int(r['requested_crops']), int(r['shortfall'])
            if cid in seen or n != actual_counts[cid] or not (0 <= n <= req and gap == req-n):
                issue('BLOCK', 'CLASS_COVERAGE_MISMATCH', category=cid, detail=f'csv={n}, manifest={actual_counts[cid]}, requested={req}, shortfall={gap}')
            seen.add(cid)
            coverage_totals.update(extracted=n, requested=req, shortfall=gap, deficit=int(r['deficit']))
        if not set(actual_counts).issubset(seen) or (cmap is not None and seen != set(cmap)):
            issue('BLOCK', 'CLASS_COVERAGE_MISSING_OR_EXTRA')
    except (OSError, ValueError, KeyError, TypeError) as e:
        issue('BLOCK', 'COVERAGE_CSV_INVALID', detail=e)

    counts = Counter(i['severity'] for i in issues)
    summary = dict(status='BLOCKED' if counts['BLOCK'] else 'INTEGRITY_PASS_VISUAL_QC_REQUIRED',
                   checked_at_utc=datetime.now(timezone.utc).isoformat(), source=base.name,
                   manifest_sha256=manifest_hash, expected_count=expected, manifest_records=len(rows),
                   unique_crop_ids=len(by_id), png_files=len(png_names), decoded_images=decoded,
                   blocking_issues=counts['BLOCK'], review_issues=counts['REVIEW'],
                   blocked_crop_ids=len({i['crop_id'] for i in issues if i['severity']=='BLOCK' and i['crop_id']}),
                   review_crop_ids=len({i['crop_id'] for i in issues if i['severity']=='REVIEW' and i['crop_id']}),
                   issue_counts=dict(Counter(i['code'] for i in issues)), class_coverage=dict(coverage_totals),
                   visual_qc_decisions=dict(decisions), class_map_checked=cmap is not None,
                   source_archive_bytes_rechecked=False, visual_qc_performed=False, training_approved=False)
    return summary, issues


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('external_data/crops/target40_full_v1'))
    p.add_argument('--expected-count', type=int, default=3283)
    args = p.parse_args()
    try:
        summary, issues = audit(args.source, args.expected_count, Path.cwd())
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        out = args.source / f'audit_crop_integrity_{stamp}'
        out.mkdir(exist_ok=False)
        with (out / 'crop_audit_issues.csv').open('x', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['severity','code','crop_id','category_id','detail'])
            w.writeheader()
            w.writerows(issues)
        (out / 'crop_audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f'Reports: {out.resolve()}')
        return 1 if summary['blocking_issues'] else 0
    except (OSError, ValueError, UnicodeError) as e:
        print(f'AUDIT SETUP/REPORT ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
