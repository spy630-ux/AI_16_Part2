"""DATA-V3 second visual QC: 36 edge + 9 conditional + 30 random APPROVE.

Run from project root: python make_crop_second_qc_sheets.py
Requires Pillow. No GPU. Original images and QC files are read-only.
The 18 exceptions are the verified 2026-12-10 Gemini CSV snapshot.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

MANIFEST_SHA = '3548567f45f9b165246c75946a47706c8154fb299c6f2a82d5cba90297bc16de'
CONDITIONAL = frozenset('c3832_0010 c16232_0009 c16262_0018 c20014_0047 c21325_0007 c22074_0003 c22074_0037 c30308_0052 c32310_0016'.split())
HOLD = frozenset('c1900_0029 c3544_0019 c3544_0029 c18147_0052 c21325_0043 c21771_0049 c22347_0046 c32310_0022 c33009_0007'.split())
SEED = 42


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def select(rows):
    ids = {r['crop_id'] for r in rows}
    require(len(rows) == len(ids) == 3283, 'Expected 3283 unique crops')
    require(len(CONDITIONAL) == len(HOLD) == 9 and not CONDITIONAL & HOLD
            and (CONDITIONAL | HOLD) <= ids, 'Gemini exception mismatch')
    edge = []
    for r in rows:
        x, y, w, h = map(float, r['bbox_crop_xywh'])
        if min(x, y, r['crop_width']-x-w, r['crop_height']-y-h) <= 1:
            edge.append(r['crop_id'])
    require(len(edge) == 36 and not set(edge) & (CONDITIONAL | HOLD), 'Unexpected edge/exception overlap or count')
    # Reproducible simple random sample without replacement from remaining APPROVE.
    available = sorted(ids - set(edge) - CONDITIONAL - HOLD)
    sample = random.Random(SEED).sample(available, 30)
    by_id = {r['crop_id']: (i, r) for i, r in enumerate(rows)}
    chosen = [(i, 'EDGE', 'APPROVE') for i in edge]
    chosen += [(i, 'CONDITIONAL', 'CONDITIONAL') for i in sorted(CONDITIONAL)]
    chosen += [(i, 'RANDOM_APPROVE', 'APPROVE') for i in sorted(sample)]
    require(len(chosen) == len({i for i, _, _ in chosen}) == 75, 'Selection mismatch')
    # Shuffle categories for independent/blind review; labels on sheets omit prior decisions.
    random.Random(SEED + 1).shuffle(chosen)
    return [dict(by_id[i][1], original_page=f'page_{by_id[i][0]//24+1:03d}.jpg',
                 selection_reason=reason, previous_decision=prev) for i, reason, prev in chosen]


def read_crop(base, r):
    ident = r['crop_id']
    require(re.fullmatch(r'c\d+_\d+', ident) and r['crop_path'] == f'images/{ident}.png', 'Invalid crop path')
    with Image.open(base/r['crop_path']) as f:
        require(f.format == 'PNG' and f.mode == 'RGB', f'Unexpected format: {ident}')
        im = f.copy()
    require(im.size == (r['crop_width'], r['crop_height']), f'Size mismatch: {ident}')
    digest = hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
    require(digest == r['crop_pixel_sha256'], f'Pixel hash mismatch: {ident}')
    return im


def font(size):
    for name in ('arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_page(items, output, page_no):
    # 2 columns x 3 rows, each crop shown as original + annotation overlay.
    # 400-px preview preserves more detail than the 24-on-one pilot sheet.
    tile_w, tile_h, panel = 880, 495, 420
    canvas = Image.new('RGB', (2*tile_w, 80+math.ceil(len(items)/2)*tile_h), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 20), f'DATA-V3 SECOND VISUAL QC | PAGE {page_no:03d} | {len(items)} crops', font=font(30), fill='#111111')
    for j, (r, im) in enumerate(items):
        xx, yy = (j%2)*tile_w, 80+(j//2)*tile_h
        draw.rectangle((xx+4, yy+4, xx+tile_w-5, yy+tile_h-5), fill='white', outline='#aaaaaa', width=2)
        ident = r['crop_id']
        draw.text((xx+12, yy+8), f'{ident}  |  class {r["category_id"]}  |  {im.width}x{im.height}', font=font(24), fill='#151515')
        thumb = ImageOps.contain(im, (panel, panel), Image.Resampling.LANCZOS)
        bx, by, bw, bh = map(float, r['bbox_crop_xywh'])
        sx, sy = thumb.width/im.width, thumb.height/im.height
        for k, label in enumerate(('Original crop', 'BBox overlay')):
            ix = xx+12+k*(panel+12)+(panel-thumb.width)//2
            iy = yy+61+(panel-thumb.height)//2
            draw.text((xx+12+k*(panel+12), yy+36), label, font=font(18), fill='#333333')
            canvas.paste(thumb, (ix, iy))
            if k:
                draw.rectangle((ix+bx*sx, iy+by*sy, ix+(bx+bw)*sx, iy+(by+bh)*sy), outline='#ff2020', width=3)
    canvas.save(output, 'JPEG', quality=95, subsampling=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('external_data/crops/target40_full_v1'))
    args = ap.parse_args()
    try:
        base = args.source.resolve()
        raw = (base/'crop_manifest.jsonl').read_bytes()
        require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, 'Manifest differs from verified full v1; stop and report')
        rows = [json.loads(s) for s in raw.decode('utf-8-sig').splitlines() if s.strip()]
        picked = select(rows)
        # Validate all selected originals before writing any deliverable.
        items = [(r, read_crop(base, r)) for r in picked]
        out = base/f'second_qc_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
        out.mkdir(exist_ok=False)
        (out/'contact_sheets').mkdir()
        records = []
        for start in range(0, len(items), 6):
            page_no = start//6+1
            batch = items[start:start+6]
            name = f'second_qc_page_{page_no:03d}.jpg'
            render_page(batch, out/'contact_sheets'/name, page_no)
            for r, _ in batch:
                records.append(dict(page=name, crop_id=r['crop_id'], category_id=r['category_id'],
                                    original_page=r['original_page'], previous_decision=r['previous_decision'],
                                    selection_reason=r['selection_reason'], crop_pixel_sha256=r['crop_pixel_sha256'],
                                    decision='PENDING', reason=''))
        # Keep prior decisions and selection reasons local to avoid anchoring reviewer.
        with (out/'second_qc_selection.csv').open('x', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
        with (out/'gemini_review_template.csv').open('x', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['page','crop_id','category_id','decision','reason'])
            w.writeheader(); w.writerows({k:r[k] for k in w.fieldnames} for r in records)
        summary = {'status':'SECOND_QC_SHEETS_COMPLETE_VISUAL_REVIEW_REQUIRED',
                   'manifest_sha256':MANIFEST_SHA,'seed':SEED,'selected':len(records),
                   'selection_counts':dict(Counter(r['selection_reason'] for r in records)),
                   'excluded_hold':len(HOLD),'pages':math.ceil(len(records)/6),
                   'visual_qc_performed':False,'training_approved':False,'output':str(out)}
        (out/'second_qc_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f'SECOND QC FAILED: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
