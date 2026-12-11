#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create visual QC contact sheets for SAM pill-mask candidates.

This script is READ-ONLY with respect to source crops, masks, annotations,
and training data. It creates:
  - qc_contact_sheets/*.png
  - mask_qc_review_template.csv
  - qc_summary.json

Expected pool layout:
  external_data/crops/target40_sample_v1_sam_all_v2/
    images/<crop_id>.png
    rgba/<crop_id>.png
    mask_manifest.jsonl

Run from the project root:
  python make_mask_qc_contact_sheets.py
Or:
  python make_mask_qc_contact_sheets.py --pool-dir external_data/crops/target40_sample_v1_sam_all_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


DEFAULT_POOL = Path("external_data/crops/target40_sample_v1_sam_all_v2")
TILE_W = 510
TILE_H = 220
THUMB_W = 150
THUMB_H = 158
COLS = 3
ROWS = 6
PER_PAGE = COLS * ROWS


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "C:/Windows/Fonts/arial.ttf", "malgun.ttf", "C:/Windows/Fonts/malgun.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def find_manifest(pool_dir: Path, project_root: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = project_root / p
        if p.exists():
            return p
        raise FileNotFoundError(f"Manifest not found: {p}")

    candidates = [
        pool_dir / "mask_manifest.jsonl",
        pool_dir / "mask_manifest(1).jsonl",
        project_root / "mask_manifest.jsonl",
        project_root / "mask_manifest(1).jsonl",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "mask_manifest.jsonl was not found. Expected it inside the pool folder "
        "or project root. Use --manifest to specify the exact path."
    )


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def load_categories(project_root: Path) -> dict[int, str]:
    candidates = [project_root / "train.json", project_root / "annotations" / "train.json"]
    for path in candidates:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                return {int(c["id"]): str(c.get("name", "")) for c in data.get("categories", [])}
            except Exception:
                pass
    return {}


def safe_rel_path(pool_dir: Path, value: str | None, fallback: str) -> Path:
    rel = Path(value) if value else Path(fallback)
    return rel if rel.is_absolute() else pool_dir / rel


def fit_image(image: Image.Image, size: tuple[int, int], background=(238, 238, 238)) -> Image.Image:
    image = image.convert("RGBA")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", size, (*background, 255))
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.alpha_composite(image, (x, y))
    return canvas.convert("RGB")


def make_tile(
    row: dict[str, Any],
    pool_dir: Path,
    category_names: dict[int, str],
    font: ImageFont.ImageFont,
    small_font: ImageFont.ImageFont,
) -> Image.Image:
    crop_id = str(row.get("crop_id", "unknown"))
    category_id = int(row.get("category_id", -1))
    class_name = category_names.get(category_id, "")
    status = str(row.get("status", row.get("qc_status", "UNKNOWN")))
    flags = row.get("flags") or []
    if isinstance(flags, str):
        flags_text = flags
    else:
        flags_text = ";".join(str(x) for x in flags)

    crop_path = safe_rel_path(pool_dir, row.get("crop_path"), f"images/{crop_id}.png")
    mask_path = safe_rel_path(pool_dir, row.get("mask_path"), f"rgba/{crop_id}.png")

    tile = Image.new("RGB", (TILE_W, TILE_H), "white")
    draw = ImageDraw.Draw(tile)

    title = f"{crop_id} | class {category_id}"
    if class_name:
        title += f" | {class_name}"
    draw.text((8, 5), title[:72], fill=(20, 20, 20), font=font)
    draw.text((8, 27), f"STATUS: {status}    FLAGS: {flags_text or 'none'}"[:85],
              fill=(150, 45, 25) if flags_text else (60, 90, 60), font=small_font)

    crop_img = None
    mask_img = None
    if crop_path.exists():
        crop_img = Image.open(crop_path).convert("RGB")
    if mask_path.exists():
        mask_img = Image.open(mask_path).convert("RGBA")

    panel_y = 52
    labels = ["SOURCE CROP", "MASK CUTOUT", "MASK ON CROP"]
    panel_xs = [8, 178, 348]

    if crop_img is not None:
        crop_thumb = fit_image(crop_img, (THUMB_W, THUMB_H))
        tile.paste(crop_thumb, (panel_xs[0], panel_y))
    else:
        draw.rectangle((panel_xs[0], panel_y, panel_xs[0] + THUMB_W, panel_y + THUMB_H),
                       fill=(245, 225, 225))
        draw.text((panel_xs[0] + 8, panel_y + 65), "MISSING CROP", fill="red", font=small_font)

    if mask_img is not None:
        mask_bg = Image.new("RGBA", mask_img.size, (145, 145, 145, 255))
        mask_bg.alpha_composite(mask_img)
        mask_thumb = fit_image(mask_bg, (THUMB_W, THUMB_H), (145, 145, 145))
        tile.paste(mask_thumb, (panel_xs[1], panel_y))
    else:
        draw.rectangle((panel_xs[1], panel_y, panel_xs[1] + THUMB_W, panel_y + THUMB_H),
                       fill=(245, 225, 225))
        draw.text((panel_xs[1] + 8, panel_y + 65), "MISSING MASK", fill="red", font=small_font)

    if crop_img is not None and mask_img is not None:
        if mask_img.size != crop_img.size:
            mask_img = mask_img.resize(crop_img.size, Image.Resampling.NEAREST)
        overlay = crop_img.convert("RGBA")
        # Keep the original cutout's alpha; add a subtle cyan tint to make its boundary visible.
        alpha = mask_img.getchannel("A")
        tint = Image.new("RGBA", crop_img.size, (0, 210, 255, 72))
        tint.putalpha(alpha.point(lambda a: int(a * 0.42)))
        overlay = Image.alpha_composite(overlay, tint)
        metrics = row.get("mask_metrics") or {}
        bbox = metrics.get("mask_bbox_xyxy")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            d = ImageDraw.Draw(overlay)
            d.rectangle(tuple(float(v) for v in bbox), outline=(255, 40, 30, 255), width=3)
        overlay_thumb = fit_image(overlay, (THUMB_W, THUMB_H))
        tile.paste(overlay_thumb, (panel_xs[2], panel_y))
    else:
        draw.rectangle((panel_xs[2], panel_y, panel_xs[2] + THUMB_W, panel_y + THUMB_H),
                       fill=(245, 225, 225))
        draw.text((panel_xs[2] + 8, panel_y + 65), "NO OVERLAY", fill="red", font=small_font)

    for x, label in zip(panel_xs, labels):
        draw.text((x, panel_y + THUMB_H + 3), label, fill=(40, 40, 40), font=small_font)

    return tile


def main() -> int:
    parser = argparse.ArgumentParser(description="Create SAM mask visual-QC contact sheets.")
    parser.add_argument("--project-root", default=".", help="Project root containing train.json.")
    parser.add_argument("--pool-dir", default=str(DEFAULT_POOL), help="SAM pool directory.")
    parser.add_argument("--manifest", default=None, help="Optional explicit JSONL manifest path.")
    parser.add_argument("--output-dir", default=None, help="Optional output folder.")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    pool_dir = Path(args.pool_dir)
    if not pool_dir.is_absolute():
        pool_dir = project_root / pool_dir
    pool_dir = pool_dir.resolve()

    manifest_path = find_manifest(pool_dir, project_root, args.manifest)
    rows = read_manifest(manifest_path)
    if not rows:
        raise RuntimeError("Manifest contains no rows.")

    category_names = load_categories(project_root)
    output_dir = Path(args.output_dir) if args.output_dir else pool_dir / "qc_contact_sheets"
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    font = load_font(14)
    small_font = load_font(11)

    # Preserve any existing human decisions without modifying the source QC CSV.
    prior_decisions: dict[str, tuple[str, str]] = {}
    prior_candidates = [
        pool_dir / "mask_visual_qc.csv",
        project_root / "mask_visual_qc.csv",
        project_root / "mask_visual_qc(1).csv",
    ]
    for prior in prior_candidates:
        if prior.exists():
            try:
                with prior.open("r", encoding="utf-8-sig", newline="") as f:
                    for item in csv.DictReader(f):
                        prior_decisions[str(item.get("crop_id", ""))] = (
                            str(item.get("decision", "PENDING")),
                            str(item.get("notes", "")),
                        )
                break
            except Exception:
                pass

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        status = str(row.get("status", row.get("qc_status", "UNKNOWN")))
        grouped.setdefault(status, []).append(row)

    missing_crops = 0
    missing_masks = 0
    for row in rows:
        crop_id = str(row.get("crop_id", "unknown"))
        if not safe_rel_path(pool_dir, row.get("crop_path"), f"images/{crop_id}.png").exists():
            missing_crops += 1
        if not safe_rel_path(pool_dir, row.get("mask_path"), f"rgba/{crop_id}.png").exists():
            missing_masks += 1

    sheet_count = 0
    status_order = {"REVIEW_PRIORITY": 0, "PENDING_QC": 1}
    for status, status_rows in sorted(grouped.items(), key=lambda item: (status_order.get(item[0], 99), item[0])):
        for page_index in range(math.ceil(len(status_rows) / PER_PAGE)):
            page_rows = status_rows[page_index * PER_PAGE:(page_index + 1) * PER_PAGE]
            sheet = Image.new("RGB", (COLS * TILE_W, ROWS * TILE_H), (225, 225, 225))
            for i, row in enumerate(page_rows):
                tile = make_tile(row, pool_dir, category_names, font, small_font)
                x = (i % COLS) * TILE_W
                y = (i // COLS) * TILE_H
                sheet.paste(tile, (x, y))
            safe_status = "".join(ch.lower() if ch.isalnum() else "_" for ch in status).strip("_")
            out_path = output_dir / f"mask_qc_{safe_status}_{page_index + 1:02d}.png"
            sheet.save(out_path, optimize=True)
            sheet_count += 1

    review_path = output_dir / "mask_qc_review_template.csv"
    fields = ["crop_id", "category_id", "class_name", "status", "flags", "decision", "notes",
              "crop_path", "mask_path", "source_name", "source_split"]
    with review_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            crop_id = str(row.get("crop_id", ""))
            decision, notes = prior_decisions.get(crop_id, ("PENDING", ""))
            flags = row.get("flags") or []
            writer.writerow({
                "crop_id": crop_id,
                "category_id": row.get("category_id", ""),
                "class_name": category_names.get(int(row.get("category_id", -1)), ""),
                "status": row.get("status", row.get("qc_status", "")),
                "flags": ";".join(map(str, flags)) if isinstance(flags, list) else flags,
                "decision": decision,
                "notes": notes,
                "crop_path": row.get("crop_path", ""),
                "mask_path": row.get("mask_path", ""),
                "source_name": row.get("source_name", ""),
                "source_split": row.get("source_split", ""),
            })

    summary = {
        "manifest": str(manifest_path),
        "pool_dir": str(pool_dir),
        "candidate_count": len(rows),
        "status_counts": {k: len(v) for k, v in sorted(grouped.items())},
        "missing_crop_files": missing_crops,
        "missing_mask_files": missing_masks,
        "contact_sheets": sheet_count,
        "review_template": str(review_path),
        "source_files_modified": False,
        "note": "All decisions remain PENDING unless preserved from an existing review CSV. No masks or annotations were changed."
    }
    (output_dir / "qc_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("MASK QC CONTACT SHEETS: COMPLETE")
    print(f"Manifest: {manifest_path}")
    print(f"Candidates: {len(rows)}")
    for status, count in sorted(summary["status_counts"].items()):
        print(f"  {status}: {count}")
    print(f"Missing crop files: {missing_crops}")
    print(f"Missing mask files: {missing_masks}")
    print(f"Contact sheets: {sheet_count}")
    print(f"Output: {output_dir}")
    print("Source masks / annotations / train-val files: NOT MODIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
