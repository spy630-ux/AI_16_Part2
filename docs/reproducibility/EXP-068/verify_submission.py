"""Check the published EXP-068 submission or a regenerated copy with Python 3."""
import csv
import hashlib
import io
import math
import sys
from collections import Counter
from pathlib import Path

EXPECTED = "013aaa8ea58ef58c79621a842f026a385e304e23a6f5a224e5b77383a2d4c42e"
ROOT = Path(__file__).resolve().parents[3]


def verify(path):
    data = path.read_bytes()
    normalized = data.replace(b"\r\n", b"\n")
    print("SHA256 (raw):", hashlib.sha256(data).hexdigest())
    rows = csv.reader(io.StringIO(normalized.decode("utf-8")))
    if next(rows, []) != "annotation_id,image_id,category_id,bbox_x,bbox_y,bbox_w,bbox_h,score".split(","):
        raise ValueError("Unexpected CSV header")
    ids, images, boxes = set(), set(), Counter()
    for line, row in enumerate(rows, 2):
        ann, image, category, x, y, w, h, score = row
        values = list(map(float, (x, y, w, h, score)))
        if not all(map(math.isfinite, values)) or min(values[2:4]) <= 0 or not 0 <= values[4] <= 1:
            raise ValueError(f"Invalid box or score on line {line}")
        if int(ann) in ids:
            raise ValueError(f"Repeated annotation on line {line}")
        ids.add(int(ann))
        images.add(int(image))
        boxes[(image, x, y, w, h)] += 1
    print(f"{len(images)} images, {len(boxes)} boxes, {len(ids)} rows")
    if (len(images), len(boxes), len(ids)) != (842, 3424, 10272) or set(boxes.values()) != {3}:
        raise ValueError("Unexpected EXP-068 shape")
    if hashlib.sha256(normalized).hexdigest() != EXPECTED:
        raise ValueError("Content differs from the repository after CRLF normalization")
    print("PASS: matches repository after CRLF normalization")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python verify_submission.py [path.csv]")
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "submissions/EXP-068_cls3.csv")
