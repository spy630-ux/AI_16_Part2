
import os
import re
import argparse

import pandas as pd
from ultralytics import YOLO


def predict_test(weights, test_dir, imgsz, out_csv):

    # YOLO 클래스 번호 → 원본 category_id
    yolo2cat = (
        pd.read_csv("splits/class_map.csv", encoding="utf-8-sig")
        .set_index("yolo_id")["category_id"]
        .to_dict()
    )

    rows = []

    # Test 이미지 전체 추론
    results = YOLO(weights).predict(
        source=test_dir,
        imgsz=imgsz,
        conf=0.001,
        max_det=300,
        stream=True,
        verbose=False
    )

    for r in results:

        filename = os.path.basename(r.path)

        # 이미지 파일명에서 숫자 추출
        match = re.search(r"(\d+)(?=\.[^.]+$)", filename)

        if match is None:
            raise ValueError(f"이미지 ID를 추출할 수 없습니다: {filename}")

        img_id = int(match.group(1))

        # 이미지 내 객체 예측 결과
        for (x1, y1, x2, y2), c, s in zip(
            r.boxes.xyxy.tolist(),
            r.boxes.cls.tolist(),
            r.boxes.conf.tolist()
        ):
            rows.append({
                "image_id": img_id,
                "category_id": yolo2cat[int(c)],
                "bbox_x": x1,
                "bbox_y": y1,
                "bbox_w": x2 - x1,
                "bbox_h": y2 - y1,
                "score": s
            })

    df = pd.DataFrame(rows)

    # annotation_id 고유 번호 부여
    df.insert(0, "annotation_id", range(1, len(df) + 1))

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"Test 이미지 예측 완료!")
    print(f"예측 객체 수: {len(df)}")
    print(f"결과 저장: {out_csv}")

    return df


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        required=True
    )

    parser.add_argument(
        "--test-dir",
        default="data/test_images"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    parser.add_argument(
        "--output",
        default="runs/test_submission.csv"
    )

    args = parser.parse_args()

    predict_test(
        weights=args.weights,
        test_dir=args.test_dir,
        imgsz=args.imgsz,
        out_csv=args.output
    )
