import os
import random
import importlib.util
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as F

# 기존 학습 파일에서 클래스/함수 불러오기
spec = importlib.util.spec_from_file_location("train_mod", Path(__file__).resolve().parents[1] / "s03_models" / "ssdlite_320.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

@torch.no_grad()
def test_inference(num_samples=10, score_thresh=0.2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights", "best_step4.pth")
    img_dir = "data/raw/images"
    train_json = "data/splits/train.json"
    test_dir = "data/test_images"
    save_dir = "test_results"
    os.makedirs(save_dir, exist_ok=True)

    # 1. 약품 이름표(label2name) 불러오기
    train_ds = train_mod.PillCocoDataset(img_dir, train_json, is_train=False)
    label2name = train_ds.label2name
    n_cls = len(train_ds.cat2label)

    # 2. 모델 로드
    model = train_mod.build_mobile_ssd(n_cls, freeze_backbone=False)
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # 윈도우 맑은 고딕 폰트 설정 (한글 약품명 표시용)
    font_path = "C:/Windows/Fonts/malgun.ttf"
    font = ImageFont.truetype(font_path, size=18) if os.path.exists(font_path) else ImageFont.load_default()

    # 3. 테스트 이미지 중 무작위 10장 선택하여 추론
    test_files = sorted([f for f in os.listdir(test_dir) if f.endswith(".png")])
    samples = random.sample(test_files, min(num_samples, len(test_files)))

    print(f"테스트 이미지 {len(samples)}장 추론 시작 (임계값: {score_thresh})...\n")

    for fname in samples:
        img_path = os.path.join(test_dir, fname)
        orig_img = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(orig_img).to(device)

        pred = model([img_tensor])[0]
        boxes = pred["boxes"].cpu()
        labels = pred["labels"].cpu()
        scores = pred["scores"].cpu()

        keep = scores >= score_thresh
        boxes, labels, scores = boxes[keep][:4], labels[keep][:4], scores[keep][:4]

        draw = ImageDraw.Draw(orig_img)
        detected_list = []

        for box, lbl, scr in zip(boxes, labels, scores):
            x1, y1, x2, y2 = box.tolist()
            pill_name = label2name.get(lbl.item(), f"ID:{lbl.item()}")
            detected_list.append(f"{pill_name} ({scr:.2f})")

            # 빨간색 테두리와 알약 이름 표시
            draw.rectangle([x1, y1, x2, y2], outline=(255, 30, 30), width=4)
            draw.text((x1, max(0, y1 - 24)), f"{pill_name} ({scr:.2f})", fill=(255, 255, 0), font=font)

        out_path = os.path.join(save_dir, f"pred_{fname}")
        orig_img.save(out_path)
        print(f"▶ {fname} -> 탐지 결과: {detected_list if detected_list else '없음'}")

    print(f"\n완료! 결과 이미지가 '{save_dir}/' 폴더에 저장되었습니다.")

if __name__ == "__main__":
    test_inference(num_samples=10, score_thresh=0.2)
