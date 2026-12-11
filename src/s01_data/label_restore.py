"""라벨 복구용 미니 툴: 9장을 차례로 띄워서 빠진 알약에 박스를 드래그하면 restore_boxes.json에 저장한다.

실행 (레포 루트, Anaconda Prompt):
    python src/s01_data/label_restore.py
조작: 마우스로 드래그해서 박스 그리기 (다시 드래그하면 고쳐짐) → Enter = 저장하고 다음 장
      돋보기(툴바)로 확대해서 그리면 더 정확하다. 확대 모드는 다시 눌러서 꺼야 드래그가 된다.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from PIL import Image

plt.rcParams['font.family'] = 'Malgun Gothic'

# (파일, 그릴 약 코드, 설명) — 중복 박스 2장은 이 코드의 기존 박스가 잘못된 것(빨간 점선)
TARGETS = [
    ('K-003351-013900-021325_0_2_0_2_70_000_200.png', 3351, '주황 동그란 HT'),
    ('K-003351-013900-036637_0_2_0_2_70_000_200.png', 3351, '주황 동그란 HT'),
    ('K-003351-020014-022074_0_2_0_2_90_000_200.png', 20014, '큰 갈색 원형, 십자 각인'),
    ('K-003351-021325-032310_0_2_0_2_90_000_200.png', 32310, '노란 캡슐'),
    ('K-003351-033880-038162_0_2_0_2_75_000_200.png', 33880, '큰 노란 JIC'),
    ('K-003351-035206-041768_0_2_0_2_70_000_200.png', 3351, '주황 동그란 HT'),
    ('K-003544-004543-012247-016548_0_2_0_2_90_000_200.png', 4543, '흰색 원형 Airtal'),
    ('K-001900-016548-019607-033009_0_2_0_2_70_000_200.png', 16548, '노란 동그란 GB'),
    ('K-003351-020238-031863_0_2_0_2_70_000_200.png', 20238, '주황색 75 각인'),
]
OUT = Path('restore_boxes.json')


def existing_boxes(fn):
    for f in Path('data/train_annotations').glob(f'*/*/{Path(fn).stem}.json'):
        d = json.loads(f.read_text(encoding='utf-8'))
        for a in d['annotations']:
            yield a['category_id'], a['bbox']


def main():
    result = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {}
    for i, (fn, cid, desc) in enumerate(TARGETS, 1):
        key = f'{fn}|{cid}'
        fig, ax = plt.subplots(figsize=(8, 10))
        ax.imshow(Image.open(Path('data/train_images') / fn))
        for c, (x, y, w, h) in existing_boxes(fn):
            wrong = c == cid  # 중복 박스: 이 약에 엉뚱한 좌표가 들어가 있음
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec='red' if wrong else 'lime', lw=2, ls='--' if wrong else '-'))
            ax.text(x, y - 5, f'{c}{" (잘못된 박스)" if wrong else ""}', color='red' if wrong else 'lime', fontsize=8, backgroundcolor='black')
        ax.set_title(f'[{i}/{len(TARGETS)}] {desc} ({cid}) 에 박스 드래그 → Enter\n초록 박스 여백을 참고해서 그려주세요', fontsize=10)

        box = {}

        def on_select(e1, e2):
            x1, x2 = sorted([e1.xdata, e2.xdata])
            y1, y2 = sorted([e1.ydata, e2.ydata])
            box['xywh'] = [round(x1), round(y1), round(x2 - x1), round(y2 - y1)]

        selector = RectangleSelector(ax, on_select, interactive=True, props=dict(ec='yellow', fill=False, lw=2))
        fig.canvas.mpl_connect('key_press_event', lambda e: plt.close(fig) if e.key == 'enter' else None)
        plt.show()

        if 'xywh' in box:
            result[key] = box['xywh']
            OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')  # 한 장마다 저장 (중간에 꺼도 안 날아감)
            print(f'[{i}] {desc}: {box["xywh"]}')
        else:
            print(f'[{i}] {desc}: 박스 없음, 건너뜀')
    print(f'저장: {OUT} ({len(result)}개)')


if __name__ == '__main__':
    main()
