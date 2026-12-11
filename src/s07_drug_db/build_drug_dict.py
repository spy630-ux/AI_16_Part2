"""약품 사전(drug_full_dictionary.json) 1차: 대회 라벨 JSON의 약 정보로 56종 사전 생성.

실행 (레포 루트, convert_labels.py 실행 후):
    python src/s07_drug_db/build_drug_dict.py

키: item_seq(품목기준코드). 모델 출력 → splits/class_map.csv(ssd_label → item_seq) → 사전.
efficacy/dosage/interaction은 2차(식약처 API)에서 채운다.
"""
import csv
import json
from pathlib import Path

ANN_DIR = Path('data/train_annotations')
CLASS_MAP = Path('splits/class_map.csv')
OUT = Path('assets/01_drug_db/drug_full_dictionary.json')


def main():
    with open(CLASS_MAP, encoding='utf-8-sig') as f:
        cmap = {int(r['category_id']): r for r in csv.DictReader(f)}

    info = {}
    for f in sorted(ANN_DIR.rglob('*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        img = d['images'][0]
        cid = d['annotations'][0]['category_id']  # JSON 1개 = 알약 1개
        info.setdefault(cid, img)

    missing = set(cmap) - set(info)
    assert not missing, f'라벨에 없는 클래스: {missing}'

    out = {}
    for cid, r in sorted(cmap.items(), key=lambda kv: int(kv[1]['yolo_id'])):
        img = info[cid]
        out[r['item_seq']] = {
            'name': img['dl_name'],
            'category_id': cid,
            'ssd_label': int(r['ssd_label']),
            'company': img['dl_company'],
            'material': img['dl_material'],        # 성분명 (병용금기 판단에 사용)
            'otc': img['di_etc_otc_code'],         # 전문/일반의약품
            'print_front': img['print_front'],
            'print_back': img['print_back'],
            'shape': img['drug_shape'],
            'color': img['color_class1'],
            'efficacy': None,                      # 2차: 식약처 허가정보 API
            'dosage': None,                        # 2차: 식약처 허가정보 API
            'interaction': None,                   # 2차: DUR 병용금기 API
        }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{len(out)}종 저장: {OUT}')


if __name__ == '__main__':
    main()
