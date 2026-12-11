"""permit_detail.json(약 2GB)을 스트리밍으로 읽어 정상 품목·필요 필드만 남긴 detail_slim.jsonl 생성.

사용법: python src/s07_drug_db/slim.py data/raw
"""
import json, os, sys
import ijson

D = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
KEEP = ["ITEM_SEQ", "ITEM_NAME", "ENTP_NAME", "ETC_OTC_CODE", "CHART", "MATERIAL_NAME", "EE_DOC_DATA",
        "UD_DOC_DATA", "NB_DOC_DATA", "STORAGE_METHOD", "VALID_TERM", "PACK_UNIT", "EDI_CODE",
        "MAKE_MATERIAL_FLAG", "CANCEL_NAME", "CHANGE_DATE", "MAIN_ITEM_INGR", "ATC_CODE", "MAIN_INGR_ENG",
        "ITEM_PERMIT_DATE", "NARCOTIC_KIND_CODE", "ITEM_ENG_NAME", "TOTAL_CONTENT"]
n = m = 0
with open(os.path.join(D, "detail_slim.jsonl"), "w", encoding="utf-8") as out:
    for x in ijson.items(open(os.path.join(D, "permit_detail.json"), "rb"), "item"):
        n += 1
        if x.get("CANCEL_NAME") == "정상":
            out.write(json.dumps({k: x.get(k) for k in KEEP}, ensure_ascii=False) + "\n")
            m += 1
print(n, m)
