"""식약처 공공데이터 API 수집 스크립트.

사용법:
  set DATA_GO_KR_KEY=<공공데이터포털 일반 인증키(Decoding)>
  python src/s07_drug_db/fetch_mfds.py data/raw

필요한 활용신청: 의약품 제품 허가정보, 의약품개요정보(e약은요), DUR품목정보
결과: permit_list.json, permit_detail.json, easy.json, dur/<API>_<page>.json
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests

BASE = "https://apis.data.go.kr/1471000/"
KEY = os.environ.get("DATA_GO_KR_KEY")
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/raw"

APIS = [  # (endpoint, 저장 파일, 페이지당 행 수)
    ("DrugPrdtPrmsnInfoService08/getDrugPrdtPrmsnInq08", "permit_list.json", 100),
    ("DrugPrdtPrmsnInfoService08/getDrugPrdtPrmsnDtlInq08", "permit_detail.json", 100),
    ("DrbEasyDrugInfoService/getDrbEasyDrugList", "easy.json", 100),
] + [(f"DURPrdlstInfoService03/{ep}", f"dur/{ep}.json", 500) for ep in [
    "getUsjntTabooInfoList03", "getPwnmTabooInfoList03", "getSpcifyAgrdeTabooInfoList03",
    "getOdsnAtentInfoList03", "getCpctyAtentInfoList03", "getMdctnPdAtentInfoList03",
    "getEfcyDplctInfoList03", "getSeobangjeongPartitnAtentInfoList03"]]


def get(ep, page, n):
    params = dict(pageNo=page, numOfRows=n, type="json")
    if KEY:
        params["serviceKey"] = KEY
    for t in range(5):
        try:
            j = requests.get(BASE + ep, params=params, timeout=120).json()
            return j["body"]
        except Exception:
            time.sleep(3 + 3 * t)
    raise RuntimeError(f"{ep} page {page} 실패")


def fetch(ep, path, n, workers=6):
    total = get(ep, 1, 1)["totalCount"]
    pages = (total + n - 1) // n
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda p: get(ep, p, n).get("items") or [], range(1, pages + 1)))
    items = [x for r in res for x in r]
    os.makedirs(os.path.dirname(os.path.join(OUT, path)), exist_ok=True)
    json.dump(items, open(os.path.join(OUT, path), "w", encoding="utf-8"), ensure_ascii=False)
    print(path, total, len(items))


if __name__ == "__main__":
    for ep, path, n in APIS:
        fetch(ep, path, n)
