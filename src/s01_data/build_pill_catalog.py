# -*- coding: utf-8 -*-
"""알약 사전(카탈로그) 만들기: 식약처 낱알식별 API -> 사진 다운로드 -> 앞/뒤 알약 자르기 -> catalog.json

ResNet34 임베딩 사전(build_29k_pill_dictionary)에 바로 넣을 수 있는 형식으로 저장합니다.
  catalog.json : [{"code", "name", "side", "img_path", 각인/모양/색/크기/제형/업체 ...}, ...]
  앞면·뒷면을 각각 한 항목으로 넣습니다(같은 code). 검색 쪽(search_top_k)이 code 중복을 이미 걸러 줍니다.

실행 (프로젝트 폴더에서)
  set DATA_GO_KR_KEY=공공데이터포털_일반인증키(Decoding)      # cmd / Anaconda Prompt
  export DATA_GO_KR_KEY=...                                  # Git Bash
  python src/s01_data/build_pill_catalog.py                 # 전체 (약 2만 5천 품목, 다시 실행하면 이어서 진행)
  python src/s01_data/build_pill_catalog.py --limit 50      # 50개만 시험
결과: pill_catalog/catalog.json, crops/*.jpg, preview.jpg, failed.txt
"""
import argparse, json, os, sys, time, concurrent.futures as cf
from PIL import Image  # noqa: F401  Windows DLL 충돌 방지 (cv2 보다 먼저)
import cv2, numpy as np, requests

API = "https://apis.data.go.kr/1471000/MdcinGrnIdntfcInfoService03/getMdcinGrnIdntfcInfoList03"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/s01_data/ -> 저장소 루트
OUT = os.path.join(ROOT, "pill_catalog")
RAW, CROP = os.path.join(OUT, "raw"), os.path.join(OUT, "crops")
LIST_JSON = os.path.join(OUT, "grn_list.json")
CROP_MAX = 384  # 잘라낸 알약 긴 변 최대 크기(px). 임베딩 입력은 224


# ---------------- 1) 낱알식별 목록 ----------------
def fetch_list(key):
    if os.path.exists(LIST_JSON):
        d = json.load(open(LIST_JSON, encoding="utf-8")); print(f"목록 재사용 {len(d)}건"); return d
    def page(p):
        for a in range(6):
            try:
                r = requests.get(API, params=dict(serviceKey=key, type="json", numOfRows=100, pageNo=p), timeout=120)
                b = r.json()["body"]; return p, b.get("items") or [], b.get("totalCount")
            except Exception:
                time.sleep(3 + a * 3)
        return p, None, None
    _, first, total = page(1)
    if first is None:
        sys.exit("API 응답 실패: DATA_GO_KR_KEY(일반 인증키 Decoding)와 낱알식별 활용신청 승인을 확인해 주세요")
    pages = (int(total) + 99) // 100; print(f"낱알식별 {total}건 / {pages}페이지 받는 중")
    res, bad = {1: first}, []
    with cf.ThreadPoolExecutor(6) as ex:
        for p, it, _ in ex.map(page, range(2, pages + 1)):
            if it is None: bad.append(p)
            else: res[p] = it
            if p % 50 == 0: print(f"  {p}/{pages}", flush=True)
    for p in bad:  # 실패 페이지 천천히 한 번 더
        _, it, _ = page(p)
        if it is not None: res[p] = it
    left = [p for p in range(1, pages + 1) if p not in res]
    if left: sys.exit(f"받지 못한 페이지 {left} -> 다시 실행해 주세요")
    seen, d = set(), []
    for p in sorted(res):
        for x in res[p]:
            if x["ITEM_SEQ"] not in seen: seen.add(x["ITEM_SEQ"]); d.append(x)
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(LIST_JSON, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"목록 저장 {len(d)}품목"); return d


# ---------------- 2) 앞/뒤 알약 자르기 ----------------
def _mask(lab, bg, thr, h, w, k):
    m = (np.linalg.norm(lab - bg, axis=2) > thr).astype(np.uint8)
    m[int(h * 0.88):, int(w * 0.70):] = 0                         # 우하단 식약처 로고
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))   # 눈금·숫자 제거
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(m), cs, -1, 1, -1)      # 각인 구멍 메우기


def _boxes(m, amin):
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    return sorted([tuple(st[i][:4]) for i in range(1, n) if st[i, 4] > amin], key=lambda s: -s[2] * s[3])


def _split(m, amin):
    """붙어 있는 두 알약: 침식해서 둘로 갈라지는 지점을 찾아 좌우로 나눔"""
    for e in range(7, 81, 6):
        b = _boxes(cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))), amin * 0.1)
        if len(b) >= 2:
            l, r = sorted(b[:2], key=lambda s: s[0])
            cut = (l[0] + l[2] + r[0]) // 2
            out = []
            for half in (m[:, :cut], m[:, cut:]):
                ys, xs = np.nonzero(half)
                if len(xs) == 0: return None
                out.append([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1])
            out[1][0] += cut
            return [tuple(o) for o in out]
    return None


def crop_pills(bgr, pad=0.06, min_area=0.004):
    """식약처 낱알 사진(왼쪽 앞면, 오른쪽 뒷면)에서 알약 2개를 찾아 [(side, crop)] 반환"""
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                             lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    bg = np.median(border, 0)                                     # 배경(격자/파란 판) 색
    k, amin = max(5, int(min(h, w) * 0.012)) | 1, min_area * h * w
    comps = []
    for thr in (18, 12, 8):                                       # 흰 알약 + 밝은 배경이면 기준을 낮춰 재시도
        m = _mask(lab, bg, thr, h, w, k)
        comps = _boxes(m, amin)[:2]
        if len(comps) == 2: break
    if len(comps) == 1:                                           # 두 알약이 붙어 한 덩어리로 잡힌 경우
        m = _mask(lab, bg, 18, h, w, k)
        sp = _split(m, amin)
        if sp: comps = sp
    comps = sorted(comps, key=lambda s: s[0])
    out = []
    for i, (x, y, bw, bh) in enumerate(comps):
        px, py = int(bw * pad), int(bh * pad)
        c = bgr[max(0, y - py):min(h, y + bh + py), max(0, x - px):min(w, x + bw + px)]
        s = CROP_MAX / max(c.shape[:2])
        if s < 1: c = cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)
        out.append((("front", "back")[i] if len(comps) == 2 else "front", c))
    return out


def process(x):
    seq, url = x["ITEM_SEQ"], x.get("ITEM_IMAGE")
    done = [os.path.join(CROP, f"{seq}_{s}.jpg") for s in ("front", "back")]
    if all(os.path.exists(p) for p in done):
        return seq, [("front", done[0]), ("back", done[1])], None
    if not url: return seq, [], "사진 주소 없음"
    raw = os.path.join(RAW, f"{seq}.jpg")
    if not os.path.exists(raw) or os.path.getsize(raw) < 1000:
        for a in range(4):
            try:
                r = requests.get(url, timeout=60)
                if r.status_code == 200 and len(r.content) > 1000:
                    open(raw, "wb").write(r.content); break
            except Exception:
                pass
            time.sleep(2 + a * 2)
        else:
            return seq, [], "다운로드 실패"
    bgr = cv2.imdecode(np.fromfile(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None: os.remove(raw); return seq, [], "사진 읽기 실패"
    res = []
    for side, c in crop_pills(bgr):
        p = os.path.join(CROP, f"{seq}_{side}.jpg")
        cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(p)
        res.append((side, p))
    return seq, res, None if res else "알약 영역 못 찾음"


def preview(cat, path, n=48):
    rng = np.random.default_rng(0); pick = rng.choice(len(cat), min(n, len(cat)), replace=False)
    tiles = []
    for i in pick:
        c = cv2.imdecode(np.fromfile(cat[i]["img_path"], np.uint8), cv2.IMREAD_COLOR)
        t = np.zeros((160, 160, 3), np.uint8); s = 160 / max(c.shape[:2])
        c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s)))); t[:c.shape[0], :c.shape[1]] = c
        tiles.append(t)
    while len(tiles) % 8: tiles.append(np.zeros((160, 160, 3), np.uint8))
    g = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
    cv2.imencode(".jpg", g)[1].tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("DATA_GO_KR_KEY", ""))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--delete-raw", action="store_true", help="자른 뒤 원본 사진(약 3GB) 삭제")
    a = ap.parse_args()
    if not a.key and not os.path.exists(LIST_JSON):
        sys.exit("DATA_GO_KR_KEY 환경변수 또는 --key 로 공공데이터포털 인증키를 넣어 주세요")
    os.makedirs(RAW, exist_ok=True); os.makedirs(CROP, exist_ok=True)
    items = fetch_list(a.key)
    if a.limit: items = items[:a.limit]
    by = {x["ITEM_SEQ"]: x for x in items}
    t0, cat, fail = time.time(), [], []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, (seq, res, err) in enumerate(ex.map(process, items), 1):
            x = by[seq]
            if err: fail.append(f"{seq}\t{x['ITEM_NAME']}\t{err}")
            for side, p in res:
                cat.append({
                    "code": seq, "name": x["ITEM_NAME"], "side": side, "img_path": p,
                    "print_front": x.get("PRINT_FRONT") or "", "print_back": x.get("PRINT_BACK") or "",
                    "shape": x.get("DRUG_SHAPE") or "", "color1": x.get("COLOR_CLASS1") or "",
                    "color2": x.get("COLOR_CLASS2") or "", "line_front": x.get("LINE_FRONT") or "",
                    "line_back": x.get("LINE_BACK") or "", "leng_long": x.get("LENG_LONG") or "",
                    "leng_short": x.get("LENG_SHORT") or "", "thick": x.get("THICK") or "",
                    "form": x.get("FORM_CODE_NAME") or "", "entp": x.get("ENTP_NAME") or "",
                })
            if a.delete_raw and res:
                try: os.remove(os.path.join(RAW, f"{seq}.jpg"))
                except OSError: pass
            if i % 500 == 0 or i == len(items):
                print(f"  {i}/{len(items)} | 알약 {len(cat)}장 | 실패 {len(fail)} | {(time.time() - t0) / 60:.1f}분", flush=True)
    json.dump(cat, open(os.path.join(OUT, "catalog.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(OUT, "failed.txt"), "w", encoding="utf-8").write("\n".join(fail))
    if cat: preview(cat, os.path.join(OUT, "preview.jpg"))
    codes = {c["code"] for c in cat}
    n_two = sum(1 for s in codes if os.path.exists(os.path.join(CROP, f"{s}_back.jpg")))
    print(f"\n완료 | 품목 {len(codes)} (앞뒤 2장 {n_two}, 1장 {len(codes) - n_two}) | 알약 사진 {len(cat)}장 | 실패 {len(fail)}"
          f"\n  {os.path.join(OUT, 'catalog.json')}\n  확인용: {os.path.join(OUT, 'preview.jpg')}")


if __name__ == "__main__":
    main()
