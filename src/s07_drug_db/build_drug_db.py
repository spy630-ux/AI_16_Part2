"""식약처 공공데이터 → 모바일용 의약품 사전(SQLite) 빌더.

입력 (data_dir):
  permit_list.json      의약품 제품 허가정보 목록 (getDrugPrdtPrmsnInq08)
  detail_slim.jsonl     의약품 제품 허가 상세 (getDrugPrdtPrmsnDtlInq08, 정상 품목만)
  easy.json             의약품개요정보(e약은요)
  dur/*.json            DUR품목정보 (병용/임부/연령/노인/용량/투여기간/효능군중복/분할)
출력:
  drug_dict.sqlite
"""
import glob, html, json, os, re, sqlite3, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from classify import form_group, is_self_inj, hospital_only

D = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "drug_dict.sqlite")

# ---------------------------------------------------------------- text utils
TAG = re.compile(r"<[^>]+>")
WS = re.compile(r"[ \t\u00a0\u3000]+")


def clean(s):
    if not s:
        return ""
    s = str(s)
    s = s.replace("<![CDATA[", "").replace("]]>", "")
    s = re.sub(r"</(td|th)>", " | ", s, flags=re.I)
    s = re.sub(r"<(br|/tr|/p|/li)[^>]*>", "\n", s, flags=re.I)
    s = TAG.sub("", s)
    s = html.unescape(html.unescape(s))
    s = WS.sub(" ", s)
    s = re.sub(r"\s*\n\s*", "\n", s)
    s = re.sub(r"(\s*\|\s*)+\n", "\n", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()


def clip(s, n):
    if not s or len(s) <= n:
        return s or None
    cut = s[:n]
    # 문장/항목 경계에서 자르기
    m = max(cut.rfind("다."), cut.rfind(".\n"), cut.rfind("\n"), cut.rfind(". "))
    if m > n * 0.5:
        cut = cut[: m + (2 if cut[m:m + 2] in ("다.", ".\n", ". ") else 1)]
    return cut.rstrip() + " …"


def tableish(p):
    """임상시험 수치표 같은 문단인지 판정 (모바일 요약에서 제외)."""
    if p.count("|") >= 4:
        return True
    digits = sum(c.isdigit() for c in p)
    return len(p) > 40 and digits / len(p) > 0.25


ART = re.compile(r'<ARTICLE title="([^"]*)"[^>]*?(?:/>|>(.*?)</ARTICLE>)', re.S)
PAR = re.compile(r"<PARAGRAPH[^>]*>(.*?)</PARAGRAPH>", re.S)


def parse_doc(xml):
    """[(제목, [문단...])]"""
    if not xml:
        return []
    arts = ART.findall(xml)
    if not arts:
        return [("", [clean(xml)])]
    out = []
    for title, body in arts:
        pars = [clean(p) for p in PAR.findall(body or "")] or [clean(body or "")]
        out.append((clean(title), [p for p in pars if p]))
    return out


def doc_text(xml, n, drop_tables=True):
    parts = []
    for title, pars in parse_doc(xml):
        ps = [p for p in pars if not (drop_tables and tableish(p))]
        if title:
            parts.append(title)
        parts.extend(ps)
    return clip("\n".join(parts), n)


# 사용상의 주의사항(NB) 항목 분류
NB_RULES = [
    ("skip", r"(임상검사|동등성|전문가를 위한|약리|약동|독성|임상시험|임상성적|비임상)"),
    ("interactions", r"(상호작용|다음의 약을 (복용|사용)하지|병용)"),
    ("side_effects", r"(이상반응|부작용|이상사례|즉각 중지|즉시 중지)"),
    ("contraindications", r"((투여|복용|사용|복용\(사용\))하지 말 것)"),
    ("cautions", r"(신중히 투여|(복용|사용|복용\(사용\))하기 전에)"),
    ("warnings", r"^\s*[\d\.\)]*\s*경고"),
    ("pregnancy", r"(임부|수유부|가임|임신)"),
    ("child", r"(소아|청소년|신생아|영아|유아)"),
    ("elderly", r"(고령자|노인)"),
    ("overdose", r"과량"),
    ("storage", r"(보관|저장)"),
    ("general", r"."),
]
NB_RULES = [(k, re.compile(p)) for k, p in NB_RULES]
NB_LIMIT = dict(warnings=700, contraindications=900, cautions=700, side_effects=1600,
                interactions=900, pregnancy=450, child=350, elderly=350, overdose=350,
                storage=250, general=700)


SE_NOISE = re.compile(r"(임상시험|위약|투여군|대조군|피험자|환자 수|\d+\s*명|시험 기간|빈도에 대한 정의|발현빈도는 다음|빈도는 다음|목록 표|표\s*\d|안전성 프로파일|내약성이 좋|중단한 사례)")


def parse_nb(xml):
    buckets = defaultdict(list)
    for title, pars in parse_doc(xml):
        key = "general"
        for k, rx in NB_RULES:
            if rx.search(title or ""):
                key = k
                break
        if key == "skip":
            continue
        ps = [p for p in pars if not tableish(p)]
        if key == "side_effects":
            ps = [p for p in ps if not SE_NOISE.search(p)] or ps
        if ps:
            buckets[key].extend(ps)
    return {k: clip("\n".join(v), NB_LIMIT[k]) for k, v in buckets.items()}


def ingr_kor(main_item_ingr):
    # "[M040702]포도당|[M040534]주사용수" → "포도당, 주사용수"
    if not main_item_ingr:
        return None
    names = re.sub(r"\[[A-Z0-9]+\]", "", main_item_ingr)
    parts = [p.strip() for p in re.split(r"[|/]", names) if p.strip()]
    return ", ".join(dict.fromkeys(parts)) or None


# ---------------------------------------------------------------- load
def load_json_pages(path):
    j = json.load(open(path, encoding="utf-8"))
    if isinstance(j, dict):
        for v in j.values():
            yield from v
    else:
        yield from j


def main():
    lst = {x["ITEM_SEQ"]: x for x in json.load(open(os.path.join(D, "permit_list.json"), encoding="utf-8"))}
    easy = {x["itemSeq"]: x for x in json.load(open(os.path.join(D, "easy.json"), encoding="utf-8"))}

    # DUR (병용 제외) → item 단위 경고 + 제형
    forms = {}
    dur_rows = []  # (item_seq, type, ingr, content)
    item_ingr = set()
    ddi = {}
    for f in sorted(glob.glob(os.path.join(D, "dur", "*.json"))):
        is_ddi = "Usjnt" in f
        for x in load_json_pages(f):
            seq = x["ITEM_SEQ"]
            fn = x.get("FORM_NAME") or x.get("FORM_CODE_NAME")
            if fn:
                forms.setdefault(seq, fn)
            if is_ddi:
                a, b = x.get("INGR_CODE"), x.get("MIXTURE_INGR_CODE")
                if a:
                    item_ingr.add((seq, a, x.get("INGR_KOR_NAME")))
                ms = x.get("MIXTURE_ITEM_SEQ")
                if ms and b:
                    item_ingr.add((ms, b, x.get("MIXTURE_INGR_KOR_NAME")))
                    if x.get("MIXTURE_FORM_NAME"):
                        forms.setdefault(ms, x["MIXTURE_FORM_NAME"])
                if a and b:
                    key = (a, b)
                    if key not in ddi:
                        ddi[key] = (x.get("INGR_KOR_NAME"), x.get("MIXTURE_INGR_KOR_NAME"),
                                    clean(x.get("PROHBT_CONTENT")) or None)
            else:
                t = x.get("TYPE_NAME")
                ingr = x.get("INGR_NAME") or x.get("INGR_KOR_NAME") or x.get("EFFECT_NAME")
                c = clean(x.get("PROHBT_CONTENT"))
                if c in ("None",):
                    c = ""
                if t == "효능군중복":
                    c = f"{x.get('EFFECT_NAME') or ''} {('(' + x['SERS_NAME'] + ')') if x.get('SERS_NAME') else ''}".strip()
                dur_rows.append((seq, t, ingr, c or None))

    con_path = OUT + ".tmp"
    if os.path.exists(con_path):
        os.remove(con_path)
    con = sqlite3.connect(con_path)
    cols = ["item_seq TEXT PRIMARY KEY", "name TEXT", "name_en TEXT", "company TEXT", "otc TEXT",
            "drug_class TEXT", "ingredients TEXT", "ingredients_en TEXT", "material TEXT", "form TEXT",
            "self_injectable INTEGER", "chart TEXT", "efficacy TEXT", "dosage TEXT",
            "warnings TEXT", "contraindications TEXT", "cautions TEXT", "side_effects TEXT",
            "interactions TEXT", "pregnancy TEXT", "child TEXT", "elderly TEXT", "overdose TEXT",
            "general TEXT", "storage TEXT", "valid_term TEXT",
            "easy_efficacy TEXT", "easy_usage TEXT", "easy_warning TEXT", "easy_precaution TEXT",
            "easy_interaction TEXT", "easy_side_effects TEXT", "easy_storage TEXT",
            "image_url TEXT", "edi_code TEXT", "atc_code TEXT", "permit_date TEXT", "change_date TEXT"]
    names = [c.split()[0] for c in cols]
    # 긴 본문은 복제약끼리 같은 문장이 많아서 texts 테이블에 한 번만 저장하고 id로 참조
    TEXT_FIELDS = ["material", "efficacy", "dosage", "warnings", "contraindications", "cautions",
                   "side_effects", "interactions", "pregnancy", "child", "elderly", "overdose",
                   "general", "storage", "easy_efficacy", "easy_usage", "easy_warning",
                   "easy_precaution", "easy_interaction", "easy_side_effects", "easy_storage"]
    tid = {}
    def text_id(v):
        if v is None:
            return None
        if v not in tid:
            tid[v] = len(tid) + 1
        return tid[v]
    store_cols = [c if c.split()[0] not in TEXT_FIELDS else f"{c.split()[0]}_id INTEGER" for c in cols]
    con.execute(f"CREATE TABLE drugs ({', '.join(store_cols)})")
    stats = defaultdict(int)
    kept = set()
    batch = []
    for line in open(os.path.join(D, "detail_slim.jsonl"), encoding="utf-8"):
        x = json.loads(line)
        seq, nm = x["ITEM_SEQ"], (x["ITEM_NAME"] or "").strip()
        if seq in kept:
            continue
        if x.get("CANCEL_NAME") != "정상":
            stats["not_normal"] += 1; continue
        if "수출용" in nm:
            stats["export"] += 1; continue
        if hospital_only(nm, x.get("CHART")):
            stats["hospital_only"] += 1; continue
        ud = clean(x.get("UD_DOC_DATA"))
        g = form_group(nm, x.get("CHART"), forms.get(seq), ud)
        ingr_all = f"{x.get('MAIN_ITEM_INGR') or ''} {x.get('MAIN_INGR_ENG') or ''}"
        self_inj = 0
        if g == "inj":
            if is_self_inj(nm, ingr_all):
                self_inj = 1
            else:
                stats["injection_excluded"] += 1; continue
        L = lst.get(seq, {})
        e = easy.get(seq, {})
        nb = parse_nb(x.get("NB_DOC_DATA"))
        row = dict(
            item_seq=seq, name=nm, name_en=x.get("ITEM_ENG_NAME"), company=x.get("ENTP_NAME"),
            otc=x.get("ETC_OTC_CODE") or L.get("SPCLTY_PBLC"),
            drug_class=L.get("PRDUCT_TYPE"),
            ingredients=ingr_kor(x.get("MAIN_ITEM_INGR")),
            ingredients_en=x.get("MAIN_INGR_ENG") or L.get("ITEM_INGR_NAME"),
            material=clip(clean(x.get("MATERIAL_NAME")).replace("|", " "), 300),
            form=forms.get(seq) or ("주사제" if g == "inj" else None),
            self_injectable=self_inj, chart=clip(clean(x.get("CHART")), 200),
            efficacy=doc_text(x.get("EE_DOC_DATA"), 900),
            dosage=doc_text(x.get("UD_DOC_DATA"), 900),
            valid_term=x.get("VALID_TERM"),
            easy_efficacy=clip(clean(e.get("efcyQesitm")), 600),
            easy_usage=clip(clean(e.get("useMethodQesitm")), 600),
            easy_warning=clip(clean(e.get("atpnWarnQesitm")), 600),
            easy_precaution=clip(clean(e.get("atpnQesitm")), 900),
            easy_interaction=clip(clean(e.get("intrcQesitm")), 600),
            easy_side_effects=clip(clean(e.get("seQesitm")), 600),
            easy_storage=clip(clean(e.get("depositMethodQesitm")), 300),
            image_url=L.get("BIG_PRDT_IMG_URL") or e.get("itemImage") or None,
            edi_code=x.get("EDI_CODE"), atc_code=x.get("ATC_CODE"),
            permit_date=x.get("ITEM_PERMIT_DATE"), change_date=x.get("CHANGE_DATE"),
        )
        for k in NB_LIMIT:
            row[k] = nb.get(k)
        if not row["storage"]:
            row["storage"] = x.get("STORAGE_METHOD")
        for k, v in row.items():
            if v in ("", "None"):
                row[k] = None
        batch.append(tuple(text_id(row[n]) if n in TEXT_FIELDS else row[n] for n in names))
        kept.add(seq)
        stats["kept_self_inj" if self_inj else "kept"] += 1
        if len(batch) >= 2000:
            con.executemany(f"INSERT INTO drugs VALUES ({','.join('?' * len(names))})", batch); batch = []
    if batch:
        con.executemany(f"INSERT INTO drugs VALUES ({','.join('?' * len(names))})", batch)

    con.execute("CREATE TABLE texts (id INTEGER PRIMARY KEY, body TEXT)")
    con.executemany("INSERT INTO texts VALUES (?,?)", ((i, t) for t, i in tid.items()))
    sel = ", ".join(f"(SELECT body FROM texts WHERE id=d.{n}_id) AS {n}" if n in TEXT_FIELDS else f"d.{n}" for n in names)
    con.execute(f"CREATE VIEW drugs_view AS SELECT {sel} FROM drugs d")
    con.execute("CREATE TABLE dur (item_seq TEXT, type TEXT, ingredient TEXT, content TEXT)")
    con.executemany("INSERT INTO dur VALUES (?,?,?,?)",
                    sorted({r for r in dur_rows if r[0] in kept}, key=lambda r: tuple(s or "" for s in r)))
    con.execute("CREATE TABLE item_ingr (item_seq TEXT, ingr_code TEXT, ingr_name TEXT)")
    con.executemany("INSERT INTO item_ingr VALUES (?,?,?)", sorted({r for r in item_ingr if r[0] in kept}, key=lambda r: tuple(s or "" for s in r)))
    used = {r[1] for r in item_ingr if r[0] in kept}
    con.execute("CREATE TABLE ddi (ingr_code TEXT, ingr_name TEXT, mix_ingr_code TEXT, mix_ingr_name TEXT, reason TEXT)")
    con.executemany("INSERT INTO ddi VALUES (?,?,?,?,?)",
                    [(a, v[0], b, v[1], v[2]) for (a, b), v in sorted(ddi.items()) if a in used])
    con.execute("CREATE INDEX ix_drugs_name ON drugs(name)")
    con.execute("CREATE INDEX ix_dur_item ON dur(item_seq)")
    con.execute("CREATE INDEX ix_ii_item ON item_ingr(item_seq)")
    con.execute("CREATE INDEX ix_ddi ON ddi(ingr_code)")
    con.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
    con.executemany("INSERT INTO meta VALUES (?,?)", [
        ("source", "식품의약품안전처 의약품 제품 허가정보 / 의약품개요정보(e약은요) / DUR품목정보 (공공데이터포털, 공공누리 제2유형: 출처표시·상업적 이용금지)"),
        ("stats", json.dumps(stats, ensure_ascii=False)),
    ])
    con.commit()
    con.execute("VACUUM")
    con.close()
    os.replace(con_path, OUT)
    print(json.dumps(stats, ensure_ascii=False), "ddi_pairs", len(ddi), "dur_rows", len(dur_rows))


if __name__ == "__main__":
    main()
