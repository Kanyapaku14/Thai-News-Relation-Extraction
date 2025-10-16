import os, sys, json, re, unicodedata, subprocess
from datetime import datetime
import importlib.util

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
except Exception:
    pass

# ===== PATH CONFIG =====
BASE_DRIVE = r"D:\NLP_Project"
CKPT = r"D:\NLP_Project\outputs\stage3_ce_weighted\ep8_fz1_lh1e-5_le5e-6\phase2_unfreeze\checkpoint-762"
REL2ID = r"D:\NLP_Project\dataset_role\rel2id.json"
SAVE_FILE = r"D:\NLP_Project\runs\news_results.json"
os.makedirs(os.path.dirname(SAVE_FILE), exist_ok=True)

SCRIPT_CANDIDATES = [
    r"D:\NLP_Project\scripts\news_infer_rules.py",
]
THRESH_CANDIDATES = [
    r"D:\NLP_Project\outputs\stage3_ce_weighted\ep8_fz1_lh1e-5_le5e-6\thresholds.json",
    r"D:\NLP_Project\scripts\thresholds.json",
]
EXT_RULES_PATHS = [
    r"D:\NLP_Project\scripts\rules_thai_re.py",
]


THRESH_OVERRIDE = {
    "ดำรงตำแหน่ง": 0.60,
    "แต่งตั้งโดย": 0.60,
    "ถอดถอน": 0.60,
    "เป็นหัวหน้า": 0.55,
    "เข้าร่วม": 0.80,
    "เกิดขึ้นเมื่อ": 0.85,
    "เป็นสมาชิก": 0.70,
    "เป็นส่วนหนึ่งของ": 0.70,
    "เสนอโดย": 0.70,
    "เป็นบุตรของ": 0.75,
}
RELATIONS_ALL = set(THRESH_OVERRIDE.keys())

APPOINT_KWS = [
    "แต่งตั้ง", "โปรดเกล้า", "โปรดเกล้าฯ", "มอบหมาย", "มีมติแต่งตั้ง",
    "ประกาศแต่งตั้ง"
]
REMOVE_KWS = ["ถอดถอน","ปลด","ปลดออก","พ้นจากตำแหน่ง"]
JOIN_KWS = ["เข้าร่วม","ร่วมประชุม","ร่วมงาน","ร่วมพิธี","เข้าร่วมประชุม","เข้าร่วมเวที","เข้าร่วมกิจกรรม"]

ORG_FALLBACK_TOKENS = ["พรรค","กระทรวง","คณะกรรมการ","สภา","สำนัก","สำนักนายกรัฐมนตรี","หน่วยงาน","องค์กร","สถาบัน"]
ROLE_KEYWORDS = [
    "รัฐมนตรี","นายกรัฐมนตรี","รองนายกรัฐมนตรี","ที่ปรึกษา","กรรมาธิการ","หัวหน้า","เลขานุการ",
    "อธิบดี","ปลัด","โฆษก","อธิการบดี","ประธาน","รองประธาน","ผู้ว่าราชการ","ผู้อำนวยการ",
    "เลขาธิการ","เลขาธิการพรรค","กรรมการบริหารพรรค","หัวหน้าพรรค","สมาชิกสภา","ส.ส.","ส.ว.",
]
RANK_TOKENS = ["พลเอก","พล.ท.","พล.ต.","พล.ต.อ.","พล.ต.ท.","พล.ต.ต.","ร.ต.อ.","ร.ต.ต.","พ.ต.","พ.ต.อ.","พ.ต.ท.","พ.ต.ต."]

def _first_exists(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return ""

SCRIPT = _first_exists(SCRIPT_CANDIDATES)
THRESH = _first_exists(THRESH_CANDIDATES)

USE_MODEL = bool(SCRIPT and os.path.exists(CKPT) and os.path.exists(REL2ID))
if not USE_MODEL:
    missing = []
    if not SCRIPT: missing.append("news_infer_rules.py/news_infer.py")
    if not os.path.exists(CKPT): missing.append(f"checkpoint: {CKPT}")
    if not os.path.exists(REL2ID): missing.append(f"rel2id.json: {REL2ID}")
    if missing:
        print("โหมด rules-only: ไม่พบไฟล์โมเดล:\n- " + "\n- ".join(missing))

REL_LINE = re.compile(r"^[•\-\s]*(.+?)\s*--\((.+?)\)--> \s*(.+?) \[p=([\d\.]+)\]")
THAI_MONTHS_FULL = ("มกราคม","กุมภาพันธ์","มีนาคม","เมษายน","พฤษภาคม","มิถุนายน","กรกฎาคม","สิงหาคม","กันยายน","ตุลาคม","พฤศจิกายน","ธันวาคม")
THAI_MONTHS_ABBR = ("ม.ค.","ก.พ.","มี.ค.","เม.ย.","พ.ค.","มิ.ย.","ก.ค.","ส.ค.","ก.ย.","ต.ค.","พ.ย.","ธ.ค.")
THAI_MONTH_RE = "|".join(list(THAI_MONTHS_FULL) + list(THAI_MONTHS_ABBR))
DATE_CORE = rf"\d{{1,2}}\s*(?:{THAI_MONTH_RE})\s*\d{{4}}"
DATE_FORMS = [rf"(?:เมื่อวันที่|วันที่)\s*{DATE_CORE}", rf"{DATE_CORE}", rf"วันนี้\s*\(\s*{DATE_CORE}\s*\)"]
DATE_THAI_PATTERN = re.compile("|".join(DATE_FORMS))

def extract_all_dates_with_spans(text: str):
    return [(m.group(0).strip(), m.start(), m.end()) for m in DATE_THAI_PATTERN.finditer(text or "")]

PERSON_RE = re.compile(r"(พลเอก|นาย|นางสาว|นาง|เด็กชาย|เด็กหญิง|พล\.ท\.|พล\.ต\.|พล\.ต\.อ\.|ดร\.|ศ\.)\s*[^\s,，]{1,30}(?:\s[^\s,，]{1,30}){0,2}")
PARTY_RE = re.compile(r"(พรรค[^\s,，]{1,40})")

_SENT_SPLIT = re.compile(r"(?<=[\.\?!]|[。！？])\s+|[\n\r]+")
def split_with_spans(text: str):
    spans = []
    i = 0
    parts = _SENT_SPLIT.split(text or "")
    for part in parts:
        part = part.strip()
        if not part:
            continue
        j = text.find(part, i)
        if j == -1: j = text.find(part)
        start, end = j, j+len(part)
        spans.append((start, end, part))
        i = end
    if not spans:
        spans = [(0, len(text), text)]
    return spans

def normalize_text(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").strip()

def parse_relations(output_text: str):
    rels = []
    for line in (output_text or "").splitlines():
        m = REL_LINE.search(line.strip())
        if m:
            rels.append({"head": m.group(1).strip(),"relation": m.group(2).strip(),"tail": m.group(3).strip(),"score": float(m.group(4))})
    return rels

def load_thresholds_map():
    base = {}
    if THRESH and os.path.exists(THRESH):
        try:
            with open(THRESH, "r", encoding="utf-8") as f:
                obj = json.load(f)
                if isinstance(obj, dict):
                    base.update(obj)
        except Exception:
            pass
    base.update(THRESH_OVERRIDE)
    return base

def _appears(text: str, s: str) -> bool:
    return bool(s) and (s in text)

def _is_person(s: str) -> bool:
    return bool(PERSON_RE.search(s or ""))

def _extract_party(text: str) -> str | None:
    m = PARTY_RE.search(text or "")
    return m.group(1).strip() if m else None

def _clean_arg(arg: str) -> str:
    s = (arg or "").lstrip("•- ").strip()
    s = re.sub(r"\s*พร้อมทั้งแต่งตั้ง.*$", "", s)
    s = re.sub(r"\s*จํานวนมากเข้าร่วม$", "", s)
    return s.strip()

def _canon_org_from_arg(arg: str, full_text: str) -> str | None:
    s = (arg or "")
    if any(tok in s for tok in ORG_FALLBACK_TOKENS): return s
    m = re.search(r"(พรรค[^\s,，]{0,40}|กระทรวง[^\s,，]{0,40}|คณะกรรมการ[^\s,，]{0,40}|สภา[^\s,，]{0,40}|สำนัก[^\s,，]{0,40}|หน่วยงาน[^\s,，]{0,40}|องค์กร[^\s,，]{0,40})", full_text)
    if m: return m.group(1)
    if "คณะรัฐมนตรี" in full_text: return "คณะรัฐมนตรี"
    return None

def _dedup_triples(items):
    seen = set(); out = []
    for r in items:
        key = (r["head"], r["relation"], r["tail"])
        if key in seen: continue
        seen.add(key); out.append(r)
    return out

def _all_indices(text: str, sub: str):
    i = 0
    while True:
        i = text.find(sub, i)
        if i == -1: break
        yield i
        i += max(1, len(sub))

def _is_head_tail_close(text: str, head: str, tail: str, max_gap: int = 80) -> bool:
    head_pos = list(_all_indices(text, head))
    tail_pos = list(_all_indices(text, tail))
    for h in head_pos:
        for t in tail_pos:
            if abs(t - h) <= max_gap:
                return True
    if re.search(re.escape(head) + r"\s*,?\s*" + re.escape(tail), text): return True
    if re.search(re.escape(tail) + r"\s*,?\s*" + re.escape(head), text): return True
    return False

def _segment_spans(text: str):
    cuts = [m.start() for m in re.finditer(r"[，,]+", text)]
    spans = []; last = 0
    for c in cuts:
        spans.append((last, c)); last = c + 1
    spans.append((last, len(text)))
    return spans

def _head_owns_tail_role(text: str, head: str, tail: str) -> bool:
    for s,e,part in split_with_spans(text):
        if head in part and tail in part:
            return True
    for s,e in _segment_spans(text):
        seg = text[s:e]
        if head in seg and tail in seg:
            return True
    return _is_head_tail_close(text, head, tail, max_gap=80)

ROLE_WORD_CORE = r"(?:รัฐมนตรี|นายกรัฐมนตรี|รองนายกรัฐมนตรี|ที่ปรึกษา|กรรมาธิการ|หัวหน้า|เลขานุการ|อธิบดี|ปลัด|โฆษก|อธิการบดี|ประธาน|รองประธาน|ผู้ว่าราชการ|ผู้อำนวยการ|เลขาธิการ(?:พรรค)?|กรรมการบริหารพรรค|หัวหน้าพรรค|สมาชิกสภา|ส\.ส\.|ส\.ว\.)"
APPOS_PAIR_RE = re.compile(rf"({PERSON_RE.pattern})\s+([^\s,，]{{1,80}}(?:{ROLE_WORD_CORE})[^\s,，]{{0,80}})", re.U)

def extract_person_role_pairs(text: str):
    pairs = {}
    for m in APPOS_PAIR_RE.finditer(text or ""):
        person = m.group(1).strip()
        role = m.group(2).strip()
        role = re.sub(r"\s*(?:,|และ|ที่|ซึ่ง).*$", "", role)
        pairs.setdefault(person, set()).add(role)
    return pairs

_COMPILED_EVENT_CUES = [
    ("การประชุม", re.compile(r"ประชุม")),
    ("การลงมติ", re.compile(r"(ลงมติ|มีมติ)")),
    ("การแต่งตั้ง", re.compile(r"(แต่งตั้ง|โปรดเกล้า)")),
    ("การถอดถอน", re.compile(r"(ถอดถอน|ปลด|พ้นจากตำแหน่ง)")),
    ("การเลือกตั้ง", re.compile(r"เลือกตั้ง")),
    ("การสำรวจ", re.compile(r"(โพล|สำรวจ(ความคิดเห็น)?)")),
    ("การวิเคราะห์", re.compile(r"วิเคราะห์")),
    ("การเจรจา", re.compile(r"(เจรจา|หารือ)")),
    ("การแถลง", re.compile(r"(แถลงข่าว|การแถลง)")),
    ("การประชุม", re.compile(r"ที่ประชุม")),
]

_EVENT_NAME_RE = re.compile(r"(การ[^\n,，]{3,120}?(?:ประชุม|สุดยอด|ผู้นำ|เวที|ฟอรั่ม|สัมมนา|แถลงข่าว|ลงมติ)[^\n,，]{0,120}?(?:\([^)]+\))?)")
_EVENT_KEYWORDS = ("ประชุม","สุดยอด","ผู้นำ","เวที","ฟอรั่ม","สัมมนา","แถลง","แถลงข่าว","ลงมติ")
_STOP_TOKENS = (" และ"," โดย"," จากนั้น"," เนื่องจาก"," เพื่อ"," ซึ่ง"," เข้าร่วม"," พร้อมทั้ง"," รวมทั้ง"," มีมติ"," ถอดถอน"," แต่งตั้ง"," จัดขึ้นระหว่าง")

def _trim_event_name(s: str) -> str:
    s = re.sub(r"\s*ที่\s+.*$", "", s)
    s = re.sub(r"\s*จัดขึ้นระหว่างวันที่\s*\d{1,2}\s*[^\s]+\s*\d{4}\s*[–\-]\s*\d{1,2}\s*[^\s]+\s*\d{4}.*$", "", s)
    for tok in _STOP_TOKENS:
        idx = s.find(tok)
        if idx > 0:
            s = s[:idx]
            break
    return s.strip()[:80]

def _fix_event_typos(s: str) -> str:
    s = re.sub(r"\bการพรรค\s*", "การ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s

def _looks_like_event(s: str) -> bool:
    if not s.startswith("การ"): return False
    return any(k in s for k in _EVENT_KEYWORDS)

_DEFLECT_MEETING = re.compile(r"สมัยประชุม")
def _meeting_cue_valid(x: str) -> bool:
    return ("ประชุม" in x) and not _DEFLECT_MEETING.search(x)

def _closest_event_phrase(win_text: str) -> str | None:
    cands = [m.group(1).strip() for m in _EVENT_NAME_RE.finditer(win_text)]
    cands = [_trim_event_name(c) for c in cands]
    cands = [c for c in cands if _looks_like_event(c)]
    if cands:
        ev = sorted(set(cands), key=lambda s: (-len(s), s))[0]
        return _fix_event_typos(ev)
    cands = [mm.group(1).strip() for mm in re.finditer(r"(การ[^\s,，]{1,20}(?:\s[^\s,，]{1,20}){0,6})", win_text)]
    cands = [_trim_event_name(c) for c in cands]
    cands = [c for c in cands if _looks_like_event(c)]
    if cands:
        ev = sorted(set(cands), key=lambda s: (-len(s), s))[0]
        return _fix_event_typos(ev)
    if _meeting_cue_valid(win_text):
        return "การประชุม"
    if "แถลง" in win_text:
        return "การแถลง"
    return None

def _collect_orgs(text: str):
    orgs = set()
    for pat in [
        r"(พรรค[^\s,，]{0,40})",
        r"(กระทรวง[^\s,，]{0,40})",
        r"(คณะกรรมการ[^\s,，]{0,40})",
        r"(สภา[^\s,，]{0,40})",
        r"(สำนัก[^\s,，]{0,40})",
        r"(หน่วยงาน[^\s,，]{0,40})",
        r"(องค์กร[^\s,，]{0,40})",
    ]:
        for m in re.finditer(pat, text):
            orgs.add(m.group(1).strip())
    if "คณะรัฐมนตรี" in text:
        orgs.add("คณะรัฐมนตรี")
    return sorted(orgs, key=lambda s: (-len(s), s))

def _guess_event_head_for_window(win_text: str, full_text: str) -> str | None:
    ev = _closest_event_phrase(win_text)
    if ev: return ev
    if ("คณะรัฐมนตรี" in win_text) or ("คณะรัฐมนตรี" in full_text):
        if ("มีมติ" in win_text) or ("ลงมติ" in win_text):
            return "การลงมติของ คณะรัฐมนตรี"
        if "ประชุม" in win_text:
            return "การประชุมคณะรัฐมนตรี"
    party = _extract_party(full_text)
    if party and ("ที่ประชุมใหญ่" in win_text or "ที่ประชุมใหญ่" in full_text):
        return f"การประชุมใหญ่ของ {party}"
    for label, pat in _COMPILED_EVENT_CUES:
        if pat.search(win_text):
            orgs = _collect_orgs(win_text) or _collect_orgs(full_text)
            if orgs and label in {"การประชุม","การลงมติ","การแต่งตั้ง","การถอดถอน","การเลือกตั้ง","การเจรจา","การแถลง"}:
                return f"{label}ของ {orgs[0]}" if label != "การถอดถอน" else f"{label}โดย {orgs[0]}"
            return label
    if "แถลง" in win_text: return "การแถลง"
    if _meeting_cue_valid(win_text): return "การประชุม"
    if "มีมติ" in win_text or "ลงมติ" in win_text: return "การลงมติ"
    if "แต่งตั้ง" in win_text: return "การแต่งตั้ง"
    if "ถอดถอน" in win_text or "ปลด" in win_text or "พ้นจากตำแหน่ง" in win_text: return "การถอดถอน"
    if "เลือกตั้ง" in win_text: return "การเลือกตั้ง"
    if "โพล" in win_text or "สำรวจ" in win_text: return "การสำรวจ"
    if "วิเคราะห์" in win_text: return "การวิเคราะห์"
    return "การประชุม"

def link_event_dates(full_text: str):
    rels = []
    dates = extract_all_dates_with_spans(full_text)
    if not dates: return rels
    sent_spans = split_with_spans(full_text)
    def _head_for_pos(pos):
        ss = sent_spans
        idx = None
        for i,(s,e,_) in enumerate(ss):
            if s <= pos < e: idx = i; break
        win_text = " ".join(x[2] for x in ss[max(0,(idx or 0)-1): min(len(ss)-1,(idx or 0)+1)+1]) if idx is not None else full_text
        party = _extract_party(full_text)
        if party and ("ที่ประชุมใหญ่" in win_text or "ที่ประชุมใหญ่" in full_text):
            return f"การประชุมใหญ่ของ {party}"
        ev = _closest_event_phrase(win_text)
        if ev: return ev
        if ("คณะรัฐมนตรี" in win_text) or ("คณะรัฐมนตรี" in full_text):
            if ("มีมติ" in win_text) or ("ลงมติ" in win_text):
                return "การลงมติของ คณะรัฐมนตรี"
            if "ประชุม" in win_text:
                return "การประชุมคณะรัฐมนตรี"
        for label, pat in _COMPILED_EVENT_CUES:
            if pat.search(win_text):
                orgs = _collect_orgs(win_text) or _collect_orgs(full_text)
                if orgs and label in {"การประชุม","การลงมติ","การแต่งตั้ง","การถอดถอน","การเลือกตั้ง","การเจรจา","การแถลง"}:
                    return f"{label}ของ {orgs[0]}" if label != "การถอดถอน" else f"{label}โดย {orgs[0]}"
                return label
        if "แถลง" in win_text: return "การแถลง"
        if _meeting_cue_valid(win_text): return "การประชุม"
        if "มีมติ" in win_text or "ลงมติ" in win_text: return "การลงมติ"
        if "แต่งตั้ง" in win_text: return "การแต่งตั้ง"
        if "ถอดถอน" in win_text or "ปลด" in win_text or "พ้นจากตำแหน่ง" in win_text: return "การถอดถอน"
        if "เลือกตั้ง" in win_text: return "การเลือกตั้ง"
        if "โพล" in win_text or "สำรวจ" in win_text: return "การสำรวจ"
        if "วิเคราะห์" in win_text: return "การวิเคราะห์"
        return "การประชุม"
    m_range = re.search(r"จัดขึ้นระหว่างวันที่\s*(\d{1,2}\s*[^\s]+\s*\d{4})\s*[–\-]\s*(\d{1,2}\s*[^\s]+\s*\d{4})", full_text)
    used_positions = set()
    if m_range:
        d_start = full_text.find(m_range.group(1))
        head = _head_for_pos(d_start)
        rels.append({"head": head, "relation":"เกิดขึ้นเมื่อ", "tail": "เมื่อวันที่ " + m_range.group(1).strip(), "score": 0.96})
        used_positions.add(d_start)
    for date_phrase, d_start, _ in dates:
        if d_start in used_positions: continue
        head = _head_for_pos(d_start)
        tail = date_phrase if date_phrase.startswith(("เมื่อวันที่","วันที่","วันนี้")) else ("เมื่อวันที่ " + date_phrase)
        rels.append({"head": head, "relation":"เกิดขึ้นเมื่อ", "tail": tail, "score": 0.92})
    rels = _dedup_triples(rels)
    rels = [r for r in rels if (r["relation"]!="เกิดขึ้นเมื่อ") or (r.get("head") and r["head"].startswith("การ"))]
    first_by_head = {}
    ordered = []
    for r in rels:
        if r["relation"] != "เกิดขึ้นเมื่อ":
            ordered.append(r); continue
        h = r["head"]
        if h not in first_by_head:
            first_by_head[h] = True
            ordered.append(r)
    return ordered

def _load_ext_rules():
    for p in EXT_RULES_PATHS:
        if os.path.exists(p):
            try:
                spec = importlib.util.spec_from_file_location("rules_thai_ext", p)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                print(f"🔌 ใช้กฎภายนอกจาก: {p}")
                return mod
            except Exception as e:
                print(f"⚠️ โหลดกฎจาก {p} ไม่สำเร็จ:", e)
    return None

_ext = _load_ext_rules()
if _ext:
    _rel_rules = getattr(_ext, "RELATION_RULES", None) or getattr(_ext, "RULES", None)
    if isinstance(_rel_rules, dict):
        for k in ("แต่งตั้งโดย","แต่งตั้ง"):
            for kw in _rel_rules.get(k, []):
                if kw not in APPOINT_KWS:
                    APPOINT_KWS.append(kw)
        for k in ("ถอดถอน","ปลด"):
            for kw in _rel_rules.get(k, []):
                if kw not in REMOVE_KWS:
                    REMOVE_KWS.append(kw)
        for kw in _rel_rules.get("เข้าร่วม", []):
            if kw not in JOIN_KWS:
                JOIN_KWS.append(kw)
    _event_cues = getattr(_ext, "EVENT_CUES", None)
    if isinstance(_event_cues, (list, tuple)):
        exist = {(lbl, pat.pattern) for (lbl, pat) in _COMPILED_EVENT_CUES}
        for item in _event_cues:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                label, pat = item
                if isinstance(pat, str):
                    pat = re.compile(pat)
                if hasattr(pat, "search"):
                    key = (label, getattr(pat, "pattern", str(pat)))
                    if key not in exist:
                        _COMPILED_EVENT_CUES.append((label, pat))
                        exist.add(key)

ROLE_OR_CONN = r"(พร้อมด้วย|ให้|เป็น|ออกจากตำแหน่ง|แทน)"
PERSON_TOKEN_RE = re.compile(PERSON_RE.pattern)
_RE_REPLACE = re.compile(r"แทน\s*(%s)\s*ที่(?:พ้นจากตำแหน่ง|ถูก(?:ปลด|ถอดถอน))" % PERSON_RE.pattern)

def _clean_person_name(s: str):
    s = re.split(ROLE_OR_CONN + r"|(" + ROLE_WORD_CORE + r")", s)[0]
    s = re.sub(r"\s{2,}", " ", s).strip(" ,‚，")
    return s

def _iter_persons_clean(t: str):
    seen = set()
    for mm in PERSON_RE.finditer(t):
        p = _clean_person_name(mm.group(0).strip())
        if p and p not in seen:
            seen.add(p); yield p

def _nearest_person(text: str, anchor_span: tuple[int,int]) -> str | None:
    a,b = anchor_span
    nearest, best = None, 10**9
    for m in PERSON_TOKEN_RE.finditer(text):
        dist = min(abs(m.start()-a), abs(m.end()-b))
        if dist < best:
            best, nearest = dist, _clean_person_name(m.group(0).strip())
    return nearest

def _span_of(sub: str, text: str) -> tuple[int,int] | None:
    i = text.find(sub)
    if i == -1: return None
    return (i, i+len(sub))

def augment_from_patterns(text: str):
    t = text
    rels = []
    party = _extract_party(t)
    for m in re.finditer(
        rf"(?:คณะรัฐมนตรี|ที่ประชุมคณะรัฐมนตรี)?[^\.‚,，\n]*?"
        rf"(?:มีมติ)?(?:แต่งตั้ง|โปรดเกล้า|โปรดเกล้าฯ|มอบหมาย|ประกาศแต่งตั้ง)\s*"
        rf"({PERSON_RE.pattern})\s*"
        rf"(?:เป็น|ให้\s*ด(?:ำ|ํา)รงต(?:ำ|ํา)แหน(?:่|้)ง)?\s*"
        rf"([^\n,‚，\.]{{2,160}})",
        t
    ):
        person = _clean_person_name(m.group(1).strip())
        position = re.sub(r"\s*(พร้อมทั้งแต่งตั้ง|และ|,).*$", "", m.group(2).strip())
        if any(k in position for k in ROLE_KEYWORDS):
            rels.append({"head": person, "relation": "ดำรงตำแหน่ง", "tail": position, "score": 0.945})
            by = "คณะรัฐมนตรี" if ("คณะรัฐมนตรี" in t and ("มีมติ" in t or "ลงมติ" in t or "ที่ประชุม" in t)) else (_canon_org_from_arg("", t) or (party if party else "องค์กร"))
            rels.append({"head": person, "relation": "แต่งตั้งโดย", "tail": by, "score": 0.94})
    for m in re.finditer(
        rf"(ที่ประชุมคณะรัฐมนตรี|คณะรัฐมนตรี|ที่ประชุมใหญ่ของ\s*{re.escape(party) if party else '.*?'}|ที่ประชุมใหญ่|ที่ประชุม)[^\.‚,，\n]*?"
        rf"(?:มีมติ)?(?:แต่งตั้ง|ประกาศแต่งตั้ง)\s*"
        rf"({PERSON_RE.pattern})\s*"
        rf"(?:ให้\s*ด(?:ำ|ํา)รงต(?:ำ|ํา)แหน(?:่|้)ง|เป็น)\s*"
        rf"([^\n,‚，\.]{{2,160}})",
        t
    ):
        person = _clean_person_name(m.group(2).strip()) if m.lastindex and m.lastindex >= 3 else _clean_person_name(m.group(1).strip())
        position = re.sub(r"\s*(พร้อมทั้งแต่งตั้ง|และ|,).*$", "", m.group(m.lastindex).strip())
        if any(k in position for k in ROLE_KEYWORDS):
            rels.append({"head": person, "relation": "ดำรงตำแหน่ง", "tail": position, "score": 0.948})
            rels.append({"head": person, "relation": "แต่งตั้งโดย", "tail": "คณะรัฐมนตรี" if "คณะรัฐมนตรี" in t else (_canon_org_from_arg("", t) or (party if party else "องค์กร")), "score": 0.94})
    for m in re.finditer(
        rf"(?:พร้อมทั้ง\s*)?(?:แต่งตั้ง|ประกาศแต่งตั้ง)\s*"
        rf"({PERSON_RE.pattern})\s*"
        rf"(?:เป็น|ให้\s*ด(?:ำ|ํา)รงต(?:ำ|ํา)แหน(?:่|้)ง)\s*"
        rf"([^\n,‚，\.]{{2,160}})",
        t
    ):
        person = _clean_person_name(m.group(1).strip())
        position = re.sub(r"\s*(พร้อมทั้งแต่งตั้ง|และ|,).*$", "", m.group(2).strip())
        if any(k in position for k in ROLE_KEYWORDS):
            rels.append({"head": person, "relation": "ดำรงตำแหน่ง", "tail": position, "score": 0.942})
            rels.append({"head": person, "relation": "แต่งตั้งโดย", "tail": "คณะรัฐมนตรี" if "คณะรัฐมนตรี" in t else (_canon_org_from_arg("", t) or (party if party else "องค์กร")), "score": 0.935})
    if any(k in t for k in REMOVE_KWS):
        m1 = re.search(r"(?:ถอดถอน|ปลด|พ้นจากตำแหน่ง)\s*(%s)" % PERSON_RE.pattern, t)
        if m1:
            removed = _clean_person_name(m1.group(1).strip())
            org = "คณะรัฐมนตรี" if "คณะรัฐมนตรี" in t else (_canon_org_from_arg("", t) or (party if party else "องค์กร"))
            rels.append({"head": org, "relation": "ถอดถอน", "tail": removed, "score": 0.94})
        m2 = re.search(r"แทน\s*(%s)\s*ที่(?:พ้นจากตำแหน่ง|ถูก(?:ปลด|ถอดถอน))" % PERSON_RE.pattern, t)
        if m2:
            removed = _clean_person_name(m2.group(1).strip())
            org = "คณะรัฐมนตรี" if "คณะรัฐมนตรี" in t else (_canon_org_from_arg("", t) or (party if party else "องค์กร"))
            rels.append({"head": org, "relation": "ถอดถอน", "tail": removed, "score": 0.94})
    if party:
        for m in re.finditer(rf"เลือกตั้ง\s*({PERSON_RE.pattern})\s*ให้\s*ด(?:ำ|ํา)รงต(?:ำ|ํา)แหน(?:่|้)ง\s*หัวหน้าพรรค(?:{re.escape(party)})?", t):
            p = _clean_person_name(m.group(1).strip())
            rels.append({"head": p, "relation": "เป็นหัวหน้า", "tail": party, "score": 0.95})
            rels.append({"head": p, "relation": "ดำรงตำแหน่ง", "tail": f"หัวหน้า{party}", "score": 0.93})
        for m in re.finditer(rf"(?:ประกาศแต่งตั้ง|แต่งตั้ง)\s*({PERSON_RE.pattern})\s*(?:เป็น|ให้\s*ด(?:ำ|ํา)รงต(?:ำ|ํา)แหน(?:่|้)ง)\s*เลขาธิการพรรค(?:{re.escape(party)})?", t):
            p = _clean_person_name(m.group(1).strip())
            rels.append({"head": p, "relation": "ดำรงตำแหน่ง", "tail": f"เลขาธิการ{party}", "score": 0.93})
            rels.append({"head": p, "relation": "แต่งตั้งโดย", "tail": party, "score": 0.90})
    if any(k in t for k in JOIN_KWS):
        persons = list(_iter_persons_clean(t))
        if persons:
            phrase = _closest_event_phrase(t) or ("การประชุม" if "ประชุม" in t else "กิจกรรม")
            phrase = _fix_event_typos(phrase)
            for p in persons:
                if re.search(ROLE_OR_CONN, p) or re.search(ROLE_WORD_CORE, p) or ("ออกจากตำแหน่ง" in p):
                    continue
                rels.append({"head": p, "relation": "เข้าร่วม", "tail": phrase, "score": 0.88})
    return _dedup_triples(rels)

def _filter_previous_holder_noise(items, full_text):
    bad = set()
    for m in re.finditer(r"แทน\s*(%s)\s*ที่(?:พ้นจากตำแหน่ง|ถูก(?:ปลด|ถอดถอน))" % PERSON_RE.pattern, full_text):
        bad.add(_clean_person_name(m.group(1).strip()))
    for m in re.finditer(r"(%s)\s*(?:พ้นจากตำแหน่ง|ถูก(?:ปลด|ถอดถอน))" % PERSON_RE.pattern, full_text):
        bad.add(_clean_person_name(m.group(1).strip()))
    if not bad: return items
    return [r for r in items if not (r["relation"]=="ดำรงตำแหน่ง" and _clean_person_name(r["head"]) in bad)]

def sanitize_relations(full_text: str, rels: list[dict]):
    t = full_text; out = []
    pr_map = extract_person_role_pairs(t)
    for r in rels:
        rel = r.get("relation","").strip()
        head = _clean_arg(r.get("head","")); tail = _clean_arg(r.get("tail",""))
        score = float(r.get("score", 0.0))
        if rel not in RELATIONS_ALL:
            continue
        if rel != "เกิดขึ้นเมื่อ":
            if not head.startswith("(") and not _appears(t, head):
                if rel not in ("แต่งตั้งโดย","ถอดถอน"):
                    continue
        tail_ok = _appears(t, tail)
        if rel == "แต่งตั้งโดย":
            if not any(k in t for k in APPOINT_KWS):
                continue
            if not _is_person(head):
                continue
            if ("คณะรัฐมนตรี" in t) and (("มีมติ" in t) or ("ลงมติ" in t) or ("ที่ประชุม" in t)):
                tail = "คณะรัฐมนตรี"; tail_ok = True
            else:
                if not tail_ok:
                    can = _canon_org_from_arg("", t)
                    if can: tail = can; tail_ok = True
        elif rel == "ถอดถอน":
            if not any(k in t for k in REMOVE_KWS):
                continue
            if not _is_person(tail):
                m = re.search(r"(?:ถอดถอน|ปลด|พ้นจากตำแหน่ง)\s*(%s)" % PERSON_RE.pattern, t)
                if m: tail = _clean_person_name(m.group(1).strip()); tail_ok = True
            if not tail_ok:
                continue
            if not _appears(t, head):
                head_can = _canon_org_from_arg("", t)
                if head_can: head = head_can
        elif rel == "เป็นหัวหน้า":
            party = _extract_party(t)
            if not party or not _is_person(head):
                continue
            tail = party; tail_ok = True
        elif rel == "ดำรงตำแหน่ง":
            if tail in RANK_TOKENS:
                continue
            if not any(k in tail for k in ROLE_KEYWORDS):
                continue
            if re.fullmatch(r"(คณะรัฐมนตรี|พรรค[^\s]+|กระทรวง[^\s]+|สภา[^\s]+|คณะกรรมการ[^\s]+)", tail):
                continue
            if any(k in t for k in APPOINT_KWS):
                tail_ok = True
            else:
                owns = any(any(w in rtxt and w in tail for w in ROLE_KEYWORDS) for rtxt in pr_map.get(head, set()))
                same_win = _head_owns_tail_role(t, head, tail)
                if not (owns or same_win or "หัวหน้าพรรค" in tail or "เลขาธิการพรรค" in tail or "เลขาธิการ" in tail):
                    continue
                sp = _span_of(tail, t)
                if sp:
                    nearest = _nearest_person(t, sp)
                    mrep = _RE_REPLACE.search(t)
                    if nearest and nearest != head:
                        if not (mrep and _clean_person_name(mrep.group(1).strip()) == nearest):
                            continue
                tail_ok = True
        elif rel == "เข้าร่วม":
            if not any(k in t for k in JOIN_KWS):
                continue
            if not _is_person(head):
                continue
            join_pos = t.find("เข้าร่วม")
            if join_pos == -1: join_pos = t.find("ร่วมประชุม")
            win = t
            if join_pos != -1:
                ss = split_with_spans(t)
                idx = None
                for i,(s,e,_) in enumerate(ss):
                    if s <= join_pos < e: idx = i; break
                if idx is not None:
                    win = " ".join(x[2] for x in ss[max(0,idx-1):min(len(ss)-1,idx+1)+1])
            ev = _closest_event_phrase(win)
            tail = ev if ev else ("การประชุม" if ("ประชุม" in win or "ประชุม" in t) else "กิจกรรม")
            if "จัดขึ้นระหว่าง" in tail:
                tail = _trim_event_name(tail)
            if not re.search(r"^การ.*(ประชุม|สุดยอด|ผู้นำ|เวที|ฟอรั่ม|สัมมนา|แถลง|แถลงข่าว|ลงมติ)", tail):
                tail = _closest_event_phrase(win) or ("การประชุม" if ("ประชุม" in win or "ประชุม" in t) else "กิจกรรม")
            tail = _fix_event_typos(tail)
            if re.search(ROLE_OR_CONN, head) or re.search(ROLE_WORD_CORE, head):
                continue
            tail_ok = True
        elif rel == "เกิดขึ้นเมื่อ":
            continue
        if rel in ("แต่งตั้งโดย","ถอดถอน") and not tail_ok:
            tail_ok = True
        if not tail_ok and rel not in ("เกิดขึ้นเมื่อ",):
            continue
        out.append({"head": head, "relation": rel, "tail": tail, "score": score})
    out = _dedup_triples(out)
    out = _filter_previous_holder_noise(out, t)
    return out

def apply_thresholds(items: list[dict], thr_map: dict):
    return [r for r in items if float(r.get("score", 0.0)) >= float(thr_map.get(r["relation"], 0.0))]

def _trim_after_stops(s: str, limit_chars: int = 80) -> str:
    s = s.strip()
    for tok in _STOP_TOKENS:
        idx = s.find(tok)
        if idx > 0:
            s = s[:idx].strip()
            break
    s = re.sub(r"\s*(?:ที่|ณ|ใน)\s+[^,‚，]+$", "", s).strip()
    if len(s) > limit_chars:
        s = s[:limit_chars].rstrip(" ,‚，")
    return s

def _compact_role(s: str) -> str:
    s = s.strip()
    s = re.sub(r"พรรคพรรค", "พรรค", s)
    s = re.sub(r"\s*(?:ชั่วคราว|รักษาการ|คนใหม่|คนเดิม)$", "", s)
    s = re.sub(r"\s*(?:ของ|ประจำ)\s+(?:ประเทศ|จังหวัด|สำนัก).*?$", "", s)
    return _trim_after_stops(s, limit_chars=60)

def _compact_event(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*จัดขึ้นระหว่างวันที่\s*\d{1,2}\s*[^\s]+\s*\d{4}\s*[–\-]\s*\d{1,2}\s*[^\s]+\s*\d{4}.*$", "", s)
    s = _trim_event_name(s)
    if not s.startswith("การ") and re.search(r"(ประชุม|สุดยอด|ผู้นำ|เวที|ฟอรั่ม|สัมมนา|แถลง|แถลงข่าว|ลงมติ)", s):
        s = "การ" + s
    s = re.sub(r"\s*ที่\s+.*$", "", s).strip()
    s = _fix_event_typos(s)
    return s

def _compact_date_tail(s: str) -> str:
    s = s.strip()
    if not s.startswith(("เมื่อวันที่","วันที่","วันนี้")):
        s = "เมื่อวันที่ " + s
    s = re.sub(r"\s*(?:เวลา|ช่วง|ระหว่าง|จนถึง).*$", "", s).strip()
    return s

def _compact_person(s: str) -> str:
    s = re.sub(r"\s*(?:เข้าร่วม|กล่าว|เผย|ย้ำ|ระบุ).*$", "", s).strip(" ,‚，")
    return s

def compact_relations(items: list[dict]) -> list[dict]:
    out = []
    for r in items:
        h, rel, t, sc = r["head"], r["relation"], r["tail"], float(r.get("score", 0.0))
        if rel in ("เข้าร่วม", "ดำรงตำแหน่ง", "แต่งตั้งโดย") and ("ออกจากตำแหน่ง" in h):
            continue
        h = _compact_person(h)
        if rel == "เข้าร่วม":
            t = _compact_event(t)
            if not re.search(r"^การ.*(ประชุม|สุดยอด|ผู้นำ|เวที|ฟอรั่ม|สัมมนา|แถลง|แถลงข่าว|ลงมติ)", t):
                t = "การประชุม"
        elif rel == "เกิดขึ้นเมื่อ":
            h = _compact_event(h) if h.startswith("การ") else h
            t = _compact_date_tail(t)
        elif rel in ("ดำรงตำแหน่ง","เป็นหัวหน้า"):
            t = _compact_role(t)
        elif rel in ("แต่งตั้งโดย","ถอดถอน"):
            t = _trim_after_stops(t, limit_chars=60)
        h = h.strip(" ,‚，"); t = t.strip(" ,‚，")
        if rel == "เข้าร่วม" and re.search(r"(แต่งตั้ง|เลือกตั้ง|ประกาศ|จากนั้น|เนื่องจาก|เพื่อ|มีมติ|ถอดถอน)", t):
            pass
        if rel == "ดำรงตำแหน่ง" and re.fullmatch(r"(คณะรัฐมนตรี|พรรค[^\s]+|กระทรวง[^\s]+|สภา[^\s]+|คณะกรรมการ[^\s]+)", t):
            continue
        out.append({"head": h, "relation": rel, "tail": t, "score": sc})
    seen, uniq = set(), []
    for r in out:
        k = (r["head"], r["relation"], r["tail"])
        if k in seen:
            continue
        seen.add(k); uniq.append(r)
    return uniq

def call_model(text: str, max_len=256, use_rules=True, debug=False):
    clean = normalize_text(text)
    if not clean: return [], ""
    if not USE_MODEL:
        return [], ""
    cmd = [sys.executable, SCRIPT, "--ckpt", CKPT, "--rel2id", REL2ID, "--text", clean, "--max_len", str(max_len)]
    if THRESH: cmd += ["--thresholds", THRESH]
    if use_rules: cmd.append("--use_rules")
    if debug: cmd.append("--debug")
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = (res.stdout or "") + (("\n"+res.stderr) if res.stderr else "")
    rels = parse_relations(out)
    return rels, out

def save_result(text: str, raw_output: str, relations: list[dict], relation_names: list[str]):
    try:
        data = json.load(open(SAVE_FILE,"r",encoding="utf-8"))
        if not isinstance(data, list): data = []
    except Exception:
        data = []
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "text": text,
        "relations": relations,
        "relations_found_names": relation_names,
        "raw_output": raw_output
    }
    with open(SAVE_FILE,"w",encoding="utf-8") as f:
        data.append(entry); json.dump(data, f, ensure_ascii=False, indent=2)

def run_infer(text: str, max_len=256):
    clean = normalize_text(text)
    rels_model, raw = call_model(clean, max_len=max_len, use_rules=True, debug=False)
    rels_aug = augment_from_patterns(clean)
    merged = _dedup_triples(rels_model + rels_aug)
    merged = sanitize_relations(clean, merged)
    event_dates = link_event_dates(clean)
    merged = _dedup_triples(merged + event_dates)
    thr_map = load_thresholds_map()
    merged = apply_thresholds(merged, thr_map)
    merged = [r for r in merged if not (r["relation"]=="เข้าร่วม" and not re.search(r"^การ.*(ประชุม|สุดยอด|ผู้นำ|เวที|ฟอรั่ม|สัมมนา|แถลง|แถลงข่าว|ลงมติ)", r["tail"]))]
    merged = [r for r in merged if not (r["relation"] == "เกิดขึ้นเมื่อ" and str(r["head"]).startswith("("))]
    merged = [r for r in merged if not (r["relation"] in ("เข้าร่วม","ดำรงตำแหน่ง") and not _is_person(r["head"]))]
    merged = compact_relations(merged)
    def _upgrade_event_name(r):
        if r["relation"] in ("เข้าร่วม","เกิดขึ้นเมื่อ") and r["tail"].strip() == "การประชุม":
            ev2 = _closest_event_phrase(clean)
            if ev2: r["tail"] = ev2
        if r["relation"] == "เกิดขึ้นเมื่อ" and (not r["head"] or r["head"].strip() == "การประชุม"):
            ss = split_with_spans(clean)
            pos = clean.find(r["tail"].replace("เมื่อวันที่ ",""))
            if pos != -1:
                idx = None
                for i,(s,e,_) in enumerate(ss):
                    if s <= pos < e: idx = i; break
                win = " ".join(x[2] for x in ss[max(0,(idx or 0)-1):min(len(ss)-1,(idx or 0)+1)+1]) if idx is not None else clean
                ev2 = _closest_event_phrase(win)
                if ev2: r["head"] = ev2
        return r
    merged = [_upgrade_event_name(r) for r in merged]
    print("\n📰:", clean)
    if merged:
        for r in merged:
            print(f"• {r['head']} --({r['relation']})--> {r['tail']} [p={float(r.get('score',0.0)):.4f}]")
    else:
        print("— no relation (หลัง post-filter/threshold) —")
    names = sorted({r["relation"] for r in merged})
    print("\nความสัมพันธ์ที่พบ:", ", ".join(names) if names else "—")
    save_result(clean, raw, merged, names)
    return merged, raw, names

if __name__ == "__main__":
    mode = "MODEL+RULES" if USE_MODEL else "RULES-ONLY"
    print("พิมพ์ข่าวแล้วกด Enter (exit เพื่อออก)")
    print("log จะถูกบันทึกที่ ->", SAVE_FILE)
    while True:
        try:
            news = input("> ").strip()
        except EOFError:
            news = ""
        if news == "" or news.lower() == "exit":
            print("done:", SAVE_FILE)
            break
        run_infer(news)
