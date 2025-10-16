# -*- coding: utf-8 -*-
REL_RULES = {
    "ดำรงตำแหน่ง": {
        "head_types": {"PERSON", "ORG"},
        "tail_types": {"ORG", "POSITION", "ROLE"},
        "triggers": ["ดำรงตำแหน่ง", "เป็น", "รับตำแหน่ง"],
    },
    "แต่งตั้งโดย": {
        "head_types": {"PERSON", "ROLE", "POSITION"},
        "tail_types": {"ORG"},
        "triggers": ["แต่งตั้ง", "โปรดเกล้า", "โปรดเกล้าฯ", "มอบหมาย"],
        "direction_hints": {
            "forward": ["ได้รับการแต่งตั้ง", "ถูกแต่งตั้ง", "แต่งตั้งเป็น"],
            "reverse": ["แต่งตั้ง", "มีมติแต่งตั้ง", "คณะรัฐมนตรีมีมติแต่งตั้ง"],
        }
    },
    "ถอดถอน": {
        "head_types": {"ORG"},
        "tail_types": {"PERSON"},
        "triggers": ["ถอดถอน", "ปลด", "ปลดออก", "ปลดจากตำแหน่ง", "พ้นจากตำแหน่ง"],
        "synonyms": {"ปลดออก":"ถอดถอน", "ปลด":"ถอดถอน", "ปลดจากตำแหน่ง":"ถอดถอน", "พ้นจากตำแหน่ง":"ถอดถอน"}
    },
    "เป็นหัวหน้า": {
        "head_types": {"PERSON"},
        "tail_types": {"ORG", "PARTY"},
        "triggers": ["หัวหน้าพรรค", "หัวหน้า", "ผู้นำพรรค"],
    },
    "เข้าร่วม": {
        "head_types": {"PERSON", "ORG"},
        "tail_types": {"EVENT"},
        "triggers": ["เข้าร่วม", "ร่วมประชุม", "ร่วมงาน", "ร่วมพิธี", "ร่วมเสวนา", "ขึ้นเวที", "ร่วมเวที", "ร่วมเสวนาวิชาการ"],
    },
    "เกิดขึ้นเมื่อ": {
        "head_types": {"EVENT"},
        "tail_types": {"DATE"},
        "triggers": ["เมื่อวันที่", "วันที่", "เมื่อวัน", "จัดขึ้นเมื่อ", "ในปี"],
    },
}

TITLE_PERSON = ["นาย","นาง","นางสาว","พลเอก","พล.ต.","พล.ต.อ.","พล.อ.","ร.ต.","ร.อ.","ดร.","ศ.","ผศ.","รศ."]
ORG_KEYWORDS  = ["พรรค","กระทรวง","คณะรัฐมนตรี","คสช","สภา","คณะกรรมการ","สำนักนายกรัฐมนตรี","ศาล","กกต","สมาคม","องค์การ","บริษัท","ธนาคาร","ทำเนียบ"]
EVENT_KEYWORDS= ["ประชุม","ประชุมสุดยอด","สัมมนา","การประชุม","งาน","พิธี","เวที","เสวนา"]
DATE_KEYWORDS = ["เมื่อวันที่","วันที่","พ.ศ.","ค.ศ.","ม.ค.","ก.พ.","มี.ค.","เม.ย.","พ.ค.","มิ.ย.","ก.ค.","ส.ค.","ก.ย.","ต.ค.","พ.ย.","ธ.ค."]
POSITION_KEYWORDS = ["รัฐมนตรี","รัฐมนตรีช่วย","โฆษก","ปลัด","ผู้ว่าราชการ","ประธาน","เลขาธิการ","หัวหน้าพรรค"]

def guess_type(name: str) -> str:
    n = name.strip()
    if any(n.startswith(t) for t in TITLE_PERSON): return "PERSON"
    if any(k in n for k in POSITION_KEYWORDS) and not any(k in n for k in ORG_KEYWORDS):
        return "POSITION"
    if any(k in n for k in ORG_KEYWORDS): return "ORG"
    if any(k in n for k in EVENT_KEYWORDS): return "EVENT"
    if any(k in n for k in DATE_KEYWORDS) or any(ch.isdigit() for ch in n): return "DATE"
    if len(n.split()) in (1,2) and not any(ch.isdigit() for ch in n): return "PERSON"
    return "UNKNOWN"
