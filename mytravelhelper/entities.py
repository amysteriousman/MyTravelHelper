"""Trích xuất thực thể từ yêu cầu của khách (lai giữa mô hình NER và luật).

* Mô hình NER (``Davlan/xlm-roberta-base-wikiann-ner``) → LOC / PER / ORG.
* Từ điển địa danh (khớp không phân biệt dấu) → bổ sung khi người dùng gõ chữ thường / không dấu.
* Luật regex song ngữ Việt–Anh → DATE, DURATION, MONEY, PEOPLE, STARS, COMPANION
  (những thực thể mà WikiANN không có nhãn).

Thứ tự ưu tiên khi trùng vị trí: luật > từ điển địa danh > mô hình NER.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text_utils import fold_accents, normalize_text

ENTITY_LABELS_VI = {
    "LOC": "Địa điểm",
    "PER": "Người",
    "ORG": "Tổ chức / khách sạn",
    "DATE": "Thời gian",
    "DURATION": "Thời lượng",
    "MONEY": "Ngân sách / giá",
    "PEOPLE": "Số người",
    "STARS": "Hạng sao",
    "COMPANION": "Đi cùng",
}


@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    score: float = 1.0
    source: str = "rule"  # rule | gazetteer | model
    normalized: str | None = None

    def as_dict(self) -> dict:
        return {
            "Thực thể": self.text,
            "Loại": self.label,
            "Ý nghĩa": ENTITY_LABELS_VI.get(self.label, self.label),
            "Chuẩn hóa": self.normalized or "",
            "Độ tin cậy": round(self.score, 3),
            "Nguồn": self.source,
        }


# --------------------------------------------------------------------------- #
# Luật regex
# --------------------------------------------------------------------------- #
_WORD_NUM = r"(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|one|two|three|four|five|six|seven|eight|nine|ten)"
_INT = rf"(?:\d{{1,3}}|{_WORD_NUM})"
_AMT = r"(?:\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)"
_MONEY_UNIT = (
    r"(?:triệu|trieu|tr|nghìn|nghin|ngàn|ngan|k|tỷ|tỉ|vnd|vnđ|đồng|đ|usd|đô la|đô|"
    r"dollars?|bucks|eur|euros?)"
)
_WEEKDAYS_EN = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
_MONTHS_EN = (
    "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    "sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_B = r"(?<![\w])"  # biên trái theo nghĩa "từ" (an toàn với chữ có dấu)
_E = r"(?!\w)"  # biên phải

_RULES: dict[str, list[re.Pattern]] = {
    "DURATION": [
        re.compile(
            rf"{_B}{_INT}\s*(?:ngày|ngay|days?)(?:\s*{_INT}\s*(?:đêm|dem|nights?))?{_E}", re.I
        ),
        re.compile(rf"{_B}{_INT}\s*(?:đêm|dem|nights?){_E}", re.I),
        re.compile(rf"{_B}{_INT}\s*(?:tuần|tuan|weeks?){_E}", re.I),
        re.compile(rf"{_B}{_INT}\s*(?:tháng|thang(?!\s*may\b)|months?)(?!\s*\d){_E}", re.I),
        re.compile(rf"{_B}\d\s?n\s?\d\s?(?:đ|d){_E}", re.I),  # 3N2Đ / 3n2d
    ],
    "DATE": [
        re.compile(rf"{_B}(?:(?:ngày|ngay)\s+)?\d{{1,2}}\s+(?:tháng|thang)\s+\d{{1,2}}(?:\s+(?:năm|nam)\s+\d{{4}})?{_E}", re.I),
        re.compile(rf"{_B}(?:(?:ngày|ngay)\s+)?\d{{1,2}}\s*/\s*\d{{1,2}}(?:\s*/\s*\d{{2,4}})?(?![\d/])", re.I),
        re.compile(rf"{_B}\d{{1,2}}[-.]\d{{1,2}}[-.]\d{{2,4}}(?!\d)", re.I),
        re.compile(rf"{_B}(?:tháng|thang(?!\s*may\b))\s+\d{{1,2}}(?:\s*/\s*\d{{4}}|\s+(?:năm|nam)\s+\d{{4}})?(?![\d/])", re.I),
        re.compile(rf"{_B}(?:ngày|ngay)\s+\d{{1,2}}(?!\d)", re.I),
        re.compile(
            rf"{_B}(?:hôm nay|hom nay|ngày mai|ngay mai|ngày kia|ngay kia|ngày mốt|ngay mot|"
            rf"tối nay|toi nay|sáng mai|sang mai|chiều nay|chieu nay|"
            rf"(?:cuối tuần|cuoi tuan)(?:\s+(?:này|nay|sau|tới|toi))?|"
            rf"(?:tuần|tuan)\s+(?:sau|tới|toi|này|nay)|(?:tháng|thang)\s+(?:sau|tới|toi|này|nay)|"
            rf"(?:năm|nam)\s+(?:sau|nay)|tết(?:\s+(?:nguyên đán|dương lịch))?|tet\s+(?:nguyen dan|duong lich)|"
            rf"dịp\s+(?:lễ|tết)|dip\s+(?:le|tet)|"
            rf"mùa\s+(?:hè|đông|thu|xuân)|mua\s+(?:he|dong|thu|xuan)|kỳ nghỉ(?:\s+hè)?|ky nghi(?:\s+he)?)"
            rf"{_E}",
            re.I,
        ),
        re.compile(
            rf"{_B}(?:(?:thứ|thu)\s+(?:hai|ba|tư|tu|bốn|bon|năm|nam|sáu|sau|bảy|bay|[2-7])|chủ nhật|chu nhat)"
            rf"(?:\s+(?:(?:tuần|tuan)\s+)?(?:này|nay|sau|tới|toi))?{_E}",
            re.I,
        ),
        re.compile(
            rf"{_B}(?:(?:next|this|coming)\s+(?:week(?:end)?|month|year|summer|winter|{_WEEKDAYS_EN})|"
            rf"today|tonight|tomorrow|day after tomorrow)"
            rf"{_E}",
            re.I,
        ),
        re.compile(rf"{_B}(?:{_MONTHS_EN})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?{_E}", re.I),
        re.compile(rf"{_B}\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTHS_EN})(?:\s+\d{{4}})?{_E}", re.I),
        re.compile(rf"{_B}(?:{_WEEKDAYS_EN}){_E}", re.I),
    ],
    "MONEY": [
        re.compile(
            rf"(?<![\w.,$])(?:{_AMT}\s*(?:-|–|đến|den|tới|toi|to)\s*)?{_AMT}\s*{_MONEY_UNIT}{_E}", re.I
        ),
        re.compile(rf"[$€]\s?{_AMT}(?:\s?[kK])?(?![\w])"),
    ],
    "PEOPLE": [
        re.compile(
            rf"(?<![\w.,]){_INT}\s*(?:người lớn|nguoi lon|trẻ em|tre em|trẻ nhỏ|tre nho|em bé|em be|"
            rf"người|nguoi|khách|khach|bé|adults?|children|child|"
            rf"kids?|people|persons?|guests?|pax|travell?ers?){_E}",
            re.I,
        ),
    ],
    "STARS": [
        re.compile(rf"(?<![\w.,])[1-5][\s-]*(?:sao|stars?){_E}", re.I),
    ],
    "COMPANION": [
        re.compile(
            rf"{_B}(?:đi một mình|di mot minh|một mình|mot minh|cặp đôi|cap doi|vợ chồng|vo chong|"
            rf"gia đình|gia dinh|nhóm bạn|nhom ban|bạn bè|ban be|đồng nghiệp|dong nghiep|"
            rf"tuần trăng mật|tuan trang mat|trăng mật|trang mat|solo|couple|family|friends|honeymoon){_E}",
            re.I,
        ),
    ],
}
_RULE_ORDER = ["DURATION", "DATE", "MONEY", "PEOPLE", "STARS", "COMPANION"]

_VI_NUM = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10}
_EN_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _word_to_int(token: str) -> int | None:
    token = token.lower()
    if token.isdigit():
        return int(token)
    return _VI_NUM.get(token) or _EN_NUM.get(token)


def _parse_amount(s: str) -> float:
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s):  # 2.000.000 hoặc 2,000,000
        return float(re.sub(r"[.,]", "", s))
    return float(s.replace(",", "."))


def _normalize_money(text: str) -> str | None:
    amounts = re.findall(_AMT, text)
    if not amounts:
        return None
    low = text.lower()
    unit_match = re.search(rf"{_MONEY_UNIT}\s*$", low) or re.search(rf"{_MONEY_UNIT}", low)
    unit = unit_match.group(0).strip() if unit_match else ""
    if "$" in text or unit in {"usd", "đô la", "đô", "dollar", "dollars", "bucks"}:
        currency, mult = "USD", 1
    elif "€" in text or unit.startswith("eur"):
        currency, mult = "EUR", 1
    else:
        currency = "VND"
        mult = {"triệu": 1e6, "trieu": 1e6, "tr": 1e6, "nghìn": 1e3, "nghin": 1e3, "ngàn": 1e3, "ngan": 1e3,
                "k": 1e3, "tỷ": 1e9, "tỉ": 1e9}.get(unit, 1)
    if text.strip().lower().endswith("k") and currency == "USD":
        mult = 1e3
    try:
        values = [_parse_amount(a) * mult for a in amounts]
    except ValueError:
        return None
    return "–".join(f"{v:,.0f}" for v in values) + f" {currency}"


def _normalize_rule(label: str, text: str) -> str | None:
    low = text.lower()
    folded_low = fold_accents(low)
    if label == "MONEY":
        return _normalize_money(text)
    if label == "DURATION":
        m = re.search(r"(\d)\s?n\s?(\d)\s?[đd]", low)
        if m:
            return f"{m.group(1)} ngày {m.group(2)} đêm"
        nums = [_word_to_int(t) for t in re.findall(rf"\d+|{_WORD_NUM}", low)]
        nums = [n for n in nums if n is not None]
        if "ngay" in folded_low or "day" in low:
            return f"{nums[0]} ngày" + (f" {nums[1]} đêm" if len(nums) > 1 else "") if nums else None
        if "dem" in folded_low or "night" in low:
            return f"{nums[0]} đêm" if nums else None
        if "tuan" in folded_low or "week" in low:
            return f"{nums[0]} tuần" if nums else None
        if "thang" in folded_low or "month" in low:
            return f"{nums[0]} tháng" if nums else None
    if label == "PEOPLE":
        m = re.match(rf"\s*(\d+|{_WORD_NUM})", low)
        n = _word_to_int(m.group(1)) if m else None
        if n is None:
            return None
        kind = "trẻ em" if re.search(r"tre em|tre nho|em be|trẻ|bé|child|kid", low) else (
            "người lớn" if re.search(r"nguoi lon|adult", folded_low) else "người"
        )
        return f"{n} {kind}"
    if label == "STARS":
        m = re.search(r"[1-5]", text)
        return f"{m.group(0)} sao" if m else None
    return None


def _overlaps(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    return any(start < e and s < end for s, e in taken)


def extract_rule_entities(text: str) -> list[Entity]:
    """Trích xuất DATE / DURATION / MONEY / PEOPLE / STARS / COMPANION bằng regex."""
    text = normalize_text(text)
    found: list[Entity] = []
    taken: list[tuple[int, int]] = []
    for label in _RULE_ORDER:
        candidates: list[tuple[int, int]] = []
        for pat in _RULES[label]:
            candidates.extend((m.start(), m.end()) for m in pat.finditer(text))
        # ưu tiên mảnh dài hơn, rồi mảnh xuất hiện sớm hơn
        for start, end in sorted(set(candidates), key=lambda se: (-(se[1] - se[0]), se[0])):
            if _overlaps(start, end, taken):
                continue
            span = text[start:end]
            found.append(
                Entity(span, label, start, end, 1.0, "rule", _normalize_rule(label, span))
            )
            taken.append((start, end))
    return sorted(found, key=lambda e: e.start)


# --------------------------------------------------------------------------- #
# Từ điển địa danh (khớp không phân biệt dấu / hoa thường)
# --------------------------------------------------------------------------- #
_GAZETTEER: dict[str, list[str]] = {
    "Hà Nội": ["Hà Nội", "Hanoi", "Ha Noi"],
    "TP. Hồ Chí Minh": ["Hồ Chí Minh", "TP.HCM", "TPHCM", "TP HCM", "Sài Gòn", "Saigon", "Ho Chi Minh City"],
    "Đà Nẵng": ["Đà Nẵng", "Danang"],
    "Huế": ["Huế"],
    "Hội An": ["Hội An"],
    "Nha Trang": ["Nha Trang"],
    "Đà Lạt": ["Đà Lạt"],
    "Phú Quốc": ["Phú Quốc"],
    "Sa Pa": ["Sa Pa", "Sapa"],
    "Hạ Long": ["Vịnh Hạ Long", "Hạ Long", "Ha Long Bay"],
    "Ninh Bình": ["Ninh Bình"],
    "Vũng Tàu": ["Vũng Tàu"],
    "Quy Nhơn": ["Quy Nhơn"],
    "Mũi Né": ["Mũi Né"],
    "Phan Thiết": ["Phan Thiết"],
    "Cần Thơ": ["Cần Thơ"],
    "Hải Phòng": ["Hải Phòng"],
    "Côn Đảo": ["Côn Đảo"],
    "Phong Nha": ["Phong Nha"],
    "Mộc Châu": ["Mộc Châu"],
    "Hà Giang": ["Hà Giang"],
    "Cát Bà": ["Cát Bà"],
    "Tam Đảo": ["Tam Đảo"],
    "Bà Nà Hills": ["Bà Nà Hills", "Bà Nà"],
    "Ngũ Hành Sơn": ["Ngũ Hành Sơn"],
    "Mỹ Khê": ["Mỹ Khê"],
    "Lý Sơn": ["Lý Sơn"],
    "Buôn Ma Thuột": ["Buôn Ma Thuột"],
    "Tam Cốc": ["Tam Cốc"],
    "Đồng Hới": ["Đồng Hới"],
    "Bangkok": ["Bangkok"],
    "Singapore": ["Singapore"],
    "Tokyo": ["Tokyo"],
    "Osaka": ["Osaka"],
    "Kyoto": ["Kyoto"],
    "Seoul": ["Seoul"],
    "Paris": ["Paris"],
    "London": ["London"],
    "Bali": ["Bali"],
    "Phuket": ["Phuket"],
    "Kuala Lumpur": ["Kuala Lumpur"],
    "Siem Reap": ["Siem Reap"],
    "Luang Prabang": ["Luang Prabang"],
    "Hong Kong": ["Hong Kong"],
    "Taipei": ["Taipei"],
    "Dubai": ["Dubai"],
    "Sydney": ["Sydney"],
    "New York": ["New York"],
}


def _build_gazetteer() -> tuple[re.Pattern, dict[str, str]]:
    alias_to_canon: dict[str, str] = {}
    for canon, aliases in _GAZETTEER.items():
        for alias in aliases:
            alias_to_canon[fold_accents(alias).lower()] = canon
    alts = sorted(alias_to_canon, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(a) for a in alts) + r")(?!\w)", re.I)
    return pattern, alias_to_canon


_GAZ_PATTERN, _GAZ_ALIAS = _build_gazetteer()


def extract_gazetteer_entities(text: str) -> list[Entity]:
    text = normalize_text(text)
    folded = fold_accents(text)
    out = []
    for m in _GAZ_PATTERN.finditer(folded):
        canon = _GAZ_ALIAS[m.group(0).lower()]
        out.append(Entity(text[m.start():m.end()], "LOC", m.start(), m.end(), 1.0, "gazetteer", canon))
    return out


# --------------------------------------------------------------------------- #
# Mô hình NER
# --------------------------------------------------------------------------- #
def extract_model_entities(ner_pipe, text: str, threshold: float = 0.6) -> list[Entity]:
    """Chạy NER, loại điểm thấp và gộp các mảnh liền kề cùng loại (vd. "Đà" + "Nẵng")."""
    text = normalize_text(text)
    if not text or ner_pipe is None:
        return []
    raw = ner_pipe(text)
    pieces = []
    for r in raw:
        label = str(r.get("entity_group") or r.get("entity", "")).split("-")[-1].upper()
        if label not in {"LOC", "PER", "ORG"} or float(r["score"]) < threshold:
            continue
        pieces.append([int(r["start"]), int(r["end"]), label, float(r["score"])])
    pieces.sort()
    merged: list[list] = []
    for p in pieces:
        if merged and merged[-1][2] == p[2] and text[merged[-1][1]:p[0]].strip() == "":
            merged[-1][1] = p[1]
            merged[-1][3] = min(merged[-1][3], p[3])
        else:
            merged.append(p)
    entities = []
    for start, end, label, score in merged:
        span = text[start:end]
        stripped = span.strip(" ,.;:!?\"'()")
        if len(stripped) < 2 or not any(ch.isupper() for ch in stripped):
            continue
        start += span.index(stripped)
        end = start + len(stripped)
        entities.append(Entity(stripped, label, start, end, score, "model"))
    return entities


# --------------------------------------------------------------------------- #
# Hàm chính
# --------------------------------------------------------------------------- #
def extract_entities(ner_pipe, text: str, ner_threshold: float = 0.6) -> list[Entity]:
    """Kết hợp luật + từ điển + NER; khi trùng vị trí giữ theo thứ tự ưu tiên."""
    text = normalize_text(text)
    final: list[Entity] = []
    taken: list[tuple[int, int]] = []
    for batch in (
        extract_rule_entities(text),
        extract_gazetteer_entities(text),
        extract_model_entities(ner_pipe, text, ner_threshold),
    ):
        for ent in batch:
            if not _overlaps(ent.start, ent.end, taken):
                final.append(ent)
                taken.append((ent.start, ent.end))
    return sorted(final, key=lambda e: e.start)


def summarize_slots(text: str, entities: list[Entity]) -> dict[str, list[str] | str]:
    """Gom thực thể thành các "slot" của yêu cầu đặt chỗ / tư vấn."""
    slots: dict[str, list[str] | str] = {}
    locs = [e for e in entities if e.label == "LOC"]
    if locs:
        names = [e.normalized or e.text for e in locs]
        before_first = fold_accents(text[: locs[0].start]).lower().strip()
        between_first_two = (
            fold_accents(text[locs[0].end : locs[1].start]).lower().strip()
            if len(locs) >= 2
            else ""
        )
        has_origin = len(locs) >= 2 and (
            bool(re.search(r"(?<!\w)(?:tu|from|xuat phat(?:\s+tu)?)$", before_first))
            or (
                len(locs) == 2
                and bool(re.fullmatch(r"(?:di|den|toi|ra|vao|ve|to|->|→|-|–)", between_first_two))
            )
        )
        if has_origin:
            slots["Điểm đi"] = names[0]
            slots["Điểm đến"] = names[-1]
        else:
            slots["Điểm đến"] = names[0]
            if len(names) > 1:
                slots["Địa điểm khác"] = names[1:]
    mapping = {
        "DATE": "Thời gian",
        "DURATION": "Thời lượng",
        "MONEY": "Ngân sách",
        "PEOPLE": "Số người",
        "STARS": "Hạng sao",
        "COMPANION": "Đi cùng",
        "ORG": "Tổ chức / khách sạn",
        "PER": "Người",
    }
    for label, name in mapping.items():
        vals = [e.normalized or e.text for e in entities if e.label == label]
        if vals:
            slots[name] = vals
    return slots
