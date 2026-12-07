"""Phân loại ý định (intent) của khách bằng phương pháp lai (Zero-Shot NLI + Từ khóa).

Quy trình:
1. Chấm điểm ngữ nghĩa cho mọi ý định bằng mô hình NLI zero-shot (single-label softmax).
2. Khớp từ khóa song ngữ Việt–Anh (có hỗ trợ ``keyword_boost`` cho động từ hành động như hủy/đổi).
3. Nếu có từ khóa khớp, trộn xác suất NLI và phân phối từ khóa theo ``INTENT_KEYWORD_WEIGHT``.
4. Cơ chế từ chối (abstention): nếu không có từ khóa du lịch và ý định cao nhất có điểm dưới
   ``confidence_threshold``, chuyển về nhãn ``other`` (ngoài phạm vi / mơ hồ) với ``confident=False``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .text_utils import english_keyword_regex, fold_accents, normalize_text
from .zeroshot import zero_shot_scores


@dataclass
class IntentScore:
    intent: str
    name_vi: str
    icon: str
    score: float


@dataclass
class IntentResult:
    top: IntentScore
    ranking: list[IntentScore]
    confident: bool  # False: điểm cao nhất thấp hoặc thuộc nhóm "other"


_AMBIGUOUS_FOLDED_VI = {"co mua", "mua khong", "co nang", "nang khong", "cho o", "noi o"}


def _compile_intent_patterns() -> dict[str, re.Pattern | None]:
    pats: dict[str, re.Pattern | None] = {}
    for key, spec in config.INTENTS.items():
        vi_raw = list(spec.get("keywords_vi", []))
        vi_variants = set(vi_raw)
        for w in vi_raw:
            if len(w.split()) >= 2:
                fw = fold_accents(w).lower()
                if fw not in _AMBIGUOUS_FOLDED_VI:
                    vi_variants.add(fw)
        vi = sorted(vi_variants, key=len, reverse=True)
        en = sorted(spec.get("keywords_en", []), key=len, reverse=True)
        alts = [r"(?<!\w)" + re.escape(w) + r"(?!\w)" for w in vi]
        alts += [english_keyword_regex(w) for w in en]
        pats[key] = re.compile("|".join(alts), re.IGNORECASE) if alts else None
    return pats


_INTENT_PATTERNS = _compile_intent_patterns()


def find_intent_keywords(text: str) -> dict[str, float]:
    """Đếm mức độ khớp từ khóa của từng ý định (có nhân ``keyword_boost``)."""
    hits: dict[str, float] = {}
    for key, pat in _INTENT_PATTERNS.items():
        if pat is None:
            continue
        count = len(pat.findall(text))
        if count > 0:
            boost = float(config.INTENTS[key].get("keyword_boost", 1.0))
            hits[key] = count * boost
    return hits


def classify_intent(zeroshot_pipe, text: str, confidence_threshold: float = 0.35) -> IntentResult:
    """Chọn ý định phù hợp nhất bằng tổ hợp zero-shot NLI và từ khóa."""
    text = normalize_text(text)
    keys = list(config.INTENTS)
    phrases = [config.INTENTS[k]["phrase"] for k in keys]
    raw = zero_shot_scores(
        zeroshot_pipe,
        [text],
        phrases,
        template=config.INTENT_TEMPLATE,
        multi_label=False,
    )[0]
    nli_by_key = {k: float(raw[config.INTENTS[k]["phrase"]]) for k in keys}

    kw_hits = find_intent_keywords(text)
    if kw_hits:
        total_kw = sum(kw_hits.values())
        w = config.INTENT_KEYWORD_WEIGHT
        final = {
            k: (1.0 - w) * nli_by_key[k] + w * (kw_hits.get(k, 0.0) / total_kw)
            for k in keys
        }
    else:
        final = dict(nli_by_key)
        travel_keys = [k for k in keys if k != "other"]
        best_travel = max((final[k] for k in travel_keys), default=0.0)
        if "other" in final and best_travel < confidence_threshold and final["other"] >= 0.08:
            # Không có từ khóa du lịch, ý định du lịch thấp và mô hình không bác bỏ nhãn "other"
            final["other"] = max(final["other"], 1.0 - best_travel)
            norm = sum(final.values()) or 1.0
            final = {k: v / norm for k, v in final.items()}

    ranking = [
        IntentScore(k, config.INTENTS[k]["vi"], config.INTENTS[k]["icon"], final[k])
        for k in keys
    ]
    ranking.sort(key=lambda s: s.score, reverse=True)
    top = ranking[0]
    confident = (top.intent != "other") and (top.score >= confidence_threshold)
    return IntentResult(top=top, ranking=ranking, confident=confident)
