"""Phân tích cảm xúc theo khía cạnh (Aspect-Based Sentiment Analysis).

Quy trình lai (hybrid):
1. Tách bài đánh giá thành các mệnh đề nhỏ (tách tại "nhưng", "tuy nhiên", dấu phẩy...).
2. Xác định khía cạnh của từng mệnh đề: từ khóa (nhanh, chính xác) → thừa hưởng từ mệnh đề
   liền trước (vd. "Giá đắt, không đáng tiền") → zero-shot NLI (dự phòng).
3. Chấm cảm xúc từng mệnh đề: ưu tiên NLI zero-shot khi có ``zeroshot_pipe`` (xử lý mệnh đề ngắn
   chính xác hơn nhiều so với classifier toàn bài), hoặc dùng mô hình sentiment nhanh khi chạy lô.
4. Gộp theo khía cạnh: điểm trung bình, nhãn tích cực / tiêu cực / trung lập / lẫn lộn.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config
from .sentiment import Sentiment, predict_sentiment, predict_sentiment_nli, sentiment_label_vi
from .text_utils import english_keyword_regex, split_clauses
from .zeroshot import zero_shot_scores

ASPECT_TEMPLATE = "This sentence is about {}."

# Các cụm danh từ ghép chỉ GIÁ phòng ("giá phòng", "tiền phòng", "room price"...) – tránh gắn nhầm sang "room".
_COMPOUND_ROOM_PRICE = re.compile(
    r"(?<!\w)(?:(?:giá|tiền|chi phí|phí)\s+phòng|room\s+(?:prices?|rates?|costs?|fees?|charges?))(?!\w)",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Khớp từ khóa
# --------------------------------------------------------------------------- #
def _compile_patterns() -> dict[str, re.Pattern]:
    patterns: dict[str, re.Pattern] = {}
    for key, spec in config.ASPECTS.items():
        vi = sorted(spec["keywords_vi"], key=len, reverse=True)
        en = sorted(spec["keywords_en"], key=len, reverse=True)
        alts = [r"(?<!\w)" + re.escape(k) + r"(?!\w)" for k in vi]
        alts += [english_keyword_regex(k) for k in en]
        patterns[key] = re.compile("|".join(alts), re.IGNORECASE)
    return patterns


_PATTERNS = _compile_patterns()


def find_aspects_by_keywords(text: str) -> list[str]:
    """Danh sách khía cạnh có từ khóa xuất hiện trong ``text`` (theo thứ tự cấu hình)."""
    text_for_room = _COMPOUND_ROOM_PRICE.sub("giá", text)
    found: list[str] = []
    for key, pat in _PATTERNS.items():
        probe = text_for_room if key == "room" else text
        if pat.search(probe):
            found.append(key)
    return found


# --------------------------------------------------------------------------- #
# Kiểu dữ liệu kết quả
# --------------------------------------------------------------------------- #
@dataclass
class ClauseResult:
    text: str
    sentiment: Sentiment
    aspects: list[str] = field(default_factory=list)
    source: str = "none"  # keyword | inherited | zero-shot | none


@dataclass
class AspectSummary:
    aspect: str
    label: str  # positive | negative | neutral | mixed
    score: float  # trung bình, [-1, 1]
    mentions: list[ClauseResult] = field(default_factory=list)


@dataclass
class ReviewAnalysis:
    overall: Sentiment
    clauses: list[ClauseResult]
    aspects: dict[str, AspectSummary]


# --------------------------------------------------------------------------- #
# Hàm chính
# --------------------------------------------------------------------------- #
def _summarize(aspect: str, mentions: list[ClauseResult], band: float) -> AspectSummary:
    scores = [m.sentiment.score for m in mentions]
    mean = sum(scores) / len(scores)
    labels = {m.sentiment.label for m in mentions}
    if mean >= band:
        label = "positive"
    elif mean <= -band:
        label = "negative"
    elif {"positive", "negative"} <= labels:
        label = "mixed"
    else:
        label = "neutral"
    return AspectSummary(aspect=aspect, label=label, score=mean, mentions=mentions)


def analyze_review(
    sentiment_pipe,
    zeroshot_pipe,
    text: str,
    use_zero_shot: bool = True,
    zero_shot_threshold: float = 0.7,
    neutral_band: float = 0.2,
) -> ReviewAnalysis:
    """Phân tích một bài đánh giá: cảm xúc tổng thể + cảm xúc theo khía cạnh."""
    overall = predict_sentiment(sentiment_pipe, [text])[0]
    clauses = split_clauses(text)
    if not clauses:
        return ReviewAnalysis(overall=overall, clauses=[], aspects={})

    clause_texts = [c.text for c in clauses]
    sentiments = None
    if use_zero_shot and zeroshot_pipe is not None:
        sentiments = predict_sentiment_nli(zeroshot_pipe, clause_texts)
    if sentiments is None:
        sentiments = predict_sentiment(sentiment_pipe, clause_texts)
    results = [ClauseResult(text=c.text, sentiment=s) for c, s in zip(clauses, sentiments)]

    # (1) từ khóa
    for res in results:
        found = find_aspects_by_keywords(res.text)
        if found:
            res.aspects, res.source = found, "keyword"

    # (2) thừa hưởng từ mệnh đề liền trước (cùng câu, nối bằng dấu phẩy / "và")
    for i, (c, res) in enumerate(zip(clauses, results)):
        if not res.aspects and c.inherit and i > 0 and results[i - 1].aspects:
            res.aspects, res.source = list(results[i - 1].aspects), "inherited"

    # (3) zero-shot cho phần còn lại
    pending = [i for i, r in enumerate(results) if not r.aspects]
    if use_zero_shot and zeroshot_pipe is not None and pending:
        keys = list(config.ASPECTS)
        labels = [config.ASPECTS[k]["zs"] for k in keys]
        all_scores = zero_shot_scores(
            zeroshot_pipe, [results[i].text for i in pending], labels, ASPECT_TEMPLATE, multi_label=True
        )
        for i, scores in zip(pending, all_scores):
            best_key = max(keys, key=lambda k: scores[config.ASPECTS[k]["zs"]])
            if scores[config.ASPECTS[best_key]["zs"]] >= zero_shot_threshold:
                results[i].aspects, results[i].source = [best_key], "zero-shot"

    # (4) gộp theo khía cạnh
    grouped: dict[str, list[ClauseResult]] = {}
    for res in results:
        for a in res.aspects:
            grouped.setdefault(a, []).append(res)
    aspects = {
        a: _summarize(a, grouped[a], neutral_band) for a in config.ASPECTS if a in grouped
    }
    return ReviewAnalysis(overall=overall, clauses=results, aspects=aspects)


_SOURCE_VI = {
    "keyword": "Từ khóa",
    "inherited": "Thừa hưởng mệnh đề trước",
    "zero-shot": "Zero-shot NLI",
    "none": "—",
}


def review_analysis_to_rows(analysis: ReviewAnalysis, vietnamese: bool = False) -> list[dict]:
    """Chuyển bảng mệnh đề thành list dict để hiển thị bằng pandas / Streamlit."""
    rows = []
    for c in analysis.clauses:
        rows.append(
            {
                "Mệnh đề": c.text,
                "Khía cạnh": ", ".join(config.ASPECTS[a]["vi"] for a in c.aspects) or "—",
                "Cảm xúc": sentiment_label_vi(c.sentiment.label) if vietnamese else c.sentiment.label,
                "Điểm": round(c.sentiment.score, 2),
                "Nguồn": _SOURCE_VI.get(c.source, c.source) if vietnamese else c.source,
            }
        )
    return rows
