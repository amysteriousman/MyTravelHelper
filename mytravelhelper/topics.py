"""Phát hiện chủ đề được nhắc đến trong bài đánh giá (lai Zero-Shot NLI + Từ khóa).

Vì sao chấm theo mệnh đề với softmax đơn nhãn + từ khóa?
- Thực nghiệm trên ``mDeBERTa-v3-base-xnli`` cho thấy chạy ``multi_label=True`` trực tiếp trên cả câu
  dài khiến điểm NLI bão hòa (5–6 chủ đề cùng đạt ≈0.98–1.00, kể cả chủ đề không xuất hiện).
- Tách bài đánh giá thành các mệnh đề ngắn (mỗi mệnh đề thường nói về 1 chủ đề chính), chấm softmax
  qua các chủ đề rồi kết hợp với tín hiệu từ khóa song ngữ cho điểm phân tách rõ rệt giữa chủ đề có
  thật (≥0.50) và chủ đề nhiễu (<0.30), đồng thời chỉ ra đúng mệnh đề làm bằng chứng.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .text_utils import english_keyword_regex, split_clauses
from .zeroshot import zero_shot_scores

_COMPOUND_ROOM_PRICE = re.compile(
    r"(?<!\w)(?:(?:giá|tiền|chi phí|phí)\s+phòng|room\s+(?:prices?|rates?|costs?|fees?|charges?))(?!\w)",
    re.IGNORECASE,
)


@dataclass
class TopicResult:
    topic: str  # khóa trong config.TOPICS
    name_vi: str
    icon: str
    score: float
    evidence: str  # mệnh đề có điểm cao nhất cho chủ đề này


def _compile_topic_patterns() -> dict[str, re.Pattern | None]:
    pats: dict[str, re.Pattern | None] = {}
    for key, spec in config.TOPICS.items():
        vi = sorted(spec.get("keywords_vi", []), key=len, reverse=True)
        en = sorted(spec.get("keywords_en", []), key=len, reverse=True)
        alts = [r"(?<!\w)" + re.escape(w) + r"(?!\w)" for w in vi]
        alts += [english_keyword_regex(w) for w in en]
        pats[key] = re.compile("|".join(alts), re.IGNORECASE) if alts else None
    return pats


_TOPIC_PATTERNS = _compile_topic_patterns()


def find_topic_keywords(text: str) -> dict[str, int]:
    """Đếm số lần khớp từ khóa của từng chủ đề trong một mệnh đề."""
    text_for_acc = _COMPOUND_ROOM_PRICE.sub("giá", text)
    hits: dict[str, int] = {}
    for key, pat in _TOPIC_PATTERNS.items():
        if pat is None:
            continue
        probe = text_for_acc if key == "accommodation" else text
        cnt = len(pat.findall(probe))
        if cnt > 0:
            hits[key] = cnt
    return hits


def detect_topics(
    zeroshot_pipe,
    text: str,
    threshold: float = 0.5,
    top_k: int = 6,
) -> tuple[list[TopicResult], list[TopicResult]]:
    """Trả về ``(chủ đề vượt ngưỡng, toàn bộ chủ đề đã sắp xếp)``.

    Mỗi mệnh đề được chấm riêng; điểm của chủ đề là điểm CAO NHẤT trên các mệnh đề,
    và mệnh đề đó được lưu làm bằng chứng. Nếu không có chủ đề nào vượt ngưỡng, trả về
    chủ đề cao điểm nhất để người dùng vẫn có gợi ý.
    """
    clauses = [c.text for c in split_clauses(text)]
    if not clauses:
        return [], []

    keys = list(config.TOPICS)
    labels = [config.TOPICS[k]["zs"] for k in keys]
    per_clause_nli = zero_shot_scores(
        zeroshot_pipe,
        clauses,
        labels,
        template=config.TOPIC_TEMPLATE,
        multi_label=False,
    )

    best_score = {k: 0.0 for k in keys}
    best_evidence = {k: clauses[0] for k in keys}
    w = config.TOPIC_KEYWORD_WEIGHT

    for clause_text, nli in zip(clauses, per_clause_nli):
        kw = find_topic_keywords(clause_text)
        total_kw = sum(kw.values())
        for k in keys:
            p_nli = float(nli[config.TOPICS[k]["zs"]])
            if total_kw > 0:
                p_kw = kw.get(k, 0) / total_kw
                sc = (1.0 - w) * p_nli + w * p_kw
                if k in kw:
                    # Giữ sàn điểm khi một mệnh đề nhắc đồng thời 2 chủ đề bằng từ khóa
                    sc = max(sc, 0.52 + 0.45 * p_nli)
            else:
                sc = p_nli
            if sc > best_score[k]:
                best_score[k] = sc
                best_evidence[k] = clause_text

    everything = [
        TopicResult(
            topic=k,
            name_vi=config.TOPICS[k]["vi"],
            icon=config.TOPICS[k]["icon"],
            score=best_score[k],
            evidence=best_evidence[k],
        )
        for k in keys
    ]
    everything.sort(key=lambda t: t.score, reverse=True)
    selected = [t for t in everything if t.score >= threshold][:top_k]
    if not selected:
        selected = everything[:1]
    return selected, everything
