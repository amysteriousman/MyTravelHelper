"""Phân tích cảm xúc (tổng thể và mệnh đề) bằng mô hình đa ngôn ngữ."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .text_utils import normalize_text
from .zeroshot import zero_shot_scores


@dataclass
class Sentiment:
    label: str  # "positive" | "neutral" | "negative"
    score: float  # P(positive) - P(negative), thuộc [-1, 1]
    probs: dict[str, float] = field(default_factory=dict)  # xác suất 3 nhóm
    fine_label: str = ""  # nhãn gốc của mô hình (vd. "Very Positive" hoặc "NLI:positive")
    fine_confidence: float = 0.0

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "score": round(self.score, 3),
            "fine_label": self.fine_label,
            "fine_confidence": round(self.fine_confidence, 3),
            **{f"p_{k}": round(v, 3) for k, v in self.probs.items()},
        }


def _group_of(label: str) -> str:
    """Quy nhãn của mô hình (3 hoặc 5 lớp) về positive / neutral / negative."""
    norm = label.strip().lower().replace("-", "_").replace(" ", "_")
    if "neg" in norm:
        return "negative"
    if "pos" in norm:
        return "positive"
    if "neu" in norm:
        return "neutral"
    raise ValueError(f"Không nhận ra nhãn cảm xúc: {label!r}")


def _as_list_of_scores(item) -> list[dict]:
    """Chuẩn hóa đầu ra pipeline cho 1 văn bản về list[{label, score}]."""
    if isinstance(item, dict):
        return [item]
    if item and isinstance(item[0], list):  # lồng thêm một cấp
        return item[0]
    return list(item)


def predict_sentiment(pipe, texts: list[str], batch_size: int = 8, max_length: int = 256) -> list[Sentiment]:
    """Dự đoán cảm xúc cho danh sách văn bản bằng mô hình sequence classification (5 mức)."""
    texts = [normalize_text(t) for t in texts]
    if not texts:
        return []
    raw = pipe(texts, batch_size=batch_size, truncation=True, max_length=max_length)
    results: list[Sentiment] = []
    for item in raw:
        scores = _as_list_of_scores(item)
        groups = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        for s in scores:
            groups[_group_of(s["label"])] += float(s["score"])
        total = sum(groups.values()) or 1.0
        groups = {k: v / total for k, v in groups.items()}
        top = max(scores, key=lambda s: s["score"])
        results.append(
            Sentiment(
                label=max(groups, key=groups.get),
                score=groups["positive"] - groups["negative"],
                probs=groups,
                fine_label=str(top["label"]),
                fine_confidence=float(top["score"]),
            )
        )
    return results


def predict_sentiment_nli(zeroshot_pipe, texts: list[str], batch_size: int = 8) -> list[Sentiment] | None:
    """Dự đoán cảm xúc cho các mệnh đề ngắn bằng zero-shot NLI.

    Trả về ``None`` nếu pipeline là mock đơn giản cho phân phối đều tuyệt đối (1/3, 1/3, 1/3)
    trên mọi câu để bên gọi tự động chuyển về ``predict_sentiment``.
    """
    texts = [normalize_text(t) for t in texts]
    if not texts:
        return []
    hyps_map = config.SENTIMENT_NLI_HYPOTHESES
    keys = ["positive", "neutral", "negative"]
    labels = [hyps_map[k] for k in keys]
    raw_scores = zero_shot_scores(zeroshot_pipe, texts, labels, template="{}", multi_label=False, batch_size=batch_size)
    if all(max(s.values()) - min(s.values()) < 1e-4 for s in raw_scores):
        return None
    results: list[Sentiment] = []
    for s in raw_scores:
        groups = {k: float(s[hyps_map[k]]) for k in keys}
        top_k = max(groups, key=groups.get)
        results.append(
            Sentiment(
                label=top_k,
                score=groups["positive"] - groups["negative"],
                probs=groups,
                fine_label=f"NLI:{top_k}",
                fine_confidence=groups[top_k],
            )
        )
    return results


def sentiment_label_vi(label: str) -> str:
    return {
        "positive": "Tích cực",
        "neutral": "Trung lập",
        "negative": "Tiêu cực",
        "mixed": "Lẫn lộn",
    }.get(label, label)


def sentiment_icon(label: str) -> str:
    return {"positive": "😊", "neutral": "😐", "negative": "😞", "mixed": "🤔"}.get(label, "❔")
