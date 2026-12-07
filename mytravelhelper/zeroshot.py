"""Tiện ích zero-shot classification dùng chung cho ý định, chủ đề, khía cạnh."""
from __future__ import annotations


def zero_shot_scores(
    pipe,
    texts: list[str],
    labels: list[str],
    template: str = "This text is about {}.",
    multi_label: bool = True,
    batch_size: int = 8,
) -> list[dict[str, float]]:
    """Trả về, với mỗi văn bản, dict ``nhãn -> điểm`` (theo đúng thứ tự ``labels``).

    * ``multi_label=True``: mỗi nhãn được chấm độc lập (entailment vs contradiction),
      điểm của các nhãn KHÔNG cộng lại bằng 1 → dùng cho chủ đề / khía cạnh.
    * ``multi_label=False``: softmax qua các nhãn → dùng cho phân loại ý định (chọn 1).
    """
    if not texts:
        return []
    raw = pipe(
        list(texts),
        candidate_labels=list(labels),
        hypothesis_template=template,
        multi_label=multi_label,
        batch_size=batch_size,
    )
    if isinstance(raw, dict):  # pipeline trả dict khi chỉ có 1 đầu vào
        raw = [raw]
    out: list[dict[str, float]] = []
    for item in raw:
        by_label = dict(zip(item["labels"], item["scores"]))
        out.append({lab: float(by_label[lab]) for lab in labels})
    return out
