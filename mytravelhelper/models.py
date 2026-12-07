"""Nạp các pipeline Hugging Face (chạy cục bộ trên CPU).

Module này KHÔNG phụ thuộc Streamlit để dùng lại được trong notebook và test.
Ở app.py các hàm ``load_*`` được bọc bằng ``@st.cache_resource`` để mỗi mô hình
chỉ nạp một lần cho mọi phiên làm việc.
"""
from __future__ import annotations

import os
from pathlib import Path

# Đặt trước khi import transformers
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from . import config  # noqa: E402


def _torch_dtype(name: str | None):
    import torch

    name = (name or config.default_dtype_name()).lower()
    return {"float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def _logits_to_float(_module, _inputs, output):
    """Hook: ép logits về float32 (pipeline cần .numpy(), bfloat16 không hỗ trợ)."""
    if hasattr(output, "logits") and output.logits is not None:
        output.logits = output.logits.float()
    return output


def _load_model(auto_cls, model_id: str, dtype_name: str | None):
    import gc
    import torch

    torch_dtype = _torch_dtype(dtype_name)
    try:  # transformers >= 4.56 dùng `dtype`
        model = auto_cls.from_pretrained(model_id, dtype=torch_dtype)
    except TypeError:  # bản cũ hơn dùng `torch_dtype`
        model = auto_cls.from_pretrained(model_id, torch_dtype=torch_dtype)
    if next(model.parameters()).dtype != torch_dtype:
        model = model.to(torch_dtype)
    model.eval()
    if torch_dtype != torch.float32:
        model.register_forward_hook(_logits_to_float)
    gc.collect()
    return model


def load_sentiment_pipeline(dtype: str | None = None):
    """Phân tích cảm xúc đa ngôn ngữ (trả về xác suất cả 5 lớp)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    model_id = config.SENTIMENT_MODEL_ID
    model = _load_model(AutoModelForSequenceClassification, model_id, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, top_k=None, device=-1)


def load_zeroshot_pipeline(dtype: str | None = None):
    """Zero-shot classification đa ngôn ngữ (NLI)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    model_id = config.ZEROSHOT_MODEL_ID
    model = _load_model(AutoModelForSequenceClassification, model_id, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return pipeline("zero-shot-classification", model=model, tokenizer=tokenizer, device=-1)


def load_ner_pipeline(dtype: str | None = None):
    """Nhận dạng thực thể (PER / ORG / LOC), gộp sub-word thành thực thể hoàn chỉnh."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    model_id = config.NER_MODEL_ID
    model = _load_model(AutoModelForTokenClassification, model_id, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return pipeline(
        "token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=-1,
    )


# --------------------------------------------------------------------------- #
# Tiện ích chẩn đoán (hiển thị trong notebook / tab giới thiệu)
# --------------------------------------------------------------------------- #
def hf_cache_dir() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)
    except Exception:  # pragma: no cover
        return Path.home() / ".cache" / "huggingface" / "hub"


def dir_size_mb(path: Path) -> float:
    total = 0
    if path.exists():
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    return total / (1024 * 1024)


def process_memory_mb() -> float | None:
    """RAM (RSS) mà tiến trình hiện đang dùng, hoặc None nếu thiếu psutil."""
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return None
