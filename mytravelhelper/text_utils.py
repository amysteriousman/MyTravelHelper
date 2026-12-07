"""Hàm xử lý văn bản dùng chung: chuẩn hóa, bỏ dấu, tách mệnh đề."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Chuẩn hóa
# --------------------------------------------------------------------------- #

def normalize_text(text: str) -> str:
    """Chuẩn hóa Unicode về NFC và gộp khoảng trắng (giữ nguyên xuống dòng)."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _fold_char(ch: str) -> str:
    if ch in "đĐ":
        return "d" if ch == "đ" else "D"
    decomposed = unicodedata.normalize("NFD", ch)
    return decomposed[0] if decomposed else ch


def fold_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt nhưng GIỮ NGUYÊN độ dài chuỗi.

    Nhờ vậy vị trí (start, end) tìm được trên chuỗi đã bỏ dấu có thể dùng
    trực tiếp để cắt chuỗi gốc.  Chuỗi đầu vào phải ở dạng NFC.
    """
    return "".join(_fold_char(c) for c in text)


def english_keyword_regex(word: str) -> str:
    """Biểu thức chính quy khớp nguyên từ tiếng Anh kèm dạng số nhiều thông thường (s/es).

    Không dùng ``\\w*`` để tránh khớp nhầm tiền tố sang từ khác nghĩa
    (vd. ``hot`` → ``hotel``, ``show`` → ``shower``, ``spa`` → ``spacious``, ``pho`` → ``photos``).
    """
    w = word.strip()
    esc = re.escape(w)
    suffix = r"(?:es)?" if w.lower().endswith(("s", "x", "z", "ch", "sh")) else r"s?"
    return rf"(?<!\w){esc}{suffix}(?!\w)"


# --------------------------------------------------------------------------- #
# Tách mệnh đề
# --------------------------------------------------------------------------- #
@dataclass
class Clause:
    text: str
    sentence_index: int
    inherit: bool = False  # True: mệnh đề này được nối với mệnh đề trước bằng dấu phẩy / "và"


_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+|\s*;\s*")

# Từ nối chỉ sự đối lập → bắt đầu một mệnh đề mới có thể mang cảm xúc ngược lại.
_CONTRAST = re.compile(
    r"\s*,?\s*(?<!\w)(?:nhưng mà|nhưng|tuy nhiên|tuy vậy|tuy thế|mặc dù|but|however|although|though)(?!\w)\s*,?\s*",
    re.IGNORECASE,
)

_SOFT_SPLIT = re.compile(r"\s*,\s*|\s+(?:và|and)\s+", re.IGNORECASE)


def _word_count(s: str) -> int:
    return len(re.findall(r"\w+", s))


def split_clauses(text: str) -> list[Clause]:
    """Tách văn bản thành các mệnh đề nhỏ để phân tích cảm xúc theo khía cạnh.

    1. Tách câu theo dấu kết thúc câu / xuống dòng / chấm phẩy.
    2. Trong mỗi câu, tách tại từ nối đối lập ("nhưng", "tuy nhiên", "but"...).
    3. Tách tiếp tại dấu phẩy / "và" / "and"; các mảnh này đánh dấu ``inherit=True``
       (có thể thừa hưởng khía cạnh của mảnh liền trước, vd. "Giá đắt, không đáng tiền").
    4. Mảnh quá ngắn (< 2 từ) được gộp vào mảnh trước.
    """
    text = normalize_text(text)
    clauses: list[Clause] = []
    if not text:
        return clauses

    for s_idx, sentence in enumerate(p for p in _SENT_SPLIT.split(text) if p and p.strip()):
        for part in _CONTRAST.split(sentence):
            part = part.strip(" ,.!?…\"'()")
            if not part:
                continue
            pieces = [p.strip(" ,.!?…\"'()") for p in _SOFT_SPLIT.split(part)]
            pieces = [p for p in pieces if p]
            first_of_part = True
            local: list[Clause] = []
            for piece in pieces:
                if local and _word_count(piece) < 2:
                    local[-1].text += ", " + piece
                    continue
                local.append(Clause(piece, s_idx, inherit=not first_of_part))
                first_of_part = False
            clauses.extend(local)
    return [c for c in clauses if _word_count(c.text) >= 1]


def split_sentences(text: str) -> list[str]:
    """Tách câu đơn giản (dùng cho phát hiện chủ đề)."""
    text = normalize_text(text)
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
