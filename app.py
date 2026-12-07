"""MyTravelHelper – giao diện Streamlit.

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from mytravelhelper import config
from mytravelhelper.aspects import analyze_review, review_analysis_to_rows
from mytravelhelper.entities import ENTITY_LABELS_VI, extract_entities, summarize_slots
from mytravelhelper.intents import classify_intent
from mytravelhelper.models import (
    dir_size_mb,
    hf_cache_dir,
    load_ner_pipeline,
    load_sentiment_pipeline,
    load_zeroshot_pipeline,
    process_memory_mb,
)
from mytravelhelper.sentiment import sentiment_icon, sentiment_label_vi
from mytravelhelper.topics import detect_topics

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")


# --------------------------------------------------------------------------- #
# Nạp mô hình – mỗi mô hình chỉ nạp MỘT lần cho mọi phiên (st.cache_resource)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Đang tải mô hình cảm xúc (lần đầu có thể mất vài phút)...")
def get_sentiment_pipe():
    return load_sentiment_pipeline()


@st.cache_resource(show_spinner="Đang tải mô hình zero-shot (lần đầu có thể mất vài phút)...")
def get_zeroshot_pipe():
    return load_zeroshot_pipeline()


@st.cache_resource(show_spinner="Đang tải mô hình NER (lần đầu có thể mất vài phút)...")
def get_ner_pipe():
    return load_ner_pipeline()


# --------------------------------------------------------------------------- #
# Hiển thị
# --------------------------------------------------------------------------- #
SENTIMENT_COLOR = {"positive": "green", "negative": "red", "neutral": "gray", "mixed": "orange"}
ENTITY_COLORS = {
    "LOC": "#fde68a", "PER": "#fbcfe8", "ORG": "#ddd6fe", "DATE": "#bfdbfe", "DURATION": "#a5f3fc",
    "MONEY": "#bbf7d0", "PEOPLE": "#fed7aa", "STARS": "#fef08a", "COMPANION": "#e9d5ff",
}
PLACEHOLDER = "— Chọn một mẫu có sẵn —"


def sentiment_badge(label: str) -> str:
    return f":{SENTIMENT_COLOR.get(label, 'gray')}[{sentiment_icon(label)} **{sentiment_label_vi(label)}**]"


def horizontal_score_chart(labels: list[str], scores: list[float], x_title: str) -> None:
    df = pd.DataFrame({"Nhãn": labels, x_title: scores})
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X(f"{x_title}:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Nhãn:N", sort=labels, axis=alt.Axis(labelLimit=260, title=None)),
            tooltip=["Nhãn:N", alt.Tooltip(f"{x_title}:Q", format=".3f")],
        )
        .properties(height=max(220, 28 * len(labels)))
    )
    st.altair_chart(chart, use_container_width=True)


def highlight_entities_html(text: str, entities) -> str:
    """Tô màu thực thể trong câu (đã escape HTML để an toàn)."""
    parts, cursor = [], 0
    for e in sorted(entities, key=lambda x: x.start):
        parts.append(html.escape(text[cursor:e.start]))
        color = ENTITY_COLORS.get(e.label, "#e5e7eb")
        label = html.escape(ENTITY_LABELS_VI.get(e.label, e.label))
        parts.append(
            f'<mark style="background:{color};padding:2px 6px;border-radius:6px;color:#111">'
            f'{html.escape(text[e.start:e.end])} <sub style="font-size:0.65em">{label}</sub></mark>'
        )
        cursor = e.end
    parts.append(html.escape(text[cursor:]))
    return '<div style="line-height:2.2;font-size:1.05rem">' + "".join(parts) + "</div>"


def sample_picker(samples: list[str], text_key: str, result_key: str | None = None) -> None:
    pick_key = f"{text_key}__pick"

    def _on_pick():
        value = st.session_state[pick_key]
        if value != PLACEHOLDER:
            st.session_state[text_key] = value
            st.session_state[pick_key] = PLACEHOLDER
            if result_key:
                st.session_state.pop(result_key, None)

    st.selectbox(
        "Mẫu thử nhanh",
        [PLACEHOLDER] + samples,
        key=pick_key,
        on_change=_on_pick,
        format_func=lambda s: s if len(s) <= 90 else s[:87] + "...",
    )


def build_understanding(intent_vi: str, slots: dict, intent_key: str = "") -> str:
    bits = [f"Mình hiểu bạn đang muốn **{intent_vi.lower()}**"]
    if "Điểm đi" in slots:
        bits.append(f"từ **{slots['Điểm đi']}**")
        if "Điểm đến" in slots:
            bits.append(f"đến **{slots['Điểm đến']}**")
    elif "Điểm đến" in slots:
        prep = "đến" if intent_key == "book_transport" else "tại/đến"
        bits.append(f"{prep} **{slots['Điểm đến']}**")
    for key, prefix in (("Thời gian", "vào"), ("Thời lượng", "trong"), ("Số người", "cho"),
                        ("Hạng sao", "hạng"), ("Ngân sách", "ngân sách")):
        if key in slots:
            bits.append(f"{prefix} **{', '.join(slots[key])}**")
    return " ".join(bits) + "."


# --------------------------------------------------------------------------- #
# Tab 1: phân tích đánh giá
# --------------------------------------------------------------------------- #
def render_review_result(res: dict, topic_threshold: float) -> None:
    analysis = res["analysis"]
    st.subheader("1️⃣ Cảm xúc tổng thể")
    c1, c2, c3 = st.columns(3)
    c1.markdown(sentiment_badge(analysis.overall.label))
    c2.metric("Điểm cảm xúc (−1 → +1)", f"{analysis.overall.score:+.2f}")
    c3.metric("Nhãn chi tiết của mô hình", analysis.overall.fine_label,
              f"độ tin cậy {analysis.overall.fine_confidence:.0%}", delta_color="off")

    st.subheader("2️⃣ Cảm xúc theo khía cạnh (Aspect-Based)")
    if not analysis.aspects:
        st.info("Không phát hiện khía cạnh cụ thể (giá, dịch vụ, phòng, ăn uống...) trong văn bản.")
    else:
        items = list(analysis.aspects.values())
        for start in range(0, len(items), 4):
            cols = st.columns(4)
            for col, item in zip(cols, items[start:start + 4]):
                spec = config.ASPECTS[item.aspect]
                with col.container(border=True):
                    st.markdown(f"**{spec['icon']} {spec['vi']}**")
                    st.markdown(sentiment_badge(item.label))
                    st.caption(f"Điểm TB {item.score:+.2f} · {len(item.mentions)} lần nhắc")
                    for m in item.mentions:
                        st.caption(f"› “{m.text}”")
    with st.expander("Chi tiết từng mệnh đề"):
        st.dataframe(
            pd.DataFrame(review_analysis_to_rows(analysis, vietnamese=True)),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("3️⃣ Chủ đề được nhắc đến")
    everything = res["topics_all"]
    chosen = [t for t in everything if t.score >= topic_threshold][: res["top_k"]] or everything[:1]
    st.markdown("  ".join(f"`{t.icon} {t.name_vi} ({t.score:.0%})`" for t in chosen))
    if not any(t.score >= topic_threshold for t in everything):
        st.caption("Không chủ đề nào vượt ngưỡng; hiển thị chủ đề gần nhất.")
    horizontal_score_chart([f"{t.icon} {t.name_vi}" for t in everything], [t.score for t in everything], "Điểm")
    with st.expander("Mệnh đề làm bằng chứng cho từng chủ đề"):
        st.dataframe(
            pd.DataFrame([{"Chủ đề": f"{t.icon} {t.name_vi}", "Điểm": round(t.score, 3), "Mệnh đề": t.evidence}
                          for t in chosen]),
            hide_index=True,
            use_container_width=True,
        )


def tab_review() -> None:
    st.markdown("Nhập một bài đánh giá du lịch (tiếng Việt hoặc tiếng Anh) để phân tích cảm xúc, khía cạnh và chủ đề.")
    st.session_state.setdefault("review_text", config.SAMPLE_REVIEWS[0])
    sample_picker(config.SAMPLE_REVIEWS, "review_text", result_key="review_result")
    text = st.text_area("Bài đánh giá", key="review_text", height=150)
    with st.expander("Tùy chọn nâng cao"):
        use_zs = st.checkbox(
            "Dùng zero-shot NLI cho cảm xúc mệnh đề ngắn & đoán khía cạnh khi không có từ khóa",
            value=True,
            key="rv_use_zs",
        )
        zs_thr = st.slider("Ngưỡng zero-shot cho khía cạnh", 0.5, 0.95, 0.7, 0.05, key="rv_zs_thr")
        topic_thr = st.slider("Ngưỡng hiển thị chủ đề", 0.25, 0.95, 0.5, 0.05, key="rv_topic_thr")
        top_k = st.slider("Số chủ đề tối đa", 1, 8, 6, key="rv_topk")
    if st.button("🔍 Phân tích đánh giá", type="primary", key="rv_btn"):
        if not text.strip():
            st.session_state.pop("review_result", None)
            st.warning("Vui lòng nhập nội dung đánh giá.")
        else:
            with st.spinner("Đang phân tích..."):
                sent_pipe = get_sentiment_pipe()
                zs_pipe = get_zeroshot_pipe()
                analysis = analyze_review(sent_pipe, zs_pipe, text, use_zero_shot=use_zs, zero_shot_threshold=zs_thr)
                _, topics_all = detect_topics(zs_pipe, text)
            st.session_state["review_result"] = {
                "text": text.strip(),
                "analysis": analysis,
                "topics_all": topics_all,
                "top_k": top_k,
            }
    if "review_result" in st.session_state and st.session_state["review_result"].get("text") == text.strip():
        res = dict(st.session_state["review_result"], top_k=top_k)
        render_review_result(res, topic_thr)


# --------------------------------------------------------------------------- #
# Tab 2: yêu cầu của khách
# --------------------------------------------------------------------------- #
def render_request_result(res: dict) -> None:
    intent, entities, text = res["intent"], res["entities"], res["text"]
    slots = summarize_slots(text, entities)
    if intent.top.intent == "other":
        st.info("Yêu cầu này có vẻ không liên quan trực tiếp đến du lịch (hoặc chưa rõ ý định cụ thể).")
    else:
        st.success(build_understanding(intent.top.name_vi, slots, intent.top.intent))
    st.subheader("1️⃣ Ý định")
    c1, c2 = st.columns([1, 2])
    c1.metric("Ý định dự đoán", f"{intent.top.icon} {intent.top.name_vi}", f"{intent.top.score:.0%}", delta_color="off")
    if not intent.confident:
        c1.warning("Độ tin cậy thấp – yêu cầu có thể mơ hồ hoặc không liên quan đến du lịch.")
    with c2:
        horizontal_score_chart(
            [f"{s.icon} {s.name_vi}" for s in intent.ranking],
            [s.score for s in intent.ranking],
            "Xác suất",
        )
    st.subheader("2️⃣ Thực thể")
    if entities:
        st.markdown(highlight_entities_html(text, entities), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([e.as_dict() for e in entities]), hide_index=True, use_container_width=True)
    else:
        st.info("Không tìm thấy thực thể nào trong yêu cầu.")
    st.subheader("3️⃣ Thông tin đã nhận diện (slot)")
    if intent.top.intent == "other" and not intent.confident:
        st.caption("Yêu cầu không thuộc phạm vi tư vấn du lịch nên không trích xuất thông tin đặt chỗ.")
    elif slots:
        st.dataframe(
            pd.DataFrame({
                "Thông tin": list(slots),
                "Giá trị": [", ".join(v) if isinstance(v, list) else v for v in slots.values()],
            }),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("Chưa nhận diện được thông tin nào.")


def tab_request() -> None:
    st.markdown("Nhập yêu cầu của khách (ví dụ: tìm khách sạn, đặt vé, hỏi thời tiết...) để nhận diện ý định và trích xuất thực thể.")
    st.session_state.setdefault("request_text", config.SAMPLE_REQUESTS[0])
    sample_picker(config.SAMPLE_REQUESTS, "request_text", result_key="request_result")
    text = st.text_area("Yêu cầu của khách", key="request_text", height=100)
    with st.expander("Tùy chọn nâng cao"):
        conf_thr = st.slider("Ngưỡng tin cậy cho ý định", 0.1, 0.9, 0.35, 0.05, key="rq_conf")
        ner_thr = st.slider("Ngưỡng tin cậy cho NER", 0.3, 0.95, 0.6, 0.05, key="rq_ner")
    if st.button("🧭 Phân tích yêu cầu", type="primary", key="rq_btn"):
        if not text.strip():
            st.session_state.pop("request_result", None)
            st.warning("Vui lòng nhập yêu cầu.")
        else:
            with st.spinner("Đang phân tích..."):
                zs_pipe = get_zeroshot_pipe()
                ner_pipe = get_ner_pipe()
                intent = classify_intent(zs_pipe, text, conf_thr)
                entities = extract_entities(ner_pipe, text, ner_thr)
            st.session_state["request_result"] = {"intent": intent, "entities": entities, "text": text}
    if "request_result" in st.session_state and st.session_state["request_result"].get("text", "").strip() == text.strip():
        render_request_result(st.session_state["request_result"])


# --------------------------------------------------------------------------- #
# Tab 3: phân tích hàng loạt (tính năng mở rộng)
# --------------------------------------------------------------------------- #
MAX_BATCH = 30


def _read_reviews(raw_text: str, upload) -> list[str]:
    if upload is not None:
        try:
            df = pd.read_csv(upload)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Không đọc được file CSV: {exc}")
            return []
        col = next((c for c in df.columns if str(c).lower() in {"review", "text", "content", "comment", "đánh giá"}), None)
        if col is None:
            col = next((c for c in df.columns if df[c].dtype == object), None)
        if col is None:
            st.error("File CSV cần có một cột văn bản (ví dụ tên cột: review).")
            return []
        return [str(v).strip() for v in df[col].dropna() if str(v).strip()]
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def tab_batch() -> None:
    st.markdown(f"Phân tích nhiều bài đánh giá cùng lúc (tối đa **{MAX_BATCH}** bài) và xem điểm trung bình theo khía cạnh.")
    raw = st.text_area("Mỗi dòng là một bài đánh giá", value="\n".join(config.SAMPLE_REVIEWS), height=180, key="batch_text")
    upload = st.file_uploader("…hoặc tải lên file CSV (cột `review`)", type=["csv"], key="batch_upload")
    use_zs = st.checkbox("Dùng zero-shot NLI cho mệnh đề ngắn & đoán khía cạnh (chính xác hơn nhưng chậm hơn)",
                         value=True, key="batch_zs")
    if st.button("📊 Phân tích hàng loạt", type="primary", key="batch_btn"):
        reviews = _read_reviews(raw, upload)
        if not reviews:
            st.warning("Không có bài đánh giá nào để phân tích.")
            return
        if len(reviews) > MAX_BATCH:
            st.info(f"Chỉ phân tích {MAX_BATCH} bài đầu tiên (giới hạn để tiết kiệm tài nguyên).")
            reviews = reviews[:MAX_BATCH]
        sent_pipe = get_sentiment_pipe()
        zs_pipe = get_zeroshot_pipe() if use_zs else None
        progress, rows = st.progress(0.0), []
        for i, review in enumerate(reviews, 1):
            a = analyze_review(sent_pipe, zs_pipe, review, use_zero_shot=use_zs)
            row = {"#": i, "Đánh giá": review if len(review) <= 80 else review[:77] + "...",
                   "Cảm xúc chung": sentiment_label_vi(a.overall.label), "Điểm chung": round(a.overall.score, 2)}
            for key, spec in config.ASPECTS.items():
                row[spec["vi"]] = round(a.aspects[key].score, 2) if key in a.aspects else None
            rows.append(row)
            progress.progress(i / len(reviews))
        progress.empty()
        st.session_state["batch_df"] = pd.DataFrame(rows)
    df = st.session_state.get("batch_df")
    if df is not None:
        st.dataframe(df, hide_index=True, use_container_width=True)
        aspect_cols = [spec["vi"] for spec in config.ASPECTS.values()]
        means = df[aspect_cols].mean(numeric_only=True).dropna()
        if not means.empty:
            st.markdown("**Điểm cảm xúc trung bình theo khía cạnh** (−1 rất tiêu cực → +1 rất tích cực)")
            st.bar_chart(means.rename("Điểm trung bình"))
        st.download_button("⬇️ Tải kết quả (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="mytravelhelper_batch.csv", mime="text/csv")


# --------------------------------------------------------------------------- #
# Tab 4: giới thiệu mô hình
# --------------------------------------------------------------------------- #
def tab_about() -> None:
    st.markdown("Tất cả mô hình đều **miễn phí**, tải từ Hugging Face Hub và chạy **cục bộ trên CPU** (không cần Access Token).")
    st.dataframe(
        pd.DataFrame(
            [{"Mô hình": m["name"], "Tác vụ": m["task"], "Ngôn ngữ": m["languages"], "Kích thước": m["size"],
              "Dùng cho": m["used_for"], "Lý do chọn": m["reason"]} for m in config.MODEL_CARDS]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.markdown(
        f"- Kiểu số đang dùng: **{config.default_dtype_name()}** "
        f"({'Streamlit Cloud – tiết kiệm RAM' if config.running_on_streamlit_cloud() else 'máy cục bộ'})\n"
        f"- Thư mục cache mô hình: `{hf_cache_dir()}` (≈ {dir_size_mb(hf_cache_dir()):,.0f} MB)\n"
        f"- Mô hình chỉ được tải khi dùng tính năng tương ứng và được giữ lại bằng `@st.cache_resource`."
    )
    mem = process_memory_mb()
    if mem is not None:
        st.metric("RAM tiến trình hiện tại", f"{mem:,.0f} MB")


def main() -> None:
    st.title("🧳 MyTravelHelper")
    st.caption("Trợ lý du lịch: phân tích đánh giá & hiểu yêu cầu của khách bằng các mô hình Hugging Face chạy cục bộ.")
    t1, t2, t3, t4 = st.tabs(["📝 Phân tích đánh giá", "🧭 Hiểu yêu cầu của khách", "📊 Phân tích hàng loạt", "ℹ️ Mô hình"])
    with t1:
        tab_review()
    with t2:
        tab_request()
    with t3:
        tab_batch()
    with t4:
        tab_about()


main()
