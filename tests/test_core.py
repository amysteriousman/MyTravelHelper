"""Unit test chạy offline (không tải mô hình) – dùng pipeline giả để kiểm tra logic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from mytravelhelper import config  # noqa: E402
from mytravelhelper.aspects import (  # noqa: E402
    analyze_review,
    find_aspects_by_keywords,
    review_analysis_to_rows,
)
from mytravelhelper.entities import (  # noqa: E402
    extract_entities,
    extract_gazetteer_entities,
    extract_model_entities,
    extract_rule_entities,
    summarize_slots,
)
from mytravelhelper.intents import classify_intent, find_intent_keywords  # noqa: E402
from mytravelhelper.sentiment import predict_sentiment, predict_sentiment_nli  # noqa: E402
from mytravelhelper.text_utils import fold_accents, normalize_text, split_clauses  # noqa: E402
from mytravelhelper.topics import detect_topics, find_topic_keywords  # noqa: E402


# ----------------------------- pipeline giả -------------------------------- #
POS_WORDS = ("đẹp", "sạch", "thân thiện", "ngon", "tuyệt", "rộng", "hợp lý", "great", "helpful", "spotless")
NEG_WORDS = ("dở", "đắt", "bẩn", "ồn", "kém", "tệ", "bland", "dropping", "mốc", "không đáng")


def fake_sentiment_pipe(texts, **_):
    out = []
    for t in texts:
        low = t.lower()
        pos = sum(w in low for w in POS_WORDS)
        neg = sum(w in low for w in NEG_WORDS)
        if pos > neg:
            probs = {"Very Negative": .02, "Negative": .03, "Neutral": .1, "Positive": .35, "Very Positive": .5}
        elif neg > pos:
            probs = {"Very Negative": .5, "Negative": .35, "Neutral": .1, "Positive": .03, "Very Positive": .02}
        else:
            probs = {"Very Negative": .05, "Negative": .1, "Neutral": .7, "Positive": .1, "Very Positive": .05}
        out.append([{"label": k, "score": v} for k, v in sorted(probs.items(), key=lambda kv: -kv[1])])
    return out


def make_fake_zeroshot(rules: dict[str, str]):
    """rules: từ khóa trong văn bản -> chuỗi con của nhãn được chấm điểm cao."""

    def pipe(texts, candidate_labels, hypothesis_template, multi_label, **_):
        res = []
        for t in texts:
            scores = []
            for lab in candidate_labels:
                hit = any(k in t.lower() and sub in lab for k, sub in rules.items())
                scores.append(0.95 if hit else 0.05)
            if not multi_label:
                total = sum(scores)
                scores = [s / total for s in scores]
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            res.append({"sequence": t, "labels": [candidate_labels[i] for i in order],
                        "scores": [scores[i] for i in order]})
        return res

    return pipe


# ------------------------------ text_utils --------------------------------- #
def test_fold_accents_keeps_length():
    s = normalize_text("Đà Nẵng – Hội An, Phú Quốc")
    assert len(fold_accents(s)) == len(s)
    assert fold_accents("Đà Nẵng") == "Da Nang"


def test_split_clauses_contrast_and_inherit():
    cl = split_clauses("Phòng sạch, nhân viên thân thiện nhưng giá đắt, không đáng tiền.")
    texts = [c.text for c in cl]
    assert texts == ["Phòng sạch", "nhân viên thân thiện", "giá đắt", "không đáng tiền"]
    assert [c.inherit for c in cl] == [False, True, False, True]


def test_split_clauses_english_and_short_fragment_merge():
    cl = split_clauses("The room was clean, great. But the food was bad.")
    assert [c.text for c in cl] == ["The room was clean, great", "the food was bad"]


def test_split_clauses_empty():
    assert split_clauses("   ") == []


# ------------------------------- aspects ----------------------------------- #
@pytest.mark.parametrize(
    "text,expected",
    [
        ("Giá hơi đắt", {"price"}),
        ("Nhân viên lễ tân rất nhiệt tình", {"service"}),
        ("The breakfast buffet was great", {"food"}),
        ("Hồ bơi và wifi tốt", {"amenities"}),
        ("Nhà vệ sinh bẩn", {"room", "cleanliness"}),
        ("Giá phòng hơi đắt so với chất lượng", {"price"}),  # 'giá phòng' là giá, không tính nhầm sang phòng ốc
        ("The room rate was overpriced", {"price"}),
        ("Hôm nay trời đẹp", set()),
        ("Cô giáo dạy tốt", set()),  # 'giáo' không được khớp với 'giá'
    ],
)
def test_keyword_aspects(text, expected):
    assert set(find_aspects_by_keywords(text)) == expected


def test_analyze_review_mixed_aspects_with_inherit():
    text = "Phòng sạch sẽ và rộng. Nhưng giá đắt, không đáng tiền. Bữa sáng dở."
    res = analyze_review(fake_sentiment_pipe, None, text)
    assert res.aspects["room"].label == "positive"
    assert res.aspects["cleanliness"].label == "positive"
    assert res.aspects["price"].label == "negative"
    assert res.aspects["food"].label == "negative"
    assert len(res.aspects["price"].mentions) == 2  # "giá đắt" + "không đáng tiền"


def test_analyze_review_zero_shot_fallback():
    zs = make_fake_zeroshot({"nhân sự": "staff"})
    res = analyze_review(fake_sentiment_pipe, zs, "Nhân sự ở đây rất tuyệt")
    assert res.aspects["service"].mentions[0].source == "zero-shot"
    res2 = analyze_review(fake_sentiment_pipe, zs, "Nhân sự ở đây rất tuyệt", use_zero_shot=False)
    assert res2.aspects == {}


def test_mixed_label():
    text = "Phòng đẹp. Phòng ồn và bẩn."
    res = analyze_review(fake_sentiment_pipe, None, text)
    assert res.aspects["room"].label == "mixed"


# ------------------------------ sentiment ---------------------------------- #
def test_predict_sentiment_groups_five_classes():
    out = predict_sentiment(fake_sentiment_pipe, ["Phòng đẹp", "Phòng bẩn", "ok"])
    assert [o.label for o in out] == ["positive", "negative", "neutral"]
    assert out[0].score == pytest.approx(0.85 - 0.05)
    assert out[0].fine_label == "Very Positive"
    assert predict_sentiment(fake_sentiment_pipe, []) == []


def test_predict_sentiment_nli_and_uniform_fallback():
    zs = make_fake_zeroshot({"spotless": "positive comment", "bland": "negative complaint"})
    out = predict_sentiment_nli(zs, ["The room was spotless", "The food was bland"])
    assert out is not None
    assert [o.label for o in out] == ["positive", "negative"]
    assert out[0].score > 0.7 and out[1].score < -0.7
    # Khi mock zero-shot cho phân phối đều 1/3, trả về None để fallback sang sentiment_pipe
    assert predict_sentiment_nli(make_fake_zeroshot({}), ["hello"]) is None


# ------------------------------- entities ---------------------------------- #
def labels(ents):
    return {(e.label, e.text.lower()) for e in ents}


def test_rule_entities_vietnamese_request():
    text = SAMPLE = config.SAMPLE_REQUESTS[0]
    ents = extract_rule_entities(text)
    got = labels(ents)
    assert ("STARS", "4 sao") in got
    assert ("PEOPLE", "2 người lớn") in got
    assert ("PEOPLE", "1 trẻ em") in got
    assert ("DATE", "ngày 20/12") in got
    assert ("DURATION", "3 ngày 2 đêm") in got
    assert ("MONEY", "5 triệu") in got
    money = next(e for e in ents if e.label == "MONEY")
    assert money.normalized == "5,000,000 VND"
    assert next(e for e in ents if e.label == "DURATION").normalized == "3 ngày 2 đêm"


def test_rule_entities_english_request():
    ents = extract_rule_entities(config.SAMPLE_REQUESTS[1])
    got = labels(ents)
    assert ("DATE", "next friday") in got
    assert ("PEOPLE", "2 people") in got
    assert ("MONEY", "$300") in got
    assert next(e for e in ents if e.label == "MONEY").normalized == "300 USD"


@pytest.mark.parametrize(
    "text,label,expected",
    [
        ("giá 2.000.000đ một đêm", "MONEY", "2.000.000đ"),
        ("khoảng 500k thôi", "MONEY", "500k"),
        ("từ 2-3 triệu", "MONEY", "2-3 triệu"),
        ("đi 3N2Đ", "DURATION", "3N2Đ"),
        ("ở 2 tháng", "DURATION", "2 tháng"),
        ("ngày 20 tháng 12", "DATE", "ngày 20 tháng 12"),
        ("vào tháng 12", "DATE", "tháng 12"),
        ("đi cuối tuần này", "DATE", "cuối tuần này"),
        ("thứ 7 này", "DATE", "thứ 7 này"),
        ("on December 20th", "DATE", "December 20th"),
        ("đi cặp đôi", "COMPANION", "cặp đôi"),
        ("năm người", "PEOPLE", "năm người"),
    ],
)
def test_rule_patterns(text, label, expected):
    assert (label, expected.lower()) in labels(extract_rule_entities(text))


def test_rules_do_not_confuse_ranges_with_dates():
    ents = extract_rule_entities("ngân sách 2-3 triệu")
    assert all(e.label != "DATE" for e in ents)
    ents = extract_rule_entities("ở 3 ngày 2 đêm")
    assert [e.label for e in ents] == ["DURATION"]


def test_gazetteer_accent_insensitive_and_offsets():
    text = "toi muon di da nang va Hội An, sau do ve sai gon"
    ents = extract_gazetteer_entities(text)
    assert [e.normalized for e in ents] == ["Đà Nẵng", "Hội An", "TP. Hồ Chí Minh"]
    for e in ents:
        assert text[e.start:e.end] == e.text


def test_model_entities_merge_and_threshold():
    text = "Tôi ở Đà Nẵng cùng Nguyễn Văn A"

    i_da, i_nang, i_per = text.index("Đà"), text.index("Nẵng"), text.index("Nguyễn")

    def fake_ner(_):
        return [
            {"entity_group": "LOC", "score": 0.9, "start": i_da, "end": i_da + 2},
            {"entity_group": "LOC", "score": 0.8, "start": i_nang, "end": i_nang + 4},  # gộp với "Đà"
            {"entity_group": "PER", "score": 0.95, "start": i_per, "end": len(text)},
            {"entity_group": "ORG", "score": 0.3, "start": 0, "end": 3},  # dưới ngưỡng
        ]

    ents = extract_model_entities(fake_ner, text)
    assert [(e.text, e.label) for e in ents] == [("Đà Nẵng", "LOC"), ("Nguyễn Văn A", "PER")]
    assert ents[0].score == pytest.approx(0.8)


def test_extract_entities_priority_and_slots():
    text = "Book a flight from Hanoi to Phu Quoc next Friday"

    def fake_ner(_):  # NER sai: gắn "Hanoi" là ORG; luật/từ điển phải thắng
        return [{"entity_group": "ORG", "score": 0.9, "start": 20, "end": 25}]

    ents = extract_entities(fake_ner, text)
    assert ("LOC", "hanoi") in labels(ents)
    assert not any(e.label == "ORG" for e in ents)
    slots = summarize_slots(text, ents)
    assert slots["Điểm đi"] == "Hà Nội"
    assert slots["Điểm đến"] == "Phú Quốc"
    assert slots["Thời gian"] == ["next Friday"]


# ---------------------------- intent / topics ------------------------------ #
def test_classify_intent_hybrid_and_abstention():
    zs = make_fake_zeroshot({"khách sạn": "hotel"})
    res = classify_intent(zs, "Tìm khách sạn ở Huế")
    assert res.top.intent == "search_hotel" and res.confident
    assert res.ranking[0].score >= res.ranking[-1].score

    # Động từ hủy/đổi (keyword_boost=2.0) thắng danh từ phương tiện (flight)
    res_cancel = classify_intent(make_fake_zeroshot({}), "Can I change my flight to next Monday?")
    assert res_cancel.top.intent == "modify_cancel" and res_cancel.confident
    assert find_intent_keywords("Can I change my flight to next Monday?")["modify_cancel"] > 1.0

    # Câu không có từ khóa du lịch và điểm NLI thấp → chuyển về "other", confident=False
    res_oos = classify_intent(make_fake_zeroshot({}), "xin chào")
    assert res_oos.top.intent == "other"
    assert not res_oos.confident


def test_detect_topics_hybrid_over_clauses():
    zs = make_fake_zeroshot({"ăn": "food", "giá": "price"})
    selected, everything = detect_topics(zs, "Đồ ăn ngon. Phòng ổn. Giá hợp lý.")
    assert {t.topic for t in selected} == {"food", "accommodation", "price"}
    assert len(everything) == len(config.TOPICS)
    food = next(t for t in selected if t.topic == "food")
    assert food.evidence == "Đồ ăn ngon"
    # 'giá phòng' chỉ kích hoạt từ khóa giá, không kích hoạt chỗ ở
    assert set(find_topic_keywords("giá phòng quá đắt")) == {"price"}


def test_detect_topics_fallback_when_nothing_above_threshold():
    selected, _ = detect_topics(make_fake_zeroshot({}), "Xin chào mọi người")
    assert len(selected) == 1


# --------------------- regression tests (UI QA bugs) ----------------------- #
@pytest.mark.parametrize(
    "text,expected",
    [
        ("The hotel room was very spacious and spotless", {"room", "cleanliness"}),
        ("The room made me feel at home, 500 feet away", {"room"}),
        ("This hostel is clean", {"cleanliness"}),
        ("The taxi fare was reasonable", set()),
        ("It was nearly midnight", set()),
        ("Cleanliness and spotless rooms", {"cleanliness", "room"}),
        ("Affordable prices and no hidden fees", {"price"}),
        ("Close to the beaches and nearby shops", {"location"}),
    ],
)
def test_english_aspect_keywords_do_not_match_unrelated_prefixes(text, expected):
    assert set(find_aspects_by_keywords(text)) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("The hotel room was great", {"accommodation"}),
        ("The shower was broken", set()),
        ("The restaurant was very busy", {"food", "crowd_noise"}),
        ("Well-trained staff", {"staff_service"}),
        ("The room was barely clean", {"accommodation", "cleanliness"}),
    ],
)
def test_english_topic_keywords_do_not_match_unrelated_prefixes(text, expected):
    assert set(find_topic_keywords(text)) == expected


def test_english_intent_keywords_do_not_hijack_photos_or_phone():
    kw_photos = find_intent_keywords("Best places to take photos in Hoi An next weekend")
    assert "find_restaurant" not in kw_photos
    assert "find_attraction" in kw_photos
    assert "find_restaurant" not in find_intent_keywords("What is the reception phone number?")
    assert "find_restaurant" in find_intent_keywords("Where to eat good pho in Hanoi?")


def test_classify_intent_does_not_force_other_when_nli_rejects_other():
    def travel_split_nli(texts, candidate_labels, **_):
        scores = []
        for lab in candidate_labels:
            if "unrelated to travel" in lab:
                scores.append(0.02)
            elif "tourist attractions" in lab:
                scores.append(0.31)
            elif "itinerary" in lab:
                scores.append(0.27)
            else:
                scores.append(0.40 / (len(candidate_labels) - 3))
        return [{"sequence": texts[0], "labels": list(candidate_labels), "scores": scores}]

    res = classify_intent(travel_split_nli, "Where would you recommend wandering around in Hue?")
    assert res.top.intent == "find_attraction"


def test_unaccented_vietnamese_intent_classification():
    res = classify_intent(
        make_fake_zeroshot({}),
        "cho minh hoi gia ve may bay tu sai gon di da lat cuoi tuan sau",
    )
    assert res.top.intent == "ask_price"
    assert res.confident
    assert find_intent_keywords("Bạn có mua không?") == {}


def test_unaccented_vietnamese_entities_and_origin_destination_slots():
    text = "cho minh hoi gia ve may bay tu sai gon di da lat cuoi tuan sau"
    ents = extract_entities(None, text)
    assert ("DATE", "cuoi tuan sau") in labels(ents)
    slots = summarize_slots(text, ents)
    assert slots["Điểm đi"] == "TP. Hồ Chí Minh"
    assert slots["Điểm đến"] == "Đà Lạt"
    assert slots["Thời gian"] == ["cuoi tuan sau"]

    text2 = "Đặt vé xe Sài Gòn đi Đà Lạt ngày mai"
    slots2 = summarize_slots(text2, extract_entities(None, text2))
    assert slots2["Điểm đi"] == "TP. Hồ Chí Minh"
    assert slots2["Điểm đến"] == "Đà Lạt"


def test_model_entities_ignores_all_lowercase_common_noun_hallucinations():
    text = "Giải giúp mình phương trình bậc hai x^2 - 5x + 6 = 0"
    span = "phương trình bậc hai"
    start = text.index(span)

    def fake_ner(_):
        return [{"entity_group": "ORG", "score": 0.93, "start": start, "end": start + len(span)}]

    assert extract_model_entities(fake_ner, text) == []


def test_review_analysis_to_rows_vietnamese_translation():
    res = analyze_review(fake_sentiment_pipe, None, "Phòng sạch nhưng bữa sáng dở.")
    rows_default = review_analysis_to_rows(res)
    assert rows_default[0]["Cảm xúc"] == "positive"
    assert rows_default[0]["Nguồn"] == "keyword"

    rows_vi = review_analysis_to_rows(res, vietnamese=True)
    assert rows_vi[0]["Cảm xúc"] == "Tích cực"
    assert rows_vi[1]["Cảm xúc"] == "Tiêu cực"
    assert rows_vi[0]["Nguồn"] == "Từ khóa"


