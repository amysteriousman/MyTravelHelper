"""Cấu hình trung tâm của MyTravelHelper.

Mọi thứ "dữ liệu" (tên mô hình, danh sách khía cạnh / ý định / chủ đề, từ khóa)
đều nằm ở đây để dễ chỉnh sửa mà không phải đụng vào logic.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. Mô hình Hugging Face (đều miễn phí, chạy cục bộ trên CPU)
# --------------------------------------------------------------------------- #
SENTIMENT_MODEL_ID = "tabularisai/multilingual-sentiment-analysis"
ZEROSHOT_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL_ID = "Davlan/xlm-roberta-base-wikiann-ner"

# Thông tin giới thiệu mô hình (dùng cho notebook và tab "Giới thiệu mô hình").
# Kích thước là số xấp xỉ; notebook sẽ truy vấn số liệu thật bằng huggingface_hub.
MODEL_CARDS = [
    {
        "key": "sentiment",
        "name": SENTIMENT_MODEL_ID,
        "task": "Text Classification (phân tích cảm xúc, 5 mức)",
        "languages": "23 ngôn ngữ, gồm tiếng Việt và tiếng Anh",
        "size": "≈135M tham số (DistilBERT multilingual), ≈0.5 GB",
        "reason": (
            "Nhỏ, nhanh trên CPU; hỗ trợ tiếng Việt (khác với nhiều model sentiment "
            "chỉ có tiếng Anh); đầu ra 5 mức (rất tiêu cực → rất tích cực)."
        ),
        "used_for": "Cảm xúc tổng thể của bài đánh giá (5 mức) và chế độ phân tích hàng loạt tốc độ cao",
    },
    {
        "key": "zeroshot",
        "name": ZEROSHOT_MODEL_ID,
        "task": "Zero-Shot Classification (NLI đa ngôn ngữ)",
        "languages": "100 ngôn ngữ (tinh chỉnh NLI trên 27 ngôn ngữ, có tiếng Việt)",
        "size": "≈280M tham số (mDeBERTa-v3-base), ≈1.1 GB",
        "reason": (
            "Model gợi ý trong đề bài; không cần dữ liệu huấn luyện, chỉ cần đổi danh sách "
            "nhãn → dùng chung cho phân loại ý định, phát hiện chủ đề và khía cạnh."
        ),
        "used_for": "Phân loại ý định, phát hiện chủ đề, cảm xúc mệnh đề ngắn và phát hiện khía cạnh",
    },
    {
        "key": "ner",
        "name": NER_MODEL_ID,
        "task": "Token Classification (NER: PER / ORG / LOC)",
        "languages": "20 ngôn ngữ (WikiANN), gồm tiếng Việt và tiếng Anh",
        "size": "≈280M tham số (XLM-RoBERTa-base), ≈1.1 GB",
        "reason": (
            "Model NER nhỏ hiếm hoi có tiếng Việt; kết hợp thêm luật (regex) cho ngày, "
            "ngân sách, số người... và từ điển địa danh."
        ),
        "used_for": "Trích xuất địa điểm / người / tổ chức từ yêu cầu của khách",
    },
]


# --------------------------------------------------------------------------- #
# 2. Chọn kiểu số (dtype) theo môi trường để tiết kiệm RAM
# --------------------------------------------------------------------------- #
def running_on_streamlit_cloud() -> bool:
    """Nhận biết tương đối Streamlit Community Cloud (app được mount ở /mount/src)."""
    if os.getenv("MTH_FORCE_CLOUD") == "1":
        return True
    return (
        Path(__file__).resolve().as_posix().startswith("/mount/src/")
        or Path.home().as_posix() in {"/home/appuser", "/home/adminuser"}
    )


def default_dtype_name() -> str:
    """float32 khi chạy máy cá nhân; bfloat16 trên Streamlit Cloud (RAM ~2.7 GB).

    Có thể ghi đè bằng biến môi trường ``MTH_DTYPE`` = ``float32`` | ``bfloat16``.
    """
    forced = os.getenv("MTH_DTYPE", "").strip().lower()
    if forced in {"float32", "bfloat16"}:
        return forced
    return "bfloat16" if running_on_streamlit_cloud() else "float32"


# --------------------------------------------------------------------------- #
# 3. Khía cạnh (Aspect-Based Sentiment Analysis)
# --------------------------------------------------------------------------- #
# keywords_vi: khớp nguyên từ; keywords_en: khớp nguyên từ + số nhiều (s/es) và các biến thể từ loại phổ biến
ASPECTS: dict[str, dict] = {
    "price": {
        "vi": "Giá cả",
        "icon": "💰",
        "zs": "price and value for money",
        "keywords_vi": [
            "giá", "giá cả", "chi phí", "đắt", "mắc", "rẻ", "tiền", "đáng tiền",
            "đáng đồng tiền", "phí", "giá trị", "hợp túi tiền", "chặt chém", "bóc lột",
        ],
        "keywords_en": [
            "price", "pricing", "cost", "costly", "expensive", "cheap", "cheaper", "cheapest",
            "afford", "affordable", "value", "overpriced", "money", "fee", "budget",
        ],
    },
    "service": {
        "vi": "Dịch vụ & nhân viên",
        "icon": "🤝",
        "zs": "staff and customer service",
        "keywords_vi": [
            "nhân viên", "phục vụ", "dịch vụ", "lễ tân", "tiếp đón", "thái độ",
            "hướng dẫn viên", "quản lý", "chủ nhà", "check-in", "check in", "bảo vệ",
            "hỗ trợ", "chu đáo",
        ],
        "keywords_en": [
            "staff", "service", "reception", "receptionist", "host", "waiter",
            "waitress", "manager", "employee", "guide", "check-in", "helpful", "unhelpful",
        ],
    },
    "room": {
        "vi": "Phòng ốc",
        "icon": "🛏️",
        "zs": "the room, bed and bathroom",
        "keywords_vi": [
            "phòng", "giường", "nệm", "gối", "chăn", "điều hòa", "điều hoà", "máy lạnh",
            "nhà vệ sinh", "toilet", "phòng tắm", "ban công", "cách âm", "nội thất", "rèm",
        ],
        "keywords_en": [
            "room", "bed", "bedroom", "mattress", "pillow", "bathroom", "shower", "balcony",
            "balconies", "aircon", "air conditioning", "soundproof", "soundproofing", "suite",
        ],
    },
    "food": {
        "vi": "Ẩm thực",
        "icon": "🍜",
        "zs": "food and drinks",
        "keywords_vi": [
            "đồ ăn", "thức ăn", "món", "món ăn", "ăn", "ăn sáng", "bữa sáng", "bữa",
            "buffet", "nhà hàng", "ẩm thực", "đồ uống", "uống", "cà phê", "cafe",
            "hải sản", "ngon", "dở", "phở", "bún",
        ],
        "keywords_en": [
            "food", "breakfast", "dinner", "lunch", "meal", "buffet", "restaurant", "dish",
            "drink", "coffee", "taste", "tasty", "delicious", "cuisine", "menu", "seafood",
        ],
    },
    "location": {
        "vi": "Vị trí & cảnh quan",
        "icon": "📍",
        "zs": "location, surroundings and view",
        "keywords_vi": [
            "vị trí", "địa điểm", "gần", "xa", "trung tâm", "đi bộ", "view", "cảnh",
            "tầm nhìn", "view biển", "biển", "bãi biển", "di chuyển", "khu vực", "xung quanh",
        ],
        "keywords_en": [
            "location", "near", "nearby", "close to", "far", "central", "centrally",
            "walking distance", "view", "scenery", "beach", "surrounding", "neighborhood", "neighbourhood",
        ],
    },
    "cleanliness": {
        "vi": "Vệ sinh",
        "icon": "🧼",
        "zs": "cleanliness and hygiene",
        "keywords_vi": [
            "sạch", "sạch sẽ", "vệ sinh", "bẩn", "dơ", "mùi", "gián", "chuột", "mốc",
            "hôi", "bụi", "ẩm mốc", "côn trùng", "muỗi", "kiến",
        ],
        "keywords_en": [
            "clean", "cleaned", "cleaning", "cleanliness", "dirty", "hygiene", "hygienic",
            "smell", "smelly", "stain", "stained", "dust", "dusty", "mold", "moldy",
            "mould", "mouldy", "cockroach", "bug", "filthy", "spotless",
        ],
    },
    "amenities": {
        "vi": "Tiện nghi",
        "icon": "🏊",
        "zs": "facilities and amenities such as pool, wifi or gym",
        "keywords_vi": [
            "hồ bơi", "bể bơi", "wifi", "wi-fi", "gym", "phòng gym", "spa", "thang máy",
            "bãi đỗ xe", "đỗ xe", "tiện nghi", "tiện ích", "đưa đón", "máy giặt", "sân chơi",
            "internet", "mạng",
        ],
        "keywords_en": [
            "pool", "wifi", "wi-fi", "gym", "spa", "elevator", "lift", "parking",
            "amenities", "amenity", "facilities", "facility", "shuttle", "laundry",
        ],
    },
}

# --------------------------------------------------------------------------- #
# 4. Ý định của khách (Intent Classification)
# --------------------------------------------------------------------------- #
# Kết hợp (hybrid): điểm zero-shot NLI (cụm danh từ "phrase" đặt vào INTENT_TEMPLATE)
# + điểm từ khóa (keywords). Thí nghiệm cho thấy NLI thuần dễ nhầm sang "tham quan" /
# "lịch trình" khi câu có địa danh hoặc ngày tháng; từ khóa giúp sửa các trường hợp này.
INTENT_TEMPLATE = "This message is about {}."
INTENT_KEYWORD_WEIGHT = 0.6  # trọng số của từ khóa khi có ít nhất một từ khóa khớp

INTENTS: dict[str, dict] = {
    "search_hotel": {
        "vi": "Tìm khách sạn / chỗ ở",
        "icon": "🏨",
        "phrase": "finding a hotel or accommodation",
        "keywords_vi": ["khách sạn", "nhà nghỉ", "homestay", "resort", "villa", "chỗ ở", "phòng nghỉ", "nơi ở", "căn hộ"],
        "keywords_en": ["hotel", "hostel", "accommodation", "place to stay", "places to stay", "airbnb", "guesthouse", "lodging"],
    },
    "book_transport": {
        "vi": "Đặt vé / phương tiện",
        "icon": "✈️",
        "phrase": "booking a flight, train or bus ticket",
        "keywords_vi": ["vé máy bay", "vé tàu", "vé xe", "chuyến bay", "máy bay", "đặt vé", "mua vé", "thuê xe", "xe khách", "đưa đón sân bay"],
        "keywords_en": ["flight", "ticket", "taxi", "car rental", "airport transfer", "airline"],
    },
    "find_restaurant": {
        "vi": "Tìm nhà hàng / món ăn",
        "icon": "🍽️",
        "phrase": "finding a restaurant or food",
        "keywords_vi": ["quán ăn", "nhà hàng", "món ăn", "ăn gì", "ăn ở đâu", "đặc sản", "quán cà phê", "ăn vặt", "quán nhậu", "món ngon"],
        "keywords_en": ["restaurant", "cafe", "street food", "where to eat", "seafood", "pho", "dishes", "eat", "eating", "eatery", "eateries"],
    },
    "find_attraction": {
        "vi": "Tìm điểm tham quan",
        "icon": "🏞️",
        "phrase": "tourist attractions and places to visit",
        "keywords_vi": [
            "tham quan", "địa điểm", "đi đâu chơi", "chơi ở đâu", "điểm đến", "danh lam",
            "check-in", "chụp ảnh", "chụp hình", "sống ảo", "ngắm cảnh", "có gì chơi", "có gì hay",
        ],
        "keywords_en": [
            "attraction", "sightseeing", "place to visit", "places to visit", "place to go", "places to go",
            "where to go", "things to do", "landmark", "see in", "take photo", "take picture",
            "photo spot", "must-see", "scenic",
        ],
    },
    "plan_itinerary": {
        "vi": "Lập lịch trình",
        "icon": "🗺️",
        "phrase": "planning a travel itinerary",
        "keywords_vi": ["lịch trình", "kế hoạch", "lên kế hoạch", "gợi ý lịch"],
        "keywords_en": ["itinerary", "itineraries", "plan a trip", "plan my trip", "planning a trip", "schedule for"],
    },
    "ask_weather": {
        "vi": "Hỏi thời tiết",
        "icon": "🌦️",
        "phrase": "the weather",
        "keywords_vi": ["thời tiết", "nhiệt độ", "có mưa", "có nắng", "dự báo", "bão", "mưa không", "nắng không"],
        "keywords_en": ["weather", "temperature", "forecast", "climate", "rain", "rainy", "raining", "typhoon"],
    },
    "ask_price": {
        "vi": "Hỏi giá / ngân sách",
        "icon": "💰",
        "phrase": "how much something costs",
        "keywords_vi": ["bao nhiêu tiền", "giá bao nhiêu", "hỏi giá", "giá vé", "giá phòng", "giá tour", "báo giá", "chi phí là", "tốn bao nhiêu", "mất bao nhiêu"],
        "keywords_en": ["how much", "cost of", "price of"],
        "keyword_boost": 1.5,
    },
    "modify_cancel": {
        "vi": "Hủy / đổi đặt chỗ",
        "icon": "🔁",
        "phrase": "cancelling or changing a booking",
        "keywords_vi": ["hủy", "huỷ", "hủy phòng", "hủy vé", "đổi", "đổi vé", "đổi phòng", "đổi lịch", "dời", "dời lịch", "hoãn", "hoàn tiền", "thay đổi"],
        "keywords_en": [
            "cancel", "cancelling", "canceling", "cancelled", "canceled",
            "change my", "changing my", "reschedule", "rescheduling", "refund", "postpone", "modify", "modifying",
        ],
        "keyword_boost": 2.0,  # động từ hủy/đổi thể hiện ý định rõ hơn danh từ (vé, phòng...)
    },
    "ask_travel_info": {
        "vi": "Hỏi thông tin du lịch",
        "icon": "ℹ️",
        "phrase": "visa, safety and practical travel information",
        "keywords_vi": ["visa", "hộ chiếu", "giấy tờ", "giờ mở cửa", "tiêm chủng", "cần chuẩn bị", "lưu ý", "cần mang", "thủ tục"],
        "keywords_en": ["visa", "passport", "documents", "document", "opening hours", "travel tips", "vaccination", "customs"],
    },
    "other": {
        "vi": "Khác / không liên quan du lịch",
        "icon": "❔",
        "phrase": "something unrelated to travel",
        "keywords_vi": [],
        "keywords_en": [],
    },
}

# --------------------------------------------------------------------------- #
# 5. Chủ đề của bài đánh giá (Topic Detection)
# --------------------------------------------------------------------------- #
# Điểm chủ đề của một mệnh đề = trộn softmax zero-shot (đơn nhãn, "zs") với từ khóa.
# Thí nghiệm: zero-shot ĐA NHÃN cho điểm ≈1.0 cho gần như mọi chủ đề nên không phân biệt được.
TOPIC_TEMPLATE = "This review is about {}."
TOPIC_KEYWORD_WEIGHT = 0.5

TOPICS: dict[str, dict] = {
    "accommodation": {
        "vi": "Chỗ ở", "icon": "🏨", "zs": "hotel accommodation and rooms",
        "keywords_vi": ["khách sạn", "phòng", "giường", "resort", "homestay", "villa", "chỗ ở", "nơi ở", "điều hòa", "điều hoà", "máy lạnh", "nhà vệ sinh"],
        "keywords_en": ["hotel", "room", "bed", "hostel", "stay", "stayed", "staying", "bathroom", "accommodation"],
    },
    "food": {
        "vi": "Ẩm thực", "icon": "🍜", "zs": "food and drinks",
        "keywords_vi": ["ăn", "uống", "món", "đồ ăn", "thức ăn", "bữa", "nhà hàng", "ẩm thực", "cà phê", "buffet", "ngon", "hải sản", "đặc sản"],
        "keywords_en": ["food", "breakfast", "dinner", "lunch", "meal", "restaurant", "drink", "taste", "tasty", "delicious", "cuisine", "coffee"],
    },
    "transport": {
        "vi": "Di chuyển", "icon": "🚌", "zs": "transportation and getting around",
        "keywords_vi": ["xe", "đi lại", "di chuyển", "taxi", "grab", "sân bay", "tàu", "máy bay", "chuyến bay", "xe buýt", "đưa đón", "kẹt xe"],
        "keywords_en": ["bus", "flight", "airport", "train", "shuttle", "traffic", "taxi", "transport", "transportation"],
    },
    "attractions": {
        "vi": "Điểm tham quan", "icon": "🏛️", "zs": "tourist attractions and sightseeing",
        "keywords_vi": ["tham quan", "điểm đến", "di tích", "bảo tàng", "chùa", "tour", "thắng cảnh", "vé vào cửa", "hang động", "vịnh"],
        "keywords_en": ["attraction", "sightseeing", "museum", "temple", "tour", "tourist", "tourism", "landmark", "sights"],
    },
    "staff_service": {
        "vi": "Nhân viên & dịch vụ", "icon": "🤝", "zs": "staff and customer service",
        "keywords_vi": ["nhân viên", "phục vụ", "dịch vụ", "lễ tân", "hướng dẫn viên", "thái độ", "chủ nhà", "quản lý", "hỗ trợ"],
        "keywords_en": ["staff", "service", "reception", "receptionist", "guide", "host", "manager", "helpful", "unhelpful", "rude"],
    },
    "price": {
        "vi": "Giá cả", "icon": "💰", "zs": "price and value for money",
        "keywords_vi": ["giá", "đắt", "mắc", "rẻ", "chi phí", "tiền", "đáng tiền", "chặt chém"],
        "keywords_en": ["price", "pricing", "expensive", "cheap", "cheaper", "cost", "costly", "value", "overpriced", "money", "afford", "affordable"],
    },
    "cleanliness": {
        "vi": "Vệ sinh", "icon": "🧼", "zs": "cleanliness and hygiene",
        "keywords_vi": ["sạch", "bẩn", "vệ sinh", "dơ", "mùi", "mốc", "gián", "côn trùng", "hôi"],
        "keywords_en": ["clean", "cleaned", "cleaning", "cleanliness", "dirty", "hygiene", "hygienic", "smell", "smelly", "mold", "moldy", "mould", "mouldy", "cockroach", "spotless", "filthy"],
    },
    "nature": {
        "vi": "Thiên nhiên & cảnh quan", "icon": "🌅", "zs": "nature, beaches and scenery",
        "keywords_vi": ["biển", "bãi biển", "núi", "rừng", "thiên nhiên", "cảnh", "phong cảnh", "view", "hồ", "thác", "hoàng hôn", "bình minh"],
        "keywords_en": ["beach", "sea", "mountain", "scenery", "nature", "lake", "sunset", "sunrise", "view", "landscape"],
    },
    "shopping": {
        "vi": "Mua sắm", "icon": "🛍️", "zs": "shopping and souvenirs",
        "keywords_vi": ["mua sắm", "chợ", "quà lưu niệm", "cửa hàng", "mua quà", "trung tâm thương mại"],
        "keywords_en": ["shopping", "market", "souvenir", "mall", "shop", "store"],
    },
    "entertainment": {
        "vi": "Giải trí & hoạt động", "icon": "🎉", "zs": "entertainment, nightlife and activities",
        "keywords_vi": ["giải trí", "vui chơi", "quán bar", "hoạt động", "lặn", "biểu diễn", "trò chơi", "tiệc"],
        "keywords_en": ["entertainment", "activity", "activities", "nightlife", "party", "parties", "club", "show", "diving", "bar"],
    },
    "safety": {
        "vi": "An toàn", "icon": "🛡️", "zs": "safety and security",
        "keywords_vi": ["an toàn", "an ninh", "trộm", "cướp", "lừa đảo", "móc túi", "nguy hiểm"],
        "keywords_en": ["safe", "safety", "unsafe", "scam", "theft", "security", "dangerous", "robbery", "robberies"],
    },
    "weather": {
        "vi": "Thời tiết", "icon": "🌦️", "zs": "weather",
        "keywords_vi": ["thời tiết", "mưa", "nắng", "nóng", "lạnh", "gió", "bão", "oi bức", "sương mù"],
        "keywords_en": ["weather", "rain", "rainy", "raining", "hot", "cold", "sunny", "humid", "humidity", "storm", "stormy", "windy"],
    },
    "crowd_noise": {
        "vi": "Đông đúc & tiếng ồn", "icon": "🔊", "zs": "crowds and noise",
        "keywords_vi": ["đông", "đông đúc", "ồn", "ồn ào", "chen chúc", "tiếng ồn", "chật chội", "xếp hàng"],
        "keywords_en": ["crowded", "crowd", "noise", "noisy", "busy", "queue", "queuing", "packed", "loud"],
    },
}

# --------------------------------------------------------------------------- #
# 5b. Cảm xúc mệnh đề bằng NLI (zero-shot) – dùng cho phân tích theo khía cạnh
# --------------------------------------------------------------------------- #
# Thí nghiệm trên 30 câu/mệnh đề gán nhãn tay: NLI đúng 30/30, trong khi mô hình sentiment
# riêng chỉ đúng 22/30 và sai nhiều với mệnh đề ngắn (vd. "The room was spotless" → tiêu cực).
SENTIMENT_NLI_HYPOTHESES = {
    "positive": "This is a positive comment.",
    "negative": "This is a negative complaint.",
    "neutral": "This is a neutral comment.",
}

# --------------------------------------------------------------------------- #
# 6. Mẫu câu thử nghiệm (dùng cho app + notebook)
# --------------------------------------------------------------------------- #
SAMPLE_REVIEWS = [
    "Khách sạn nằm ngay trung tâm, đi bộ ra biển chỉ 5 phút. Phòng rộng và sạch sẽ, nhân viên rất thân thiện. "
    "Tuy nhiên bữa sáng khá dở và giá phòng hơi đắt so với chất lượng.",
    "The room was spotless and the staff were incredibly helpful, but the breakfast was bland and the "
    "wifi kept dropping. Great location near the beach though.",
    "Tour Hạ Long rất tuyệt vời, cảnh đẹp, hướng dẫn viên nhiệt tình. Đồ ăn trên tàu ngon nhưng đông người quá, "
    "hơi ồn ào. Giá hợp lý.",
    "Nhà vệ sinh bẩn, phòng có mùi ẩm mốc và điều hòa kêu rất to. Nhân viên lễ tân thiếu thân thiện. "
    "Sẽ không quay lại.",
]

SAMPLE_REQUESTS = [
    "Tôi muốn tìm khách sạn 4 sao gần biển ở Đà Nẵng cho 2 người lớn và 1 trẻ em, từ ngày 20/12 trong 3 ngày 2 đêm, "
    "ngân sách khoảng 5 triệu.",
    "Book me a flight from Hanoi to Phu Quoc next Friday for 2 people under $300.",
    "Gợi ý giúp mình lịch trình 4 ngày 3 đêm ở Đà Lạt cho cặp đôi vào tháng 1.",
    "Thời tiết Sapa cuối tuần này thế nào?",
    "Mình muốn hủy phòng đã đặt ở Hội An vào ngày mai.",
]
