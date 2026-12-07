# 🧳 MyTravelHelper

Trợ lý du lịch phân tích văn bản bằng **mô hình Hugging Face miễn phí chạy cục bộ** (thư viện `transformers`, CPU)
với giao diện **Streamlit**. Không cần mua credit, không cần Access Token.

🌐 **Ứng dụng đã triển khai (Streamlit Community Cloud):** https://mytravelapper-dqvd3y8mgkwusmbtebfhxt.streamlit.app/

## Chức năng

| Tab | Mô tả | Mô hình |
|---|---|---|
| 📝 Phân tích đánh giá | Cảm xúc tổng thể, **cảm xúc theo khía cạnh** (giá, dịch vụ, phòng, ăn uống, vị trí, vệ sinh, tiện nghi), **chủ đề** | sentiment + zero-shot + từ khóa |
| 🧭 Hiểu yêu cầu của khách | **Phân loại ý định** (lai zero-shot + từ khóa) + **trích xuất thực thể** (địa điểm, ngày, thời lượng, ngân sách, số người, hạng sao...) | zero-shot + NER + luật |
| 📊 Phân tích hàng loạt | Nhiều đánh giá / CSV, điểm trung bình theo khía cạnh, tải kết quả CSV | sentiment (+ zero-shot) |
| ℹ️ Mô hình | Thông tin mô hình, cache, RAM | – |

Mô hình sử dụng (tiếng Việt + tiếng Anh):

* `tabularisai/multilingual-sentiment-analysis` – cảm xúc 5 mức, ≈135M tham số
* `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` – zero-shot đa ngôn ngữ, ≈280M
* `Davlan/xlm-roberta-base-wikiann-ner` – NER (có tiếng Việt), ≈280M

## Cấu trúc

```
MyTravelHelper/
├── MyTravelHelper.ipynb      # notebook trình bày toàn bộ quá trình
├── app.py                    # giao diện Streamlit
├── requirements.txt          # thư viện cần cài (torch bản CPU, transformers, streamlit...)
├── mytravelhelper/           # các module Python
│   ├── config.py             # tên mô hình, khía cạnh / ý định / chủ đề, từ khóa
│   ├── models.py             # nạp pipeline (không phụ thuộc Streamlit)
│   ├── text_utils.py         # chuẩn hóa, bỏ dấu, tách mệnh đề
│   ├── sentiment.py          # cảm xúc tổng thể
│   ├── aspects.py            # cảm xúc theo khía cạnh
│   ├── intents.py            # phân loại ý định
│   ├── entities.py           # NER + từ điển địa danh + regex
│   ├── topics.py             # phát hiện chủ đề
│   └── zeroshot.py           # tiện ích zero-shot dùng chung
└── tests/test_core.py        # unit test chạy offline
```

## Chạy trên máy

```bash
python -m venv .venv && .venv\Scripts\activate        # (tùy chọn)
pip install -r requirements.txt
streamlit run app.py
```

Lần đầu dùng mỗi tính năng, mô hình được tải về `~/.cache/huggingface` (≈2.7 GB cho cả ba mô hình).
**Không nộp / không commit thư mục cache** – xem `.gitignore`.

Kiểm thử logic (không cần tải mô hình): `python -m pytest tests -q`

## Triển khai lên Streamlit Community Cloud (miễn phí)

1. Đẩy toàn bộ thư mục này lên một repository **GitHub** (không gồm cache mô hình).
2. Vào <https://share.streamlit.io> → *Create app* → chọn repo, nhánh, **Main file path = `app.py`**.
3. Bấm *Deploy*. Lần đầu khởi động sẽ cài `requirements.txt` và tải mô hình nên khá lâu.
4. Ghi đường link `https://<tên-app>.streamlit.app` vào mục 9 của notebook (đã ghi: xem đầu file).

Giới hạn RAM của Community Cloud ≈ 2.7 GB → trên Cloud ứng dụng tự động nạp mô hình ở dạng `bfloat16`
(giảm một nửa RAM) và chỉ nạp mô hình khi tính năng tương ứng được dùng. Có thể ép kiểu số bằng biến môi trường
`MTH_DTYPE=float32|bfloat16`.
