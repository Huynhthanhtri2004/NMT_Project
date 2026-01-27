# 🧠 NMT Project - Neural Machine Translation

Hệ thống dịch máy thần kinh cho cặp ngôn ngữ **English ↔ Vietnamese**

## 📋 Yêu cầu

- Python 3.8+
- Các thư viện trong `requirements.txt`

## 🚀 Cài đặt

```bash
pip install -r requirements.txt
```

## 💻 Chạy ứng dụng

### Cách 1: Chạy trực tiếp trên Visual Studio Code
```bash
python main.py
```

### Cách 2: Chạy GUI trực tiếp
```bash
python nmt_gui.py
```


## 🎯 Tính năng

- ✅ Dịch English → Vietnamese (sử dụng VinAI model)
- ✅ Dịch Vietnamese → English (sử dụng Helsinki NLP model)
- ✅ Giao diện GUI hiện đại với CustomTkinter
- ✅ Translation history
- ✅ Character counter (không tính khoảng trắng)
- ✅ Hỗ trợ gõ tiếng Việt có dấu

## 📊 Dataset

- **TED2020 English-Vietnamese**: 322,781 cặp câu
- Tự động chia: Train (80%), Val (10%), Test (10%)

## 🔧 Cấu trúc dự án

```
NMT_Project/
├── main.py                 # Entry point
├── nmt_gui.py              # GUI interface
├── nmt_translator.py       # Translation engine
├── data_manager.py         # Dataset management
├── model_evaluator.py      # Model evaluation
└── data/                   # Dataset files
```


## 📝 License

Xem file LICENSE trong thư mục data/raw/en-vi.txt/


