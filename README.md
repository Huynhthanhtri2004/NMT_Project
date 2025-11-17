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

### Cách 1: Chạy trực tiếp
```bash
python main.py
```

### Cách 2: Chạy GUI trực tiếp
```bash
python nmt_gui.py
```

### Cách 3: Chạy trong PyCharm

**QUAN TRỌNG:** Để gõ được tiếng Việt trong PyCharm, bạn cần:

1. **Cấu hình Run Configuration:**
   - Vào `Run` → `Edit Configurations...`
   - Trong phần `Environment variables`, thêm:
     ```
     PYTHONIOENCODING=utf-8
     PYTHONUTF8=1
     ```

2. **Hoặc sử dụng script:**
   ```bash
   run_pycharm.bat
   ```

3. **Đảm bảo bàn phím tiếng Việt đã bật:**
   - Unikey, Vietkey, hoặc Windows IME
   - Chế độ gõ: Telex hoặc VNI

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

## ⚠️ Lưu ý về gõ tiếng Việt

Nếu không gõ được dấu tiếng Việt trong PyCharm:

1. **Thêm environment variables trong Run Configuration:**
   - `PYTHONIOENCODING=utf-8`
   - `PYTHONUTF8=1`

2. **Hoặc chạy bằng script:**
   ```bash
   run_pycharm.bat
   ```

3. **Kiểm tra bàn phím tiếng Việt:**
   - Đảm bảo Unikey/Vietkey đã bật
   - Chế độ gõ đúng (Telex/VNI)

## 📝 License

Xem file LICENSE trong thư mục data/raw/en-vi.txt/

