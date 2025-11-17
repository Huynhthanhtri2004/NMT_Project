# -*- coding: utf-8 -*-
"""
NMT Project - Neural Machine Translation
English ↔ Vietnamese Translation System

File này là entry point chính của ứng dụng, chịu trách nhiệm:
- Cấu hình encoding UTF-8 cho Windows
- Kiểm tra dependencies
- Khởi tạo thư mục cần thiết
- Khởi động GUI application
"""
import os
import sys

# ============================================================================
# CẤU HÌNH ENCODING UTF-8 CHO WINDOWS
# ============================================================================
# Trên Windows, cần cấu hình encoding UTF-8 để hiển thị và xử lý tiếng Việt đúng
# Nếu không có cấu hình này, các ký tự tiếng Việt có thể bị lỗi hiển thị
if sys.platform == 'win32':
    import locale
    # Thiết lập biến môi trường để Python sử dụng UTF-8
    os.environ['PYTHONIOENCODING'] = 'utf-8'  # Cho input/output
    os.environ['PYTHONUTF8'] = '1'  # Bật UTF-8 mode
    try:
        # Thiết lập locale mặc định của hệ thống
        locale.setlocale(locale.LC_ALL, '')
    except:
        # Nếu không thể set locale, bỏ qua (không ảnh hưởng chức năng chính)
        pass

from nmt_gui import NMTGUI


def check_dependencies():
    """
    Kiểm tra các thư viện cần thiết đã được cài đặt chưa
    
    Returns:
        bool: True nếu tất cả dependencies đã có, False nếu thiếu
    
    Kiểm tra các thư viện quan trọng:
    - torch: Framework deep learning
    - transformers: Thư viện Hugging Face cho NLP models
    - customtkinter: GUI framework
    - pandas: Xử lý dữ liệu
    """
    try:
        # Thử import các thư viện quan trọng
        import torch
        import transformers
        import customtkinter
        import pandas
        return True  # Tất cả đã được cài đặt
    except ImportError as e:
        # Nếu thiếu thư viện nào đó, in thông báo lỗi
        print(f"❌ Missing dependency: {e}")
        print("📦 Please install dependencies: pip install -r requirements.txt")
        return False


def initialize_application():
    """
    Khởi tạo ứng dụng: kiểm tra dependencies và tạo thư mục cần thiết
    
    Returns:
        bool: True nếu khởi tạo thành công, False nếu có lỗi
    
    Quy trình:
    1. Kiểm tra dependencies
    2. Tạo các thư mục cần thiết cho dự án
    """
    print("🚀 Initializing NMT Project...")

    # Bước 1: Kiểm tra dependencies
    # Nếu thiếu thư viện, dừng lại và báo lỗi
    if not check_dependencies():
        return False

    # Bước 2: Tạo các thư mục cần thiết
    # Các thư mục này sẽ chứa dữ liệu, models, và assets
    required_dirs = [
        'data/raw',        # Dữ liệu thô (dataset gốc)
        'data/processed',  # Dữ liệu đã xử lý (train/val/test splits)
        'models',          # Lưu trữ models đã train (nếu có)
        'assets'           # Tài nguyên như icons, images
    ]
    
    # Tạo từng thư mục nếu chưa tồn tại
    for dir_path in required_dirs:
        os.makedirs(dir_path, exist_ok=True)  # exist_ok=True: không báo lỗi nếu đã tồn tại
        print(f"✅ Directory ready: {dir_path}")

    return True


def main():
    """
    Hàm chính của ứng dụng - Entry point
    
    Quy trình thực thi:
    1. In banner chào mừng
    2. Khởi tạo ứng dụng (kiểm tra dependencies, tạo thư mục)
    3. Khởi động GUI application
    4. Xử lý các exception (Ctrl+C, lỗi khác)
    """
    # In banner chào mừng
    print("=" * 60)
    print("🧠 NMT PROJECT - NEURAL MACHINE TRANSLATION")
    print("English ↔ Vietnamese Translation System")
    print("=" * 60)
    print()

    try:
        # Bước 1: Khởi tạo ứng dụng
        # Kiểm tra dependencies và tạo thư mục cần thiết
        if not initialize_application():
            print("❌ Initialization failed. Please check dependencies.")
            return  # Dừng chương trình nếu khởi tạo thất bại

        print()
        print("🎨 Starting GUI Application...")
        print("   Please wait while models are loading...")
        print()

        # Bước 2: Khởi động GUI
        # Tạo instance của NMTGUI và chạy ứng dụng
        # Lưu ý: Việc load models sẽ mất một chút thời gian lần đầu
        app = NMTGUI()
        app.run()  # Bắt đầu event loop của GUI

    except KeyboardInterrupt:
        # Xử lý khi user nhấn Ctrl+C để dừng ứng dụng
        print("\n👋 Application interrupted by user")
    except Exception as e:
        # Xử lý các lỗi không mong đợi khác
        print(f"❌ Application error: {e}")
        import traceback
        traceback.print_exc()  # In stack trace để debug


# ============================================================================
# ENTRY POINT
# ============================================================================
# Chỉ chạy hàm main() khi file này được execute trực tiếp
# (không chạy khi được import như một module)
if __name__ == "__main__":
    main()
