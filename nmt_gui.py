"""
NMT GUI - Giao diện người dùng cho Neural Machine Translation

File này chứa class NMTGUI - giao diện đồ họa của ứng dụng.
Chịu trách nhiệm:
- Tạo và quản lý GUI components
- Xử lý user input và hiển thị kết quả
- Quản lý translation history
- Xử lý threading để không block UI khi dịch
- Hỗ trợ gõ tiếng Việt có dấu
"""
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
from nmt_translator import NMTTranslator
import threading
from datetime import datetime
import sys


class NMTGUI:
    """
    Graphical User Interface for Neural Machine Translation
    English ↔ Vietnamese
    
    Class này quản lý toàn bộ giao diện người dùng:
    - Input/output text areas
    - Language direction selection
    - Translation history
    - Control buttons
    - Status bar
    """

    def __init__(self):
        """
        Khởi tạo NMTGUI
        
        Quy trình:
        1. Tạo translator instance (sẽ load models)
        2. Khởi tạo translation history
        3. Setup GUI components
        """
        # Khởi tạo translator
        # Lưu ý: Việc load models có thể mất vài giây lần đầu
        self.translator = NMTTranslator(use_stable_model=True)

        # Translation history: Lưu lịch sử các lần dịch
        self.history = []          # List các dictionary chứa thông tin dịch
        self.max_history = 50      # Giới hạn tối đa 50 lần dịch (tránh tốn memory)

        # Setup GUI: Tạo tất cả components
        self.setup_gui()

    def setup_gui(self):
        """Setup the main GUI"""
        if sys.platform == 'win32':
            try:
                import os
                import locale
                os.environ['PYTHONIOENCODING'] = 'utf-8'
                locale.setlocale(locale.LC_ALL, '')
            except:
                pass
        
        # Configure customtkinter
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        # Create main window
        self.root = ctk.CTk()
        self.root.title("NMT Project - Neural Machine Translation")
        self.root.geometry("1000x800")
        self.root.minsize(900, 700)
        
        # Cấu hình encoding cho tkinter root window
        if sys.platform == 'win32':
            try:
                # Cấu hình encoding UTF-8 cho tkinter
                self.root.tk.call('encoding', 'system', 'utf-8')
            except:
                pass

        # Create main frame
        self.main_frame = ctk.CTkFrame(self.root)
        self.main_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Setup all GUI components
        self.create_header()
        self.create_input_section()
        self.create_output_section()
        self.create_controls()
        self.create_history_section()
        self.create_status_bar()

    def create_header(self):
        """Create application header"""
        header_frame = ctk.CTkFrame(self.main_frame, corner_radius=10)
        header_frame.pack(fill="x", pady=(0, 20))

        # Title
        title_label = ctk.CTkLabel(
            header_frame,
            text="🧠 Neural Machine Translation",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.pack(pady=15)

        # Subtitle
        subtitle_label = ctk.CTkLabel(
            header_frame,
            text="English ↔ Vietnamese",
            font=ctk.CTkFont(size=14)
        )
        subtitle_label.pack(pady=(0, 15))

        # Model info
        # model_info = self.translator.get_model_info()
        # info_text = f"Model: {model_info['current_model']} | Device: {model_info['device']}"
        # info_label = ctk.CTkLabel(
        #     header_frame,
        #     text=info_text,
        #     font=ctk.CTkFont(size=12),
        #     text_color="gray"
        # )
        # info_label.pack(pady=(0, 10))

    def create_input_section(self):
        """Create input section with language selection"""
        input_frame = ctk.CTkFrame(self.main_frame)
        input_frame.pack(fill="x", pady=(0, 15))

        # Language selection
        lang_frame = ctk.CTkFrame(input_frame)
        lang_frame.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(lang_frame, text="Translation Direction:",
                     font=ctk.CTkFont(weight="bold")).pack(side="left")

        self.direction_var = tk.StringVar(value="en2vi")

        # Language buttons
        button_frame = ctk.CTkFrame(lang_frame)
        button_frame.pack(side="left", padx=(20, 0))

        self.en2vi_btn = ctk.CTkButton(
            button_frame,
            text="English → Vietnamese",
            command=lambda: self.set_direction("en2vi"),
            width=180,
            fg_color="#2b5b84" if self.direction_var.get() == "en2vi" else "#3b8ed0"
        )
        self.en2vi_btn.pack(side="left", padx=(0, 10))

        self.vi2en_btn = ctk.CTkButton(
            button_frame,
            text="Vietnamese → English",
            command=lambda: self.set_direction("vi2en"),
            width=180,
            fg_color="#2b5b84" if self.direction_var.get() == "vi2en" else "#3b8ed0"
        )
        self.vi2en_btn.pack(side="left")

        # Input text area
        input_text_frame = ctk.CTkFrame(input_frame)
        input_text_frame.pack(fill="x", padx=10, pady=(0, 10))

        ctk.CTkLabel(input_text_frame, text="Input Text:",
                     font=ctk.CTkFont(weight="bold")).pack(anchor="w")

        # Sử dụng tkinter Text widget để hỗ trợ IME cho tiếng Việt
        is_dark = ctk.get_appearance_mode() == "Dark"
        bg_color = "#2b2b2b" if is_dark else "#ffffff"
        fg_color = "#ffffff" if is_dark else "#000000"
        
        text_container = tk.Frame(input_text_frame, bg=bg_color)
        text_container.pack(fill="both", expand=True, pady=(5, 0))
        
        scrollbar = tk.Scrollbar(text_container, bg=bg_color, troughcolor=bg_color)
        scrollbar.pack(side="right", fill="y")
        self.input_text = tk.Text(
            text_container,
            height=5,
            font=("Segoe UI", 12),
            wrap="word",
            yscrollcommand=scrollbar.set,
            bg=bg_color,
            fg=fg_color,
            insertbackground=fg_color,
            relief="flat",
            borderwidth=1,
            highlightthickness=1,
            highlightbackground="#3b8ed0",
            padx=10,
            pady=10,
            selectbackground="#3b8ed0"
        )
        self.input_text.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.input_text.yview)
        
        # Cấu hình Unicode cho Windows
        if sys.platform == 'win32':
            try:
                self.root.tk.call('encoding', 'system', 'utf-8')
            except:
                pass
        
        self.input_text.insert("1.0", "Enter text to translate...")
        
        # Character count
        count_frame = ctk.CTkFrame(input_text_frame)
        count_frame.pack(fill="x", pady=(5, 0))

        self.input_count_label = ctk.CTkLabel(count_frame, text="Characters: 0")
        self.input_count_label.pack(side="left")

        self.clear_input_btn = ctk.CTkButton(
            count_frame,
            text="Clear",
            command=self.clear_input,
            width=60,
            height=25
        )
        self.clear_input_btn.pack(side="right")

        # Bind text change event
        self.input_text.bind("<KeyRelease>", self.update_input_count)

    def create_output_section(self):
        """Create output section"""
        output_frame = ctk.CTkFrame(self.main_frame)
        output_frame.pack(fill="x", pady=(0, 15))

        output_header_frame = ctk.CTkFrame(output_frame)
        output_header_frame.pack(fill="x", padx=10, pady=(10, 5))

        ctk.CTkLabel(output_header_frame, text="Translation Result:",
                     font=ctk.CTkFont(weight="bold")).pack(side="left")

        # Translation info
        self.translation_info_label = ctk.CTkLabel(
            output_header_frame,
            text="Ready to translate...",
            text_color="gray"
        )
        self.translation_info_label.pack(side="right")

        # Output text area
        self.output_text = ctk.CTkTextbox(
            output_frame,
            height=120,
            font=ctk.CTkFont(size=12),
            wrap="word",
            state="disabled"
        )
        self.output_text.pack(fill="x", padx=10, pady=(0, 10))

    def create_controls(self):
        """Create control buttons"""
        control_frame = ctk.CTkFrame(self.main_frame)
        control_frame.pack(fill="x", pady=(0, 15))

        # Left side buttons
        left_frame = ctk.CTkFrame(control_frame, fg_color="transparent")
        left_frame.pack(side="left", padx=10, pady=10)

        # Translate button
        self.translate_btn = ctk.CTkButton(
            left_frame,
            text="🚀 Translate",
            command=self.start_translation,
            font=ctk.CTkFont(weight="bold", size=14),
            height=45,
            width=150,
            fg_color="#2b5b84",
            hover_color="#1a3d5c"
        )
        self.translate_btn.pack(side="left", padx=(0, 10))

        # Right side buttons
        right_frame = ctk.CTkFrame(control_frame, fg_color="transparent")
        right_frame.pack(side="right", padx=10, pady=10)

        # Copy button
        self.copy_btn = ctk.CTkButton(
            right_frame,
            text="📋 Copy",
            command=self.copy_result,
            height=35,
            width=100
        )
        self.copy_btn.pack(side="right", padx=(10, 0))

        # Clear all button
        self.clear_all_btn = ctk.CTkButton(
            right_frame,
            text="🗑️ Clear All",
            command=self.clear_all,
            height=35,
            width=100
        )
        self.clear_all_btn.pack(side="right")

    def create_history_section(self):
        """Create translation history section"""
        history_frame = ctk.CTkFrame(self.main_frame)
        history_frame.pack(fill="both", expand=True, pady=(0, 15))

        # History header
        history_header = ctk.CTkFrame(history_frame)
        history_header.pack(fill="x", padx=10, pady=10)

        ctk.CTkLabel(history_header, text="Translation History",
                     font=ctk.CTkFont(weight="bold")).pack(side="left")

        self.clear_history_btn = ctk.CTkButton(
            history_header,
            text="Clear History",
            command=self.clear_history,
            width=100,
            height=25
        )
        self.clear_history_btn.pack(side="right")

        # History listbox
        self.history_listbox = tk.Listbox(
            history_frame,
            font=("Arial", 10),
            bg="#2b2b2b" if ctk.get_appearance_mode() == "Dark" else "#ffffff",
            fg="white" if ctk.get_appearance_mode() == "Dark" else "black",
            selectbackground="#3b8ed0",
            relief="flat",
            height=8
        )

        # Add scrollbar to history
        history_scrollbar = ctk.CTkScrollbar(history_frame, command=self.history_listbox.yview)
        self.history_listbox.configure(yscrollcommand=history_scrollbar.set)

        self.history_listbox.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=(0, 10))
        history_scrollbar.pack(side="right", fill="y", padx=(0, 10), pady=(0, 10))

        # Bind double-click to load history item
        self.history_listbox.bind("<Double-Button-1>", self.load_history_item)

    def create_status_bar(self):
        """Create status bar"""
        self.status_var = tk.StringVar(value="Ready - Model: Helsinki-NLP/opus-mt")

        status_frame = ctk.CTkFrame(self.main_frame, height=25)
        status_frame.pack(fill="x", pady=(0, 5))
        status_frame.pack_propagate(False)

        status_label = ctk.CTkLabel(
            status_frame,
            textvariable=self.status_var,
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        status_label.pack(side="left", padx=10)

    def set_direction(self, direction):
        """Set translation direction"""
        self.direction_var.set(direction)

        # Update button colors
        self.en2vi_btn.configure(fg_color="#2b5b84" if direction == "en2vi" else "#3b8ed0")
        self.vi2en_btn.configure(fg_color="#2b5b84" if direction == "vi2en" else "#3b8ed0")

        # Update placeholder text
        self.input_text.delete("1.0", "end")
        if direction == "en2vi":
            self.input_text.insert("1.0", "Enter English text here...")
        else:
            self.input_text.insert("1.0", "Nhập văn bản tiếng Việt ở đây...")

        self.update_input_count()

    def update_input_count(self, event=None):
        """Update input character count (không tính khoảng trắng)"""
        text = self.input_text.get("1.0", "end-1c")
        # Loại bỏ khoảng trắng và đếm ký tự
        text_no_spaces = text.replace(" ", "").replace("\n", "").replace("\t", "")
        char_count = len(text_no_spaces)
        total_count = len(text)
        
        # Hiển thị cả hai: ký tự không tính khoảng trắng và tổng số
        if char_count != total_count:
            self.input_count_label.configure(text=f"Characters: {char_count}")
        else:
            self.input_count_label.configure(text=f"Characters: {char_count}")

    def clear_input(self):
        """Clear input text"""
        self.input_text.delete("1.0", "end")
        self.update_input_count()

    def start_translation(self):
        """
        Bắt đầu quá trình dịch thuật trong thread riêng
        
        Quy trình:
        1. Lấy text từ input area
        2. Validate input (không rỗng, không phải placeholder)
        3. Disable button và hiển thị trạng thái "Translating..."
        4. Chạy translation trong thread riêng (không block UI)
        
        Lưu ý quan trọng về threading:
        - Translation có thể mất vài giây (đặc biệt lần đầu)
        - Nếu chạy trong main thread, UI sẽ bị đơ (freeze)
        - Thread riêng giúp UI vẫn responsive trong khi dịch
        - daemon=True: Thread tự động dừng khi app đóng
        """
        # Lấy text từ input area
        # "1.0" = dòng 1, ký tự 0 (đầu file)
        # "end-1c" = cuối file trừ 1 ký tự (bỏ ký tự xuống dòng cuối)
        input_text = self.input_text.get("1.0", "end-1c").strip()

        # ============================================================
        # VALIDATE INPUT
        # ============================================================
        # Kiểm tra xem có phải placeholder text không
        placeholders = ["Enter text to translate...", "Enter English text here...",
                        "Nhập văn bản tiếng Việt ở đây..."]
        if input_text in placeholders:
            messagebox.showwarning("Warning", "Please enter some text to translate.")
            return

        # Kiểm tra text có rỗng không
        if not input_text:
            messagebox.showwarning("Warning", "Please enter some text to translate.")
            return

        # ============================================================
        # CẬP NHẬT UI TRẠNG THÁI
        # ============================================================
        # Disable button để tránh user click nhiều lần
        self.translate_btn.configure(state="disabled", text="Translating...")
        self.translation_info_label.configure(text="Processing translation...")
        self.status_var.set("Translating...")

        # ============================================================
        # CHẠY TRANSLATION TRONG THREAD RIÊNG
        # ============================================================
        # threading.Thread: Tạo thread mới
        # target: Hàm sẽ chạy trong thread này
        # args: Tham số truyền vào hàm
        # daemon=True: Thread sẽ tự động dừng khi main thread dừng
        thread = threading.Thread(target=self.perform_translation, args=(input_text,))
        thread.daemon = True
        thread.start()  # Bắt đầu thread

    def perform_translation(self, text):
        """
        Thực hiện dịch thuật (chạy trong thread riêng)
        
        Args:
            text: Văn bản cần dịch
        
        Quy trình:
        1. Xác định hướng dịch (en→vi hoặc vi→en)
        2. Gọi translator để dịch
        3. Lưu vào history
        4. Cập nhật GUI trong main thread (thread-safe)
        
        Lưu ý quan trọng về thread-safe:
        - Hàm này chạy trong background thread
        - KHÔNG được trực tiếp update GUI từ thread này
        - Phải dùng root.after(0, ...) để schedule update trong main thread
        - root.after(0, func, args): Chạy func trong main thread ngay khi có thể
        """
        try:
            # Lấy hướng dịch từ UI
            direction = self.direction_var.get()

            # ============================================================
            # THỰC HIỆN DỊCH THUẬT
            # ============================================================
            if direction == "en2vi":
                result, processing_time, info = self.translator.translate_en_to_vi(text)
            else:
                result, processing_time, info = self.translator.translate_vi_to_en(text)

            # ============================================================
            # LƯU VÀO HISTORY
            # ============================================================
            # Tạo history item với thông tin đầy đủ
            history_item = {
                'timestamp': datetime.now().strftime("%H:%M:%S"),  # Thời gian dịch
                'input': text[:100] + "..." if len(text) > 100 else text,      # Input (rút gọn để hiển thị)
                'output': result[:100] + "..." if len(result) > 100 else result, # Output (rút gọn)
                'direction': direction,                              # Hướng dịch
                'time': f"{processing_time:.2f}s",                  # Thời gian xử lý
                'full_input': text,                                  # Input đầy đủ (để load lại)
                'full_output': result                                # Output đầy đủ (để load lại)
            }
            # Thêm vào đầu list (mới nhất ở trên)
            self.history.insert(0, history_item)

            # Giới hạn kích thước history (tránh tốn memory)
            if len(self.history) > self.max_history:
                self.history.pop()  # Xóa item cũ nhất (cuối list)

            # ============================================================
            # CẬP NHẬT GUI TRONG MAIN THREAD (THREAD-SAFE)
            # ============================================================
            # root.after(0, ...): Schedule function để chạy trong main thread
            # Số 0 = chạy ngay khi main thread rảnh
            # Đây là cách an toàn để update GUI từ background thread
            self.root.after(0, self.display_result, result, processing_time, info)
            self.root.after(0, self.update_history_display)

        except Exception as e:
            # Xử lý lỗi: Cũng phải update GUI trong main thread
            error_msg = f"Translation error: {str(e)}"
            self.root.after(0, self.display_error, error_msg)

    def display_result(self, result, processing_time, info):
        """Display translation result"""
        # Enable output text for writing
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("1.0", result)
        self.output_text.configure(state="disabled")

        # Update info
        info_text = f"Translated in {processing_time:.2f}s | Model: {info.get('model', 'N/A')}"
        self.translation_info_label.configure(text=info_text)

        # Re-enable translate button
        self.translate_btn.configure(state="normal", text="🚀 Translate")
        self.status_var.set(f"Ready - Last translation: {processing_time:.2f}s")

    def display_error(self, error_msg):
        """Display error message"""
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("1.0", error_msg)
        self.output_text.configure(state="disabled")

        self.translation_info_label.configure(text="Translation failed")
        self.translate_btn.configure(state="normal", text="🚀 Translate")
        self.status_var.set("Error occurred during translation")

    def copy_result(self):
        """Copy result to clipboard"""
        result = self.output_text.get("1.0", "end-1c")
        if result and result not in ["", "Translation error..."]:
            self.root.clipboard_clear()
            self.root.clipboard_append(result)
            messagebox.showinfo("Success", "Translation copied to clipboard!")

    def clear_all(self):
        """Clear all text areas"""
        self.input_text.delete("1.0", "end")
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.configure(state="disabled")
        self.translation_info_label.configure(text="Ready to translate...")
        self.update_input_count()


    def update_history_display(self):
        """Update history listbox"""
        try:
            self.history_listbox.delete(0, tk.END)

            for item in self.history:
                direction_symbol = "🇺🇸→🇻🇳" if item['direction'] == "en2vi" else "🇻🇳→🇺🇸"
                display_text = f"[{item['timestamp']}] {direction_symbol} {item['input']}"
                self.history_listbox.insert(tk.END, display_text)
            
            # Scroll to top để hiển thị item mới nhất
            if len(self.history) > 0:
                self.history_listbox.see(0)
        except Exception as e:
            print(f"Error updating history display: {e}")

    def load_history_item(self, event):
        """Load selected history item"""
        selection = self.history_listbox.curselection()
        if selection:
            index = selection[0]
            if index < len(self.history):
                item = self.history[index]

                # Load into input and output
                self.input_text.delete("1.0", "end")
                self.input_text.insert("1.0", item['full_input'])

                self.output_text.configure(state="normal")
                self.output_text.delete("1.0", "end")
                self.output_text.insert("1.0", item['full_output'])
                self.output_text.configure(state="disabled")

                # Set direction
                self.set_direction(item['direction'])

                self.update_input_count()

    def clear_history(self):
        """Clear translation history"""
        self.history.clear()
        self.history_listbox.delete(0, tk.END)

    def run(self):
        """Start the application"""
        self.root.mainloop()

