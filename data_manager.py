"""
Data Manager - Quản lý dataset cho Neural Machine Translation

File này chứa class NMTDataManager - quản lý việc load, xử lý và chia dataset.
Chịu trách nhiệm:
- Load dataset TED2020 hoặc custom dataset
- Xử lý và làm sạch dữ liệu
- Chia dataset thành train/validation/test sets
- Cung cấp thông tin và samples cho testing
"""
import pandas as pd
import os
import logging
from tqdm import tqdm


class NMTDataManager:
    """
    Quản lý dataset cho Neural Machine Translation
    English ↔ Vietnamese
    
    Class này xử lý toàn bộ pipeline dữ liệu:
    - Load dataset từ file
    - Làm sạch và validate dữ liệu
    - Chia train/val/test
    - Lưu trữ và truy xuất dữ liệu
    """

    def __init__(self):
        """
        Khởi tạo NMTDataManager
        
        Thiết lập đường dẫn thư mục và tạo các thư mục cần thiết
        """
        # Đường dẫn thư mục dữ liệu
        self.data_dir = "data"
        self.raw_dir = f"{self.data_dir}/raw"           # Dữ liệu thô (chưa xử lý)
        self.processed_dir = f"{self.data_dir}/processed"  # Dữ liệu đã xử lý (train/val/test)

        # Tạo thư mục nếu chưa tồn tại
        # exist_ok=True: không báo lỗi nếu thư mục đã có
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

        # Setup logger để theo dõi quá trình xử lý
        self.logger = self._setup_logger()

    def _setup_logger(self):
        """Setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        return logging.getLogger(__name__)

    def load_ted2020_dataset(self, en_file_path: str = None, vi_file_path: str = None):
        """
        Load dataset TED2020 từ 2 file riêng biệt (English và Vietnamese)
        
        TED2020 là dataset lớn với 322,781 cặp câu từ các bài nói chuyện TED.
        Format: Mỗi file có một câu trên một dòng, các dòng tương ứng là bản dịch.
        
        Args:
            en_file_path: Đường dẫn đến file tiếng Anh (TED2020.en-vi.en)
                         Nếu None, tự động tìm trong data/raw/en-vi.txt/
            vi_file_path: Đường dẫn đến file tiếng Việt (TED2020.en-vi.vi)
                          Nếu None, tự động tìm trong data/raw/en-vi.txt/
        
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
                (train_df, val_df, test_df) - Các dataset đã được chia
        
        Quy trình:
        1. Tự động tìm file nếu không chỉ định
        2. Đọc cả hai file
        3. Kiểm tra và đồng bộ số dòng
        4. Làm sạch dữ liệu (bỏ dòng trống, câu quá ngắn)
        5. Chia thành train/val/test
        """
        # ============================================================
        # BƯỚC 1: TỰ ĐỘNG TÌM FILE NẾU KHÔNG CHỈ ĐỊNH
        # ============================================================
        if en_file_path is None or vi_file_path is None:
            ted_dir = f"{self.raw_dir}/en-vi.txt"
            if en_file_path is None:
                en_file_path = f"{ted_dir}/TED2020.en-vi.en"
            if vi_file_path is None:
                vi_file_path = f"{ted_dir}/TED2020.en-vi.vi"
        
        print(f"📥 Loading TED2020 dataset...")
        print(f"   English file: {en_file_path}")
        print(f"   Vietnamese file: {vi_file_path}")
        
        try:
            # ============================================================
            # BƯỚC 2: ĐỌC FILE TIẾNG ANH
            # ============================================================
            # encoding='utf-8': Đảm bảo đọc đúng ký tự tiếng Việt
            # strip(): Loại bỏ khoảng trắng đầu/cuối và ký tự xuống dòng
            with open(en_file_path, 'r', encoding='utf-8') as f:
                english_lines = [line.strip() for line in f.readlines()]
            
            # ============================================================
            # BƯỚC 3: ĐỌC FILE TIẾNG VIỆT
            # ============================================================
            with open(vi_file_path, 'r', encoding='utf-8') as f:
                vietnamese_lines = [line.strip() for line in f.readlines()]
            
            # ============================================================
            # BƯỚC 4: KIỂM TRA VÀ ĐỒNG BỘ SỐ DÒNG
            # ============================================================
            # Hai file phải có cùng số dòng để ghép cặp
            if len(english_lines) != len(vietnamese_lines):
                print(f"⚠️ Warning: Number of lines don't match!")
                print(f"   English: {len(english_lines)} lines")
                print(f"   Vietnamese: {len(vietnamese_lines)} lines")
                # Lấy số dòng nhỏ hơn để đảm bảo mỗi cặp đều có đủ 2 câu
                min_lines = min(len(english_lines), len(vietnamese_lines))
                english_lines = english_lines[:min_lines]
                vietnamese_lines = vietnamese_lines[:min_lines]
            
            # ============================================================
            # BƯỚC 5: LÀM SẠCH DỮ LIỆU
            # ============================================================
            english_sentences = []
            vietnamese_sentences = []
            
            print(f"🔍 Processing {len(english_lines):,} sentence pairs...")
            
            # Duyệt qua từng cặp câu và lọc
            # tqdm: Hiển thị progress bar
            for i in tqdm(range(len(english_lines)), desc="Processing dataset"):
                en_text = english_lines[i].strip()
                vi_text = vietnamese_lines[i].strip()
                
                # Bỏ qua dòng trống (không có nội dung)
                if not en_text or not vi_text:
                    continue
                
                # Lọc các câu quá ngắn (có thể là lỗi hoặc không có ý nghĩa)
                # Ngưỡng: > 5 ký tự (ví dụ: "Hi" quá ngắn, "Hello" thì OK)
                if len(en_text) > 5 and len(vi_text) > 5:
                    english_sentences.append(en_text)
                    vietnamese_sentences.append(vi_text)
            
            # ============================================================
            # BƯỚC 6: TẠO DATAFRAME
            # ============================================================
            # DataFrame giúp dễ dàng xử lý và chia dataset
            df = pd.DataFrame({
                'english': english_sentences,
                'vietnamese': vietnamese_sentences
            })
            
            print(f"✅ Dataset loaded successfully!")
            print(f"   Total valid pairs: {len(df):,}")
            
            # ============================================================
            # BƯỚC 7: CHIA THÀNH TRAIN/VAL/TEST
            # ============================================================
            return self._split_dataset(df)
            
        except Exception as e:
            # Nếu có lỗi (file không tồn tại, format sai, ...)
            # Tạo dataset mẫu để ứng dụng vẫn chạy được
            print(f"❌ Error loading TED2020 dataset: {e}")
            return self._create_sample_dataset()

    def load_custom_dataset(self, file_path: str):
        """
        Load dataset từ file en-vi.txt đã tải thủ công

        Format expected:
        en_text \t vi_text
        hoặc
        en_text ||| vi_text
        """
        print(f"📥 Loading custom dataset from: {file_path}")

        try:
            # Đọc file
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            english_sentences = []
            vietnamese_sentences = []

            print(f"🔍 Processing {len(lines)} lines...")

            for i, line in enumerate(tqdm(lines, desc="Processing dataset")):
                line = line.strip()
                if not line:
                    continue

                # Xử lý các format phân cách khác nhau
                if '\t' in line:
                    parts = line.split('\t')
                elif '|||' in line:
                    parts = line.split('|||')
                else:
                    # Nếu không có phân cách rõ ràng, bỏ qua
                    continue

                if len(parts) >= 2:
                    en_text = parts[0].strip()
                    vi_text = parts[1].strip()

                    # Lọc các câu quá ngắn hoặc có vấn đề
                    if len(en_text) > 5 and len(vi_text) > 5:
                        english_sentences.append(en_text)
                        vietnamese_sentences.append(vi_text)

            # Tạo DataFrame
            df = pd.DataFrame({
                'english': english_sentences,
                'vietnamese': vietnamese_sentences
            })

            print(f"✅ Dataset loaded successfully!")
            print(f"   Total valid pairs: {len(df):,}")

            # Chia thành train/val/test
            return self._split_dataset(df)

        except Exception as e:
            print(f"❌ Error loading custom dataset: {e}")
            return self._create_sample_dataset()

    def _split_dataset(self, df, train_ratio=0.8, val_ratio=0.1):
        """
        Chia dataset thành train/validation/test sets
        
        Args:
            df: DataFrame chứa dữ liệu cần chia
            train_ratio: Tỷ lệ dữ liệu training (mặc định 80%)
            val_ratio: Tỷ lệ dữ liệu validation (mặc định 10%)
                      Test sẽ là phần còn lại (10%)
        
        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
                (train_df, val_df, test_df)
        
        Quy trình:
        1. Tính toán kích thước từng tập
        2. Shuffle dữ liệu (quan trọng để tránh bias)
        3. Chia thành 3 tập
        4. Lưu vào file CSV
        5. Trả về các DataFrame
        
        Lưu ý:
        - random_state=42: Đảm bảo kết quả reproducible (cùng seed = cùng kết quả)
        - Shuffle trước khi chia: Tránh bias (ví dụ: dữ liệu đầu tốt hơn dữ liệu cuối)
        """
        # Tính toán kích thước từng tập
        total_size = len(df)
        train_size = int(total_size * train_ratio)  # 80%
        val_size = int(total_size * val_ratio)      # 10%
        # Test size = 100% - 80% - 10% = 10%

        # ============================================================
        # SHUFFLE DATASET
        # ============================================================
        # Shuffle rất quan trọng để đảm bảo dữ liệu được phân bố ngẫu nhiên
        # Nếu không shuffle, có thể dữ liệu train/test khác biệt về chất lượng
        # frac=1: Lấy 100% dữ liệu (shuffle toàn bộ)
        # random_state=42: Seed cố định để kết quả reproducible
        # reset_index(drop=True): Reset index sau khi shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        # ============================================================
        # CHIA THÀNH 3 TẬP
        # ============================================================
        train_df = df[:train_size]                                    # 0 -> train_size
        val_df = df[train_size:train_size + val_size]                # train_size -> train_size + val_size
        test_df = df[train_size + val_size:]                          # train_size + val_size -> end

        # ============================================================
        # LƯU VÀO FILE CSV
        # ============================================================
        # index=False: Không lưu index vào file
        # encoding='utf-8': Đảm bảo lưu đúng ký tự tiếng Việt
        train_df.to_csv(f"{self.processed_dir}/train.csv", index=False, encoding='utf-8')
        val_df.to_csv(f"{self.processed_dir}/val.csv", index=False, encoding='utf-8')
        test_df.to_csv(f"{self.processed_dir}/test.csv", index=False, encoding='utf-8')

        # In thông tin
        print(f"📊 Dataset split completed:")
        print(f"   Training set: {len(train_df):,} samples")
        print(f"   Validation set: {len(val_df):,} samples")
        print(f"   Test set: {len(test_df):,} samples")

        return train_df, val_df, test_df

    def _create_sample_dataset(self):
        """Tạo dataset mẫu nếu load custom dataset thất bại"""
        print("🔄 Creating sample dataset...")

        sample_data = {
            'english': [
                "Hello, how are you?",
                "What is your name?",
                "Thank you very much",
                "I love programming",
                "Good morning everyone",
                "Where is the nearest hospital?",
                "How much does this cost?",
                "Can you help me please?",
                "What time is it now?",
                "I don't understand",
                "This is very important",
                "Please wait a moment",
                "Where are you from?",
                "Nice to meet you",
                "Have a good day"
            ],
            'vietnamese': [
                "Xin chào, bạn có khỏe không?",
                "Tên bạn là gì?",
                "Cảm ơn bạn rất nhiều",
                "Tôi yêu lập trình",
                "Chào buổi sáng mọi người",
                "Bệnh viện gần nhất ở đâu?",
                "Cái này giá bao nhiêu?",
                "Bạn có thể giúp tôi được không?",
                "Bây giờ là mấy giờ?",
                "Tôi không hiểu",
                "Điều này rất quan trọng",
                "Xin vui lòng chờ một chút",
                "Bạn đến từ đâu?",
                "Rất vui được gặp bạn",
                "Chúc bạn một ngày tốt lành"
            ]
        }

        df = pd.DataFrame(sample_data)
        train_df, val_df, test_df = self._split_dataset(df)
        print("✅ Sample dataset created!")
        return train_df, val_df, test_df

    def get_dataset_info(self):
        """Lấy thông tin dataset"""
        try:
            train_df = pd.read_csv(f"{self.processed_dir}/train.csv")
            print(f"📊 Dataset Information:")
            print(f"   Total samples: {len(train_df):,}")
            print(f"   Columns: {list(train_df.columns)}")

            # Hiển thị một số mẫu
            print(f"\n🔍 Sample translations:")
            for i in range(min(3, len(train_df))):
                print(f"   EN: {train_df['english'].iloc[i][:80]}...")
                print(f"   VI: {train_df['vietnamese'].iloc[i][:80]}...")
                print("   " + "-" * 50)

            return train_df
        except Exception as e:
            print(f"❌ Error reading dataset: {e}")
            return None

    def get_sample_for_testing(self, n=5):
        """Lấy mẫu để test translation"""
        try:
            test_df = pd.read_csv(f"{self.processed_dir}/test.csv")
            samples = test_df.head(n)

            print(f"\n🧪 Test samples for translation:")
            for idx, row in samples.iterrows():
                print(f"   Sample {idx + 1}:")
                print(f"   EN: {row['english']}")
                print(f"   VI: {row['vietnamese']}")
                print("   " + "=" * 60)

            return samples
        except:
            print("❌ No test dataset found")
            return None

