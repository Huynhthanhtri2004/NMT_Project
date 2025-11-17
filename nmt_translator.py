"""
NMT Translator - Neural Machine Translation Engine

File này chứa class NMTTranslator - engine dịch thuật chính của ứng dụng.
Chịu trách nhiệm:
- Load và quản lý các mô hình dịch thuật (VinAI, Helsinki-NLP)
- Thực hiện dịch thuật English ↔ Vietnamese
- Xử lý fallback khi models không khả dụng
- Tối ưu tham số generation cho chất lượng dịch tốt nhất
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import time
from typing import Tuple, Dict
import logging


class NMTTranslator:
    """
    Neural Machine Translation Engine
    English ↔ Vietnamese using Stable Models
    
    Class này quản lý việc load models và thực hiện dịch thuật.
    Sử dụng các pre-trained models từ Hugging Face:
    - VinAI: Tốt nhất cho English → Vietnamese
    - Helsinki-NLP: Ổn định cho cả hai chiều
    """

    def __init__(self, use_stable_model=True):
        """
        Khởi tạo NMTTranslator
        
        Args:
            use_stable_model: Có sử dụng mô hình ổn định không (hiện tại không dùng)
        
        Quy trình:
        1. Xác định device (GPU nếu có, không thì CPU)
        2. Khởi tạo dictionaries để lưu models và tokenizers
        3. Setup logger
        4. Load models
        """
        # Xác định device: ưu tiên GPU (CUDA) nếu có, không thì dùng CPU
        # GPU sẽ nhanh hơn nhiều cho inference
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🖥️ Using device: {self.device}")

        # Dictionary để lưu models và tokenizers cho từng hướng dịch
        # Key: 'en2vi' (English to Vietnamese) hoặc 'vi2en' (Vietnamese to English)
        self.models = {}      # Lưu các model objects
        self.tokenizers = {}  # Lưu các tokenizer objects
        
        # Trạng thái load model
        self.model_loaded = False
        self.use_stable_model = use_stable_model
        self.current_model = "unknown"  # Tên model hiện tại đang sử dụng

        # Setup logging system
        self._setup_logger()
        # Load models ngay khi khởi tạo
        self.load_models()

    def _setup_logger(self):
        """
        Thiết lập hệ thống logging
        
        Logging giúp theo dõi quá trình load models và dịch thuật,
        hữu ích cho việc debug và monitoring
        """
        logging.basicConfig(
            level=logging.INFO,  # Chỉ log từ level INFO trở lên
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'  # Format log message
        )
        self.logger = logging.getLogger(__name__)  # Tạo logger cho module này

    def load_models(self):
        """
        Load translation models với chiến lược fallback
        
        Chiến lược load models (theo thứ tự ưu tiên):
        1. Hybrid models: VinAI (en→vi) + Helsinki (vi→en) - TỐT NHẤT
        2. VinAI models đầy đủ (cả hai chiều)
        3. Helsinki models đầy đủ (cả hai chiều)
        4. Fallback (dictionary-based) - Nếu tất cả đều thất bại
        
        Lý do: VinAI tốt nhất cho en→vi, Helsinki ổn định cho vi→en
        """
        self.logger.info("🔄 Loading translation models...")

        # Ưu tiên 1: Thử load hybrid models (tốt nhất)
        if self._load_hybrid_models():
            self.model_loaded = True
            self.logger.info("✅ Hybrid models loaded successfully!")
            return  # Thành công, dừng lại

        # Fallback strategies: Nếu hybrid thất bại, thử các chiến lược khác
        model_strategies = [
            self._load_vinai_models_direct,  # Thử VinAI đầy đủ
            self._load_helsinki_models,      # Thử Helsinki đầy đủ
        ]

        # Thử từng chiến lược cho đến khi thành công
        for strategy in model_strategies:
            if strategy():
                self.model_loaded = True
                self.logger.info("✅ Model loading completed successfully!")
                return  # Thành công, dừng lại

        # Nếu tất cả đều thất bại: sử dụng fallback (dictionary-based)
        self._load_fallback_model()
        self.logger.warning("⚠️ Using fallback translation service")

    def _load_helsinki_models(self):
        """Load Helsinki NLP models"""
        try:
            self.logger.info("📥 Loading Helsinki NLP models (Stable & Fast)...")

            model_name_vi_en = "Helsinki-NLP/opus-mt-vi-en"
            self.tokenizers['vi2en'] = AutoTokenizer.from_pretrained(model_name_vi_en)
            self.models['vi2en'] = AutoModelForSeq2SeqLM.from_pretrained(model_name_vi_en).to(self.device)

            model_name_en_vi = "Helsinki-NLP/opus-mt-en-vi"
            self.tokenizers['en2vi'] = AutoTokenizer.from_pretrained(model_name_en_vi)
            self.models['en2vi'] = AutoModelForSeq2SeqLM.from_pretrained(model_name_en_vi).to(self.device)

            self.current_model = "Helsinki-NLP/opus-mt"
            self.logger.info("✅ Helsinki NLP models loaded successfully!")
            return True

        except Exception as e:
            self.logger.warning(f"❌ Helsinki NLP models failed: {e}")
            return False

    def _load_hybrid_models(self):
        """
        Load hybrid models: Kết hợp tốt nhất của cả hai model
        
        Chiến lược:
        - English → Vietnamese: Sử dụng VinAI (chất lượng tốt nhất cho tiếng Việt)
        - Vietnamese → English: Sử dụng Helsinki-NLP (ổn định và nhanh)
        
        Returns:
            bool: True nếu load thành công, False nếu thất bại
        
        Lý do hybrid:
        - VinAI được train chuyên biệt cho tiếng Việt nên dịch en→vi rất tốt
        - Helsinki-NLP ổn định và nhanh cho vi→en
        """
        try:
            self.logger.info("📥 Loading hybrid models (VinAI en-vi + Helsinki vi-en)...")
            
            # ============================================================
            # BƯỚC 1: Load English → Vietnamese model (VinAI)
            # ============================================================
            try:
                # Load tokenizer và model từ Hugging Face
                # src_lang="en_XX" chỉ định ngôn ngữ nguồn là tiếng Anh
                self.tokenizers['en2vi'] = AutoTokenizer.from_pretrained(
                    "vinai/vinai-translate-en2vi",
                    src_lang="en_XX"  # Source language: English
                )
                # Load model và chuyển sang device (GPU hoặc CPU)
                self.models['en2vi'] = AutoModelForSeq2SeqLM.from_pretrained(
                    "vinai/vinai-translate-en2vi"
                ).to(self.device)
                self.logger.info("✅ VinAI en-vi model loaded")
            except Exception as e:
                # Nếu VinAI thất bại, fallback sang Helsinki cho en→vi
                self.logger.warning(f"⚠️ VinAI en-vi failed, using Helsinki: {e}")
                model_name_en_vi = "Helsinki-NLP/opus-mt-en-vi"
                self.tokenizers['en2vi'] = AutoTokenizer.from_pretrained(model_name_en_vi)
                self.models['en2vi'] = AutoModelForSeq2SeqLM.from_pretrained(model_name_en_vi).to(self.device)
            
            # ============================================================
            # BƯỚC 2: Load Vietnamese → English model (Helsinki)
            # ============================================================
            try:
                model_name_vi_en = "Helsinki-NLP/opus-mt-vi-en"
                self.tokenizers['vi2en'] = AutoTokenizer.from_pretrained(model_name_vi_en)
                self.models['vi2en'] = AutoModelForSeq2SeqLM.from_pretrained(model_name_vi_en).to(self.device)
                self.logger.info("✅ Helsinki vi-en model loaded")
            except Exception as e:
                # Nếu Helsinki vi→en thất bại, coi như hybrid thất bại
                self.logger.warning(f"⚠️ Helsinki vi-en failed: {e}")
                return False

            # Đánh dấu model hiện tại là hybrid
            self.current_model = "Hybrid (VinAI en-vi + Helsinki vi-en)"
            self.logger.info("✅ Hybrid models loaded successfully!")
            return True

        except Exception as e:
            self.logger.warning(f"❌ Hybrid models failed: {e}")
            return False

    def _load_vinai_models_direct(self):
        """Load VinAI models"""
        try:
            self.logger.info("📥 Loading VinAI models (Best for en-vi)...")

            self.tokenizers['vi2en'] = AutoTokenizer.from_pretrained(
                "vinai/vinai-translate-vi2en",
                src_lang="vi_VN"
            )
            self.models['vi2en'] = AutoModelForSeq2SeqLM.from_pretrained(
                "vinai/vinai-translate-vi2en"
            ).to(self.device)

            self.tokenizers['en2vi'] = AutoTokenizer.from_pretrained(
                "vinai/vinai-translate-en2vi",
                src_lang="en_XX"
            )
            self.models['en2vi'] = AutoModelForSeq2SeqLM.from_pretrained(
                "vinai/vinai-translate-en2vi"
            ).to(self.device)

            self.current_model = "vinai/vinai-translate"
            self.logger.info("✅ VinAI models loaded successfully!")
            return True

        except Exception as e:
            self.logger.warning(f"❌ VinAI models failed: {e}")
            return False

    def _load_fallback_model(self):
        """Fallback model"""
        self.models['vi2en'] = None
        self.models['en2vi'] = None
        self.current_model = "fallback"
        self.model_loaded = False

    def translate_vi_to_en(self, text: str) -> Tuple[str, float, Dict]:
        """
        Dịch tiếng Việt → tiếng Anh
        
        Args:
            text: Văn bản tiếng Việt cần dịch
        
        Returns:
            Tuple[str, float, Dict]:
                - str: Văn bản đã dịch sang tiếng Anh
                - float: Thời gian xử lý (giây)
                - Dict: Thông tin về quá trình dịch (model, device, ...)
        
        Quy trình:
        1. Kiểm tra model đã load chưa
        2. Tokenize input text
        3. Generate translation với các tham số tối ưu
        4. Decode kết quả
        5. Trả về kết quả và metadata
        """
        start_time = time.time()  # Bắt đầu đếm thời gian

        try:
            # Kiểm tra model đã sẵn sàng chưa
            if not self.model_loaded or self.models['vi2en'] is None:
                # Nếu không có model, sử dụng fallback (dictionary-based)
                return self._fallback_translation(text, 'vi', 'en'), 0.1, {"model": "fallback"}

            # ============================================================
            # BƯỚC 1: TOKENIZE INPUT
            # ============================================================
            # Chuyển text thành tokens mà model có thể hiểu
            # return_tensors="pt": Trả về PyTorch tensors
            # padding=True: Thêm padding để đồng nhất độ dài (nếu batch)
            # .to(self.device): Chuyển sang GPU/CPU
            inputs = self.tokenizers['vi2en'](text, return_tensors="pt", padding=True).to(self.device)

            # ============================================================
            # BƯỚC 2: GENERATE TRANSLATION
            # ============================================================
            # torch.no_grad(): Tắt gradient computation (chỉ inference, không train)
            # Giúp tiết kiệm memory và tăng tốc độ
            with torch.no_grad():
                outputs = self.models['vi2en'].generate(
                    **inputs,  # Unpack input tokens
                    max_length=256,              # Độ dài tối đa của output
                    early_stopping=True,         # Dừng sớm khi gặp end token
                    num_beams=5,                 # Beam search với 5 beams (cân bằng chất lượng/tốc độ)
                    repetition_penalty=1.5,      # Phạt lặp lại từ (tránh lặp từ)
                    length_penalty=0.8,          # Khuyến khích output ngắn hơn một chút
                    no_repeat_ngram_size=3,      # Không lặp lại cụm 3 từ
                    do_sample=False,             # Không sampling (deterministic)
                    temperature=1.0,             # Temperature cho sampling (không dùng khi do_sample=False)
                )

            # ============================================================
            # BƯỚC 3: DECODE OUTPUT
            # ============================================================
            # Chuyển token IDs về text
            # skip_special_tokens=True: Bỏ qua các special tokens như [PAD], [EOS]
            translation = self.tokenizers['vi2en'].decode(outputs[0], skip_special_tokens=True)
            processing_time = time.time() - start_time  # Tính thời gian xử lý

            # Trả về kết quả kèm metadata
            return translation, processing_time, {
                "model": self.current_model,
                "device": str(self.device),
                "direction": "vi2en",
                "input_length": len(text),
                "output_length": len(translation),
                "processing_time": f"{processing_time:.2f}s"
            }

        except Exception as e:
            # Xử lý lỗi nếu có
            self.logger.error(f"Translation error (VI→EN): {e}")
            error_msg = f"Translation error: {str(e)}"
            return error_msg, 0.0, {"error": str(e), "model": "error"}

    def translate_en_to_vi(self, text: str) -> Tuple[str, float, Dict]:
        """
        Dịch tiếng Anh → tiếng Việt
        
        Args:
            text: Văn bản tiếng Anh cần dịch
        
        Returns:
            Tuple[str, float, Dict]:
                - str: Văn bản đã dịch sang tiếng Việt
                - float: Thời gian xử lý (giây)
                - Dict: Thông tin về quá trình dịch
        
        Đặc biệt:
        - Sử dụng tham số khác nhau cho VinAI và Helsinki
        - VinAI cần tham số đặc biệt để dịch tiếng Việt tốt hơn
        """
        start_time = time.time()

        try:
            # Kiểm tra model đã sẵn sàng chưa
            if not self.model_loaded or self.models['en2vi'] is None:
                return self._fallback_translation(text, 'en', 'vi'), 0.1, {"model": "fallback"}

            # Xác định xem đang dùng VinAI hay không
            # VinAI cần tham số generation đặc biệt
            is_vinai = ("vinai" in self.current_model.lower() or 
                       "hybrid" in self.current_model.lower())
            
            # Tokenize input
            inputs = self.tokenizers['en2vi'](text, return_tensors="pt", padding=True).to(self.device)

            with torch.no_grad():
                # Lấy độ dài input để tính toán tham số phù hợp
                input_length = inputs['input_ids'].shape[1]
                
                # ============================================================
                # XỬ LÝ CHO VINAI MODEL (tốt nhất cho en→vi)
                # ============================================================
                if is_vinai:
                    try:
                        # VinAI model cần decoder_start_token_id để chỉ định ngôn ngữ đích
                        # "vi_VN" là code cho tiếng Việt
                        decoder_start_token_id = self.tokenizers['en2vi'].lang_code_to_id.get("vi_VN")
                    except:
                        # Nếu không có lang_code_to_id, set None
                        decoder_start_token_id = None
                    
                    # Tham số generation tối ưu cho VinAI
                    # Được điều chỉnh qua nhiều lần test để có chất lượng tốt nhất
                    generate_kwargs = {
                        "max_length": min(80, input_length * 2),      # Max length dựa trên input
                        "min_length": max(2, input_length // 4),       # Min length để tránh output quá ngắn
                        "early_stopping": True,                         # Dừng sớm khi gặp EOS
                        "num_beams": 2,                                 # Beam search nhỏ (nhanh hơn)
                        "repetition_penalty": 3.5,                      # Phạt lặp mạnh (tiếng Việt dễ lặp)
                        "length_penalty": 0.3,                          # Khuyến khích output ngắn
                        "no_repeat_ngram_size": 6,                      # Không lặp cụm 6 từ
                        "do_sample": False,                             # Deterministic
                    }
                    
                    # Thêm decoder_start_token_id nếu có
                    if decoder_start_token_id:
                        generate_kwargs["decoder_start_token_id"] = decoder_start_token_id
                    
                    outputs = self.models['en2vi'].generate(**inputs, **generate_kwargs)
                
                # ============================================================
                # XỬ LÝ CHO HELSINKI MODEL (fallback)
                # ============================================================
                else:
                    # Tham số cho Helsinki (khác với VinAI)
                    max_len = min(128, input_length * 3)
                    outputs = self.models['en2vi'].generate(
                        **inputs,
                        max_length=max_len,
                        min_length=max(5, input_length // 2),
                        early_stopping=True,
                        num_beams=3,                    # Beam search vừa phải
                        repetition_penalty=2.0,         # Phạt lặp vừa phải
                        length_penalty=0.6,              # Length penalty vừa phải
                        no_repeat_ngram_size=4,         # Không lặp cụm 4 từ
                        do_sample=False,
                    )

            # Decode output
            translation = self.tokenizers['en2vi'].decode(outputs[0], skip_special_tokens=True)
            processing_time = time.time() - start_time

            # Trả về kết quả
            return translation, processing_time, {
                "model": self.current_model,
                "device": str(self.device),
                "direction": "en2vi",
                "input_length": len(text),
                "output_length": len(translation),
                "processing_time": f"{processing_time:.2f}s"
            }

        except Exception as e:
            self.logger.error(f"Translation error (EN→VI): {e}")
            error_msg = f"Lỗi dịch thuật: {str(e)}"
            return error_msg, 0.0, {"error": str(e), "model": "error"}

    def _fallback_translation(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """
        Fallback translation - Dịch bằng dictionary khi không có model
        
        Được sử dụng khi:
        - Models không load được (lỗi network, thiếu disk space, ...)
        - Models chưa được tải xong
        
        Args:
            text: Văn bản cần dịch
            src_lang: Ngôn ngữ nguồn ('en' hoặc 'vi')
            tgt_lang: Ngôn ngữ đích ('en' hoặc 'vi')
        
        Returns:
            str: Bản dịch (hoặc text gốc nếu không tìm thấy trong dictionary)
        
        Lưu ý: Đây chỉ là giải pháp tạm thời, chất lượng thấp
        """
        # Dictionary đơn giản với các cụm từ thông dụng
        # Chỉ dùng khi không có model thực sự
        dictionary = {
            'vi': {
                'en': {
                    'xin chào': 'hello',
                    'cảm ơn': 'thank you',
                    'tôi yêu': 'i love',
                    'bạn khỏe không': 'how are you',
                    'tên bạn là gì': 'what is your name',
                    'tạm biệt': 'goodbye',
                    'làm ơn': 'please',
                    'xin lỗi': 'sorry',
                    'hôm nay': 'today',
                    'thời tiết': 'weather',
                    'rất đẹp': 'very beautiful'
                }
            },
            'en': {
                'vi': {
                    'hello': 'xin chào',
                    'thank you': 'cảm ơn',
                    'i love': 'tôi yêu',
                    'how are you': 'bạn khỏe không',
                    'what is your name': 'tên bạn là gì',
                    'goodbye': 'tạm biệt',
                    'please': 'làm ơn',
                    'sorry': 'xin lỗi',
                    'today': 'hôm nay',
                    'weather': 'thời tiết',
                    'very beautiful': 'rất đẹp',
                    'programming': 'lập trình'
                }
            }
        }

        text_lower = text.lower()

        # Tìm kiếm trong dictionary
        for key, value in dictionary.get(src_lang, {}).get(tgt_lang, {}).items():
            if key in text_lower:
                return value

        # Fallback mặc định
        if src_lang == 'vi' and tgt_lang == 'en':
            return f"[VI→EN] {text}"
        else:
            return f"[EN→VI] {text}"

    def get_model_info(self) -> Dict:
        """Lấy thông tin model"""
        info = {
            "device": str(self.device),
            "model_loaded": self.model_loaded,
            "current_model": self.current_model,
            "translation_directions": ["en2vi", "vi2en"],
            "dataset_info": {
                "total_samples": "322,781",
                "source": "TED2020"
            }
        }

        for direction, model in self.models.items():
            if model is not None:
                info[f"{direction}_type"] = "direct_model"
                info[f"{direction}_model"] = type(model).__name__

        return info

