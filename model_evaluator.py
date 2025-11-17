"""
Model Evaluator - Đánh giá hiệu suất và chất lượng model dịch thuật

File này chứa class ModelEvaluator - đánh giá chất lượng dịch thuật.
Chịu trách nhiệm:
- Đánh giá chất lượng dịch thuật (BLEU score, similarity)
- Benchmark hiệu suất (thời gian xử lý)
- So sánh với ground truth
- Tạo báo cáo đánh giá
"""
import pandas as pd
import numpy as np
from nmt_translator import NMTTranslator
from data_manager import NMTDataManager
import time
from typing import Dict
import logging

# ============================================================================
# KIỂM TRA BLEU SCORE LIBRARY
# ============================================================================
# BLEU (Bilingual Evaluation Understudy) là metric chuẩn để đánh giá chất lượng dịch
# sacrebleu là implementation chuẩn và được sử dụng rộng rãi
try:
    from sacrebleu import BLEU
    BLEU_AVAILABLE = True
except ImportError:
    # Nếu không có sacrebleu, vẫn có thể đánh giá bằng similarity
    BLEU_AVAILABLE = False
    print("⚠️ sacrebleu not available. Install with: pip install sacrebleu")


class ModelEvaluator:
    """
    Đánh giá hiệu suất và chất lượng của model dịch thuật
    
    Class này cung cấp các công cụ để:
    - Đánh giá chất lượng dịch (so sánh với ground truth)
    - Đo hiệu suất (thời gian xử lý)
    - Tạo báo cáo chi tiết
    """

    def __init__(self):
        """
        Khởi tạo ModelEvaluator
        
        Tạo các instance cần thiết:
        - translator: Để thực hiện dịch thuật
        - data_manager: Để lấy test samples
        - logger: Để ghi log
        """
        # Tạo translator để thực hiện dịch thuật
        self.translator = NMTTranslator(use_stable_model=True)
        # Tạo data manager để lấy test samples
        self.data_manager = NMTDataManager()
        # Setup logger
        self.logger = self._setup_logger()

    def _setup_logger(self):
        """Setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        return logging.getLogger(__name__)

    def evaluate_translation_quality(self, n_samples=50):
        """
        Đánh giá chất lượng dịch thuật
        
        Args:
            n_samples: Số lượng samples từ test set để đánh giá (mặc định 50)
        
        Returns:
            Dict: Kết quả đánh giá bao gồm:
                - total_samples: Tổng số samples đã đánh giá
                - average_similarity: Điểm similarity trung bình
                - average_bleu_score: BLEU score trung bình (nếu có)
                - average_processing_time: Thời gian xử lý trung bình
                - total_evaluation_time: Tổng thời gian đánh giá
                - evaluations: Danh sách chi tiết từng sample
        
        Quy trình:
        1. Lấy n_samples từ test set
        2. Dịch từng sample
        3. So sánh với ground truth (tính similarity và BLEU)
        4. Tính toán metrics tổng quan
        5. In báo cáo
        
        Metrics:
        - Similarity: Jaccard similarity (độ tương đồng từ vựng)
        - BLEU: Metric chuẩn trong NLP (đánh giá chất lượng dịch)
        """
        print(f"📊 Evaluating translation quality with {n_samples} samples...")

        try:
            # ============================================================
            # BƯỚC 1: LẤY TEST SAMPLES
            # ============================================================
            test_samples = self.data_manager.get_sample_for_testing(n_samples)
            if test_samples is None:
                self.logger.warning("No test samples available")
                return None

            # ============================================================
            # BƯỚC 2: ĐÁNH GIÁ TỪNG SAMPLE
            # ============================================================
            evaluations = []  # Lưu kết quả đánh giá từng sample
            total_time = 0    # Tổng thời gian xử lý

            for idx, row in test_samples.iterrows():
                start_time = time.time()

                # Dịch từ Anh sang Việt
                en_text = row['english']                    # Input: câu tiếng Anh
                vi_ground_truth = row['vietnamese']         # Ground truth: bản dịch đúng
                vi_translation, time_taken, info = self.translator.translate_en_to_vi(en_text)

                total_time += time_taken

                # ============================================================
                # BƯỚC 3: TÍNH ĐIỂM ĐÁNH GIÁ
                # ============================================================
                # Similarity: Độ tương đồng từ vựng (Jaccard similarity)
                # Đơn giản nhưng hiệu quả để đánh giá nhanh
                similarity_score = self._calculate_similarity(vi_ground_truth, vi_translation)
                
                # BLEU score: Metric chuẩn trong NLP
                # Đánh giá chất lượng dịch dựa trên n-gram overlap
                bleu_score = self._calculate_bleu_score(vi_ground_truth, vi_translation)

                # Lưu kết quả đánh giá cho sample này
                evaluation = {
                    'sample_id': idx,
                    'input_english': en_text,
                    'ground_truth_vietnamese': vi_ground_truth,
                    'translation_vietnamese': vi_translation,
                    'processing_time': time_taken,
                    'similarity_score': similarity_score,
                    'bleu_score': bleu_score,
                    'model_info': info
                }

                evaluations.append(evaluation)

                # In progress mỗi 10 samples
                if (idx + 1) % 10 == 0:
                    print(f"   Processed {idx + 1}/{len(test_samples)} samples...")

            # ============================================================
            # BƯỚC 4: TÍNH TOÁN METRICS TỔNG QUAN
            # ============================================================
            avg_similarity = np.mean([e['similarity_score'] for e in evaluations])
            avg_bleu = np.mean([e['bleu_score'] for e in evaluations]) if BLEU_AVAILABLE else None
            avg_time = np.mean([e['processing_time'] for e in evaluations])
            total_samples = len(evaluations)

            # Tổng hợp kết quả
            results = {
                'total_samples': total_samples,
                'average_similarity': avg_similarity,
                'average_bleu_score': avg_bleu,
                'average_processing_time': avg_time,
                'total_evaluation_time': total_time,
                'evaluations': evaluations  # Chi tiết từng sample
            }

            # In báo cáo
            self._print_evaluation_summary(results)
            return results

        except Exception as e:
            self.logger.error(f"Evaluation error: {e}")
            return None

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Tính điểm tương đồng đơn giản giữa 2 văn bản (Jaccard similarity)
        
        Args:
            text1: Văn bản thứ nhất (ground truth)
            text2: Văn bản thứ hai (translation)
        
        Returns:
            float: Điểm similarity từ 0.0 đến 1.0
                  - 1.0: Hoàn toàn giống nhau
                  - 0.0: Không có từ nào chung
        
        Jaccard Similarity:
        - Công thức: |A ∩ B| / |A ∪ B|
        - A: Tập từ trong text1
        - B: Tập từ trong text2
        - Đo độ overlap về từ vựng giữa 2 văn bản
        
        Ưu điểm: Đơn giản, nhanh, không cần thư viện đặc biệt
        Nhược điểm: Chỉ xét từ vựng, không xét thứ tự và ngữ nghĩa
        """
        # Chuyển thành chữ thường và tách từ
        # set(): Loại bỏ từ trùng lặp, chỉ giữ unique words
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        # Nếu một trong hai văn bản rỗng, similarity = 0
        if not words1 or not words2:
            return 0.0

        # Tính Jaccard similarity
        # intersection: Từ chung giữa 2 văn bản
        # union: Tất cả từ trong cả 2 văn bản (không trùng)
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))

        # Tránh chia cho 0
        return intersection / union if union > 0 else 0.0

    def _calculate_bleu_score(self, reference: str, translation: str) -> float:
        """
        Tính BLEU score giữa reference và translation
        """
        if not BLEU_AVAILABLE:
            return 0.0
        
        try:
            bleu = BLEU()
            # sacrebleu expects list of translations and list of list of references
            score = bleu.corpus_score([translation], [[reference]])
            return score.score / 100.0  # Convert to 0-1 scale
        except Exception as e:
            self.logger.warning(f"BLEU calculation error: {e}")
            return 0.0

    def _print_evaluation_summary(self, results: Dict):
        """In kết quả đánh giá"""
        print("\n" + "=" * 70)
        print("📈 TRANSLATION MODEL EVALUATION SUMMARY")
        print("=" * 70)

        print(f"📊 Total Samples Evaluated: {results['total_samples']}")
        print(f"🎯 Average Similarity Score: {results['average_similarity']:.3f}")
        if results['average_bleu_score'] is not None:
            print(f"📈 Average BLEU Score: {results['average_bleu_score']:.3f}")
        print(f"⏱️ Average Processing Time: {results['average_processing_time']:.3f}s")
        print(f"🕒 Total Evaluation Time: {results['total_evaluation_time']:.2f}s")

        # Phân loại chất lượng dựa trên BLEU nếu có, nếu không dùng similarity
        if results['average_bleu_score'] is not None:
            score = results['average_bleu_score']
            if score >= 0.5:
                quality = "EXCELLENT"
            elif score >= 0.3:
                quality = "GOOD"
            elif score >= 0.2:
                quality = "FAIR"
            else:
                quality = "POOR"
        else:
            similarity = results['average_similarity']
            if similarity >= 0.7:
                quality = "EXCELLENT"
            elif similarity >= 0.5:
                quality = "GOOD"
            elif similarity >= 0.3:
                quality = "FAIR"
            else:
                quality = "POOR"

        print(f"🏆 Overall Quality: {quality}")

        # Hiển thị một số mẫu
        print(f"\n🔍 Sample Evaluations:")
        samples_to_show = min(3, len(results['evaluations']))
        for i in range(samples_to_show):
            eval_data = results['evaluations'][i]
            print(f"\nSample {i + 1}:")
            print(f"   EN: {eval_data['input_english']}")
            print(f"   GT: {eval_data['ground_truth_vietnamese']}")
            print(f"   TR: {eval_data['translation_vietnamese']}")
            score_text = f"Similarity: {eval_data['similarity_score']:.3f}"
            if eval_data.get('bleu_score', 0) > 0:
                score_text += f" | BLEU: {eval_data['bleu_score']:.3f}"
            score_text += f" | Time: {eval_data['processing_time']:.2f}s"
            print(f"   {score_text}")
            print("   " + "-" * 50)

    def performance_benchmark(self, n_runs=10):
        """
        Benchmark hiệu suất model
        """
        print(f"⚡ Running performance benchmark ({n_runs} runs)...")

        test_texts = [
            "Hello, how are you?",
            "I love machine learning",
            "The weather is beautiful today",
            "Thank you for your help",
            "What is your name?"
        ]

        times_en2vi = []
        times_vi2en = []

        # Benchmark EN→VI
        for text in test_texts:
            run_times = []
            for _ in range(n_runs):
                start_time = time.time()
                result, _, _ = self.translator.translate_en_to_vi(text)
                run_times.append(time.time() - start_time)
            times_en2vi.append(np.mean(run_times))

        # Benchmark VI→EN
        vi_texts = [
            "Xin chào, bạn khỏe không?",
            "Tôi yêu học máy",
            "Hôm nay thời tiết rất đẹp",
            "Cảm ơn bạn đã giúp đỡ",
            "Tên bạn là gì?"
        ]

        for text in vi_texts:
            run_times = []
            for _ in range(n_runs):
                start_time = time.time()
                result, _, _ = self.translator.translate_vi_to_en(text)
                run_times.append(time.time() - start_time)
            times_vi2en.append(np.mean(run_times))

        benchmark_results = {
            'en2vi_avg_time': np.mean(times_en2vi),
            'vi2en_avg_time': np.mean(times_vi2en),
            'en2vi_std': np.std(times_en2vi),
            'vi2en_std': np.std(times_vi2en),
            'test_samples': len(test_texts),
            'runs_per_sample': n_runs
        }

        self._print_benchmark_results(benchmark_results)
        return benchmark_results

    def _print_benchmark_results(self, results: Dict):
        """In kết quả benchmark"""
        print("\n" + "=" * 60)
        print("⚡ PERFORMANCE BENCHMARK RESULTS")
        print("=" * 60)

        print(f"📊 Test Configuration:")
        print(f"   Samples: {results['test_samples']}")
        print(f"   Runs per sample: {results['runs_per_sample']}")

        print(f"\n⏱️ Average Translation Times:")
        print(f"   English → Vietnamese: {results['en2vi_avg_time']:.3f}s ± {results['en2vi_std']:.3f}s")
        print(f"   Vietnamese → English: {results['vi2en_avg_time']:.3f}s ± {results['vi2en_std']:.3f}s")

        print(f"\n🚀 Performance Rating:")
        avg_time = (results['en2vi_avg_time'] + results['vi2en_avg_time']) / 2
        if avg_time < 0.5:
            rating = "EXCELLENT"
        elif avg_time < 1.0:
            rating = "GOOD"
        elif avg_time < 2.0:
            rating = "ACCEPTABLE"
        else:
            rating = "SLOW"

        print(f"   Overall: {rating} ({avg_time:.3f}s average)")

