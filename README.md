# ĐỀ TÀI S08: LoRA & QLoRA — TINH CHỈNH MÔ HÌNH LỚN HIỆU QUẢ VỀ SỐ LƯỢNG THAM SỐ

> **Học phần:** Trí tuệ Nhân tạo (*Artificial Intelligence*) — Đại học Kinh tế TP. Hồ Chí Minh (UEH)  
> **Quy mô nhóm:** 03 thành viên | **Môi trường:** PyCharm + `uv` (Python 3.10+) + PyTorch + Hugging Face PEFT

---

## 1. Tổng quan dự án
Dự án nghiên cứu, hiện thực hóa từ gốc bằng PyTorch và đánh giá thực nghiệm các kỹ thuật **Parameter-Efficient Fine-Tuning (PEFT)** gồm **LoRA** (*Hu et al., ICLR 2022*) và **QLoRA** (*Dettmers et al., NeurIPS 2023*):
- Chứng minh toán học mức giảm tham số trên lớp tuyến tính $1024 \times 1024$ và phân rã VRAM mô hình 7B.
- Tự cài đặt lớp `LoRALinear` bằng PyTorch thuần (`src/lora_layer.py`) và kiểm chứng phép gộp trọng số suy luận $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA$.
- Mô phỏng hội tụ trên bài toán thích ứng hạng nội tại thấp (`src/train_synthetic.py`).
- Mô phỏng lượng tử hóa 4-bit NormalFloat (NF4) và Double Quantization (`src/qlora_demo.py`).
- Huấn luyện đối chứng `distilbert-base-uncased` trên tập phân loại cảm xúc SST-2 (`src/train_hf_peft.py`).

---

## 2. Cấu trúc thư mục

```text
Project/
├── data/
│   └── sst2_sample.csv            # Tập mẫu mô phỏng theo cấu trúc SST-2 (120 câu dự phòng offline)
├── figures/                       # Biểu đồ 300 DPI phục vụ Báo cáo & Slide
│   ├── lora_architecture.png      # Sơ đồ kiến trúc W_0 + (alpha/r) * BA & Merge
│   ├── lora_vs_qlora.png          # Sơ đồ đối chiếu luồng tính toán LoRA vs QLoRA
│   ├── params_comparison.png      # So sánh tham số lớp 1024x1024 (r=4, 8, 16)
│   ├── vram_breakdown.png         # Phân rã VRAM 7B: Full FT vs LoRA vs QLoRA
│   ├── loss_convergence.png       # Hội tụ hàm mất mát bài toán mô phỏng
│   └── hf_peft_convergence.png    # Kết quả huấn luyện thực tế DistilBERT PEFT
├── reports/
│   ├── BaoCao_Nhom_S08.docx       # Bản Word hoàn chỉnh (Bìa UEH + trang i–iii + 8 trang nội dung A4 + 2 trang TLTK & Phụ lục)
│   ├── BaoCao_Nhom_S08.pdf        # Bản PDF sẵn sàng nộp bài (14 trang tổng, đúng chuẩn 6–10 trang nội dung S08)
│   ├── N7_BaoCao_S08.docx         # Bản đồng bộ của BaoCao_Nhom_S08.docx
│   ├── N7_BaoCao_S08.pdf          # Bản đồng bộ của BaoCao_Nhom_S08.pdf
│   └── BaoCao_Nhom_S08.md         # Bản nguồn Markdown của Báo cáo nghiên cứu chuẩn IMRaD
├── results/                       # File JSON lưu log số liệu đo đạc thực nghiệm
├── slides/
│   ├── Slide_Nhom_S08.md          # Kịch bản 12 slide thuyết trình & ngân hàng 11 câu Q&A
│   ├── Slide_Nhom_S08.pptx        # Bộ slide PowerPoint 16:9 (12 trang chiếu) có chèn đủ 6 hình
│   └── Slide_Nhom_S08.pdf         # Bản PDF trình chiếu sẵn sàng nộp bài
├── src/
│   ├── __init__.py
│   ├── calculate_parameters.py    # Tính bảng tham số 1024x1024 & phân rã VRAM 7B
│   ├── lora_layer.py              # Cài đặt LoRALinear bằng PyTorch thuần + self-check
│   ├── plot_architecture.py       # Vẽ sơ đồ kiến trúc LoRA & đối chiếu LoRA vs QLoRA
│   ├── qlora_demo.py              # Mô phỏng NF4 + Double Quant & cấu hình HF QLoRA
│   ├── train_synthetic.py         # Thí nghiệm mô phỏng hạng nội tại r*=8
│   └── train_hf_peft.py           # Thí nghiệm thực tế DistilBERT (Full vs LoRA r=4, 16)
├── tests/
│   └── test_lora_layer.py         # Unit tests kiểm chứng LoRALinear & toán học tham số
├── main.py                        # Điểm vào thống nhất chạy trọn gói toàn bộ dự án
├── overall.md                     # Tài liệu đặc tả tổng quan ban đầu
├── pyproject.toml                 # Khai báo cấu hình dự án & thư viện chuẩn uv (PEP 621)
├── uv.lock                        # Khóa phiên bản thư viện đảm bảo tái lập 100% giữa các máy
└── README.md                      # Tài liệu hướng dẫn này
```

---

## 3. Phân công công việc nhóm (03 thành viên)

| Thành viên | Vai trò | Nhiệm vụ chính |
| :--- | :--- | :--- |
| **Nguyễn Văn Minh Triều** *(Nhóm trưởng)* | Lead Kỹ thuật & Tổng hợp | Nghiên cứu *Hu et al. (2022)*, cài đặt `calculate_parameters.py`, phân tích đánh đổi VRAM/Optimizer States, chủ trì biên tập Báo cáo. |
| **Ngô Trọng Phúc** | Thực nghiệm & Trực quan hóa | Cài đặt `lora_layer.py`, `train_synthetic.py`, `train_hf_peft.py`, vẽ sơ đồ `W + BA`, đóng gói mã nguồn & viết kết quả thảo luận. |
| **Nguyễn Phúc Vương** | Nghiên cứu Mở rộng & Slide | Nghiên cứu *Dettmers et al. (2023)* (`qlora_demo.py`), so sánh 5 phương pháp, phân tích phản biện giới hạn LoRA, thiết kế bộ Slide. |

---

## 4. Hướng dẫn cài đặt & thực thi trên PyCharm (Windows)

### Bước 1: Đồng bộ môi trường với `uv` (Khuyên dùng)
Dự án sử dụng trình quản lý gói hiện đại **[uv](https://docs.astral.sh/uv/)** giúp cài đặt nhanh và khóa phiên bản đồng nhất cho cả nhóm qua `uv.lock` (vẫn tự động tạo thư mục `.venv` tương thích hoàn toàn với PyCharm):

```powershell
# (Nếu máy chưa cài uv, chạy 1 lần lệnh sau trong PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Tự động tạo .venv và cài đặt toàn bộ thư viện đúng phiên bản trong uv.lock
uv sync
```
- **Cấu hình trên PyCharm:** Vào `Settings` $\rightarrow$ `Project` $\rightarrow$ `Python Interpreter` $\rightarrow$ `Add Interpreter` $\rightarrow$ `Existing` và trỏ tới `.venv\Scripts\python.exe` (hoặc chọn trực tiếp kiểu môi trường **uv** trên PyCharm bản mới).

### Bước 2: Chạy trọn gói toàn bộ dự án bằng 1 lệnh duy nhất (`main.py`)
Bấm trực tiếp nút **Run (`Play`)** trên file `main.py` trong PyCharm, hoặc chạy lệnh:
```powershell
# Tái lập đúng bộ số liệu chính thức trong Báo cáo & Slide trên GLUE/SST-2 gốc (500 train / 200 eval, 3 epochs)
uv run python main.py --full-hf

# Chạy nhanh chế độ offline (dùng tập mẫu mô phỏng data/sst2_sample.csv, ~20s)
uv run python main.py

# Tùy chọn chạy siêu nhanh chỉ phần toán học & PyTorch thuần (~2s, bỏ qua DistilBERT)
uv run python main.py --skip-hf
```

### Bước 3: (Tùy chọn) Chạy lẻ từng phần hoặc kiểm thử riêng
```powershell
# Chỉ chạy Unit Tests
uv run python -m unittest discover -s tests -v

# 1. Tính toán tham số 1024x1024, phân rã VRAM 7B & xuất biểu đồ
uv run python src/calculate_parameters.py

# 2. Kiểm thử tự động LoRALinear (torch.allclose(y_1, y_2, atol=1e-5))
uv run python src/lora_layer.py

# 3. Xuất sơ đồ kiến trúc LoRA
uv run python src/plot_architecture.py

# 4. Thí nghiệm hội tụ bài toán mô phỏng hạng nội tại r*=8
uv run python src/train_synthetic.py

# 5. Mô phỏng lượng tử hóa NF4 4-bit + Double Quantization
uv run python src/qlora_demo.py

# 6. Huấn luyện DistilBERT trên dữ liệu SST-2 mẫu (chạy nhanh, không phụ thuộc tải dataset)
uv run python src/train_hf_peft.py --quick --offline
```
Để chạy tập dữ liệu SST-2 đầy đủ hơn khi có kết nối mạng ổn định:
```powershell
uv run python src/train_hf_peft.py --epochs 3 --max-train-samples 500 --max-eval-samples 200
```

---

## 5. Lưu ý kỹ thuật về QLoRA trên Windows
Thư viện `bitsandbytes` dùng nhân CUDA đặc thù tối ưu cho **Linux / Google Colab**. Khi chạy cục bộ trên Windows/CPU:
- Module `src/qlora_demo.py` tự động kích hoạt chế độ mô phỏng chuẩn xác thuật toán lượng tử hóa **NF4 (16 mức phân vị Gauss)** và **Double Quantization** bằng PyTorch thuần để đo lường sai số MSE/Cosine Similarity và tỷ lệ nén bit/tham số.
- Hàm `build_qlora_peft_config()` trong `src/qlora_demo.py` cung cấp sẵn cấu hình `BitsAndBytesConfig` (`load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`) kết hợp `LoraConfig(target_modules="all-linear")` theo khuyến nghị của Dettmers et al. (2023) để chạy trực tiếp nếu nhóm chuyển sang Google Colab có GPU T4/A100.
