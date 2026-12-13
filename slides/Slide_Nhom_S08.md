# BỘ SLIDE THUYẾT TRÌNH SEMINAR (12 TRANG CHIẾU)
**ĐỀ TÀI S08: LoRA & QLoRA — TỐI ƯU HÓA TINH CHỈNH MÔ HÌNH NGÔN NGỮ LỚN**  
*Học phần: Trí tuệ Nhân tạo (UEH) | Thời lượng: 10 phút trình bày + 5 phút phản biện*

> **Mạch kể chuyện (Storytelling Flow):**
> 1. **Hiểu bản chất (Slide 2–3):** Phân biệt *Parameter* trong code thường vs. *Trọng số* trong ML → Phóng to lên LLM 7B, 10B, GPT 175B.
> 2. **Nút thắt thực tế (Slide 4):** Hàng tỷ trọng số đòi hỏi phần cứng gì? Doanh nghiệp/cá nhân có đáp ứng nổi không?
> 3. **Giải pháp tối ưu (Slide 5–6):** Kỹ thuật **LoRA** & **QLoRA** giải quyết bài toán đó như thế nào?
> 4. **Cách làm & Bằng chứng (Slide 7–10):** Quy trình 5 bước triển khai, kết quả thực nghiệm PyTorch/DistilBERT và bảng đánh đổi.
> 5. **Thực chiến & Tương lai (Slide 11–12):** Case study ứng dụng AI Local cho doanh nghiệp (Namecard + Qwen2.5-3B) và hướng phát triển mới.

---

## SLIDE 1: TRANG BÌA (TITLE SLIDE)
- **Tiêu đề lớn:** **LoRA & QLoRA: Tối ưu hóa Tinh chỉnh Mô hình Ngôn ngữ Lớn**
- **Phụ đề:** Từ khái niệm Trọng số đến Ứng dụng AI Local cho Cá nhân & Doanh nghiệp
- **Thông tin học phần:** Đề tài S08 — Học phần Trí tuệ Nhân tạo | Đại học Kinh tế TP. Hồ Chí Minh (UEH)
- **Nhóm thực hiện:**
  - Nguyễn Văn Minh Triều *(Nhóm trưởng — Toán học & Tổng hợp)*
  - Ngô Trọng Phúc *(Thực nghiệm & Trực quan hóa)*
  - Nguyễn Phúc Vương *(QLoRA, Tổng quan bài báo & Phản biện)*

---

## SLIDE 2: GIẢI MÃ "PARAMETER" — CODE THƯỜNG VS. TRỌNG SỐ TRONG ML
- **Tránh nhầm lẫn kinh điển (trùng tên tiếng Việt "tham số"):**
  - **Lập trình truyền thống:** `calPoint(a, b, c, d)` → trả về `0.1*a + 0.2*b + 0.2*c + 0.5*d`
    - `a, b, c, d` là **đầu vào (Input / Features)** — *không* phải tham số mô hình.
    - Con người phải biết sẵn quy luật rồi **gõ cứng** các hệ số `0.1, 0.2, 0.2, 0.5`.
  - **Machine Learning (Học máy):**
    - Đưa dữ liệu lịch sử (ví dụ: *đi học trễ, học bài giỏi, hát hay* → *điểm thực tế*).
    - Máy **tự học** ra các **trọng số (Model Parameters / Weights)**: ví dụ `-0.2 × đi trễ + 0.5 × học giỏi + 0.3 × hát hay`.
    - Khi dự đoán: vẫn truyền thông tin sinh viên vào `model.predict(sinhvien)`, máy tự nhân với trọng số đã học để ra kết quả.
- **Ghi nhớ nhanh:** *Input* = dữ liệu đưa vào | *Model Parameters (Weights)* = con số "kiến thức" máy tự học | *Hyperparameters* = cấu hình người chọn (`lr`, `epochs`, rank `r`).

---

## SLIDE 3: TỪ 4 TRỌNG SỐ ĐẾN LLM 7B, 10B, GPT 175B — "MẤY TỶ THAM SỐ" LÀ GÌ?
- **Mạng nơ-ron & LLM** thực chất là **rất nhiều phép nhân tuyến tính $y = Wx + b$ xếp chồng lên nhau**:
  - **1 lớp Linear đơn lẻ** ($1024 \times 1024$) đã chứa $1{,}048{,}576$ (**~1 triệu**) trọng số $w$.
  - **1 mô hình LLM 7B (như LLaMA-7B):** xếp chồng **32 tầng Transformer** (mỗi tầng có ma trận Attention $W_Q, W_K, W_V, W_O$ + MLP khổng lồ) + bảng Embedding từ vựng → tổng cộng **~7 tỷ con số trọng số**.
- **Thang đo quy mô mô hình:**
  | Mô hình | Số tham số (Trọng số) | Dung lượng trọng số gốc (FP16) |
  | :--- | :---: | :---: |
  | **DistilBERT** *(thực nghiệm nhóm)* | **67 triệu (67M)** | ~0.13 GB |
  | **Qwen2.5-3B** *(chạy Local)* | **3 tỷ (3B)** | ~6 GB |
  | **LLaMA / Qwen 7B – 10B** | **7 – 10 tỷ** | ~14 – 20 GB |
  | **LLaMA 65B** | **65 tỷ** | ~130 GB |
  | **GPT-3 (175B)** | **175 tỷ** | ~350 GB |
- **Tóm lại:** "7B / 175B tham số" = **7 tỷ / 175 tỷ con số kiến thức** lưu trong các ma trận trọng số của mô hình.

---

## SLIDE 4: RÀO CẢN PHẦN CỨNG — DOANH NGHIỆP CÓ ĐÁP ỨNG ĐƯỢC KHÔNG?
- **Chạy thử (Inference) khác hoàn toàn với Dạy thêm (Full Fine-tuning):**
  - Để **Full Fine-tuning** mô hình **7B (FP16)**, GPU không chỉ chứa trọng số gốc (14 GB), mà phải gánh thêm:
    - **Gradients (FP16):** 14 GB
    - **Optimizer AdamW (FP32 — $m_t, v_t$):** **56 GB** *(ngốn bộ nhớ nhất!)*
    - **Activations trung gian:** ~6 GB
    - **Tổng VRAM cần thiết: ~90 GB** *(65B > 780 GB; GPT-3 175B ~ 1.2 TB!)*.
- **Thực tế tại cá nhân & hầu hết doanh nghiệp (SME):**
  - GPU phổ thông chỉ có **8–24 GB VRAM** (RTX 3060/4070/4090, Colab T4 16 GB) → **Tràn bộ nhớ (OOM), không thể chạy nổi!**
  - Thuê cụm GPU trung tâm dữ liệu (A100/H100 80 GB) quá đắt đỏ; lưu mỗi tác vụ 1 bản sao 14–100 GB bất khả thi.
- **Câu hỏi đặt ra:** *Làm sao để tinh chỉnh LLM ngay trên GPU phổ thông mà không làm mất hiệu quả?*
- *Biểu đồ minh họa:* `figures/vram_breakdown.png`

---

## SLIDE 5: KỸ THUẬT LoRA (LOW-RANK ADAPTATION) LÀ GÌ?
- **Ý tưởng cốt lõi (Hu et al., ICLR 2022):**
  - Khi dạy mô hình thêm 1 tác vụ mới, lượng thay đổi trọng số $\Delta W$ thực chất nằm trong một **không gian con hạng thấp** ($r \ll \min(d, k)$).
  - **Đóng băng** toàn bộ trọng số gốc $W_0$ (giữ nguyên 7 tỷ con số cũ), chỉ gắn thêm 2 ma trận phụ siêu nhỏ $A \in \mathbb{R}^{r \times k}$ và $B \in \mathbb{R}^{d \times r}$ để học $\Delta W = B \cdot A$.
- **Công thức toán học:**
  $$W' = W_0 + \frac{\alpha}{r} B A, \qquad h = W_0 x + \frac{\alpha}{r}(BA)x$$
  - Khởi tạo $A \sim \mathcal{N}(0, \sigma^2)$, $B = 0 \Rightarrow \Delta W = 0$ tại bước đầu (không làm nhiễu mô hình gốc).
- **Lợi thế đột phá:**
  - Giảm **97%–99% tham số phải huấn luyện**, giảm **~77% VRAM** (90 GB → 20.4 GB cho 7B).
  - **Zero Inference Latency:** Train xong gộp thẳng $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA$ → **tốc độ chạy thực tế không hề chậm đi!**
- *Hình minh họa:* `figures/lora_architecture.png`

---

## SLIDE 6: KỸ THUẬT QLoRA (QUANTIZED LoRA) LÀ GÌ?
- **Vấn đề còn sót lại của LoRA:** Dù đã cắt giảm gradient/optimizer, GPU vẫn phải chứa trọng số gốc $W_0$ ở 16-bit (**14 GB** cho 7B) → GPU 12–16 GB vẫn rất chật.
- **Đột phá của QLoRA (Dettmers et al., NeurIPS 2023):** Nén luôn trọng số gốc $W_0$ xuống **4-bit** nhờ 3 trụ cột:
  1. **4-bit NormalFloat (NF4):** Định dạng 16 mức phân vị chuẩn tối ưu theo lý thuyết thông tin cho trọng số phân phối chuẩn $\mathcal{N}(0, \sigma^2)$.
  2. **Double Quantization (DQ):** Lượng tử hóa luôn các hằng số chia tỷ lệ từ FP32 xuống FP8 → tiết kiệm thêm **0.373 bit/tham số** (~3 GB trên 65B).
  3. **Paged Optimizers:** Tự động hoán đổi bộ nhớ GPU ↔ CPU qua Unified Memory khi tăng đột biến, chống tràn OOM.
- **Kết quả & Đánh đổi:**
  - Giảm VRAM mô hình 7B từ **90 GB → ~10.03 GB (-88.85%)** — **chạy ngon trên 1 GPU phổ thông 12–16 GB!**
  - Đánh đổi: Thời gian train chậm hơn LoRA 16-bit khoảng **~39%** do phải giải nén động NF4 → BF16 ở mỗi bước tính toán.
- *Hình minh họa:* `figures/lora_vs_qlora.png`

---

## SLIDE 7: QUY TRÌNH 5 BƯỚC XÂY DỰNG & HUẤN LUYỆN LoRA / QLoRA
- **Bước 1 — Chọn Mô hình Nền (Base Model):** Tải trọng số pre-trained từ Hugging Face (DistilBERT, Qwen2.5-3B, LLaMA-7B...).
- **Bước 2 — Chuẩn bị Dữ liệu Nghiệp vụ:** Thu thập và làm sạch **300 – 1.000+ cặp mẫu** `(Input → Output chuẩn)` (ví dụ: câu văn → nhãn cảm xúc, hoặc Text OCR → JSON).
- **Bước 3 — Cấu hình & Gắn Adapter:**
  - Đóng băng $W_0$ (nếu là QLoRA: nạp $W_0$ dưới dạng **4-bit NF4 + DQ**).
  - Gắn ma trận LoRA ($r = 4, 8, 16$; $\alpha = 2r$) vào các lớp tuyến tính (`q_proj`, `v_proj` hoặc `all-linear`).
- **Bước 4 — Huấn luyện (Fine-tuning):** Chỉ tính gradient và cập nhật ~1% tham số $A, B$ → xuất ra file adapter siêu nhẹ (**vài MB – vài chục MB**).
- **Bước 5 — Gộp trọng số & Triển khai (Merge & Deploy):**
  - Gộp $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA$ (đảm bảo **0 độ trễ cộng thêm**).
  - Nếu chạy Local: convert sang **GGUF** để nạp vào **Ollama / llama.cpp** hoặc phục vụ qua **vLLM**.

---

## SLIDE 8: KIỂM CHỨNG TOÁN HỌC — GIẢM THAM SỐ & MÔ PHỎNG NF4
- **1. Kiểm chứng trên lớp Linear $1024 \times 1024$ (`src/calculate_parameters.py`):**
  - **Full Fine-tuning:** $1024 \times 1024 = \mathbf{1{,}048{,}576}$ tham số (100%).
  - **LoRA ($r=4$):** $4 \times 2048 = \mathbf{8{,}192}$ (**Giảm 99.22%**).
  - **LoRA ($r=8$):** $8 \times 2048 = \mathbf{16{,}384}$ (**Giảm 98.44%**).
  - **LoRA ($r=16$):** $16 \times 2048 = \mathbf{32{,}768}$ (**Giảm 96.88%**).
- **2. Kiểm chứng mã nguồn PyTorch (`src/lora_layer.py` + `tests/`):**
  - Đạt **9/9 Unit tests**: khóa hoàn toàn gradient của $W_0$, sai số gộp trọng số tối đa chỉ `1.43e-06` (`merge_verified = True`).
- **3. Mô phỏng QLoRA 4-bit NF4 (`src/qlora_demo.py`):**
  - **NF4 + Double Quant:** đạt **4.127 bit/tham số** (nén **3.88×** so với FP16, tiết kiệm đúng `0.373 bpp`), độ tương đồng **Cosine Similarity = 0.9958** (sai số gần như bằng 0).
- *Biểu đồ minh họa:* `figures/params_comparison.png`

---

## SLIDE 9: KẾT QUẢ THỰC NGHIỆM — HỘI TỤ RANK $r$ & DISTILBERT PEFT
- **1. Bài học chọn Rank $r$ (`src/train_synthetic.py`, bài toán có hạng thực $r^* = 8$):**
  - Chọn $r = 4 < r^*$: thiếu năng lực biểu diễn → **Underfitting** (`Val MSE = 3.5810`).
  - Chọn $r = 8$ hoặc $r = 16$: hội tụ cực sâu (`Val MSE = 0.00034` và `0.00025`) chỉ với **5.86%–11.07%** tham số.
- **2. Thực nghiệm DistilBERT 67M trên GLUE/SST-2 (`src/train_hf_peft.py`):**
  - **Full FT:** 66.96M tham số (100%) | Acc **80.0%** | 98.57s | Tensor State **1,021.7 MiB**.
  - **LoRA ($r=4$):** 0.98% tham số | Acc **78.0%** | **66.02s** | **265.6 MiB (-74.0%)**.
  - **LoRA ($r=16$):** 1.31% tham số | Acc **79.5%** *(bám sát Full FT)* | **72.15s (nhanh hơn 1.37×)** | **269.0 MiB (-73.7%)**.
- *Biểu đồ minh họa:* `figures/loss_convergence.png` & `figures/hf_peft_convergence.png`

---

## SLIDE 10: BẢNG ĐÁNH ĐỔI 5 CHIỀU & RANH GIỚI ỨNG DỤNG
- **Ma trận đánh đổi:**
  | Tiêu chí | Full Fine-tuning | LoRA (FP16) | QLoRA (4-bit NF4 + DQ) |
  | :--- | :---: | :---: | :---: |
  | **Tham số học** | 100% | ~0.5% – 3% | ~0.5% – 3% |
  | **VRAM (7B)** | ~90 GB | **~20.4 GB (-77%)** | **~10.0 GB (-89%)** |
  | **Tốc độ Train** | Chậm nhất | **Nhanh nhất** | Chậm hơn LoRA ~39% |
  | **Tốc độ Inference** | Chuẩn (0 trễ) | **0 độ trễ (sau gộp)** | Nhẹ VRAM / 0 trễ khi gộp |
  | **Lưu trữ / tác vụ** | ~14–100 GB | **Vài MB** | **Vài MB** |
- **Khi nào KHÔNG nên dùng LoRA / LLM?**
  1. **Dữ liệu bảng số (Excel/SQL):** Dự báo doanh thu, chấm điểm tín dụng → **ML truyền thống (XGBoost, LightGBM)** vẫn nhanh, rẻ và chính xác hơn.
  2. **Domain shift cực lớn:** Dạy ngôn ngữ mới hoàn toàn hoặc nạp kiến thức khổng lồ → cần Continual Pre-training / Full FT (*Biderman et al., 2024*).

---

## SLIDE 11: ỨNG DỤNG THỰC TẾ — AI LOCAL CHO CÁ NHÂN & DOANH NGHIỆP
- **Tư duy Transfer Learning thực chiến:** Thay vì mất nhiều năm gom hàng triệu dữ liệu để tự train từ đầu, doanh nghiệp lấy **AI nguồn mở có sẵn** + dùng **LoRA/QLoRA "dạy thêm nghiệp vụ riêng"**.
- **Case Study thực tế — Trích xuất trường Namecard Local với `Qwen2.5-3B`:**
  - **Pipeline:** `Ảnh Namecard → OCR → Text thô → Qwen2.5-3B (QLoRA) → JSON (Tên, Chức vụ, Công ty, SĐT, Email)`.
  - **Lộ trình tối ưu:** Thử Prompting/Few-shot trước → Fine-tune **QLoRA** với 300–1.000 mẫu trên GPU phổ thông (8–12 GB) khi gặp OCR nhiễu, song ngữ hoặc cần JSON chuẩn 100%.
  - **Lợi ích sống còn:** Chạy **100% Local** (Ollama/vLLM), **bảo mật tuyệt đối** dữ liệu khách hàng, không tốn phí API theo token.
- **Mở rộng sang doanh nghiệp:** Đọc hóa đơn/chứng từ kế toán, tóm tắt & rà soát hợp đồng pháp lý, chatbot CSKH nội bộ theo văn phong công ty.

---

## SLIDE 12: HƯỚNG PHÁT TRIỂN TƯƠNG LAI & KẾT LUẬN
- **4 hướng tiến hóa mạnh mẽ của hệ sinh thái LoRA:**
  1. **DoRA (Weight-Decomposed LoRA):** Tách trọng số thành *độ lớn* và *hướng*, giúp học sát Full Fine-tuning hơn nữa.
  2. **AdaLoRA & LoRA+:** Tự động phân bổ rank $r$ thông minh cho tầng quan trọng và tối ưu tốc độ học riêng cho $A, B$.
  3. **Multimodal LoRA (VLM):** Fine-tune trực tiếp mô hình đa phương thức (như `Qwen2.5-VL`) để đọc thẳng ảnh Namecard/Hóa đơn mà không cần bước OCR trung gian.
  4. **Multi-LoRA Serving (S-LoRA / Punica):** Nạp **1 mô hình gốc duy nhất** trên server để phục vụ đồng thời hàng chục adapter LoRA cho từng phòng ban (Kế toán, Pháp chế, Sales).
- **Thông điệp kết luận:**
  > *LoRA & QLoRA là bài toán tối ưu hóa kinh điển: thu hẹp không gian tìm kiếm tham số để biến LLM hàng tỷ trọng số thành công cụ AI cá nhân hóa, bảo mật và nằm gọn trong tầm tay mọi cá nhân & doanh nghiệp.*
- **Kê khai AI:** Công cụ AI chỉ hỗ trợ rà soát cấu trúc/code/slide; toàn bộ phép tính, mã nguồn PyTorch và số liệu thực nghiệm (`results/*.json`) đều do nhóm tự chạy và kiểm chứng độc lập.
