# BỘ SLIDE THUYẾT TRÌNH SEMINAR (12 TRANG CHIẾU)
**ĐỀ TÀI S08: LoRA & QLoRA — TINH CHỈNH MÔ HÌNH LỚN HIỆU QUẢ VỀ SỐ LƯỢNG THAM SỐ**  
*Học phần: Trí tuệ Nhân tạo (UEH) | Thời lượng: 10 phút trình bày + 5 phút phản biện*

> **Phân công điều phối thuyết trình (mỗi thành viên ~3.3 phút):**
> - **Slide 1 – 5 (~3.3 phút):** Nguyễn Phúc Vương *(Bối cảnh, Câu hỏi NC, So sánh 5 khái niệm, QLoRA & Tổng hợp phát hiện 2 bài báo gốc)*
> - **Slide 6 – 8 (~3.3 phút):** Nguyễn Văn Minh Triều *(Cơ sở toán học LoRA, Ví dụ tính tay $2\times 3$ + $1024 \times 1024$ & Bản chất VRAM)*
> - **Slide 9 – 12 (~3.4 phút):** Ngô Trọng Phúc *(Thực nghiệm PyTorch/PEFT, Bảng đánh đổi 5 trục, Hạn chế, Liên hệ môn học & Kê khai AI)*

---

## SLIDE 1: TRANG BÌA (TITLE SLIDE)
- **Tiêu đề lớn:** **LoRA & QLoRA: Tinh chỉnh Mô hình Lớn Hiệu quả về Số lượng Tham số**
- **Phụ đề:** Đề tài S08 — Học phần Trí tuệ Nhân tạo | Đại học Kinh tế TP. Hồ Chí Minh (UEH)
- **Nhóm thực hiện:**
  - Nguyễn Văn Minh Triều *(Nhóm trưởng — Toán học & Tổng hợp)*
  - Ngô Trọng Phúc *(Thực nghiệm & Trực quan hóa)*
  - Nguyễn Phúc Vương *(QLoRA, Tổng quan bài báo, Phản biện & Slide)*
- *Nguồn tham chiếu chính: Hu et al. (ICLR 2022) [1]; Dettmers et al. (NeurIPS 2023) [2].*

---

## SLIDE 2: BỐI CẢNH, CÂU HỎI NGHIÊN CỨU & NỖI ĐAU CỦA FULL FT
*(Người trình bày: Nguyễn Phúc Vương)*
- **Câu hỏi định hướng:** *Làm thế nào thích ứng mô hình hàng triệu–hàng tỷ tham số mà không cần cập nhật toàn bộ trọng số?*
- **Mô hình 7B ở FP16** đòi hỏi tới **80–160 GB VRAM** để tinh chỉnh toàn phần:
  - Trọng số gốc: **14 GB** | Gradients (FP16): **14 GB** | AdamW FP32 ($m_t, v_t$): **56 GB** | Activations: nhiều GB.
- **3 rào cản vận hành:** Chi phí lưu $N$ bản sao (14–100 GB/tác vụ); **Catastrophic Forgetting**; **Serial Adapters** làm tăng độ trễ suy luận.
- **Góc nhìn môn Cơ sở AI:** Bài toán *tác tử duy lý* (khung PEAS) tối ưu hiệu năng dưới ràng buộc phần cứng & *thu hẹp không gian tìm kiếm cục bộ* từ $\mathbb{R}^{dk}$ xuống $\mathbb{R}^{r(d+k)}$.
- *Nguồn: Đề tài S08 (UEH); Hu et al. (ICLR 2022) [1]; Houlsby et al. (ICML 2019) [3]; Loshchilov & Hutter (ICLR 2019) [10].*

---

## SLIDE 3: SO SÁNH 5 PHƯƠNG PHÁP THÍCH ỨNG MÔ HÌNH
*(Người trình bày: Nguyễn Phúc Vương)*
- **PEFT** là họ kỹ thuật tổng quát (gồm Adapters, Prefix/Prompt Tuning, LoRA, QLoRA).

| Phương pháp | Tham số cập nhật | VRAM huấn luyện | Lưu trữ đa tác vụ | Độ trễ suy luận |
| :--- | :---: | :---: | :---: | :---: |
| **Pre-training** | 100% (từ đầu) | Cực lớn | 1 bản gốc | Chuẩn |
| **Full Fine-tuning** | 100% | Rất lớn (80–160 GB) | $N$ bản sao lớn | Chuẩn (0 tăng thêm) |
| **Linear Probing** | Lớp đầu ra | Rất thấp | Rất gọn | Chuẩn |
| **Serial Adapters** | Lớp chèn tuần tự | Thấp | Gọn | **Tăng độ trễ** |
| **LoRA / QLoRA (PEFT)** | **Ma trận hạng thấp (< 1–3%)** | **Thấp / Rất thấp** | **Vài MB / tác vụ** | **Bằng 0 (sau gộp)** |

- *Nguồn: Nhóm tổng hợp từ Houlsby et al. (2019) [3], Hu et al. (2022) [1] và Dettmers et al. (2023) [2].*

---

## SLIDE 4: ĐỘT PHÁ CỦA QLoRA (DETTMERS ET AL., 2023)
*(Người trình bày: Nguyễn Phúc Vương)*
- **Mục tiêu:** Giải quyết bài toán nén *chính trọng số gốc $W_0$* từ 16-bit xuống 4-bit mà không sụt giảm độ chính xác.
- **3 trụ cột kỹ thuật:**
  1. **4-bit NormalFloat (NF4):** Định dạng 16 phân vị chuẩn tối ưu theo lý thuyết thông tin cho trọng số $\mathcal{N}(0, \sigma^2)$.
  2. **Double Quantization:** Lượng tử hóa luôn các hằng số absmax từ FP32 xuống FP8 (tiết kiệm thêm **~0.373 bit/tham số** $\approx 3$ GB cho 65B).
  3. **Paged Optimizers:** Hoán đổi tự động trạng thái optimizer GPU $\leftrightarrow$ CPU qua NVIDIA Unified Memory, chống lỗi OOM.
- **Đánh đổi:** Giải lượng tử động NF4 $\rightarrow$ BF16 làm thời gian huấn luyện chậm hơn **~39%** so với LoRA 16-bit.
- *Sơ đồ đối chiếu trực quan LoRA vs QLoRA:* `figures/lora_vs_qlora.png`
- *Nguồn: Dettmers et al. (NeurIPS 2023) [2]; Sơ đồ nhóm tự thiết kế bằng `src/plot_architecture.py`.*

---

## SLIDE 5: TỔNG HỢP PHÁT HIỆN TỪ 2 BÀI BÁO GỐC VS. PHẠM VI NHÓM S08
*(Người trình bày: Nguyễn Phúc Vương)*
- **Hu et al. (ICLR 2022) — LoRA [1] *(Kết quả bài báo gốc)*:**
  - **GPT-3 175B:** Giảm tới **$10{,}000\times$ tham số** (checkpoint 350 GB $\rightarrow$ **~35 MB**), giảm **$3\times$ VRAM** (1.2 TB $\rightarrow$ **350 GB**).
  - Chỉ với **4.7M–37.7M** tham số đạt ngang/vượt Full FT: WikiSQL (**74.0** vs 73.8), MNLI (**91.7** vs 89.5), SAMSum (**53.8** vs 52.0 ROUGE-1).
  - Chỉ cần $r \in \{1, 2, 4\}$ trên $W_q, W_v$; $\Delta W$ khuếch đại đặc trưng ít được nhấn mạnh trong $W_0$ (~$20\times$).
- **Dettmers et al. (NeurIPS 2023) — QLoRA [2] *(Kết quả bài báo gốc)*:**
  - **LLaMA 65B:** Giảm VRAM từ **$>780$ GB** xuống **$<48$ GB** (chạy trên **1 GPU 48 GB**; 33B trên 24 GB), bảo toàn hiệu năng 16-bit (MMLU 5-shot).
  - **Guanaco 65B:** Đạt **99.3% ChatGPT** trên Vicuna benchmark sau 24 giờ / 1 GPU (33B đạt **97.8%** sau 12 giờ).
  - **Phát hiện quan trọng:** Cần gắn LoRA lên **toàn bộ các lớp tuyến tính** (`all-linear`), không chỉ $Q, V$.
- **Tách bạch phạm vi Nhóm S08:** Nhóm tự thực hiện kiểm chứng toán học ($2\times 3$, $1024\times 1024$), cài đặt `LoRALinear`, mô phỏng NF4 và đối chứng DistilBERT 67M trên CPU để kiểm chứng nguyên lý.
- *Nguồn: Hu et al. (ICLR 2022) [1]; Dettmers et al. (NeurIPS 2023) [2].*

---

## SLIDE 6: CƠ CHẾ TOÁN HỌC CỦA LoRA & BẢNG KÝ HIỆU
*(Người trình bày: Nguyễn Văn Minh Triều)*
- **Giả thuyết hạng nội tại:** Cập nhật $\Delta W$ có hạng nội tại $r \ll \min(d, k)$ (Aghajanyan et al., 2021 [6]; Hu et al., 2022 [1]).
- **Công thức cốt lõi:**
  $$W' = W_0 + \frac{\alpha}{r} B A, \qquad h = W_0 x + \frac{\alpha}{r} (B A) x$$
  - $W_0 \in \mathbb{R}^{d \times k}$ (**Đóng băng**, FP16/NF4); $x \in \mathbb{R}^k$; $h \in \mathbb{R}^d$; $d, k, r \in \mathbb{Z}^+$; $\alpha \in \mathbb{R}^+$.
  - $A \in \mathbb{R}^{r \times k} \sim \mathcal{N}(0, \sigma^2)$ và $B \in \mathbb{R}^{d \times r} = 0$ (**Huấn luyện**, đảm bảo $\Delta W = 0$ tại bước 0).
- **Gộp trọng số suy luận:** $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA \Rightarrow$ **Zero Inference Latency**.
- *Hình minh họa:* `figures/lora_architecture.png`
- *Nguồn: Phương trình từ Hu et al. (ICLR 2022) [1]; Hình nhóm tự vẽ bằng `src/plot_architecture.py`.*

---

## SLIDE 7: VÍ DỤ TÍNH TOÁN SỐ (TÍNH TAY $2\times 3$ & LỚP $1024 \times 1024$)
*(Người trình bày: Nguyễn Văn Minh Triều)*
- **Ví dụ tính tay từng bước ($d=2, k=3, r=1, \alpha=2 \Rightarrow \frac{\alpha}{r}=2$):**
  - Nhánh song song (training): $h_{\text{base}} = W_0 x = [2.4,\ -0.2]^T$; $z = Ax = -0.4$; $\Delta h = 2(Bz) = [-0.24,\ 0.32]^T \Rightarrow h_{\text{train}} = [2.16,\ 0.12]^T$.
  - Gộp trọng số (inference): $W_{\text{deploy}} = W_0 + 2BA \Rightarrow h_{\text{deploy}} = W_{\text{deploy}} x = [2.16,\ 0.12]^T \equiv h_{\text{train}}$.
- **Định lượng giảm tham số trên lớp $1024 \times 1024$ (bỏ qua bias):**
  - **Full FT:** $1024 \times 1024 = \mathbf{1,048,576}$ tham số.
  - **LoRA ($r=4$):** $4 \times 2048 = \mathbf{8,192}$ (**Giảm 99.22%**) | **$r=8$:** $\mathbf{16,384}$ (**98.44%**) | **$r=16$:** $\mathbf{32,768}$ (**96.88%**).
- *Biểu đồ cột:* `figures/params_comparison.png`
- *Nguồn: Nhóm tự tính tay và kiểm chứng bằng `src/calculate_parameters.py` theo công thức Hu et al. [1].*

---

## SLIDE 8: PHẢN BIỆN MẤU CHỐT — THAM SỐ VS. VRAM THỰC TẾ
*(Người trình bày: Nguyễn Văn Minh Triều)*
- **Thông điệp cốt lõi:** **Giảm 99% tham số huấn luyện $\neq$ Giảm 99% VRAM GPU!**
- **Phân rã mô hình 7B** *(giả định $1\text{ GB}=10^9\text{ B}$, AdamW FP32, LoRA 0.5% trainable, Activations $= 6\text{ GB}$)*:
  - **Full FT (FP16):** $14 + 14 + 56 + 6 = \mathbf{90.00\text{ GB}}$.
  - **LoRA (FP16):** Triệt tiêu $>99\%$ Optimizer States & Gradients $\rightarrow \mathbf{20.42\text{ GB}}$ (**-77.31%**, vẫn còn 14 GB $W_0$ + 6 GB Activations).
  - **QLoRA (NF4+DQ):** Nén tiếp $W_0$ xuống ~3.61 GB $\rightarrow \mathbf{10.03\text{ GB}}$ (**-88.85%**), chạy được trên GPU 12–16 GB!
- *Biểu đồ phân rã VRAM:* `figures/vram_breakdown.png`
- *Nguồn: Nhóm tự mô hình hóa bằng `src/calculate_parameters.py` dựa trên [1], [2], [10].*

---

## SLIDE 9: KIỂM CHỨNG MÃ NGUỒN PYTORCH, SYNTHETIC & MÔ PHỎNG NF4
*(Người trình bày: Ngô Trọng Phúc)*
- **Cài đặt `LoRALinear` thuần PyTorch (`src/lora_layer.py` + `tests/`):**
  - 9/9 Unit tests đạt: `base_layer.weight.grad is None`, `from_linear()`, biên $r=0$, bắt lỗi siêu tham số, sai số gộp tối đa `1.43e-06` (`torch.allclose(..., atol=1e-5) == True`).
- **Thí nghiệm hạng nội tại thực $r^* = 8$ trên lớp $256\times 256$ (`src/train_synthetic.py`):**
  - $r=4 < r^*$: underfitting (`Val MSE = 3.5810`); $r=8, 16$: hội tụ sâu (`0.000339` & `0.000249`) chỉ với **5.86%–11.07%** tham số.
- **Mô phỏng lượng tử hóa 4-bit (`src/qlora_demo.py`, $1024\times 1024$):**
  - **NF4 vs Uniform INT4 (cùng 4.500 bpp):** NF4 giảm **8.33% RMSE** (`0.002008` $\rightarrow$ `0.001841`, Cosine `0.9958` vs `0.9950`).
  - **NF4 + Double Quant:** Tiết kiệm đúng **0.373 bpp** (`4.127 bpp`, nén **3.88×** so với FP16, MSE tăng chỉ +0.03%).
- *Biểu đồ hội tụ:* `figures/loss_convergence.png`
- *Nguồn: Kết quả tự thực nghiệm của nhóm (`results/synthetic_metrics.json`, `results/qlora_simulation.json`).*

---

## SLIDE 10: THỰC NGHIỆM ĐỐI CHỨNG DISTILBERT TRÊN GLUE/SST-2 GỐC
*(Người trình bày: Ngô Trọng Phúc)*
- **Thiết lập:** `distilbert-base-uncased` [5] (`q_lin`, `v_lin`); tập **GLUE/SST-2 gốc** (`nyu-mll/glue/sst2` [8], [9], 500 train / 200 eval, 3 epochs, 96 bước tối ưu, CPU).
- **Kết quả thực nghiệm (`results/hf_peft_metrics.json`):**
  - **Full FT (`lr=3e-5`):** 66.96M tham số (100%) | Acc **80.0%** | F1 **0.8039** | **98.57s** | Tensor State: **1,021.65 MiB** | Process RSS: **1,739.2 MiB**.
  - **LoRA $r=4$ (`lr=3e-4`):** **665,858** (0.98%; chỉ **73,728 = 0.11%** LoRA thuần) | Acc **78.0%** | F1 **0.7822** | **66.02s** | **265.57 MiB (-74.0%)** | RSS: **894.5 MiB (-48.6%)**.
  - **LoRA $r=16$ (`lr=3e-4`):** **887,042** (1.31%; chỉ **294,912 = 0.43%** LoRA thuần) | Acc **79.5%** | F1 **0.7897** | **72.15s** | **268.95 MiB (-73.7%)** | RSS: **926.8 MiB (-46.7%)**.
- **Điểm nhấn:** LoRA $r=16$ bám sát Full FT (79.5% vs 80.0%), nhanh hơn **1.37×**, giảm **73.7%** bộ nhớ tensor trạng thái và **46.7%** Process RSS thực tế.
- *Biểu đồ thực nghiệm:* `figures/hf_peft_convergence.png`
- *Nguồn: Kết quả tự thực nghiệm của nhóm (`src/train_hf_peft.py`); mô hình nền Sanh et al. [5]; dữ liệu GLUE/SST-2 [8], [9].*

---

## SLIDE 11: PHÂN TÍCH ĐÁNH ĐỔI 5 CHIỀU (TRADE-OFF MATRIX)
*(Người trình bày: Ngô Trọng Phúc)*

| Trục đánh đổi | Full Fine-tuning | LoRA (FP16/BF16) [1] | QLoRA (4-bit NF4 + DQ) [2] |
| :--- | :--- | :--- | :--- |
| **Chất lượng** | Trần cao nhất (domain shift lớn) | Ngang/sát Full FT (DistilBERT 79.5% vs 80.0%) | Khớp 16-bit khi gắn `all-linear` |
| **VRAM** | Rất lớn (~90 GB / 7B; >780 GB / 65B) | Giảm **~74–77%** (~20.4 GB / 7B) | Giảm **~89%** (~10.0 GB / 7B; <48 GB / 65B) |
| **Thời gian** | Chậm nhất (100% gradients) | Nhanh hơn (**1.37–1.49×** trên DistilBERT) | **Chậm ~39%** so với LoRA 16-bit (dequant) |
| **Suy luận & Lưu trữ** | 0 độ trễ, tốn $N$ bản sao lớn | **0 độ trễ sau gộp**, vài MB/tác vụ | Vài MB/tác vụ; cần giải lượng tử khi gộp |
| **Rủi ro thực nghiệm** | OOM, quên thảm khốc [7] | $r < r^*$ underfitting; nhạy `target_modules` | Phụ thuộc CUDA Linux; sai số nếu lệch chuẩn |

- *Nguồn: Tổng hợp từ Hu et al. [1], Dettmers et al. [2], Biderman et al. [7] và thực nghiệm nhóm S08.*

---

## SLIDE 12: KHI NÀO LoRA KHÔNG TỐI ƯU? KẾT LUẬN & KÊ KHAI AI
*(Người trình bày: Ngô Trọng Phúc)*
- **4 trường hợp LoRA/QLoRA không tối ưu:**
  1. **Domain shift cực lớn:** Ngôn ngữ hiếm / dữ liệu xa lạ hoàn toàn với tập tiền huấn luyện.
  2. **Nạp tri thức mới quy mô lớn:** *Biderman et al. (2024)* [7] chứng minh LoRA "học ít hơn, quên ít hơn" (hạng hiệu dụng Full FT lớn hơn 10–100×).
  3. **Serving đa adapter chưa gộp trong 1 batch:** Phát sinh chi phí tách nhánh tính toán.
  4. **Phần cứng QLoRA:** Phụ thuộc CUDA kernels trên Linux và chậm hơn ~39% [2].
- **Kết luận & Liên hệ môn Cơ sở AI:** LoRA/QLoRA hiện thực hóa tư duy *trừu tượng hóa không gian tìm kiếm* & *tác tử duy lý dưới ràng buộc tài nguyên*, đưa tinh chỉnh LLM về GPU phổ thông với 0 độ trễ suy luận.
- **Kê khai AI:** Công cụ AI chỉ hỗ trợ rà soát cấu trúc/code/LaTeX; mọi số liệu bài báo [1], [2], phép tính tay và log thực thi (`results/*.json`) đều do nhóm tự kiểm chứng độc lập.
- *Nguồn: Biderman et al. (TMLR 2024) [7]; Dettmers et al. (NeurIPS 2023) [2]; Tổng hợp & Kê khai của Nhóm S08.*

---

## PHỤ LỤC: NGÂN HÀNG CÂU HỎI PHẢN BIỆN SEMINAR (5 PHÚT HỎI ĐÁP)

1. **Tại sao ma trận $B$ phải khởi tạo bằng $0$ còn $A$ khởi tạo theo phân phối Gauss?**  
   *Gợi ý trả lời (Triều):* Để tại bước $0$, $\Delta W = BA = 0$, đảm bảo hàm đầu ra ban đầu giống hệt mô hình gốc $W_0$ mà không gây nhiễu ngẫu nhiên. Nếu cả $A$ và $B$ cùng bằng $0$, gradient truyền qua hai ma trận đều bằng $0$ và mô hình không thể học (symmetry trap).

2. **Ý nghĩa của hệ số tỷ lệ $\frac{\alpha}{r}$ là gì? Tại sao không giữ nguyên $\Delta W = BA$?**  
   *Gợi ý trả lời (Triều):* Khi tăng hoặc giảm hạng $r$, biên độ phương sai của tích $BA$ thay đổi tỷ lệ thuận theo $r$. Chia cho $r$ và nhân với hằng số $\alpha$ giúp chuẩn hóa độ lớn cập nhật, nhờ đó khi thử nghiệm nhiều mức $r$ khác nhau ta không phải tìm kiếm lại Learning Rate từ đầu.

3. **Tại sao giảm 99% tham số huấn luyện nhưng VRAM thực tế không giảm 99%?**  
   *Gợi ý trả lời (Triều):* Vì GPU vẫn bắt buộc phải giữ toàn bộ trọng số gốc $W_0$ (14 GB cho 7B FP16) và bộ nhớ kích hoạt trung gian (Activations) trong quá trình lan truyền thuận/ngược. Phần được cắt giảm mạnh là Gradients và AdamW Optimizer States (khoảng 75–78% tổng bộ nhớ Full Fine-tuning).

4. **Tại sao nói LoRA đạt "Zero Inference Latency" trong khi Serial Adapters lại làm chậm suy luận?**  
   *Gợi ý trả lời (Phúc):* Serial Adapters chèn thêm lớp phi tuyến tính nối tiếp nên không thể gộp đại số vào $W_0$. LoRA là phép cộng hai biến đổi tuyến tính cùng đầu vào $x$, do đó sau khi huấn luyện có thể cộng trực tiếp $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA$ và vứt bỏ nhánh phụ khi suy luận.

5. **Trong code `LoRALinear`, tại sao phải tính `(x @ A^T) @ B^T` thay vì tính `B @ A` trước rồi mới nhân `x`?**  
   *Gợi ý trả lời (Phúc):* Nếu tính $B \cdot A$ trước trong lúc training, ta tạo ra ma trận trung gian kích thước $d \times k$ tốn bộ nhớ $O(dk)$ và độ phức tạp $O(rdk)$. Nhân tuần tự $x A^T$ (chiếu xuống chiều $r$) rồi nhân $B^T$ giảm bộ nhớ trung gian và phép tính xuống $O(r(d+k))$.

6. **Khác biệt cốt lõi giữa NF4 (NormalFloat4) và INT4 thông thường trong QLoRA là gì?**  
   *Gợi ý trả lời (Vương):* INT4 chia khoảng giá trị thành các bậc cách đều nhau, lãng phí độ chính xác ở hai đuôi nơi ít trọng số xuất hiện. NF4 chia 16 mức theo phân vị xác suất đều nhau của phân phối chuẩn $\mathcal{N}(0, 1)$, tối ưu về mặt lý thuyết thông tin cho trọng số mạng nơ-ron.

7. **Double Quantization tiết kiệm bộ nhớ bằng cách nào và giải quyết nhược điểm gì?**  
   *Gợi ý trả lời (Vương):* Khi lượng tử hóa theo từng khối 64 trọng số, mỗi khối tốn 1 hằng số FP32 (32 bit), tức mất thêm $0.5$ bit/tham số. Double Quantization nén chính các hằng số này xuống FP8 theo khối 256 hằng số, giảm phần overhead xuống còn $\sim 0.127$ bit/tham số (tiết kiệm $\sim 0.373$ bit/tham số $\approx 3$ GB cho mô hình 65B).

8. **Nếu bài toán mới đòi hỏi dạy mô hình một ngôn ngữ lập trình hoàn toàn mới chưa từng có trong tiền huấn luyện, có nên dùng LoRA $r=4$ không?**  
   *Gợi ý trả lời (Vương):* Không nên. Theo *Biderman et al. (2024)*, các miền phức tạp như lập trình/toán học cần hạng hiệu dụng cao hơn LoRA mặc định 10–100×; dùng $r=4$ sẽ bị underfitting nghiêm trọng ("learns less"). Khi đó nên dùng Full Fine-tuning (continual pre-training) hoặc tăng $r$ rất lớn kết hợp mở khóa embedding/normalization.

9. **Vì sao trong thực nghiệm DistilBERT của nhóm, LoRA $r=4$ có tới 665,858 tham số huấn luyện trong khi $6 \times 2 \times 4 \times (768+768)$ chỉ bằng 73,728?**  
   *Gợi ý trả lời (Phúc):* Trong bài toán phân loại chuỗi (`TaskType.SEQ_CLS`), thư viện PEFT tự động mở khóa thêm đầu phân loại khởi tạo mới (`pre_classifier` $768\times 768 + 768 = 590,592$ và `classifier` $768\times 2 + 2 = 1,538$, tổng $592,130$ tham số). Như vậy phần adapter LoRA thuần thực chất chỉ chiếm **73,728 tham số (0.11%)**.

10. **Tại sao Hu et al. (2022) chỉ gắn LoRA lên $W_q, W_v$ là đủ, còn Dettmers et al. (2023) lại khuyến nghị gắn lên toàn bộ các lớp tuyến tính cho QLoRA?**  
    *Gợi ý trả lời (Vương):* Với QLoRA 4-bit, trọng số nền $W_0$ đã bị lượng tử hóa nên cần các adapter hạng thấp bù đắp sai số lượng tử hóa ở mọi phép chiếu tuyến tính (bao gồm cả các khối MLP/FFN). Dettmers et al. chứng minh thực nghiệm rằng gắn LoRA lên toàn bộ lớp tuyến tính là yếu tố quyết định nhất để QLoRA khớp hoàn toàn hiệu năng 16-bit Full Fine-tuning.

11. **Đề tài LoRA/QLoRA liên hệ thế nào với các kiến thức nền tảng của môn Cơ sở Trí tuệ nhân tạo?**  
    *Gợi ý trả lời (Vương / Triều):* Có hai cầu nối trực tiếp: (1) Theo khung **Tác tử duy lý & PEAS (Bài 1)**, LLM tinh chỉnh bằng LoRA/QLoRA tối đa hóa thước đo hiệu năng (**P**) dưới ràng buộc tài nguyên phần cứng của môi trường (**E**); (2) Theo tư duy **Trừu tượng hóa không gian trạng thái (Bài 2)** và **Tìm kiếm cục bộ (Bài 4)**, huấn luyện mạng nơ-ron là tối ưu hóa cục bộ trên không gian tham số liên tục cực lớn, còn LoRA thu hẹp không gian tìm kiếm từ $\mathbb{R}^{d\times k}$ xuống không gian con hạng thấp $\mathbb{R}^{r(d+k)}$ để giảm mạnh độ phức tạp bộ nhớ (*Space complexity*).
