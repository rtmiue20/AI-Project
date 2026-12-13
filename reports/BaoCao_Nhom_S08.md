# BÁO CÁO NGHIÊN CỨU KHOA HỌC
**HỌC PHẦN: TRÍ TUỆ NHÂN TẠO (ARTIFICIAL INTELLIGENCE)**  
**TRƯỜNG ĐẠI HỌC KINH TẾ TP. HỒ CHÍ MINH (UEH)**

---

**ĐỀ TÀI S08: LoRA VÀ QLoRA — TINH CHỈNH MÔ HÌNH LỚN HIỆU QUẢ VỀ SỐ LƯỢNG THAM SỐ**

**Nhóm thực hiện (03 thành viên):**
1. **Nguyễn Văn Minh Triều** — *Nhóm trưởng (Lead Kỹ thuật & Tổng hợp dự án)*
2. **Ngô Trọng Phúc** — *Thực nghiệm & Trực quan hóa*
3. **Nguyễn Phúc Vương** — *Nghiên cứu Mở rộng & Thiết kế Slide*

---

## TÓM TẮT (ABSTRACT)

Sự bùng nổ của các Mô hình Ngôn ngữ Lớn (LLMs) mang lại năng lực tổng quát hóa vượt trội nhưng đặt ra rào cản lớn về tài nguyên phần cứng khi tinh chỉnh theo phương pháp truyền thống (Full Fine-tuning). Đối với một mô hình 7 tỷ tham số (7B) ở độ chính xác FP16, chi phí lưu trữ trọng số, đạo hàm (gradients) và trạng thái bộ tối ưu AdamW (optimizer states) vượt ngưỡng 80 GB VRAM, khiến việc huấn luyện trở nên bất khả thi trên phần cứng phổ thông. Nghiên cứu này phân tích và hiện thực hóa hai kỹ thuật Tinh chỉnh Hiệu quả về Số lượng Tham số (PEFT) tiêu biểu gồm **LoRA (Low-Rank Adaptation)** và **QLoRA (Quantized LoRA)**. Bằng phân tích toán học trên lớp tuyến tính $1024 \times 1024$, LoRA giảm tới **99.22%** số tham số cần huấn luyện tại hạng $r=4$ mà không làm tăng độ trễ suy luận nhờ cơ chế gộp trọng số $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA$. Đồng thời, báo cáo làm rõ bản chất sự khác biệt giữa mức giảm tham số huấn luyện và mức giảm VRAM thực tế, triển khai kiểm thử `LoRALinear` bằng PyTorch thuần, mô phỏng lượng tử hóa 4-bit NormalFloat (NF4) và thực nghiệm đối chứng trên mô hình `distilbert-base-uncased` với tập dữ liệu SST-2.

---

## 1. GIỚI THIỆU & ĐỘNG LỰC NGHIÊN CỨU (INTRODUCTION)

### 1.1. Bối cảnh bài toán
Trong kỷ nguyên Deep Learning hiện đại, mô hình Transformer tiền huấn luyện [4] (Pre-trained Foundation Models) đạt kích thước từ hàng trăm triệu đến hàng trăm tỷ tham số. Để thích ứng mô hình tổng quát vào các tác vụ chuyên biệt (phân loại cảm xúc, hỏi đáp tài chính, tóm tắt văn bản y khoa), phương pháp truyền thống là **Full Fine-tuning** — cập nhật toàn bộ ma trận trọng số của mô hình.

### 1.2. Bốn nỗi đau thực tế của Full Fine-tuning
1. **Khủng hoảng bộ nhớ phần cứng (VRAM Bottleneck):** Với mô hình 7B tham số ở định dạng FP16 (2 bytes/tham số), ngoài **14 GB** lưu trọng số gốc, quá trình huấn luyện bắt buộc phải lưu:
   - Đạo hàm (Gradients FP16): $7\text{B} \times 2 \text{ bytes} = 14\text{ GB}$.
   - Trạng thái bộ tối ưu AdamW [10] (lưu moment bậc một $m_t$ và bậc hai $v_t$ ở FP32): $2 \times 4 \text{ bytes} \times 7\text{B} = 56\text{ GB}$.
   - Bộ nhớ kích hoạt trung gian (Activations): nhiều GB tùy thuộc độ dài ngữ cảnh (context length) và batch size.
   $\Rightarrow$ Tổng nhu cầu lên tới **80–160 GB VRAM** (yêu cầu cụm GPU A100/H100 đắt đỏ), vượt xa khả năng của sinh viên, nhóm nghiên cứu nhỏ và doanh nghiệp vừa/nhỏ.
2. **Dư thừa lưu trữ & triển khai đa tác vụ (Storage & Serving Redundancy):** Khi triển khai cho $N$ bài toán khác nhau, Full Fine-tuning buộc phải lưu $N$ bản sao mô hình độc lập (14–100 GB/bản) và gây độ trễ cao khi chuyển đổi mô hình trên server suy luận [1].
3. **Hiện tượng quên thảm khốc (Catastrophic Forgetting):** Việc cập nhật toàn bộ tham số trên tập dữ liệu hẹp dễ phá vỡ tri thức tổng quát đã tích lũy trong giai đoạn tiền huấn luyện [7].
4. **Hạn chế của Serial Adapters cổ điển:** Các lớp Adapter chèn tuần tự [3] vào giữa các khối Transformer làm tăng chiều sâu tính toán, gây ra độ trễ suy luận (inference latency) đáng kể do không thể gộp trực tiếp vào trọng số gốc [1].

### 1.3. Câu hỏi nghiên cứu, mục tiêu và phạm vi thực hiện
* **Câu hỏi nghiên cứu định hướng:** *"Làm thế nào để thích ứng một mô hình có hàng triệu hoặc hàng tỷ tham số vào tác vụ chuyên biệt mà không cần cập nhật toàn bộ trọng số?"*
* **Mục tiêu nghiên cứu:** (1) Giải thích chặt chẽ cơ chế phân rã hạng thấp $W' = W_0 + \frac{\alpha}{r}BA$ và cơ chế lượng tử hóa 4-bit của QLoRA; (2) Định lượng mức tiết kiệm số tham số huấn luyện trên ma trận $1024 \times 1024$ và lý giải sự khác biệt với mức giảm VRAM GPU thực tế; (3) Tổng hợp có đối chiếu các phát hiện từ hai bài báo gốc [1], [2] và tự kiểm chứng nguyên lý thông qua mã nguồn PyTorch/PEFT.
* **Phạm vi nghiên cứu:** Báo cáo kết hợp tổng hợp học thuật ở quy mô LLM 33B–175B từ [1], [2] với chuỗi thí nghiệm tự xây dựng quy mô nhỏ trên CPU (kiểm chứng `LoRALinear`, bài toán hạng nội tại $r^*=8$, mô phỏng NF4 vs INT4, và tinh chỉnh đối chứng `distilbert-base-uncased` 67M trên tập GLUE/SST-2 gốc [8], [9]).

### 1.4. Liên hệ với nền tảng học phần Cơ sở Trí tuệ nhân tạo
Trong bức tranh tổng thể của học phần *Cơ sở Trí tuệ nhân tạo*, đề tài S08 thuộc mảng **Các mô hình AI hiện đại** (kỷ nguyên Deep Learning & Generative AI) nhưng chia sẻ trực tiếp các nguyên lý tư duy nền tảng của môn học:
* **Tác tử duy lý & Khung mô tả PEAS (Bài 1):** Một LLM được tinh chỉnh bằng LoRA/QLoRA đóng vai trò lõi ra quyết định của một *tác tử duy lý (rational agent)* — tìm cách tối đa hóa thước đo hiệu năng (**P**erformance: Accuracy, F1, chất lượng suy luận) dưới ràng buộc phần cứng và chi phí lưu trữ của môi trường triển khai (**E**nvironment: giới hạn VRAM 12–24 GB, phục vụ đa tác vụ).
* **Trừu tượng hóa không gian trạng thái & Độ phức tạp bộ nhớ (Bài 2) kết hợp Tìm kiếm cục bộ (Bài 4):** Quá trình tối ưu hóa trọng số mạng nơ-ron bằng AdamW bản chất là bài toán *tìm kiếm cục bộ trong không gian tham số liên tục cực lớn* nhằm cực tiểu hóa hàm mất mát $f(W)$ (tương đồng về bản chất tối ưu hóa lân cận với Leo đồi và Luyện kim mô phỏng). Thay vì tìm kiếm trên toàn bộ không gian $\mathbb{R}^{d \times k}$, LoRA áp đặt cấu trúc hạng thấp để trừu tượng hóa và thu hẹp không gian tìm kiếm xuống không gian con $\mathbb{R}^{r(d+k)}$, qua đó cắt giảm mạnh độ phức tạp bộ nhớ (*Space complexity*) — tương tự cách khai thác cấu trúc ràng buộc nhằm thu hẹp không gian tìm kiếm trong các bài toán CSP (Bài 6).

---

## 2. CƠ SỞ LÝ THUYẾT & TỔNG QUAN BÀI BÁO (THEORETICAL BACKGROUND & LITERATURE REVIEW)

### 2.1. Phân loại và so sánh 5 phương pháp thích ứng mô hình
Trong hệ sinh thái thích ứng mô hình lớn, **PEFT (Parameter-Efficient Fine-Tuning)** là **họ kỹ thuật tổng quát** nhằm tinh chỉnh mô hình bằng cách chỉ cập nhật một tỷ lệ rất nhỏ tham số (bao gồm các nhánh như Serial Adapters [3], Prefix/Prompt Tuning, LoRA [1] và QLoRA [2]). Bảng 1 phân biệt năm khái niệm nền tảng từ giai đoạn tiền huấn luyện đến các chiến lược tinh chỉnh hiện đại:

| Tiêu chí | Pre-training | Full Fine-tuning | Linear Probing | Serial Adapters [3] | PEFT tiêu biểu (LoRA [1] / QLoRA [2]) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phạm vi cập nhật** | Toàn bộ tham số (từ đầu) | Toàn bộ tham số | Chỉ lớp phân loại đầu ra | Các module chèn tuần tự nhỏ | Ma trận hạng thấp $A, B$ song song |
| **Tài nguyên VRAM** | Cực lớn (cụm GPU) | Rất lớn (80–160 GB cho 7B) | Rất thấp | Trung bình – Thấp | Thấp (LoRA) đến Rất thấp (QLoRA) |
| **Lưu trữ đa tác vụ** | 1 mô hình gốc | $N$ bản sao đầy đủ | 1 bản gốc + $N$ đầu ra nhỏ | 1 bản gốc + $N$ adapter | 1 bản gốc + $N$ file LoRA vài MB |
| **Độ trễ suy luận** | Chuẩn (Baseline) | Không tăng thêm | Không tăng thêm | **Tăng** do tính tuần tự | **Bằng 0** (khi gộp $W_0 + \frac{\alpha}{r}BA$) |
| **Năng lực biểu diễn** | Tổng quát tối đa | Cao (nhưng dễ quên tri thức) | Thấp (không chỉnh đặc trưng sâu) | Khá cao | Tương đương Full FT trên đa số tác vụ |

*Bảng 1: So sánh 5 phương pháp thích ứng mô hình ngôn ngữ lớn. Nguồn: Nhóm tự tổng hợp từ Houlsby et al. [3], Hu et al. [1] và Dettmers et al. [2].*

### 2.2. Cơ sở toán học của LoRA (Hu et al., ICLR 2022) [1]
Kế thừa **Giả thuyết chiều nội tại (Intrinsic Dimensionality Hypothesis)** của Aghajanyan et al. [6] — vốn chứng minh các mô hình ngôn ngữ tiền huấn luyện có thể thích ứng hiệu quả trong một không gian con số chiều rất nhỏ — Hu et al. [1] đề xuất giả thuyết rằng phần biến thiên trọng số $\Delta W$ khi tinh chỉnh cũng có **hạng nội tại (intrinsic rank)** rất thấp. Thay vì cập nhật trực tiếp ma trận trọng số tiền huấn luyện $W_0 \in \mathbb{R}^{d \times k}$, LoRA đóng băng hoàn toàn $W_0$ (`requires_grad = False`) và phân rã phần cập nhật thành tích của hai ma trận hạng thấp (Phương trình 1, phỏng theo [1]):

$$W' = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A \qquad (1)$$

Phương trình lan truyền thuận (forward pass) của một lớp tuyến tính được viết thành (Phương trình 2, [1]):

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} (B A) x \qquad (2)$$

Trong đó, vai trò trực quan của các thành phần cốt lõi gồm (bảng định nghĩa đầy đủ kèm miền giá trị và giả định được trình bày ở Mục 3.1):
* $W_0 \in \mathbb{R}^{d \times k}$: ma trận trọng số tiền huấn luyện ban đầu, được **đóng băng hoàn toàn** trong suốt quá trình lan truyền ngược (`requires_grad = False`).
* $A \in \mathbb{R}^{r \times k}$: ma trận chiếu giảm chiều, được **huấn luyện** và khởi tạo ngẫu nhiên theo phân phối chuẩn $\mathcal{N}(0, \sigma^2)$ (hoặc Kaiming uniform) để phá vỡ tính đối xứng.
* $B \in \mathbb{R}^{d \times r}$: ma trận chiếu phục hồi chiều, được **huấn luyện** và **khởi tạo toàn số 0** ($B = 0$), đảm bảo $\Delta W = B A = 0$ tại bước $0$ (mô hình giữ nguyên hành vi gốc trước khi huấn luyện).
* $r \ll \min(d, k)$: hạng (rank) của phép phân rã, là siêu tham số quyết định dung lượng biểu diễn của adapter (thường chọn $r \in \{4, 8, 16\}$).
* $\alpha$: hằng số tỷ lệ (scaling factor), giúp ổn định biên độ tín hiệu cập nhật $\frac{\alpha}{r}$ khi thay đổi hạng $r$, giảm nhu cầu chỉnh lại tốc độ học (learning rate).

**Tính năng gộp trọng số khi triển khai (Zero Inference Latency):** Sau khi huấn luyện xong, hai ma trận hạng thấp được nhân và cộng trực tiếp vào trọng số gốc (Phương trình 3, [1]):

$$W_{\text{deploy}} = W_0 + \frac{\alpha}{r} B A \qquad (3)$$

Nhờ tính chất tuyến tính này, mô hình triển khai có cấu trúc và thời gian suy luận giống hệt mô hình gốc $W_0$, hoàn toàn triệt tiêu độ trễ tăng thêm so với Serial Adapters [3].

![Kiến trúc LoRA và cơ chế gộp trọng số](../figures/lora_architecture.png)
*Hình 1: Sơ đồ kiến trúc LoRA ($W_0 + \frac{\alpha}{r}BA$) và cơ chế gộp trọng số suy luận. Nguồn: Nhóm tự vẽ bằng `src/plot_architecture.py`, phỏng theo Hu et al. [1].*

### 2.3. Cơ chế lượng tử hóa QLoRA (Dettmers et al., NeurIPS 2023) [2]
QLoRA [2] mở rộng LoRA nhằm nén bộ nhớ của chính trọng số gốc đóng băng $W_0$ mà vẫn bảo toàn hiệu năng tương đương tinh chỉnh 16-bit thông qua 3 đột phá:
1. **4-bit NormalFloat (NF4):** Định dạng kiểu dữ liệu 4-bit tối ưu theo lý thuyết thông tin cho các trọng số mạng nơ-ron vốn tuân theo phân phối chuẩn $\mathcal{N}(0, \sigma^2)$. Thay vì chia đều các mức lượng tử như INT4, NF4 đặt 16 mức chia theo các phân vị xác suất đều nhau của phân phối Gauss chuẩn hóa, giúp tập trung độ phân giải ở vùng gần $0$ nơi phần lớn trọng số hội tụ.
2. **Double Quantization (Lượng tử hóa kép):** Lượng tử hóa theo khối (blockwise, `blocksize = 64`) yêu cầu lưu hằng số chuẩn hóa absmax $c_1$ ở FP32 (tốn $32 / 64 = 0.500$ bit/tham số). Double Quantization lượng tử hóa tiếp các hằng số FP32 này xuống FP8 theo khối cấp hai (`dq_blocksize = 256`), giảm chi phí hằng số xuống $8 / 64 + 32 / (64 \times 256) \approx 0.127$ bit/tham số, tiết kiệm thêm **~0.373 bit/tham số** ($\approx 3$ GB cho mô hình 65B) [2].
3. **Paged Optimizers:** Tận dụng cơ chế *NVIDIA Unified Memory* để tự động phân trang trạng thái bộ tối ưu giữa GPU VRAM và CPU RAM khi gặp các đỉnh bộ nhớ (memory spikes) từ chuỗi đầu vào dài, giúp ngăn chặn lỗi `CUDA Out of Memory (OOM)` [2].

![So sánh kiến trúc và luồng tính toán giữa LoRA và QLoRA](../figures/lora_vs_qlora.png)
*Hình 2: So sánh trực quan kiến trúc, định dạng lưu trữ và luồng tính toán giữa LoRA (FP16/BF16) và QLoRA (4-bit NF4 + Double Quantization + Paged Optimizers). Nguồn: Nhóm tự thiết kế bằng `src/plot_architecture.py`, tổng hợp từ Hu et al. [1] và Dettmers et al. [2].*

### 2.4. Tổng quan phát hiện từ hai bài báo gốc và phân biệt với thực nghiệm của nhóm

Để đáp ứng yêu cầu đối chiếu tài liệu gốc và tách bạch nguồn bằng chứng, mục này tổng hợp các mục tiêu, đóng góp, phương pháp và **phát hiện thực nghiệm gốc (reported findings)** từ hai bài báo trọng tâm [1], [2], đồng thời vạch rõ ranh giới với các thí nghiệm quy mô nhỏ do nhóm tự triển khai.

#### 2.4.1. Bài báo bắt buộc: Hu et al. (ICLR 2022) — LoRA [1]
* **Mục tiêu & Đóng góp:** Giải quyết bài toán thích ứng các mô hình ngôn ngữ tiền huấn luyện cỡ lớn (RoBERTa, DeBERTa, GPT-2 và đặc biệt là GPT-3 175B) sang nhiều tác vụ chuyên biệt mà không phải cập nhật toàn bộ trọng số, không tạo độ trễ suy luận tăng thêm và dễ dàng chuyển đổi giữa nhiều tác vụ trên cùng một mô hình nền.
* **Phương pháp thực nghiệm gốc:** Đóng băng trọng số gốc $W_0$ và chèn các cặp ma trận hạng thấp $(A, B)$ song song vào các ma trận chiếu Self-Attention ($W_q, W_k, W_v, W_o$) trong kiến trúc Transformer [4], đối chứng với Full Fine-tuning, BitFit, Prefix-Tuning và các biến thể Serial Adapters [3].
* **Các phát hiện thực nghiệm nổi bật [1]:**
  1. **Hiệu năng ngang bằng hoặc vượt Full Fine-tuning trên GPT-3 175B (Bảng 4 bài báo gốc):** Trong khi Full Fine-tuning cập nhật toàn bộ **175,255.8M** tham số đạt **73.8%** (WikiSQL), **89.5%** (MNLI-matched) và **52.0 / 28.0 / 44.5** (ROUGE-1/2/L trên SAMSum), thì LoRA chỉ huấn luyện **4.7M tham số** đã đạt **91.7%** trên MNLI-matched và **53.8 / 29.8 / 45.9** trên SAMSum; với **37.7M tham số** LoRA đạt **74.0%** trên WikiSQL.
  2. **Giảm cực mạnh tham số, dung lượng lưu trữ và VRAM:** Trên GPT-3 175B, LoRA giảm tới **10,000×** số tham số huấn luyện (kích thước checkpoint lưu trữ mỗi tác vụ giảm từ **350 GB xuống ~35 MB**), giảm khoảng **3×** nhu cầu VRAM huấn luyện với Adam (từ **~1.2 TB xuống 350 GB**), và tăng tốc độ huấn luyện khoảng **25%** so với Full Fine-tuning do không cần tính đạo hàm cho đa số trọng số.
  3. **Hạng $r$ rất nhỏ và tập trung vào $(W_q, W_v)$ đã đủ tốt:** Khảo sát trên GPT-3 cho thấy phân bổ ngân sách tham số sang nhiều loại ma trận chiếu (đặc biệt cặp $W_q, W_v$ hoặc cả $W_q, W_k, W_v, W_o$) hiệu quả hơn việc dồn hạng lớn vào một ma trận duy nhất; ngay tại hạng rất nhỏ **$r \in \{1, 2, 4\}$**, hiệu năng đã gần đạt bão hòa và tăng lên $r = 64$ không đem lại lợi ích đáng kể.
  4. **Cơ chế khuếch đại đặc trưng của $\Delta W$ (Mục 7.3 bài báo gốc):** Phân tích phân rã giá trị kỳ dị (SVD) chỉ ra rằng $\Delta W$ không lặp lại các hướng kỳ dị mạnh nhất của $W_0$, mà **khuếch đại các hướng đặc trưng chuyên biệt ít được nhấn mạnh trong $W_0$** với hệ số khuếch đại khoảng **~20×** tại $r = 4$.

#### 2.4.2. Bài báo khuyến nghị: Dettmers et al. (NeurIPS 2023) — QLoRA [2]
* **Mục tiêu & Đóng góp:** Xóa bỏ nút cổ chai bộ nhớ từ chính trọng số gốc đóng băng $W_0$ khi tinh chỉnh các LLM 33B–65B, cho phép huấn luyện trên phần cứng đơn GPU phổ thông mà không làm suy giảm độ chính xác so với tinh chỉnh 16-bit.
* **Phương pháp thực nghiệm gốc:** Lưu trữ mô hình nền $W_0$ ở định dạng **4-bit NormalFloat (NF4)** kết hợp **Double Quantization**, giải lượng tử động sang **BF16** trong mỗi bước lan truyền thuận/ngược để cập nhật các adapter LoRA (BF16) bằng **Paged Optimizers**. Đánh giá trên hơn 1,000 mô hình thuộc các họ LLaMA (7B–65B), RoBERTa, T5 trên GLUE, MMLU (5-shot) và Vicuna benchmark.
* **Các phát hiện thực nghiệm nổi bật [2]:**
  1. **Giảm VRAM từ cụm máy chủ xuống 1 GPU đơn:** Full Fine-tuning 16-bit cho mô hình **65B** tiêu tốn **>780 GB VRAM**, trong khi QLoRA rút xuống **<48 GB** (chạy trọn vẹn trên **1 GPU 48 GB**; mô hình 33B chạy vừa trên **1 GPU 24 GB**). Riêng Double Quantization tiết kiệm **0.373 bit/tham số** ($\approx 3$ GB cho mô hình 65B).
  2. **Khôi phục trọn vẹn hiệu năng 16-bit & vượt trội của NF4:** Trên các benchmark chuẩn (MMLU 5-shot, GLUE), QLoRA 4-bit NF4 + Double Quantization đạt hiệu năng tương đương hoàn toàn với Full Fine-tuning 16-bit và LoRA 16-bit; đồng thời NF4 cho perplexity và độ chính xác tốt hơn rõ rệt so với 4-bit nguyên (INT4) và 4-bit dấu phẩy động chuẩn (FP4).
  3. **Dòng mô hình Guanaco:** Tinh chỉnh LLaMA trên tập dữ liệu hội thoại OASST1 bằng QLoRA tạo ra **Guanaco 65B** đạt **99.3%** mức hiệu năng của ChatGPT trên Vicuna benchmark chỉ sau **24 giờ** trên 1 GPU (MMLU 5-shot: **63.9%**), và **Guanaco 33B** đạt **97.8%** sau **12 giờ** (MMLU 5-shot: **64.1%**).
  4. **Phát hiện then chốt về vị trí chèn adapter (`all-linear`) & đánh đổi tốc độ:** Khác với thực hành phổ biến của LoRA 16-bit chỉ gắn vào $W_q, W_v$, Dettmers et al. [2] chứng minh yếu tố quyết định nhất để QLoRA 4-bit khớp hiệu năng 16-bit Full FT là **gắn adapter LoRA lên toàn bộ các lớp tuyến tính của khối Transformer** (bao gồm cả các lớp chiếu MLP/FFN), quan trọng hơn cả việc tăng hạng $r$. Bù lại, bước giải lượng tử động từ NF4 sang BF16 khiến thời gian huấn luyện của QLoRA **chậm hơn khoảng 39%** so với LoRA 16-bit.

#### 2.4.3. So sánh hai bài báo gốc và phân biệt với phần tự thực nghiệm của nhóm S08

| Khía cạnh | Bài báo gốc Hu et al. (ICLR 2022) [1] | Bài báo gốc Dettmers et al. (NeurIPS 2023) [2] | Thực nghiệm & Mô phỏng của Nhóm S08 *(tự xây dựng)* |
| :--- | :--- | :--- | :--- |
| **Trọng tâm nghiên cứu** | Giảm tham số huấn luyện & giữ 0 độ trễ suy luận nhờ phân rã hạng thấp $BA$ | Nén thêm trọng số gốc $W_0$ xuống 4-bit NF4 + Double Quant + Paged Optimizers | Kiểm chứng toán học, cài đặt `LoRALinear` thuần PyTorch, mô phỏng NF4 & đối chứng quy mô nhỏ |
| **Quy mô mô hình & phần cứng** | RoBERTa, DeBERTa, GPT-2, **GPT-3 175B** (cụm GPU V100/A100) | LLaMA **7B–65B**, RoBERTa, T5 (**1 GPU 24–48 GB**) | Lớp tuyến tính $1024\times 1024$, mô phỏng $256\times 256$, **DistilBERT 67M** [5] (CPU Windows) |
| **Tập dữ liệu / Benchmark** | GLUE, WikiSQL, MNLI, SAMSum, E2E NLG | GLUE, MMLU (5-shot), OASST1, Vicuna benchmark | Dữ liệu tổng hợp $r^*=8$, ma trận chuẩn $\mathcal{N}(0, 0.02^2)$, **GLUE/SST-2 gốc** (`nyu-mll/glue/sst2`) [8], [9] |
| **Phát hiện cốt lõi** | Giảm tới $10{,}000\times$ tham số & $3\times$ VRAM trên GPT-3 175B; $r \in \{1, 2, 4\}$ trên $W_q, W_v$ đạt ngang/vượt Full FT | 65B giảm từ $>780$ GB xuống $<48$ GB; Guanaco 65B đạt 99.3% ChatGPT; cần gắn LoRA vào **mọi lớp tuyến tính**; chậm hơn ~39% | Giảm 96.88–99.22% tham số ($1024\times 1024$); sai số gộp $1.43\times 10^{-6}$; NF4 giảm 8.33% RMSE so với INT4 & NF4+DQ nén 3.88×; DistilBERT LoRA $r=16$ đạt 79.5% vs Full FT 80.0% và giảm 73.7% bộ nhớ trạng thái |

*Bảng 2: Đối chiếu hai bài báo nghiên cứu gốc và tách bạch phạm vi với phần tự thực nghiệm của nhóm S08. Nguồn: Tổng hợp từ [1], [2] và kết quả tự thực nghiệm của nhóm ở Mục 3–4.*

> **Lưu ý tách bạch học thuật:** Toàn bộ số liệu cấp độ LLM 33B–175B (GPT-3, LLaMA/Guanaco, MMLU, Vicuna) trong Mục 2.4 là **phát hiện được báo cáo từ bài báo gốc [1], [2]**. Các phép tính số, mô phỏng PyTorch và thực nghiệm DistilBERT ở Mục 3 và Mục 4 là **sản phẩm do nhóm S08 tự thiết kế và thực thi** trên máy tính cá nhân nhằm kiểm chứng nguyên lý, không dùng để suy diễn trực tiếp hiệu năng cho mô hình hàng chục tỷ tham số.

---

## 3. PHƯƠNG PHÁP & VÍ DỤ TÍNH TOÁN SỐ (METHODOLOGY & MATHEMATICAL VERIFICATION)

### 3.1. Định nghĩa ký hiệu, đơn vị/miền giá trị và các giả định mô hình hóa

| Ký hiệu | Ý nghĩa | Miền giá trị / Đơn vị | Trạng thái trong LoRA |
| :--- | :--- | :--- | :--- |
| $k, d$ | Số chiều đầu vào và đầu ra của lớp tuyến tính | $k, d \in \mathbb{Z}^+$ (số đặc trưng / neuron) | Cố định theo kiến trúc mô hình |
| $x$ | Vector đặc trưng đầu vào | $x \in \mathbb{R}^{k}$ (số thực không thứ nguyên, FP16/BF16/FP32) | Dữ liệu đầu vào |
| $h$ | Vector đặc trưng đầu ra | $h \in \mathbb{R}^{d}$ (số thực không thứ nguyên) | Kết quả lan truyền thuận |
| $W_0$ | Ma trận trọng số tiền huấn luyện ban đầu | $W_0 \in \mathbb{R}^{d \times k}$ (FP16/BF16 với LoRA; NF4 4-bit với QLoRA) | **Đóng băng** (`requires_grad = False`) |
| $r$ | Hạng (rank) của phép phân rã ma trận | $r \in \mathbb{Z}^+,\ 1 \le r \ll \min(d, k)$ (thường $r \in \{4, 8, 16\}$) | Siêu tham số cố định trước huấn luyện |
| $\alpha$ | Hằng số tỷ lệ (scaling constant) | $\alpha \in \mathbb{R}^+$ (thường đặt $\alpha = r$ hoặc $\alpha = 2r$) | Siêu tham số cố định trước huấn luyện |
| $\alpha / r$ | Hệ số khuếch đại nhánh cập nhật hạng thấp | $\alpha / r \in \mathbb{R}^+$ (không thứ nguyên) | Hằng số chuẩn hóa biên độ cập nhật |
| $A$ | Ma trận chiếu giảm chiều | $A \in \mathbb{R}^{r \times k}$ (FP16/BF16/FP32), khởi tạo $\mathcal{N}(0, \sigma^2)$ | **Được huấn luyện** (`requires_grad = True`) |
| $B$ | Ma trận chiếu phục hồi chiều | $B \in \mathbb{R}^{d \times r}$ (FP16/BF16/FP32), khởi tạo $B = \mathbf{0}$ | **Được huấn luyện** (`requires_grad = True`) |
| $\Delta W$ | Ma trận cập nhật trọng số hạng thấp | $\Delta W = \frac{\alpha}{r}BA \in \mathbb{R}^{d \times k}$, $\text{rank}(\Delta W) \le r$ | Tổng hợp từ $A, B$ |
| $W', W_{\text{deploy}}$ | Ma trận trọng số sau thích ứng / sau khi gộp | $W' = W_0 + \Delta W \in \mathbb{R}^{d \times k}$ | Dùng trực tiếp khi suy luận |
| Bộ nhớ VRAM | Dung lượng bộ nhớ GPU ước lượng | Đơn vị GB theo quy ước thập phân ($1\text{ GB} = 10^9\text{ bytes}$); bit/tham số (bpp) | Đại lượng đánh giá tài nguyên |

*Bảng 3: Định nghĩa đầy đủ các ký hiệu, miền giá trị, đơn vị và trạng thái huấn luyện. Nguồn: Nhóm tổng hợp và chuẩn hóa từ Hu et al. [1] và Dettmers et al. [2].*

**Các giả định mô hình hóa được áp dụng xuyên suốt báo cáo:**
1. **Bỏ qua vector điều chỉnh (bias):** Khi tính số tham số lớp chiếu tuyến tính $d \times k$ (Mục 3.3), giả định không xét bias $b \in \mathbb{R}^d$ (phù hợp với các lớp chiếu $W_q, W_k, W_v, W_o$ không dùng bias trong nhiều kiến trúc LLM hiện đại và chuẩn tính toán của [1]).
2. **Giả thuyết hạng nội tại thấp:** Biến thiên trọng số tối ưu $\Delta W^*$ khi thích ứng tác vụ có thể xấp xỉ tốt bởi ma trận có hạng tối đa $r \ll \min(d, k)$ [1], [6].
3. **Giả định phân phối trọng số cho QLoRA NF4:** Các trọng số tiền huấn luyện $W_0$ được giả định tuân theo phân phối chuẩn đối xứng quanh $0$ ($\mathcal{N}(0, \sigma^2)$), do đó bảng mã 16 phân vị NF4 là tối ưu theo lý thuyết thông tin [2].
4. **Giả định ước lượng VRAM mô hình 7B (Mục 3.4):** Quy ước $1\text{ GB} = 10^9\text{ bytes}$; sử dụng bộ tối ưu **AdamW** [10] lưu hai trạng thái moment $(m_t, v_t)$ ở FP32 ($8\text{ bytes/tham số huấn luyện}$); tỷ lệ tham số huấn luyện của LoRA/QLoRA là $0.5\%$ tổng tham số; và cố định phần bộ nhớ kích hoạt trung gian (Activations) ở mức $6.00\text{ GB}$ giữa ba cấu hình để đối chiếu công bằng.

### 3.2. Ví dụ tính toán số từng bước cho phương trình $W' = W_0 + \frac{\alpha}{r}BA$

Để minh họa trực quan quy trình đại số của LoRA từ bước khởi tạo đến gộp trọng số suy luận, xét một lớp tuyến tính cỡ nhỏ với $d = 2,\ k = 3$, chọn hạng $r = 1 < \min(2, 3)$ và hệ số tỷ lệ $\alpha = 2 \Rightarrow \frac{\alpha}{r} = \frac{2}{1} = 2$. Cho vector đầu vào $x \in \mathbb{R}^{3}$ và ma trận trọng số gốc đóng băng $W_0 \in \mathbb{R}^{2 \times 3}$:

$$x = \begin{bmatrix} 2 \\ -1 \\ 3 \end{bmatrix}, \qquad W_0 = \begin{bmatrix} 0.5 & -0.2 & 0.4 \\ -0.1 & 0.6 & 0.2 \end{bmatrix}$$

* **Bước 0 — Kiểm chứng trạng thái khởi tạo ($t = 0$):**
  Tính nhánh đóng băng $W_0 x$:
  $$h_{\text{base}} = W_0 x = \begin{bmatrix} 0.5(2) + (-0.2)(-1) + 0.4(3) \\ (-0.1)(2) + 0.6(-1) + 0.2(3) \end{bmatrix} = \begin{bmatrix} 1.0 + 0.2 + 1.2 \\ -0.2 - 0.6 + 0.6 \end{bmatrix} = \begin{bmatrix} 2.4 \\ -0.2 \end{bmatrix}$$
  Tại thời điểm khởi tạo, $B^{(0)} = \begin{bmatrix} 0 \\ 0 \end{bmatrix} \Rightarrow \Delta W^{(0)} = 2 B^{(0)} A^{(0)} = \mathbf{0}_{2 \times 3}$. Suy ra $h^{(0)} = W_0 x = \begin{bmatrix} 2.4 \\ -0.2 \end{bmatrix}$, bảo toàn tuyệt đối đầu ra của mô hình tiền huấn luyện gốc.

* **Giai đoạn 1 — Lan truyền thuận trong khi huấn luyện (tính theo nhánh song song để tránh tạo ma trận $d \times k$):**
  Giả sử sau khi cập nhật gradient bằng AdamW [10], ta thu được cặp ma trận hạng thấp:
  $$A = \begin{bmatrix} 0.2 & 0.5 & -0.1 \end{bmatrix} \in \mathbb{R}^{1 \times 3}, \qquad B = \begin{bmatrix} 0.3 \\ -0.4 \end{bmatrix} \in \mathbb{R}^{2 \times 1}$$
  1. *Chiếu giảm chiều xuống không gian hạng $r = 1$:*
     $$z = A x = 0.2(2) + 0.5(-1) + (-0.1)(3) = 0.4 - 0.5 - 0.3 = -0.4 \in \mathbb{R}^{1}$$
  2. *Chiếu phục hồi chiều $d = 2$ và nhân hệ số tỷ lệ $\frac{\alpha}{r} = 2$:*
     $$\Delta h = \frac{\alpha}{r}(B z) = 2 \cdot \begin{bmatrix} 0.3 \\ -0.4 \end{bmatrix}(-0.4) = 2 \cdot \begin{bmatrix} -0.12 \\ 0.16 \end{bmatrix} = \begin{bmatrix} -0.24 \\ 0.32 \end{bmatrix}$$
  3. *Cộng hai nhánh song song (Phương trình 2):*
     $$h_{\text{train}} = h_{\text{base}} + \Delta h = \begin{bmatrix} 2.4 \\ -0.2 \end{bmatrix} + \begin{bmatrix} -0.24 \\ 0.32 \end{bmatrix} = \begin{bmatrix} 2.16 \\ 0.12 \end{bmatrix}$$

* **Giai đoạn 2 — Gộp trọng số để suy luận (Zero Inference Latency, Phương trình 3):**
  1. *Tính tích hạng thấp $BA \in \mathbb{R}^{2 \times 3}$:*
     $$B A = \begin{bmatrix} 0.3 \\ -0.4 \end{bmatrix} \begin{bmatrix} 0.2 & 0.5 & -0.1 \end{bmatrix} = \begin{bmatrix} 0.06 & 0.15 & -0.03 \\ -0.08 & -0.20 & 0.04 \end{bmatrix}$$
     *(Lưu ý: hàng 2 bằng $-\frac{4}{3}$ lần hàng 1 nên $\text{rank}(BA) = 1 = r$.)*
  2. *Nhân hệ số tỷ lệ $\frac{\alpha}{r} = 2$:*
     $$\Delta W = 2 B A = \begin{bmatrix} 0.12 & 0.30 & -0.06 \\ -0.16 & -0.40 & 0.08 \end{bmatrix}$$
  3. *Gộp trực tiếp vào trọng số gốc $W_{\text{deploy}} = W_0 + \Delta W$:*
     $$W_{\text{deploy}} = \begin{bmatrix} 0.5 & -0.2 & 0.4 \\ -0.1 & 0.6 & 0.2 \end{bmatrix} + \begin{bmatrix} 0.12 & 0.30 & -0.06 \\ -0.16 & -0.40 & 0.08 \end{bmatrix} = \begin{bmatrix} 0.62 & 0.10 & 0.34 \\ -0.26 & 0.20 & 0.28 \end{bmatrix}$$
  4. *Kiểm chứng đầu ra sau khi gộp:*
     $$h_{\text{deploy}} = W_{\text{deploy}} x = \begin{bmatrix} 0.62(2) + 0.10(-1) + 0.34(3) \\ (-0.26)(2) + 0.20(-1) + 0.28(3) \end{bmatrix} = \begin{bmatrix} 1.24 - 0.10 + 1.02 \\ -0.52 - 0.20 + 0.84 \end{bmatrix} = \begin{bmatrix} 2.16 \\ 0.12 \end{bmatrix} \equiv h_{\text{train}}$$

Ví dụ cho thấy đầu ra trước và sau khi gộp khớp chính xác hoàn toàn ($h_{\text{deploy}} = h_{\text{train}}$). Trên ma trận cực nhỏ $2 \times 3$, số tham số huấn luyện chỉ giảm nhẹ từ $6$ xuống $5$; tuy nhiên khi áp dụng lên các ma trận kích thước thực tế như $1024 \times 1024$ (Mục 3.3), mức tiết kiệm tham số đạt tới trên **96–99%**.

### 3.3. Tính toán số lượng tham số trên lớp tuyến tính $1024 \times 1024$
Xét một ma trận chiếu tuyến tính tiêu chuẩn trong Transformer với kích thước $d = 1024, k = 1024$ (theo giả định 1 bỏ qua bias):

* **Full Fine-tuning:** $\text{Params}_{\text{Full}} = d \times k = 1024 \times 1024 = 1,048,576$ tham số.
* **LoRA:** Chỉ huấn luyện cặp ma trận $A \in \mathbb{R}^{r \times k}$ và $B \in \mathbb{R}^{d \times r}$, nên tổng tham số huấn luyện là $\text{Params}_{\text{LoRA}} = r \times (d + k) = r \times 2048$.

Bảng 4 tổng hợp kết quả được tính toán tự động từ module `src/calculate_parameters.py`:

| Phương pháp | Công thức | Tham số huấn luyện | Tỷ lệ giữ lại (%) | Tỷ lệ giảm (%) |
| :--- | :--- | ---: | ---: | ---: |
| **Full Fine-tuning** | $1024 \times 1024$ | 1,048,576 | 100.00% | 0.00% |
| **LoRA ($r=4$)** | $4 \times (1024 + 1024)$ | 8,192 | 0.78% | **99.22%** |
| **LoRA ($r=8$)** | $8 \times (1024 + 1024)$ | 16,384 | 1.56% | **98.44%** |
| **LoRA ($r=16$)** | $16 \times (1024 + 1024)$ | 32,768 | 3.12% | **96.88%** |

*Bảng 4: So sánh số lượng tham số cần huấn luyện trên lớp tuyến tính $1024 \times 1024$. Nguồn: Nhóm tự tính toán qua `src/calculate_parameters.py` (`results/parameter_analysis.json`), theo công thức của Hu et al. [1].*

![So sánh số lượng tham số huấn luyện trên lớp 1024x1024](../figures/params_comparison.png)
*Hình 3: Biểu đồ so sánh số lượng tham số huấn luyện trên lớp $1024 \times 1024$ (thang logarit). Nguồn: Nhóm tự thực hiện bằng `src/calculate_parameters.py`.*

### 3.4. Thảo luận phản biện mấu chốt: Giảm 99% tham số có đồng nghĩa giảm 99% VRAM?
**Câu trả lời là KHÔNG.** Đây là điểm hiểu lầm phổ biến nhất khi tiếp cận PEFT. Qua phân tích mô hình 7B tham số theo Giả định 4 ở Mục 3.1 ($1 \text{ GB} = 10^9 \text{ bytes}$, AdamW [10], LoRA chiếm $0.5\%$ tham số huấn luyện và Activations cố định ở $6.00 \text{ GB}$ để so sánh tương đương):

| Cấu hình (Mô hình 7B) | Weights (GB) | Gradients (GB) | AdamW States (GB) | Activations (GB) | Tổng VRAM (GB) | Giảm VRAM thực tế |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Fine-tuning (FP16)** | 14.00 | 14.00 | 56.00 | 6.00 | **90.00** | 0.00% |
| **LoRA (FP16, 0.5% trainable)** | 14.07 | 0.07 | 0.28 | 6.00 | **20.42** | **77.31%** |
| **QLoRA (NF4 + Double Quant)** | 3.68 | 0.07 | 0.28 | 6.00 | **10.03** | **88.85%** |

*Bảng 5: Phân rã ước lượng bộ nhớ VRAM lý thuyết cho mô hình 7B. Nguồn: Nhóm tự mô hình hóa bằng `src/calculate_parameters.py` dựa trên cơ chế AdamW [10], LoRA [1] và QLoRA NF4+DQ [2].*

**Lý giải bản chất:**
1. **Trọng số gốc $W_0$ vẫn phải nằm trên GPU** để thực hiện lan truyền thuận ($14\text{ GB}$ ở LoRA FP16; chỉ khi dùng QLoRA 4-bit NF4 + Double Quant mới nén xuống còn $\approx 3.61\text{ GB}$ cho phần base weights).
2. **Bộ nhớ kích hoạt trung gian (Activations)** vẫn phải lưu qua các tầng đóng băng nhằm tính chuỗi đạo hàm ngược (chain rule) dẫn về các ma trận $A, B$.
3. **Nguồn tiết kiệm lớn nhất của LoRA đến từ việc triệt tiêu hơn 99% Gradients và Optimizer States** (từ $14 + 56 = 70\text{ GB}$ xuống còn $0.07 + 0.28 = 0.35\text{ GB}$ — chiếm **~75–78%** tổng mức VRAM ban đầu của Full Fine-tuning).

![Phân rã VRAM lý thuyết cho mô hình 7B](../figures/vram_breakdown.png)
*Hình 4: Biểu đồ phân rã ước lượng VRAM lý thuyết mô hình 7B so sánh Full FT, LoRA và QLoRA. Nguồn: Nhóm tự thực hiện bằng `src/calculate_parameters.py`.*

### 3.5. Thiết kế hệ thống mã nguồn thực nghiệm
Dự án được xây dựng hoàn chỉnh bằng Python (PyTorch & Hugging Face PEFT) với 6 module độc lập (điều phối qua `main.py`):
* `src/lora_layer.py`: Cài đặt lớp `LoRALinear(nn.Module)` thuần PyTorch, hỗ trợ `merge_weights()`, `unmerge_weights()` và tính đúng đắn tích chuỗi $(x A^T) B^T$.
* `src/calculate_parameters.py`: Tính bảng tham số $1024 \times 1024$, phân rã VRAM 7B và xuất biểu đồ.
* `src/plot_architecture.py`: Vẽ sơ đồ kiến trúc LoRA ($W_0 + \frac{\alpha}{r}BA$) và sơ đồ đối chiếu trực quan LoRA vs QLoRA (`figures/lora_vs_qlora.png`).
* `src/train_synthetic.py`: Thử nghiệm kiểm chứng hội tụ trên bài toán thích ứng tuyến tính $256 \times 256$ có hạng nội tại thực $r^* = 8$.
* `src/qlora_demo.py`: Mô phỏng lượng tử hóa **Uniform INT4**, **NF4 4-bit** theo khối (`blocksize=64`) và **Double Quantization** (`dq_blocksize=256`) trên ma trận trọng số chuẩn $1024 \times 1024$, kèm cấu hình `BitsAndBytesConfig` + `LoraConfig(target_modules="all-linear")` theo Dettmers et al. [2].
* `src/train_hf_peft.py`: Tinh chỉnh thực tế mô hình `distilbert-base-uncased` [5] trên tập **GLUE/SST-2 gốc** (`nyu-mll/glue/sst2`) [8], [9] (kèm file mẫu mô phỏng `data/sst2_sample.csv` dự phòng khi chạy `--offline`) cho 3 cấu hình: Full Fine-tuning, LoRA $r=4$, và LoRA $r=16$, tự động tách riêng tham số LoRA thuần vs đầu phân loại, kiểm đếm bộ nhớ tensor trạng thái PyTorch và đo Process RSS qua `psutil`.

---

## 4. KẾT QUẢ THỰC NGHIỆM & THẢO LUẬN (RESULTS & DISCUSSION)

### 4.1. Kiểm chứng toán học và phép gộp trọng số (`src/lora_layer.py` & `tests/`)
* Bộ kiểm thử đơn vị (`unittest`) trong `tests/test_lora_layer.py` vượt qua toàn bộ **9/9 test cases** (`0.14s`): khởi tạo $\Delta W = 0$, đóng băng hoàn toàn `base_layer.weight.grad == None`, chỉ cập nhật gradient cho `lora_A` và `lora_B`, phục hồi nguyên trạng khi gọi `unmerge_weights()`, bọc `from_linear()`, biên $r=0$, bắt lỗi siêu tham số âm/không dương (`ValueError`), khớp công thức tham số $1024 \times 1024$ và xác nhận NF4 vượt trội INT4 đều kèm mức tiết kiệm 0.373 bpp của Double Quantization.
* Kiểm tra phép gộp trọng số trên lớp $1024 \times 1024$ có bias ($r=8, \alpha=16$; `16,384` tham số huấn luyện trên tổng `1,065,984` tham số):
  * `torch.allclose(y_1, y_2, atol=1e-5)` trả về **`True`** với sai số tuyệt đối cực đại là **`1.43e-06`** (phát sinh từ sai số làm tròn dấu phẩy động FP32).

### 4.2. Thực nghiệm mô phỏng hạng nội tại (`src/train_synthetic.py`)
Trên bài toán thích ứng ma trận $256 \times 256$ (150 bước AdamW, `lr=0.01`, thiết bị CPU) có độ dịch chuyển trọng số đích $\Delta W^*$ mang hạng nội tại thực $r^* = 8$:

| Cấu hình | Tham số huấn luyện | Tỷ lệ huấn luyện | Final Train MSE | Final Val MSE | Thời gian (s) | Kiểm chứng gộp (`atol=1e-5`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Full Fine-tuning** | 65,792 | 100.00% | 0.002015 | 0.011912 | 0.2475 | — |
| **LoRA ($r=4$)** | 2,048 | 3.02% | 3.220882 | 3.581031 | 0.2347 | `True` |
| **LoRA ($r=8$)** | 4,096 | 5.86% | 0.000253 | 0.000339 | 0.2516 | `True` |
| **LoRA ($r=16$)** | 8,192 | 11.07% | 0.000232 | 0.000249 | 0.2461 | `True` |

*Bảng 6: Kết quả hội tụ trên bài toán thích ứng mô phỏng $256 \times 256$ với hạng nội tại thực $r^* = 8$. Nguồn: Kết quả tự thực nghiệm của nhóm bằng `src/train_synthetic.py` (`results/synthetic_metrics.json`).*

* **Nhận xét:** Khi $r=4 < r^*$, mô hình bị giới hạn dung lượng biểu diễn (underfitting) nên dừng ở mức `Final Val MSE = 3.581031`. Khi $r \ge r^*$ ($r=8$ hoặc $r=16$), LoRA đạt `Final Val MSE` thấp hơn cả Full Fine-tuning (`0.000339` và `0.000249` so với `0.011912`) khi chỉ huấn luyện **5.86% – 11.07%** tổng số tham số *(tính trên mẫu số `base + adapter` theo chuẩn PEFT)*; kết quả này **có thể do** ràng buộc hạng thấp hoạt động như một cơ chế điều chuẩn ẩn (giảm khớp theo nhiễu $\varepsilon$), đồng thời giúp AdamW hội tụ nhanh hơn trong không gian ít chiều ở giới hạn 150 bước.

![Đường cong hội tụ hàm mất mát trên bài toán mô phỏng](../figures/loss_convergence.png)
*Hình 5: Đường cong hội tụ Validation MSE (thang logarit) trên bài toán mô phỏng hạng nội tại $r^*=8$. Nguồn: Nhóm tự thực hiện bằng `src/train_synthetic.py`.*

### 4.3. Mô phỏng lượng tử hóa Uniform INT4, NF4 & Double Quantization (`src/qlora_demo.py`)
Thử nghiệm lượng tử hóa theo khối (`blocksize = 64`) trên ma trận trọng số chuẩn $1024 \times 1024$ ($1,048,576$ tham số, phân phối $\mathcal{N}(0, 0.02^2)$), so sánh giữa 16 mức chia đều (**Uniform INT4**) với 16 mức phân vị Gauss (**NF4**) và **Double Quantization** (`dq_blocksize = 256`, chuẩn hóa theo `absmax` gốc ở bước nén rồi giải lượng tử bằng hằng số $c_1$ đã nén 8-bit theo đúng thuật toán của Dettmers et al. [2]):

| Cấu hình lượng tử hóa | Bit / tham số | Nén so với FP16 | Nén so với FP32 | MSE | RMSE | Cosine Similarity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Uniform INT4 (`blocksize=64`)** | 4.500 | 3.56x | 7.11x | 4.0328e-06 | 0.002008 | 0.995015 |
| **NF4 (Single Quant)** | 4.500 | 3.56x | 7.11x | 3.3892e-06 | **0.001841** | **0.995775** |
| **NF4 + Double Quant (`dq_blocksize=256`)** | **4.127** | **3.88x** | **7.75x** | 3.3903e-06 | **0.001841** | 0.995770 |

*Bảng 7: So sánh mô phỏng nén lượng tử hóa 4-bit Uniform INT4, NF4 và Double Quantization trên ma trận $1024 \times 1024$. Nguồn: Kết quả tự mô phỏng của nhóm bằng `src/qlora_demo.py` (`results/qlora_simulation.json`), dựa trên thuật toán của Dettmers et al. [2].*

* **Nhận xét:**
  1. Ở cùng mức ngân sách bit (`4.500` bit/tham số), **NF4 giảm 8.33% sai số RMSE** (`0.002008` $\rightarrow$ `0.001841`, tương đương giảm ~16% MSE) và nâng Cosine Similarity từ `0.995015` lên `0.995775` so với Uniform INT4 nhờ tập trung độ phân giải ở vùng gần $0$.
  2. **Double Quantization** tiết kiệm thêm đúng **`0.373` bit/tham số** (khớp lý thuyết Dettmers et al., 2023 [2]), nâng tỷ lệ nén lên **3.88x** so với FP16, trong khi sai số MSE chỉ tăng cực kỳ không đáng kể (`3.3892e-06` $\rightarrow$ `3.3903e-06`, tương đương +0.03%).

### 4.4. Thực nghiệm tinh chỉnh DistilBERT với Hugging Face PEFT (`src/train_hf_peft.py`)
Thử nghiệm phân loại cảm xúc nhị phân trên tập dữ liệu chính thức **GLUE/SST-2** (`nyu-mll/glue/sst2` [8], [9], 500 mẫu train / 200 mẫu validation, 3 epochs, `batch_size=8`, `grad_accum=2`, tổng **96 bước tối ưu** AdamW [10], CPU FP32) với mô hình `distilbert-base-uncased` [5] (chèn LoRA vào `q_lin`, `v_lin` ở 6 tầng Transformer; chế độ `--offline` dùng tập mẫu mô phỏng `data/sst2_sample.csv` khi không có mạng). Hàm `_measure_training_memory()` tách bạch hai thước đo bộ nhớ (đơn vị `MiB = 2^{20} bytes`): (a) **bộ nhớ tensor trạng thái** (kiểm đếm `numel × element_size` của các tensor `Weights + Gradients + AdamW states` cấp phát ở bước cuối), và (b) **Process RSS thực đo** của tiến trình qua `psutil` (gồm Python runtime và Activations):

| Cấu hình | LR | Tham số huấn luyện *(LoRA thuần + Head)* | Tỷ lệ tổng *(LoRA thuần)* | Eval Loss | Accuracy | F1-Score | Thời gian (s) | Bộ nhớ Tensor State & Process RSS (MiB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Fine-tuning** | `3e-5` | 66,955,010 *(toàn mạng)* | 100.00% *(—)* | **0.4160** | **80.00%** | **0.8039** | 98.57 | 1,021.65 *(W:255.4+G:255.4+Opt:510.8)* \| RSS: 1,739.2 |
| **LoRA ($r=4, \alpha=8$)** | `3e-4` | 665,858 *(73,728 + 592,130)* | **0.98%** *(**0.11%**)* | 0.4182 | 78.00% | 0.7822 | **66.02** | **265.57** *(-74.00%; G+Opt:7.6)* \| **RSS: 894.5** *(-48.6%)* |
| **LoRA ($r=16, \alpha=32$)** | `3e-4` | 887,042 *(294,912 + 592,130)* | 1.31% *(0.43%)* | 0.4199 | **79.50%** | **0.7897** | 72.15 | **268.95** *(-73.67%; G+Opt:10.2)* \| **RSS: 926.8** *(-46.7%)* |

*Bảng 8: Kết quả đối chứng tinh chỉnh DistilBERT trên tập GLUE/SST-2 gốc (500 train / 200 eval, 3 epochs, 96 bước tối ưu). Nguồn: Kết quả tự thực nghiệm của nhóm bằng `src/train_hf_peft.py` (`results/hf_peft_metrics.json`), mô hình nền `distilbert-base-uncased` [5], dữ liệu GLUE/SST-2 [8], [9].*

* **Nhận xét:**
  1. **Hội tụ nhanh và chất lượng bám sát baseline công bằng:** Theo từng epoch (`1 -> 2 -> 3`), Full Fine-tuning tăng Accuracy `51.5% -> 80.5% -> 80.0%` (`Epoch 1`: Train Loss `0.6785`, Eval Loss `0.6510`, F1 `0.6712`; kết thúc **80.00% Accuracy**, `F1 = 0.8039`, `Eval Loss = 0.4160`). Nhờ tốc độ học lớn hơn 10× (`3e-4` vs `3e-5`), **LoRA ($r=16$)** hội tụ vững `79.50%` ngay từ Epoch 1 qua cả 3 epoch (chỉ thấp hơn **0.50 điểm %**, `Eval Loss = 0.4199`) và **LoRA ($r=4$)** đạt `74.5% -> 79.5% -> 78.0%`, trong khi huấn luyện nhanh hơn **1.37× – 1.49×** (`66.02s–72.15s` so với `98.57s`).
  2. **Tách bạch cấu thành tham số (khớp log `LOAD REPORT`):** Khi nạp `distilbert-base-uncased` cho tác vụ `SEQ_CLS`, log tải trọng số xác nhận `pre_classifier` và `classifier` (`592,130` tham số) được khởi tạo mới (`MISSING` từ checkpoint MLM gốc) nên mở khóa học cùng adapter. Trong `665,858` tham số huấn luyện của LoRA $r=4$, phần adapter LoRA thuần ở 6 tầng (`q_lin`, `v_lin`) chỉ gồm **$6 \times 2 \times 4 \times (768 + 768) = 73{,}728$ tham số (0.11%)**; tương tự LoRA $r=16$ chỉ có `294,912` tham số adapter thuần (**0.43%**).
  3. **Kiểm chứng thực nghiệm luận điểm bộ nhớ (Mục 3.4):** Dù giảm **98.69% – 99.02%** số tham số huấn luyện, bộ nhớ tensor trạng thái (kiểm đếm từ tensor PyTorch cấp phát ở FP32, trùng khớp công thức 16 B/tham số huấn luyện + 4 B/tham số đóng băng) giảm **73.67% – 74.00%** (`1,021.65` $\rightarrow$ `265.57–268.95 MiB`) vì trọng số nền đóng băng (`~255–259 MiB`) vẫn tồn tại trong bộ nhớ, còn Gradients và AdamW Optimizer States giảm **>98.7%** (`766.24` $\rightarrow$ `7.62–10.15 MiB`). Đồng thời, **Process RSS thực đo** của tiến trình giảm **46.7% – 48.6%** (`1,739.2` $\rightarrow$ `894.5–926.8 MiB`) do phần đệm runtime và Activations không giảm theo tham số.
  4. **Giới hạn quy mô thực nghiệm:** Thử nghiệm chỉ sử dụng lát cắt 500 mẫu train / 200 mẫu eval trên mô hình 67M tham số (CPU), nên kết quả chỉ mang tính kiểm chứng đối chứng nguyên lý, không thay thế benchmark toàn tập GLUE trên LLM nhiều tỷ tham số của [1], [2].

![Kết quả thực nghiệm DistilBERT PEFT trên SST-2](../figures/hf_peft_convergence.png)
*Hình 6: Đường cong Training Loss (3 epochs) và so sánh Validation Accuracy giữa Full FT và LoRA ($r=4, 16$) trên DistilBERT với tập GLUE/SST-2 gốc. Nguồn: Nhóm tự thực hiện bằng `src/train_hf_peft.py`.*

### 4.5. Phân tích đánh đổi 5 chiều và các trường hợp LoRA KHÔNG tối ưu

#### 4.5.1. Bảng tổng hợp sự đánh đổi 5 chiều (Trade-off Analysis)

| Trục đánh đổi | Full Fine-tuning (FP16) | LoRA (FP16 / BF16) [1] | QLoRA (4-bit NF4 + DQ) [2] |
| :--- | :--- | :--- | :--- |
| **1. Chất lượng mô hình** | Trần biểu diễn cao nhất, đặc biệt khi chuyển dịch miền lớn hoặc nạp tri thức mới sâu [7] | Tương đương hoặc sát Full FT trên đa số tác vụ thích ứng (GPT-3 175B [1]; DistilBERT $79.5\%$ vs $80.0\%$) | Khôi phục trọn vẹn hiệu năng 16-bit Full FT trên MMLU/Vicuna khi dùng NF4 và gắn `all-linear` [2] |
| **2. Mức sử dụng bộ nhớ VRAM** | Rất lớn (~90 GB cho 7B; $>780$ GB cho 65B [2]) | Giảm **~74–77%** (~20.42 GB cho 7B; 265.6 vs 1,021.7 MiB trên DistilBERT) nhờ triệt tiêu >99% Optimizer States & Gradients | Giảm **~89%** (~10.03 GB cho 7B; $<48$ GB cho 65B [2]), chạy được trên 1 GPU phổ thông nhờ nén $W_0$ xuống ~4.127 bpp |
| **3. Thời gian huấn luyện** | Chậm nhất (tính gradient và cập nhật 100% trọng số) | Nhanh hơn Full FT (~25% trên GPT-3 [1]; **1.37×–1.49×** trên DistilBERT của nhóm) | **Chậm hơn ~39%** so với LoRA 16-bit do chi phí giải lượng tử động NF4 $\rightarrow$ BF16 mỗi bước forward/backward [2] |
| **4. Hiệu quả suy luận & lưu trữ** | 0 độ trễ tăng thêm, nhưng lưu $N$ bản sao đầy đủ (14–100 GB/tác vụ) | **0 độ trễ tăng thêm** sau khi gộp $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA$; mỗi adapter chỉ vài MB (35 MB cho GPT-3 [1]) | Lưu adapter vài MB; khi suy luận cần giữ bản lượng tử hoặc giải lượng tử để gộp vào mô hình FP16/BF16 gốc |
| **5. Rủi ro thực nghiệm & siêu tham số** | Dễ gặp CUDA OOM, quên thảm khốc (*Catastrophic Forgetting* [7]), nhạy cảm `lr` nhỏ | $r < r^*$ gây underfitting (như $r=4$ ở Bảng 6); $r$ quá lớn dễ overfit tập nhỏ; nhạy chọn `target_modules` và tỷ lệ $\alpha / r$ | Phụ thuộc chặt CUDA kernels `bitsandbytes` trên Linux (kém tương thích Windows/CPU); thiếu `all-linear` dễ tụt chất lượng [2] |

*Bảng 9: Phân tích sự đánh đổi 5 chiều giữa Full Fine-tuning, LoRA và QLoRA. Nguồn: Nhóm tổng hợp từ [1], [2], [7] và kết quả thực nghiệm của nhóm (Bảng 5, 6, 7, 8).*

#### 4.5.2. Bốn trường hợp LoRA/QLoRA không phải lựa chọn tối ưu
Mặc dù LoRA và QLoRA mang lại hiệu quả vượt trội trong đa số bài toán thích ứng tác vụ (downstream task adaptation), nhóm chỉ ra **4 trường hợp phương pháp này không phải lựa chọn tối ưu**:
1. **Chuyển dịch miền dữ liệu cực lớn (Severe Domain Shift):** Khi bài toán mới sử dụng ngôn ngữ hiếm, ký hiệu đặc thù hoặc phân phối dữ liệu hoàn toàn xa lạ với tập tiền huấn luyện (ví dụ: chuyển một LLM tiếng Anh thuần túy sang đọc mã nhị phân, DNA, hoặc ngôn ngữ ít tài nguyên chưa từng học), không gian biểu diễn tầng thấp cần được tái cấu trúc toàn diện thay vì chỉ cập nhật hạng thấp.
2. **Nạp tri thức sự kiện quy mô lớn (Large-scale Knowledge Injection / Continual Pre-training):** Theo nghiên cứu thực nghiệm của Biderman et al. [7] (*"LoRA Learns Less and Forgets Less"*), Full Fine-tuning học được các cập nhật có hạng hiệu dụng lớn gấp **10–100×** cấu hình LoRA tiêu chuẩn; do bị giới hạn bởi số bậc tự do $r(d+k)$, LoRA chống quên tốt hơn nhưng học kém hơn Full Fine-tuning ở các miền phức tạp như lập trình hay toán học chuyên sâu.
3. **Độ trễ chuyển đổi adapter khi phục vụ hàng loạt yêu cầu không đồng nhất trên phần cứng biên:** Dù gộp trọng số đạt 0 độ trễ cho 1 tác vụ, nhưng nếu một hệ thống phục vụ song song hàng trăm adapter chưa gộp theo từng request trong cùng một batch, phép nhân nhánh phụ $(xA^T)B^T$ phát sinh chi phí lập lịch nhân (kernel launch overhead).
4. **Rủi ro tương thích phần cứng/hệ điều hành và đánh đổi tốc độ với QLoRA:** Thư viện `bitsandbytes` phụ thuộc chặt vào CUDA kernels tối ưu cho Linux; ngay cả trên GPU hỗ trợ, thao tác giải lượng tử động NF4 $\rightarrow$ BF16 vẫn làm tốc độ huấn luyện chậm hơn khoảng **39%** so với LoRA 16-bit [2], và nếu triển khai trên Windows/CPU thuần thì chi phí giải lượng tử sẽ càng bất lợi.

---

## 5. KẾT LUẬN (CONCLUSION)

Nghiên cứu đã làm sáng tỏ cơ sở lý thuyết, chứng minh số học và kiểm chứng thực nghiệm sức mạnh của cặp kỹ thuật **LoRA** và **QLoRA**. Việc đóng băng $W_0$ kết hợp phân rã hạng thấp $BA$ không chỉ cắt giảm đến **98–99%** tham số huấn luyện mà còn giữ nguyên tốc độ suy luận nhờ phép gộp $W_{\text{deploy}} = W_0 + \frac{\alpha}{r}BA$. Kết hợp thêm lượng tử hóa 4-bit NF4, Double Quantization và Paged Optimizers của QLoRA, bài toán tinh chỉnh LLM 7B–65B trở nên khả thi ngay trên GPU phổ thông 12–24 GB VRAM. Tuy nhiên, người kỹ sư AI cần tỉnh táo đánh giá sự đánh đổi giữa tiết kiệm bộ nhớ, hiện tượng giới hạn dung lượng khi $r$ quá nhỏ, và giới hạn của LoRA trong các bài toán đòi hỏi thay đổi miền dữ liệu sâu hoặc nạp lượng lớn tri thức mới.

---

## TÀI LIỆU THAM KHẢO (REFERENCES)

1. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, *"LoRA: Low-Rank Adaptation of Large Language Models,"* in *International Conference on Learning Representations (ICLR)*, 2022. URL: https://mlanthology.org/iclr/2022/hu2022iclr-lora/
2. T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, *"QLoRA: Efficient Finetuning of Quantized LLMs,"* in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023. URL: https://mlanthology.org/neurips/2023/dettmers2023neurips-qlora/
3. N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. De Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly, *"Parameter-Efficient Transfer Learning for NLP,"* in *International Conference on Machine Learning (ICML)*, 2019, pp. 2790–2799.
4. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, *"Attention Is All You Need,"* in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.
5. V. Sanh, L. Debut, J. Chaumond, and T. Wolf, *"DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter,"* in *NeurIPS Workshop on Energy Efficient Machine Learning and Cognitive Computing (EMC2)*, 2019.
6. A. Aghajanyan, S. Gupta, and L. Zettlemoyer, *"Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning,"* in *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2021, pp. 7319–7328.
7. D. Biderman, J. Portes, J. J. G. Ortiz, M. Paul, P. Greengard, C. Jennings, D. King, S. Havens, V. Chiley, J. Frankle, C. Blakeney, and J. P. Cunningham, *"LoRA Learns Less and Forgets Less,"* in *Transactions on Machine Learning Research (TMLR)*, 2024.
8. R. Socher, A. Perelygin, J. Wu, J. Chuang, C. D. Manning, A. Y. Ng, and C. Potts, *"Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank,"* in *Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2013, pp. 1631–1642.
9. A. Wang, A. Singh, J. Michael, F. Hill, O. Levy, and S. R. Bowman, *"GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding,"* in *International Conference on Learning Representations (ICLR)*, 2019.
10. I. Loshchilov and F. Hutter, *"Decoupled Weight Decay Regularization,"* in *International Conference on Learning Representations (ICLR)*, 2019.

---

## PHỤ LỤC: KÊ KHAI SỬ DỤNG CÔNG CỤ AI VÀ QUY TRÌNH TỰ KIỂM CHỨNG (AI USAGE DISCLOSURE)

Thực hiện đúng yêu cầu minh bạch học thuật của đề tài S08 (Học phần Trí tuệ Nhân tạo — UEH), nhóm kê khai rõ các công cụ AI đã sử dụng trong quá trình thực hiện dự án cùng quy trình tự kiểm chứng độc lập:

| Công cụ AI / Nền tảng | Mục đích sử dụng | Phạm vi không sử dụng | Quy trình nhóm tự kiểm chứng |
| :--- | :--- | :--- | :--- |
| **Trợ lý lập trình & soạn thảo AI (LLM / Agent trong IDE)** | Gợi ý cấu trúc mã nguồn PyTorch/matplotlib, hỗ trợ rà soát chuẩn định dạng Markdown/LaTeX, gợi ý rà soát thiếu sót so với rubric đề bài | Không sao chép nguyên văn nội dung bài báo; không bịa đặt hoặc thay đổi số liệu thực nghiệm đo được | 1. Đối chiếu mọi con số bài báo gốc [1], [2] trực tiếp với bảng/mục gốc.<br>2. Tự tính tay lại ví dụ ma trận $2\times 3$ (Mục 3.2) và kiểm thử tự động bằng `tests/test_lora_layer.py`.<br>3. Chạy thực thi thật trên môi trường `uv` cục bộ và kiểm tra khớp với `results/*.json`. |
| **Thư viện mã nguồn mở & Mô hình nền** (`PyTorch`, `Hugging Face Transformers`, `PEFT`, `distilbert-base-uncased`) | Triển khai thực nghiệm đối chứng Full Fine-tuning vs LoRA và mô phỏng lượng tử hóa NF4 | Không sử dụng làm nguồn trích dẫn lý thuyết thay cho bài báo khoa học | Đã ghi rõ phiên bản thư viện khóa cứng trong `uv.lock`, seed cố định (`seed=42`) để bảo đảm tái lập 100%. |

*Bảng A1: Kê khai minh bạch các công cụ AI, thư viện sử dụng và quy trình tự kiểm chứng của nhóm S08.*

**Cam kết trách nhiệm học thuật:** Toàn bộ ba thành viên trong nhóm đã đọc hiểu trực tiếp bài báo bắt buộc [1], bài báo khuyến nghị [2], tự rà soát lại mọi công thức, số liệu, biểu đồ và chịu hoàn toàn trách nhiệm về tính chính xác của báo cáo cũng như mã nguồn nộp lên hệ thống.
