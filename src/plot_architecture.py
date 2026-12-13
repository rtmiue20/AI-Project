"""Programmatic diagram generators for LoRA architecture and LoRA vs QLoRA comparison.

Produces at 300 DPI for inclusion in the UEH report and seminar presentation slides:
- figures/lora_architecture.png: W_0 + (alpha / r) * B @ A forward & inference weight merge
- figures/lora_vs_qlora.png: Side-by-side comparison of LoRA (FP16) vs QLoRA (4-bit NF4 + DQ + Paged Optimizers)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    textcolor: str = "#111827",
    fontsize: float = 10.0,
    linestyle: str = "-",
    linewidth: float = 1.8,
    zorder: int = 3,
) -> None:
    """Draw a rounded rectangle with centered label."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.10,rounding_size=0.18",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=textcolor,
        linespacing=1.28,
        zorder=zorder + 1,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#374151",
    linewidth: float = 1.8,
    linestyle: str = "-",
    arrowstyle: str = "-|>,head_length=6.5,head_width=4.2",
    zorder: int = 4,
) -> None:
    """Draw a clean straight arrow between two coordinates."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        shrinkA=2,
        shrinkB=2,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def plot_lora_architecture(output_path: Path) -> None:
    """Render the LoRA forward computation and inference weight-merge diagram."""
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 10.8)
    ax.axis("off")

    # Title (ample space above Output box)
    ax.text(
        6.5,
        10.35,
        "Kiến trúc LoRA (Low-Rank Adaptation) & Cơ chế gộp trọng số suy luận",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#111827",
    )

    # Output node h
    _draw_box(
        ax,
        x=3.7,
        y=8.95,
        w=5.6,
        h=0.72,
        text="Đầu ra  $h = W_0 x + \\frac{\\alpha}{r} (B A) x$",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        textcolor="#065F46",
        fontsize=11.5,
    )

    # Sum node (+) cleanly separated below Output box
    sum_circle = plt.Circle(
        (6.5, 7.80), 0.38, facecolor="#ECFDF5", edgecolor="#059669", linewidth=2.0, zorder=4
    )
    ax.add_patch(sum_circle)
    ax.text(
        6.5, 7.80, "+", ha="center", va="center", fontsize=18, fontweight="bold", color="#065F46", zorder=5
    )

    # Input node x (bottom center)
    _draw_box(
        ax,
        x=5.15,
        y=1.95,
        w=2.7,
        h=0.74,
        text="Đầu vào  $x \\in \\mathbb{R}^{k}$",
        facecolor="#F3F4F6",
        edgecolor="#4B5563",
        fontsize=11,
    )

    # Left branch: Frozen W_0
    _draw_box(
        ax,
        x=1.0,
        y=4.20,
        w=3.9,
        h=2.0,
        text=(
            "Trọng số gốc đóng băng\n"
            "$W_0 \\in \\mathbb{R}^{d \\times k}$\n"
            "(requires_grad = False)"
        ),
        facecolor="#DCEEFB",
        edgecolor="#2B6CB0",
        textcolor="#1E3A8A",
        fontsize=10.5,
    )

    # Right branch: Trainable A -> B -> scaling
    _draw_box(
        ax,
        x=8.0,
        y=3.20,
        w=3.9,
        h=1.05,
        text="Ma trận $A \\in \\mathbb{R}^{r \\times k}$\nKhởi tạo $\\mathcal{N}(0, \\sigma^2)$ (Trainable)",
        facecolor="#FFEDD5",
        edgecolor="#C2410C",
        textcolor="#7C2D12",
        fontsize=10,
    )
    _draw_box(
        ax,
        x=8.0,
        y=4.85,
        w=3.9,
        h=1.05,
        text="Ma trận $B \\in \\mathbb{R}^{d \\times r}$\nKhởi tạo $= 0$ (Trainable)",
        facecolor="#FFEDD5",
        edgecolor="#C2410C",
        textcolor="#7C2D12",
        fontsize=10,
    )
    _draw_box(
        ax,
        x=8.45,
        y=6.45,
        w=3.0,
        h=0.68,
        text="Hệ số tỷ lệ: $\\times \\frac{\\alpha}{r}$",
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        textcolor="#78350F",
        fontsize=10.5,
    )

    # Branch badges positioned cleanly AWAY from all arrows
    ax.text(
        2.95,
        6.80,
        "Nhánh đóng băng (Base)",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#1E3A8A",
    )
    ax.text(
        9.95,
        7.82,
        "Nhánh thích ứng hạng thấp\n($r \\ll \\min(d, k)$)",
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color="#9A3412",
        linespacing=1.25,
    )

    # Arrows (routed cleanly without crossing any text labels)
    _draw_arrow(ax, (5.05, 2.32), (2.95, 4.08), color="#2B6CB0")
    _draw_arrow(ax, (7.95, 2.32), (9.95, 3.08), color="#C2410C")
    _draw_arrow(ax, (9.95, 4.35), (9.95, 4.75), color="#C2410C")
    _draw_arrow(ax, (9.95, 6.00), (9.95, 6.35), color="#D97706")
    # Route W_0 -> (+) from upper-right edge of W_0 to left edge of (+)
    _draw_arrow(ax, (4.70, 6.30), (6.12, 7.68), color="#2B6CB0")
    # Route Scaling -> (+) from left edge of Scaling to right edge of (+)
    _draw_arrow(ax, (8.35, 6.95), (6.88, 7.68), color="#D97706")
    # Route (+) -> Output h with crisp vertical gap
    _draw_arrow(ax, (6.5, 8.20), (6.5, 8.83), color="#059669")

    # Bottom Callout: wide container with cleanly wrapped 2-line text
    _draw_box(
        ax,
        x=0.75,
        y=0.35,
        w=11.5,
        h=1.12,
        text=(
            "Gộp trọng số khi triển khai (Zero Inference Latency):   "
            "$W_{\\text{deploy}} = W_0 + \\frac{\\alpha}{r} B A$\n"
            "$\\Rightarrow$ Kiến trúc tương đương mô hình gốc — Không tăng độ trễ và bộ nhớ suy luận!"
        ),
        facecolor="#EEF2FF",
        edgecolor="#4338CA",
        textcolor="#312E81",
        fontsize=10.2,
        linestyle="--",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_lora_vs_qlora(output_path: Path) -> None:
    """Render side-by-side architectural & memory-flow comparison of LoRA vs QLoRA."""
    fig, ax = plt.subplots(figsize=(13.6, 8.0))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    # Main Title
    ax.text(
        8.0,
        10.20,
        "So sánh kiến trúc và luồng tính toán: LoRA (FP16/BF16) vs. QLoRA (4-bit NF4)",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color="#111827",
    )

    # Two panel container frames
    left_panel = FancyBboxPatch(
        (0.35, 0.70),
        7.35,
        9.00,
        boxstyle="round,pad=0.08,rounding_size=0.22",
        facecolor="#F8FAFC",
        edgecolor="#3B82F6",
        linewidth=1.8,
        zorder=1,
    )
    right_panel = FancyBboxPatch(
        (8.30, 0.70),
        7.35,
        9.00,
        boxstyle="round,pad=0.08,rounding_size=0.22",
        facecolor="#FFFBEB",
        edgecolor="#D97706",
        linewidth=1.8,
        zorder=1,
    )
    ax.add_patch(left_panel)
    ax.add_patch(right_panel)

    # Panel headers
    ax.text(
        4.02,
        9.32,
        "A. LoRA (Hu et al., ICLR 2022)",
        ha="center",
        va="center",
        fontsize=12.2,
        fontweight="bold",
        color="#1E3A8A",
    )
    ax.text(
        11.98,
        9.32,
        "B. QLoRA (Dettmers et al., NeurIPS 2023)",
        ha="center",
        va="center",
        fontsize=12.2,
        fontweight="bold",
        color="#92400E",
    )

    # ==================== LEFT PANEL: LoRA ====================
    # Output h
    _draw_box(
        ax,
        x=1.55,
        y=8.25,
        w=4.95,
        h=0.60,
        text="Đầu ra $h = W_0 x + \\frac{\\alpha}{r}(BA)x$  (FP16/BF16)",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        textcolor="#065F46",
        fontsize=9.6,
    )
    # Sum circle (+)
    c_left = plt.Circle((4.02, 7.38), 0.30, facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.8, zorder=4)
    ax.add_patch(c_left)
    ax.text(4.02, 7.38, "+", ha="center", va="center", fontsize=15, fontweight="bold", color="#065F46", zorder=5)

    # Frozen W_0 (FP16)
    _draw_box(
        ax,
        x=0.75,
        y=4.45,
        w=3.05,
        h=1.90,
        text=(
            "Trọng số gốc $W_0$\n"
            "Lưu trữ: FP16 / BF16\n"
            "(16 bit/tham số)\n"
            "Đóng băng (~14.0 GB / 7B)"
        ),
        facecolor="#DBEAFE",
        edgecolor="#2563EB",
        textcolor="#1E3A8A",
        fontsize=8.9,
    )
    # LoRA Adapter A & B (FP16)
    _draw_box(
        ax,
        x=4.35,
        y=5.45,
        w=2.95,
        h=1.05,
        text="Ma trận $B$ (FP16, init=0)\nNhân tỷ lệ $\\times \\frac{\\alpha}{r}$",
        facecolor="#FFEDD5",
        edgecolor="#EA580C",
        textcolor="#7C2D12",
        fontsize=8.9,
    )
    _draw_box(
        ax,
        x=4.35,
        y=3.90,
        w=2.95,
        h=0.95,
        text="Ma trận $A$ (FP16, Trainable)\nThường gắn ở $W_q, W_v$",
        facecolor="#FFEDD5",
        edgecolor="#EA580C",
        textcolor="#7C2D12",
        fontsize=8.9,
    )
    # Input x
    _draw_box(
        ax,
        x=2.75,
        y=2.85,
        w=2.55,
        h=0.58,
        text="Đầu vào $x$ (FP16/BF16)",
        facecolor="#F3F4F6",
        edgecolor="#4B5563",
        fontsize=9.4,
    )
    # Optimizer box (GPU VRAM)
    _draw_box(
        ax,
        x=0.75,
        y=1.78,
        w=6.55,
        h=0.72,
        text=(
            "Bộ tối ưu: AdamW chuẩn (FP32 trên GPU VRAM) — chỉ lưu trạng thái cho $A, B$\n"
            "Triển khai: Gộp $W_{\\text{deploy}} = W_0 + \\frac{\\alpha}{r}BA$ $\\rightarrow$ 0 độ trễ suy luận"
        ),
        facecolor="#EFF6FF",
        edgecolor="#3B82F6",
        textcolor="#1E40AF",
        fontsize=8.5,
        linestyle="--",
    )
    # Bottom KPI bar Left
    _draw_box(
        ax,
        x=0.75,
        y=0.92,
        w=6.55,
        h=0.60,
        text="7B VRAM: ~20.42 GB (-77.31%)  |  Tốc độ huấn luyện: Chuẩn (1.0×)",
        facecolor="#1E3A8A",
        edgecolor="#1E3A8A",
        textcolor="#FFFFFF",
        fontsize=9.1,
    )

    # Arrows Left Panel
    _draw_arrow(ax, (2.70, 3.15), (2.28, 4.35), color="#2563EB")
    _draw_arrow(ax, (5.35, 3.15), (5.82, 3.80), color="#EA580C")
    _draw_arrow(ax, (5.82, 4.95), (5.82, 5.35), color="#EA580C")
    _draw_arrow(ax, (2.28, 6.45), (3.72, 7.30), color="#2563EB")
    _draw_arrow(ax, (5.82, 6.60), (4.32, 7.30), color="#EA580C")
    _draw_arrow(ax, (4.02, 7.70), (4.02, 8.15), color="#059669")

    # ==================== RIGHT PANEL: QLoRA ====================
    # Output h
    _draw_box(
        ax,
        x=9.50,
        y=8.25,
        w=4.95,
        h=0.60,
        text="Đầu ra $h = \\text{Dequant}(W_0^{\\text{NF4}})x + \\frac{\\alpha}{r}(BA)x$ (BF16)",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        textcolor="#065F46",
        fontsize=9.1,
    )
    # Sum circle (+)
    c_right = plt.Circle((11.98, 7.38), 0.30, facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.8, zorder=4)
    ax.add_patch(c_right)
    ax.text(11.98, 7.38, "+", ha="center", va="center", fontsize=15, fontweight="bold", color="#065F46", zorder=5)

    # Dequantize step (NF4 -> BF16)
    _draw_box(
        ax,
        x=8.70,
        y=5.92,
        w=3.05,
        h=0.80,
        text="Giải lượng tử động\nNF4 $\\rightarrow$ BF16 (tính toán)\n(Forward & Backward)",
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        textcolor="#92400E",
        fontsize=8.6,
    )
    # Frozen W_0 (4-bit NF4 + Double Quant)
    _draw_box(
        ax,
        x=8.70,
        y=3.90,
        w=3.05,
        h=1.35,
        text=(
            "Trọng số gốc $W_0^{\\text{NF4}}$\n"
            "4-bit NF4 + Double Quant\n"
            "(~4.127 bit/tham số)\n"
            "Đóng băng (~3.61 GB / 7B)"
        ),
        facecolor="#E0E7FF",
        edgecolor="#4338CA",
        textcolor="#312E81",
        fontsize=8.6,
    )
    # LoRA Adapter A & B (BF16, all-linear)
    _draw_box(
        ax,
        x=12.30,
        y=5.45,
        w=2.95,
        h=1.05,
        text="Ma trận $B$ (BF16, init=0)\nNhân tỷ lệ $\\times \\frac{\\alpha}{r}$",
        facecolor="#FFEDD5",
        edgecolor="#EA580C",
        textcolor="#7C2D12",
        fontsize=8.9,
    )
    _draw_box(
        ax,
        x=12.30,
        y=3.90,
        w=2.95,
        h=0.95,
        text="Ma trận $A$ (BF16, Trainable)\nGắn mọi lớp tuyến tính (all-linear)",
        facecolor="#FFEDD5",
        edgecolor="#EA580C",
        textcolor="#7C2D12",
        fontsize=8.5,
    )
    # Input x
    _draw_box(
        ax,
        x=10.70,
        y=2.85,
        w=2.55,
        h=0.58,
        text="Đầu vào $x$ (BF16)",
        facecolor="#F3F4F6",
        edgecolor="#4B5563",
        fontsize=9.4,
    )
    # Paged Optimizer box
    _draw_box(
        ax,
        x=8.70,
        y=1.78,
        w=6.55,
        h=0.72,
        text=(
            "Bộ tối ưu: Paged AdamW (GPU VRAM $\\leftrightarrow$ CPU RAM qua NVIDIA Unified Memory)\n"
            "Tự động hoán đổi trang khi gặp đỉnh bộ nhớ chuỗi dài $\\rightarrow$ Ngăn lỗi CUDA OOM"
        ),
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        textcolor="#78350F",
        fontsize=8.4,
        linestyle="--",
    )
    # Bottom KPI bar Right
    _draw_box(
        ax,
        x=8.70,
        y=0.92,
        w=6.55,
        h=0.60,
        text="7B VRAM: ~10.03 GB (-88.85%)  |  Tốc độ: chậm ~39%  |  Chạy 1 GPU",
        facecolor="#92400E",
        edgecolor="#92400E",
        textcolor="#FFFFFF",
        fontsize=8.6,
    )

    # Arrows Right Panel
    _draw_arrow(ax, (10.65, 3.15), (10.22, 3.80), color="#4338CA")
    _draw_arrow(ax, (13.30, 3.15), (13.78, 3.80), color="#EA580C")
    _draw_arrow(ax, (10.22, 5.35), (10.22, 5.82), color="#D97706")
    _draw_arrow(ax, (13.78, 4.95), (13.78, 5.35), color="#EA580C")
    _draw_arrow(ax, (10.22, 6.82), (11.68, 7.30), color="#D97706")
    _draw_arrow(ax, (13.78, 6.60), (12.28, 7.30), color="#EA580C")
    _draw_arrow(ax, (11.98, 7.70), (11.98, 8.15), color="#059669")

    # Footer citation
    ax.text(
        8.0,
        0.25,
        "Nguồn: Nhóm S08 tự thiết kế bằng src/plot_architecture.py, tổng hợp từ Hu et al. (ICLR 2022) & Dettmers et al. (NeurIPS 2023).",
        ha="center",
        va="center",
        fontsize=8.8,
        style="italic",
        color="#4B5563",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    lora_out = FIGURES_DIR / "lora_architecture.png"
    compare_out = FIGURES_DIR / "lora_vs_qlora.png"
    plot_lora_architecture(lora_out)
    plot_lora_vs_qlora(compare_out)
    print(f"Saved architecture diagram: {lora_out}")
    print(f"Saved LoRA vs QLoRA diagram: {compare_out}")


if __name__ == "__main__":
    main()
