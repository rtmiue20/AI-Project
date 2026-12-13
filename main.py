"""Unified entry point to run the entire S08 LoRA & QLoRA research pipeline.

Usage:
    # Run everything end-to-end (unit tests + all 6 modules in fast offline mode)
    uv run python main.py

    # Fast mathematical & pure-PyTorch check only (skip DistilBERT fine-tuning)
    uv run python main.py --skip-hf

    # Full online GLUE/SST-2 DistilBERT benchmark (500 train / 200 eval, 3 epochs)
    uv run python main.py --full-hf
"""

from __future__ import annotations

import argparse
import sys
import time
import unittest
from pathlib import Path
from typing import Callable, List, Tuple
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_console_utf8() -> None:
    """Ensure Windows terminals render Vietnamese logs cleanly."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def run_unit_tests() -> None:
    """Discover and execute all unit tests under tests/."""
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(PROJECT_ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Unit tests failed! Aborting pipeline.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đề tài S08 (UEH): Chạy trọn gói thực nghiệm LoRA & QLoRA"
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Bỏ qua bước chạy Unit Tests ban đầu",
    )
    parser.add_argument(
        "--skip-hf",
        action="store_true",
        help="Bỏ qua bước tinh chỉnh DistilBERT (chỉ chạy các module toán học & PyTorch nhanh)",
    )
    parser.add_argument(
        "--full-hf",
        action="store_true",
        help="Huấn luyện DistilBERT trên tập GLUE/SST-2 online (500 train / 200 eval, 3 epochs)",
    )
    return parser.parse_args()


def main() -> None:
    _configure_console_utf8()
    args = parse_args()

    from src import (
        calculate_parameters,
        lora_layer,
        plot_architecture,
        qlora_demo,
        train_hf_peft,
        train_synthetic,
    )

    def _run_hf_step() -> None:
        if args.full_hf:
            hf_argv = [
                "train_hf_peft.py",
                "--epochs",
                "3",
                "--max-train-samples",
                "500",
                "--max-eval-samples",
                "200",
            ]
        else:
            hf_argv = ["train_hf_peft.py", "--quick", "--offline"]
        with patch.object(sys, "argv", hf_argv):
            train_hf_peft.main()

    steps: List[Tuple[str, Callable[[], None]]] = []
    if not args.skip_tests:
        steps.append(("Bước 0: Kiểm thử đơn vị (Unit Tests)", run_unit_tests))

    steps.extend(
        [
            (
                "Bước 1: Tính toán tham số 1024x1024 & Phân rã VRAM 7B",
                calculate_parameters.main,
            ),
            (
                "Bước 2: Tự kiểm chứng LoRALinear thuần PyTorch & Gộp trọng số",
                lora_layer.verify_lora_layer,
            ),
            (
                "Bước 3: Vẽ sơ đồ kiến trúc LoRA & So sánh LoRA vs QLoRA",
                plot_architecture.main,
            ),
            (
                "Bước 4: Thí nghiệm hội tụ hạng nội tại thấp (r* = 8)",
                train_synthetic.main,
            ),
            (
                "Bước 5: Mô phỏng QLoRA 4-bit NF4 & Double Quantization",
                qlora_demo.main,
            ),
        ]
    )

    if not args.skip_hf:
        mode_label = "GLUE/SST-2 Online" if args.full_hf else "SST-2 Sample Offline"
        steps.append(
            (f"Bước 6: Tinh chỉnh DistilBERT với Hugging Face PEFT ({mode_label})", _run_hf_step)
        )

    banner = "=" * 78
    print(banner)
    print("ĐỀ TÀI S08 (UEH): LoRA & QLoRA — CHẠY TRỌN GÓI HỆ THỐNG THỰC NGHIỆM")
    print(banner)

    pipeline_t0 = time.perf_counter()
    timings: List[Tuple[str, float]] = []

    for idx, (title, fn) in enumerate(steps, start=1):
        print(f"\n>>> [{idx}/{len(steps)}] {title}")
        print("-" * 78)
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        timings.append((title, dt))

    total_dt = time.perf_counter() - pipeline_t0
    figures = sorted((PROJECT_ROOT / "figures").glob("*.png"))
    results = sorted((PROJECT_ROOT / "results").glob("*.json"))

    print(f"\n{banner}")
    print(f"HOÀN TẤT TOÀN BỘ DỰ ÁN TRONG {total_dt:.2f} GIÂY!")
    print(banner)
    for title, dt in timings:
        print(f"  [OK] {title:<64} ({dt:>5.2f}s)")

    print(f"\nBiểu đồ đã xuất ({len(figures)} files tại figures/):")
    for fig in figures:
        print(f"  - figures/{fig.name}")

    print(f"\nSố liệu thực nghiệm ({len(results)} files tại results/):")
    for res in results:
        print(f"  - results/{res.name}")
    print(banner)


if __name__ == "__main__":
    main()
