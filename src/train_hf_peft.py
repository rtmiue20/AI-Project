"""DistilBERT SST-2 benchmark comparing Full Fine-tuning vs PEFT LoRA (r=4, r=16).

Runs cleanly on CPU (Windows PyCharm) or CUDA GPU, supporting both Hugging Face
GLUE/SST-2 online loading and an offline balanced CSV fallback (data/sst2_sample.csv).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = PROJECT_ROOT / "data" / "sst2_sample.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"


def _measure_training_memory(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure exact per-config PyTorch tensor state memory + CUDA VRAM or process RSS.

    Unlike process-lifetime PeakWorkingSetSize (which increases monotonically across
    sequential runs in one Python process), inspecting live parameter, gradient, and
    AdamW optimizer state buffers yields an exact per-configuration footprint on CPU,
    while CUDA reports hardware max_memory_allocated.
    """
    mib = 1024 ** 2
    weights_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    grads_bytes = sum(
        p.grad.nelement() * p.grad.element_size()
        for p in model.parameters()
        if p.grad is not None
    )
    optim_bytes = 0
    for state in optimizer.state.values():
        if isinstance(state, dict):
            for val in state.values():
                if isinstance(val, torch.Tensor):
                    optim_bytes += val.nelement() * val.element_size()

    weights_mb = round(weights_bytes / mib, 2)
    grads_mb = round(grads_bytes / mib, 2)
    optim_mb = round(optim_bytes / mib, 2)
    state_total_mb = round((weights_bytes + grads_bytes + optim_bytes) / mib, 2)
    process_rss_mb = round(psutil.Process().memory_info().rss / mib, 2)

    if device.type == "cuda" and torch.cuda.is_available():
        peak_mb = round(torch.cuda.max_memory_allocated(device) / mib, 2)
        label = "Peak CUDA VRAM (MB)"
    else:
        peak_mb = state_total_mb
        label = "Measured Train State (MB)"

    return {
        "peak_memory_mb": peak_mb,
        "memory_metric_label": label,
        "weights_mb": weights_mb,
        "gradients_mb": grads_mb,
        "optimizer_states_mb": optim_mb,
        "measured_train_state_mb": state_total_mb,
        "process_rss_mb": process_rss_mb,
    }


def _count_parameter_breakdown(model: torch.nn.Module) -> Dict[str, Any]:
    """Decompose trainable parameters into LoRA adapters, classifier head, and backbone."""
    total_params = 0
    trainable_params = 0
    lora_adapter_params = 0
    classifier_head_params = 0

    for name, p in model.named_parameters():
        n = p.numel()
        total_params += n
        if p.requires_grad:
            trainable_params += n
            if "lora_" in name:
                lora_adapter_params += n
            elif "classifier" in name or "pre_classifier" in name:
                classifier_head_params += n

    backbone_trainable_params = trainable_params - lora_adapter_params - classifier_head_params
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "lora_adapter_params": int(lora_adapter_params),
        "classifier_head_params": int(classifier_head_params),
        "backbone_trainable_params": int(backbone_trainable_params),
        "trainable_pct": round((trainable_params / total_params) * 100.0, 4),
        "lora_adapter_pct": round((lora_adapter_params / total_params) * 100.0, 4),
    }


def _load_sst2_splits(
    offline: bool,
    max_train_samples: int | None,
    max_eval_samples: int | None,
    seed: int,
) -> Tuple[Dataset, Dataset, str, str]:
    """Load train/validation splits from official glue/sst2 or synthetic offline CSV fallback."""
    if not offline:
        last_exc: Exception | None = None
        for repo_id, config_name in (("nyu-mll/glue", "sst2"), ("stanfordnlp/sst2", None), ("glue", "sst2")):
            try:
                ds = (
                    load_dataset(repo_id, config_name)
                    if config_name is not None
                    else load_dataset(repo_id)
                )
                train_ds = ds["train"].shuffle(seed=seed)
                eval_ds = ds["validation"]
                if max_train_samples is not None:
                    train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
                if max_eval_samples is not None:
                    eval_ds = eval_ds.select(range(min(max_eval_samples, len(eval_ds))))
                source_label = f"{repo_id}/{config_name}" if config_name else repo_id
                return (
                    train_ds,
                    eval_ds,
                    source_label,
                    "Official Stanford Sentiment Treebank v2 via Hugging Face GLUE (Socher et al., 2013; Wang et al., 2019).",
                )
            except Exception as exc:
                last_exc = exc
        print(f"[WARN] Could not load official SST-2 online ({last_exc}); falling back to {DATA_PATH}")

    raw = load_dataset("csv", data_files=str(DATA_PATH))["train"]
    indices = list(range(len(raw)))
    labels = [int(x) for x in raw["label"]]
    train_idx, eval_idx = train_test_split(
        indices, test_size=1 / 3, stratify=labels, random_state=seed
    )
    train_ds = raw.select(train_idx)
    eval_ds = raw.select(eval_idx)
    if max_train_samples is not None:
        train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    if max_eval_samples is not None:
        eval_ds = eval_ds.select(range(min(max_eval_samples, len(eval_ds))))
    return (
        train_ds,
        eval_ds,
        f"offline:{DATA_PATH.name}",
        "Synthetic SST-2-style balanced movie review sample (120 sentences) for offline smoke-testing; use online glue/sst2 for benchmark evaluation.",
    )


def _prepare_dataloaders(
    train_ds: Dataset,
    eval_ds: Dataset,
    tokenizer: Any,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader]:
    """Tokenize datasets and wrap them in PyTorch DataLoaders."""

    def tokenize_fn(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
        return tokenizer(batch["sentence"], truncation=True, max_length=128)

    cols_to_remove = [c for c in train_ds.column_names if c not in ("label",)]
    train_tok = train_ds.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)
    eval_tok = eval_ds.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)

    train_tok = train_tok.rename_column("label", "labels")
    eval_tok = eval_tok.rename_column("label", "labels")

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(train_tok, batch_size=batch_size, shuffle=True, collate_fn=collator)
    eval_loader = DataLoader(eval_tok, batch_size=batch_size, shuffle=False, collate_fn=collator)
    return train_loader, eval_loader


def _build_model(
    model_name: str, lora_rank: int | None
) -> Tuple[torch.nn.Module, str, float]:
    """Create either a full fine-tuning model or a PEFT LoRA-wrapped model."""
    base_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    if lora_rank is None:
        return base_model, "Full Fine-tuning", 0.0

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_rank,
        lora_alpha=2 * lora_rank,
        lora_dropout=0.05,
        target_modules=["q_lin", "v_lin"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    return peft_model, f"LoRA (r={lora_rank}, alpha={2 * lora_rank})", float(2 * lora_rank)


def evaluate_model(
    model: torch.nn.Module, eval_loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    """Evaluate classification loss, accuracy, and macro F1 on eval_loader."""
    model.eval()
    preds: List[int] = []
    targets: List[int] = []
    total_loss = 0.0
    steps = 0

    with torch.no_grad():
        for batch in eval_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.item())
            steps += 1
            batch_preds = outputs.logits.argmax(dim=-1).cpu().tolist()
            batch_labels = batch["labels"].cpu().tolist()
            preds.extend(batch_preds)
            targets.extend(batch_labels)

    return {
        "eval_loss": round(total_loss / max(steps, 1), 4),
        "accuracy": round(float(accuracy_score(targets, preds)), 4),
        "f1": round(float(f1_score(targets, preds, zero_division=0)), 4),
    }


def train_single_config(
    model_name: str,
    lora_rank: int | None,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    epochs: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    """Run training and evaluation for one fine-tuning configuration."""
    torch.manual_seed(seed)
    model, label, _ = _build_model(model_name, lora_rank)
    model.to(device)

    param_stats = _count_parameter_breakdown(model)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    steps_per_epoch = (len(train_loader) + max(grad_accum, 1) - 1) // max(grad_accum, 1)
    total_optim_steps = max(steps_per_epoch * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(total_optim_steps // 10, 1),
        num_training_steps=total_optim_steps,
    )

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    epoch_losses: List[float] = []
    epoch_eval_losses: List[float] = []
    epoch_accs: List[float] = []
    mem_stats: Dict[str, Any] = {}
    optim_steps_executed = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            raw_loss = outputs.loss
            running_loss += float(raw_loss.item())

            scaled_loss = raw_loss / grad_accum
            scaled_loss.backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optim_steps_executed += 1
                # Snapshot live weights + gradients + AdamW states on the final optimizer step
                if epoch == epochs and step_idx == len(train_loader):
                    mem_stats = _measure_training_memory(model, optimizer, device)
                optimizer.zero_grad()

        avg_train_loss = round(running_loss / max(len(train_loader), 1), 4)
        eval_metrics = evaluate_model(model, eval_loader, device)
        epoch_losses.append(avg_train_loss)
        epoch_eval_losses.append(eval_metrics["eval_loss"])
        epoch_accs.append(eval_metrics["accuracy"])
        print(
            f"[{label}] Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
            f"Eval Loss: {eval_metrics['eval_loss']:.4f} | Acc: {eval_metrics['accuracy']:.4f} | "
            f"F1: {eval_metrics['f1']:.4f}"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    if not mem_stats:
        mem_stats = _measure_training_memory(model, optimizer, device)
    final_eval = evaluate_model(model, eval_loader, device)

    # Free model & optimizer before next run to keep process RSS clean
    del optimizer, scheduler, model
    gc.collect()

    return {
        "method": label,
        "lora_rank": lora_rank,
        "learning_rate": lr,
        "optimizer_steps": optim_steps_executed,
        **param_stats,
        "elapsed_sec": elapsed,
        **mem_stats,
        "final_eval_loss": final_eval["eval_loss"],
        "final_accuracy": final_eval["accuracy"],
        "final_f1": final_eval["f1"],
        "epoch_train_losses": epoch_losses,
        "epoch_eval_losses": epoch_eval_losses,
        "epoch_eval_accuracies": epoch_accs,
    }


def plot_hf_results(runs: List[Dict[str, Any]], output_path: Path) -> None:
    """Plot training loss convergence and accuracy vs trainable parameter ratio."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    colors = ["#374151", "#2A9D8F", "#2563EB"]

    # Panel A: Epoch training loss
    ax1 = axes[0]
    for run, color in zip(runs, colors):
        epochs = list(range(1, len(run["epoch_train_losses"]) + 1))
        ax1.plot(
            epochs,
            run["epoch_train_losses"],
            marker="o",
            linewidth=2.0,
            color=color,
            label=f"{run['method']} ({run['trainable_pct']:.2f}%)",
        )
    ax1.set_xlabel("Epoch", fontweight="bold")
    ax1.set_ylabel("Training Loss", fontweight="bold")
    ax1.set_title("Hội tụ Training Loss (DistilBERT)", fontweight="bold")
    ax1.set_xticks(list(range(1, len(runs[0]["epoch_train_losses"]) + 1)))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Eval Accuracy & Trainable Parameter %
    ax2 = axes[1]
    labels = [r["method"] for r in runs]
    accs = [r["final_accuracy"] * 100.0 for r in runs]
    bars = ax2.bar(labels, accs, color=colors[: len(runs)], width=0.5, edgecolor="#222222")
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Validation Accuracy (%)", fontweight="bold")
    ax2.set_title("Độ chính xác & Tỷ lệ tham số huấn luyện", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, run in zip(bars, runs):
        if run["lora_rank"] is not None:
            param_line = (
                f"{run['final_accuracy']*100:.1f}%\n"
                f"{run['trainable_pct']:.2f}% total\n"
                f"({run['lora_adapter_pct']:.2f}% LoRA)"
            )
        else:
            param_line = f"{run['final_accuracy']*100:.1f}%\n(100.0% params)"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            param_line,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DistilBERT Full FT vs LoRA SST-2 Benchmark")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test preset (80 train / 40 eval / 3 epochs / grad_accum=1)")
    parser.add_argument("--offline", action="store_true", help="Use local synthetic data/sst2_sample.csv instead of official glue/sst2")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Cap training examples")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Cap validation examples")
    parser.add_argument("--lr-full", type=float, default=3e-5, help="Learning rate for Full Fine-tuning")
    parser.add_argument("--lr-lora", type=float, default=3e-4, help="Learning rate for LoRA")
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased", help="HF model identifier")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.quick:
        args.epochs = max(args.epochs, 3)
        args.grad_accum = 1
        args.max_train_samples = args.max_train_samples or 80
        args.max_eval_samples = args.max_eval_samples or 40

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running DistilBERT PEFT experiment on device: {device}")

    train_ds, eval_ds, dataset_source, dataset_note = _load_sst2_splits(
        offline=args.offline,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )
    print(f"Dataset source: {dataset_source} | Train={len(train_ds)} | Eval={len(eval_ds)}")
    print(f"Dataset note:   {dataset_note}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_loader, eval_loader = _prepare_dataloaders(
        train_ds, eval_ds, tokenizer, batch_size=args.batch_size
    )

    configs = [
        (None, args.lr_full),
        (4, args.lr_lora),
        (16, args.lr_lora),
    ]

    runs: List[Dict[str, Any]] = []
    for rank, lr in configs:
        run_res = train_single_config(
            model_name=args.model_name,
            lora_rank=rank,
            train_loader=train_loader,
            eval_loader=eval_loader,
            epochs=args.epochs,
            grad_accum=args.grad_accum,
            lr=lr,
            device=device,
            seed=args.seed,
        )
        runs.append(run_res)

    print("\n=== TONG HOP KET QUA THUC NGHIEM DISTILBERT (SST-2) ===")
    for r in runs:
        lora_detail = (
            f" [LoRA: {r['lora_adapter_params']:,} ({r['lora_adapter_pct']:.2f}%) + "
            f"Head: {r['classifier_head_params']:,}]"
            if r["lora_rank"] is not None
            else ""
        )
        print(
            f"{r['method']:<24} | Trainable: {r['trainable_params']:>10,} ({r['trainable_pct']:>6.2f}%){lora_detail} | "
            f"Steps: {r['optimizer_steps']} | Acc: {r['final_accuracy']:.4f} | F1: {r['final_f1']:.4f} | "
            f"Time: {r['elapsed_sec']:.2f}s | {r['memory_metric_label']}: {r['peak_memory_mb']:.1f} MB "
            f"(W:{r['weights_mb']:.1f} + G:{r['gradients_mb']:.1f} + Opt:{r['optimizer_states_mb']:.1f})"
        )

    fig_path = FIGURES_DIR / "hf_peft_convergence.png"
    plot_hf_results(runs, fig_path)

    payload = {
        "environment": {
            "device": str(device),
            "model_name": args.model_name,
            "dataset_source": dataset_source,
            "dataset_note": dataset_note,
            "train_samples": len(train_ds),
            "eval_samples": len(eval_ds),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
        },
        "runs": runs,
    }
    json_path = RESULTS_DIR / "hf_peft_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved figure: {fig_path}")
    print(f"Saved JSON:   {json_path}")


if __name__ == "__main__":
    main()
