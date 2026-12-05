#!/usr/bin/env python3
"""Train standard softmax cross-entropy classifiers for breast ultrasound classification."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import BreastUSDataset, compute_class_weights
from src.metrics import classification_metrics, stratified_bootstrap_ci
from src.models import WarmupCosineScheduler, build_backbone


def seed_everything(seed: int, rank: int = 0) -> None:
    s = seed + rank
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def init_distributed() -> tuple[bool, int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train standard softmax breast ultrasound classifier.")
    parser.add_argument("--data-file", type=Path, help="Excel workbook (.xlsx) with train/valid/test sheets")
    parser.add_argument("--train-file", type=Path, help="Optional CSV for training split")
    parser.add_argument("--valid-file", type=Path, help="Optional CSV for validation split")
    parser.add_argument("--test-file", type=Path, help="Optional CSV for test split")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional root directory for relative image paths")
    parser.add_argument("--model", choices=["resnet34", "convnext_tiny", "swin_tiny"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64, help="Per-GPU batch size (use 32 on 2 GPUs for effective 64)")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--start-lr", type=float, default=5e-5)
    parser.add_argument("--peak-lr", type=float, default=1e-4)
    parser.add_argument("--final-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    return parser.parse_args()


def build_datasets(args: argparse.Namespace) -> tuple[BreastUSDataset, BreastUSDataset, BreastUSDataset]:
    if args.data_file is not None:
        train_ds = BreastUSDataset(args.data_file, sheet="train", image_size=args.image_size, train=True, image_root=args.image_root)
        valid_ds = BreastUSDataset(args.data_file, sheet="valid", image_size=args.image_size, train=False, image_root=args.image_root)
        test_ds = BreastUSDataset(args.data_file, sheet="test", image_size=args.image_size, train=False, image_root=args.image_root)
        return train_ds, valid_ds, test_ds
    if args.train_file and args.valid_file and args.test_file:
        train_ds = BreastUSDataset(args.train_file, image_size=args.image_size, train=True, image_root=args.image_root)
        valid_ds = BreastUSDataset(args.valid_file, image_size=args.image_size, train=False, image_root=args.image_root)
        test_ds = BreastUSDataset(args.test_file, image_size=args.image_size, train=False, image_root=args.image_root)
        return train_ds, valid_ds, test_ds
    raise ValueError("Provide either --data-file (.xlsx) or all three of --train-file, --valid-file, --test-file.")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module, amp: bool) -> dict[str, Any]:
    model.eval()
    loss_sum, count = 0.0, 0
    probs_list, labels_list, paths_list = [], [], []
    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        bs = labels.size(0)
        loss_sum += float(loss.item()) * bs
        count += bs
        probs_list.append(probs.detach().cpu().numpy())
        labels_list.append(labels.detach().cpu().numpy())
        paths_list.extend(list(paths))
    probs_np = np.concatenate(probs_list, axis=0)
    labels_np = np.concatenate(labels_list, axis=0).astype(int)
    return {
        "loss": loss_sum / max(count, 1),
        "metrics": classification_metrics(labels_np, probs_np[:, 1]),
        "probs": probs_np,
        "labels": labels_np,
        "paths": paths_list,
    }


def main() -> int:
    args = parse_args()
    is_dist, rank, world_size, local_rank = init_distributed()
    is_main = rank == 0
    seed_everything(args.seed, rank)

    device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    amp = (not args.no_amp) and device.type == "cuda"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, valid_ds, test_ds = build_datasets(args)
    weights = compute_class_weights(train_ds.labels).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    sampler = DistributedSampler(train_ds, shuffle=True) if is_dist else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = build_backbone(args.model, num_classes=2, pretrained=(not args.no_pretrained)).to(device)
    if is_dist:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    raw_model = model.module if isinstance(model, DDP) else model

    optimizer = optim.AdamW(model.parameters(), lr=args.start_lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = WarmupCosineScheduler(optimizer, total_steps, warmup_steps, args.start_lr, args.peak_lr, args.final_lr)
    scaler = (
        torch.amp.GradScaler(device.type, enabled=amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=amp)
    )

    best_f1, best_epoch = -1.0, -1
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        loss_sum = torch.tensor(0.0, device=device)
        n_seen = torch.tensor(0.0, device=device)
        last_lr = args.start_lr

        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            last_lr = scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            bs = labels.size(0)
            loss_sum += loss.detach() * bs
            n_seen += bs

        if is_dist:
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_seen, op=dist.ReduceOp.SUM)

        if is_main:
            val_res = evaluate(raw_model, valid_loader, device, criterion, amp)
            row = {
                "epoch": epoch,
                "lr": last_lr,
                "train_loss": float((loss_sum / n_seen.clamp_min(1)).item()),
                "valid_loss": val_res["loss"],
                "valid_f1": val_res["metrics"]["f1"],
                "valid_auc": val_res["metrics"]["auc"],
                "valid_accuracy": val_res["metrics"]["accuracy"],
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if row["valid_f1"] > best_f1:
                best_f1 = row["valid_f1"]
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": raw_model.state_dict(), "best_valid_f1": best_f1}, args.output_dir / "best_model.pt")
        if is_dist:
            dist.barrier()

    if is_main:
        pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
        ckpt = torch.load(args.output_dir / "best_model.pt", map_location=device, weights_only=True)
        raw_model.load_state_dict(ckpt["model"])
        test_res = evaluate(raw_model, test_loader, device, criterion, amp)
        metrics = {
            "model": args.model,
            "best_epoch": best_epoch,
            "best_valid_f1": best_f1,
            "elapsed_seconds": time.time() - t0,
            "test_metrics": test_res["metrics"],
            "test_ci95": stratified_bootstrap_ci(test_res["labels"], test_res["probs"][:, 1], n_boot=args.bootstrap_samples, seed=args.seed),
        }
        (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        pd.DataFrame(
            {
                "image_path": test_res["paths"],
                "prob_benign": test_res["probs"][:, 0],
                "prob_malignant": test_res["probs"][:, 1],
                "pred_label": test_res["probs"].argmax(axis=1),
                "true_label": test_res["labels"],
            }
        ).to_csv(args.output_dir / "predictions.csv", index=False)
        print(json.dumps(metrics, indent=2), flush=True)

    if is_dist:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
