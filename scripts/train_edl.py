#!/usr/bin/env python3
"""Train Evidential Deep Learning (EDL) classifiers with validation-calibrated rejection."""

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
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import select_validation_threshold
from src.dataset import BreastUSDataset, compute_class_weights
from src.metrics import classification_metrics, evaluate_selective_predictions
from src.models import EDLLoss, WarmupCosineScheduler, build_backbone, edl_outputs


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
    parser = argparse.ArgumentParser(description="Train EDL breast ultrasound classifier with uncertainty rejection.")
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
    parser.add_argument("--annealing-step", type=int, default=10, help="Epochs for linear KL annealing")
    parser.add_argument("--min-epoch", type=int, default=10, help="Earliest epoch eligible for best checkpoint")
    parser.add_argument("--max-rejection-rate", type=float, default=0.15, help="Validation rejection cap for selecting tau")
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
def collect_edl_predictions(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> dict[str, Any]:
    model.eval()
    probs_list, vac_list, preds_list, labels_list, paths_list = [], [], [], [], []
    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
        out = edl_outputs(logits)
        probs_list.append(out["probs"].detach().cpu().numpy())
        vac_list.append(out["vacuity"].detach().cpu().numpy())
        preds_list.append(out["preds"].detach().cpu().numpy())
        labels_list.append(labels.numpy())
        paths_list.extend(list(paths))
    return {
        "probs": np.concatenate(probs_list, axis=0),
        "uncertainty": np.concatenate(vac_list, axis=0).astype(float),
        "preds": np.concatenate(preds_list, axis=0).astype(int),
        "labels": np.concatenate(labels_list, axis=0).astype(int),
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
    class_weight_vec = compute_class_weights(train_ds.labels).to(device)
    criterion = EDLLoss(num_classes=2, annealing_step=args.annealing_step)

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
    effective_min_epoch = min(args.min_epoch, args.epochs)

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
            sample_w = class_weight_vec[labels]
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                evidence = F.softplus(model(images))
                loss = criterion(evidence, labels, epoch_num=epoch, sample_weight=sample_w)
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
            val_pred = collect_edl_predictions(raw_model, valid_loader, device, amp)
            val_m = classification_metrics(val_pred["labels"], val_pred["probs"][:, 1])
            row = {
                "epoch": epoch,
                "lr": last_lr,
                "train_loss": float((loss_sum / n_seen.clamp_min(1)).item()),
                "valid_f1": val_m["f1"],
                "valid_auc": val_m["auc"],
                "valid_accuracy": val_m["accuracy"],
                "valid_mean_u": float(val_pred["uncertainty"].mean()),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if epoch >= effective_min_epoch and row["valid_f1"] > best_f1:
                best_f1 = row["valid_f1"]
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": raw_model.state_dict(), "best_valid_f1": best_f1}, args.output_dir / "best_model.pt")
        if is_dist:
            dist.barrier()

    if is_main:
        pd.DataFrame(history).to_csv(args.output_dir / "history.csv", index=False)
        ckpt = torch.load(args.output_dir / "best_model.pt", map_location=device, weights_only=True)
        raw_model.load_state_dict(ckpt["model"])

        # Step 1: Calibrate rejection threshold exclusively on source validation set
        val_collected = collect_edl_predictions(raw_model, valid_loader, device, amp)
        thr_summary, k_scan = select_validation_threshold(
            labels=val_collected["labels"],
            preds=val_collected["preds"],
            uncertainty=val_collected["uncertainty"],
            max_rejection_rate=args.max_rejection_rate,
        )
        tau = thr_summary["tau"]
        (args.output_dir / "threshold_selection.json").write_text(json.dumps(thr_summary, indent=2), encoding="utf-8")
        k_scan.to_csv(args.output_dir / "threshold_k_scan.csv", index=False)

        # Step 2: Evaluate locked threshold on independent test set
        test_collected = collect_edl_predictions(raw_model, test_loader, device, amp)
        test_eval = evaluate_selective_predictions(
            y_true=test_collected["labels"],
            pos_scores=test_collected["probs"][:, 1],
            uncertainty=test_collected["uncertainty"],
            tau=tau,
            n_boot=args.bootstrap_samples,
            seed=args.seed,
        )
        report = {
            "model": args.model,
            "best_epoch": best_epoch,
            "best_valid_f1": best_f1,
            "elapsed_seconds": time.time() - t0,
            "threshold_selection": thr_summary,
            "test_evaluation": test_eval,
        }
        (args.output_dir / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        pd.DataFrame(
            {
                "image_path": test_collected["paths"],
                "prob_benign": test_collected["probs"][:, 0],
                "prob_malignant": test_collected["probs"][:, 1],
                "pred_label": test_collected["preds"],
                "true_label": test_collected["labels"],
                "uncertainty": test_collected["uncertainty"],
                "tau": tau,
                "accepted": (test_collected["uncertainty"] < tau).astype(int),
            }
        ).to_csv(args.output_dir / "predictions.csv", index=False)
        print(json.dumps(report, indent=2), flush=True)

    if is_dist:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
