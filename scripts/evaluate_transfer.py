#!/usr/bin/env python3
"""Directed cross-cohort transfer evaluation using an unchanged source EDL model and threshold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import BreastUSDataset
from src.metrics import evaluate_selective_predictions
from src.models import build_backbone, edl_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a source-trained EDL model on an external target cohort.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to source best_model.pt")
    parser.add_argument("--threshold-json", type=Path, required=True, help="Path to source threshold_selection.json")
    parser.add_argument("--model", choices=["resnet34", "convnext_tiny", "swin_tiny"], required=True)
    parser.add_argument("--target-file", type=Path, required=True, help="Target cohort .xlsx or .csv")
    parser.add_argument("--target-sheet", type=str, default="total", help="Sheet name when --target-file is .xlsx")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


@torch.no_grad()
def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    thr_info = json.loads(args.threshold_json.read_text(encoding="utf-8"))
    tau = float(thr_info.get("tau", thr_info.get("best_threshold")))

    sheet = args.target_sheet if args.target_file.suffix.lower() in {".xlsx", ".xls"} else None
    dataset = BreastUSDataset(args.target_file, sheet=sheet, image_size=args.image_size, train=False, image_root=args.image_root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = build_backbone(args.model, num_classes=2, pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    probs_list, vac_list, preds_list, labels_list, paths_list = [], [], [], [], []
    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        out = edl_outputs(model(images))
        probs_list.append(out["probs"].detach().cpu().numpy())
        vac_list.append(out["vacuity"].detach().cpu().numpy())
        preds_list.append(out["preds"].detach().cpu().numpy())
        labels_list.append(labels.numpy())
        paths_list.extend(list(paths))

    probs = np.concatenate(probs_list, axis=0)
    uncertainty = np.concatenate(vac_list, axis=0).astype(float)
    preds = np.concatenate(preds_list, axis=0).astype(int)
    labels = np.concatenate(labels_list, axis=0).astype(int)

    summary = evaluate_selective_predictions(
        y_true=labels,
        pos_scores=probs[:, 1],
        uncertainty=uncertainty,
        tau=tau,
        n_boot=args.bootstrap_samples,
        seed=args.seed,
    )
    (args.output_dir / "transfer_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(
        {
            "image_path": paths_list,
            "prob_benign": probs[:, 0],
            "prob_malignant": probs[:, 1],
            "pred_label": preds,
            "true_label": labels,
            "uncertainty": uncertainty,
            "tau_source": tau,
            "accepted": (uncertainty < tau).astype(int),
        }
    ).to_csv(args.output_dir / "transfer_predictions.csv", index=False)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
