# Evidential Deep Learning with Uncertainty-Based Rejection for Breast Ultrasound Classification

Official PyTorch implementation for the multicohort study:

> **Evidential deep learning with uncertainty-based rejection for breast ultrasound classification: a multicohort study**

This repository provides clean, self-contained source code for data loading and preprocessing, standard softmax and evidential deep learning (EDL) model training across three backbone families (`ResNet-34`, `ConvNeXt-Tiny`, `Swin-Tiny`), validation-calibrated uncertainty threshold selection, and directed cross-cohort selective evaluation.

---

## Method Overview

<p align="center">
  <img src="assets/model_architecture.png" alt="Standard softmax versus evidential deep learning (EDL) with uncertainty-based rejection" width="740">
</p>

1. **Backbone Architectures**: ImageNet-pretrained `ResNet-34`, `ConvNeXt-Tiny`, and `Swin-Tiny` with a two-class linear output head (benign = `0`, malignant = `1`).
2. **Evidential Deep Learning (EDL)**: Outputs non-negative class evidence $`e_c = \mathrm{softplus}(z_c)`$, Dirichlet parameters $`\alpha_c = e_c + 1`$, total strength $`S = \sum_{c=1}^{K}\alpha_c`$, belief masses $`b_c = e_c / S`$, predictive probabilities $`\hat{p}_c = \alpha_c / S`$, and Dirichlet vacuity uncertainty $`u = K / S`$ (where $`K = 2`$). Trained with class-weighted Dirichlet Bayes squared-error risk plus an annealed Kullback–Leibler divergence penalty ($`\lambda_t = \min(1, t/10)`$).
3. **Validation-Calibrated Selective Rejection**: With trained EDL weights fixed, a source-cohort uncertainty threshold $`\tau = \bar{u}_{\mathrm{valid}} + k\,s_{\mathrm{valid}}`$ is selected on the validation split over a 31-point grid $`k \in \{0.0, 0.1, \dots, 3.0\}`$ to maximize validation accepted-subset F1 score subject to a validation rejection rate $`\le 15\%`$. During internal testing and external cross-cohort transfer, images with $`u < \tau`$ receive automated labels and images with $`u \ge \tau`$ are rejected for specialist review.

---

## Repository Structure

```text
EDL-Breast-Ultrasound/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/
│   └── model_architecture.png
├── src/
│   ├── dataset.py          # Aspect-ratio-preserving black-pad resize, ultrasound augmentations, Dataset loader
│   ├── models.py           # ResNet-34 / ConvNeXt-Tiny / Swin-Tiny builders, EDLLoss, Dirichlet outputs
│   ├── calibration.py      # Validation-calibrated threshold selection (τ = μ + k·σ, k ∈ [0.0, 3.0])
│   └── metrics.py          # Binary metrics, stratified bootstrap 95% CIs, DeLong/McNemar tests, rejection eval
└── scripts/
    ├── prepare_images.py   # Offline 224×224 aspect-ratio-preserving black-padded preprocessing
    ├── train_standard.py   # Standard softmax cross-entropy classifier training
    ├── train_edl.py        # Evidential deep learning training + validation calibration + test evaluation
    └── evaluate_transfer.py# Directed cross-cohort transfer evaluation with fixed source threshold τ
```

---

## Installation

Tested with Python 3.10+ and PyTorch 2.x (CUDA or CPU):

```bash
pip install -r requirements.txt
```

---

## Data Format

The training and evaluation scripts accept either:
- An **Excel workbook (`.xlsx`)** containing sheets named `train`, `valid`, and `test` (plus optional `total` for external cohort transfer), OR
- Separate **CSV files** (`--train-file`, `--valid-file`, `--test-file`).

Each split table must contain two columns:
- `image_path`: path to the ultrasound image file (`.png`, `.jpg`, etc.)
- `pathology` (or `label`): `Benign` / `0` for benign, `Malignant` / `1` for malignant

Public breast ultrasound benchmarks supported directly by this format:
- **BUS-BRA (BUSBRA)**: Gómez-Flores et al., *Med Phys* 2024 ([doi:10.1002/mp.16812](https://doi.org/10.1002/mp.16812))
- **BUSI**: Al-Dhabyani et al., *Data Brief* 2020 ([doi:10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863))

---

## Usage

### 1. Optional Offline Image Resizing (224 × 224 with Black Padding)

```bash
python scripts/prepare_images.py \
  --input-table data/splits/BUSBRA.xlsx \
  --image-output-dir data/resized_224/BUSBRA \
  --table-output data/resized_splits/BUSBRA.xlsx \
  --target-size 224
```

### 2. Train Standard Softmax Classifier

Single GPU:
```bash
python scripts/train_standard.py \
  --data-file data/resized_splits/BUSBRA.xlsx \
  --model convnext_tiny \
  --output-dir runs/standard/BUSBRA/convnext_tiny \
  --epochs 80 --batch-size 64 --seed 2026
```

Two-GPU DistributedDataParallel (effective batch size 64 with `--batch-size 32` per GPU):
```bash
torchrun --nproc_per_node=2 scripts/train_standard.py \
  --data-file data/resized_splits/BUSBRA.xlsx \
  --model convnext_tiny \
  --output-dir runs/standard/BUSBRA/convnext_tiny \
  --epochs 80 --batch-size 32 --seed 2026
```

### 3. Train Evidential Deep Learning (EDL) Classifier & Calibrate Rejection Threshold

```bash
torchrun --nproc_per_node=2 scripts/train_edl.py \
  --data-file data/resized_splits/BUSBRA.xlsx \
  --model convnext_tiny \
  --output-dir runs/edl/BUSBRA/convnext_tiny \
  --epochs 80 --batch-size 32 --annealing-step 10 --max-rejection-rate 0.15 --seed 2026
```

`train_edl.py` automatically:
1. Trains the EDL model with inverse-frequency class weighting and retains the highest-validation-F1 checkpoint (`best_model.pt`).
2. Calibrates the uncertainty threshold $`\tau = \bar{u}_{\mathrm{valid}} + k\,s_{\mathrm{valid}}`$ exclusively on the validation split (`threshold_selection.json`).
3. Evaluates both full-set and accepted-subset test performance with 2,000 image-level stratified bootstrap 95% CIs (`test_metrics.json`, `predictions.csv`).

### 4. Directed Cross-Cohort Transfer Evaluation

Apply a source-trained EDL checkpoint and its fixed source validation threshold unchanged to an external target cohort:

```bash
python scripts/evaluate_transfer.py \
  --checkpoint runs/edl/BUSBRA/convnext_tiny/best_model.pt \
  --threshold-json runs/edl/BUSBRA/convnext_tiny/threshold_selection.json \
  --model convnext_tiny \
  --target-file data/resized_splits/BUSI.xlsx \
  --target-sheet total \
  --output-dir runs/transfer/BUSBRA_to_BUSI
```

---

## License

This project is released under the MIT License (see [LICENSE](LICENSE)). Clinical datasets are subject to their respective institutional approvals and licenses and are not distributed in this repository.
