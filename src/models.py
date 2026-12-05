"""Backbone builders, Evidential Deep Learning loss, and optimization utilities."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def build_backbone(model_name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Construct a ResNet-34, ConvNeXt-Tiny, or Swin-Tiny classifier."""
    name = model_name.lower()
    if name == "resnet34":
        weights = tv_models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.convnext_tiny(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    if name == "swin_tiny":
        weights = tv_models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model

    raise ValueError(f"Unsupported backbone: {model_name!r}. Choose from resnet34, convnext_tiny, swin_tiny.")


class EDLLoss(nn.Module):
    """Dirichlet Bayes squared-error risk with annealed KL regularization (Sensoy et al., NeurIPS 2018)."""

    def __init__(self, num_classes: int = 2, annealing_step: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.annealing_step = max(int(annealing_step), 1)

    def kl_divergence(self, alpha: torch.Tensor) -> torch.Tensor:
        ones = torch.ones((1, self.num_classes), dtype=alpha.dtype, device=alpha.device)
        sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(alpha).sum(dim=1, keepdim=True)
            + torch.lgamma(ones).sum(dim=1, keepdim=True)
            - torch.lgamma(ones.sum(dim=1, keepdim=True))
        )
        second_term = (
            (alpha - ones)
            .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
            .sum(dim=1, keepdim=True)
        )
        return first_term + second_term

    def forward(
        self,
        evidence: torch.Tensor,
        target: torch.Tensor,
        epoch_num: int,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        alpha = evidence + 1.0
        strength = torch.sum(alpha, dim=1, keepdim=True)
        y = F.one_hot(target, num_classes=self.num_classes).to(dtype=alpha.dtype)
        probs = alpha / strength

        loss_mse = torch.sum((y - probs) ** 2, dim=1, keepdim=True)
        loss_var = torch.sum(probs * (1.0 - probs) / (strength + 1.0), dim=1, keepdim=True)
        bayes_risk = loss_mse + loss_var

        alpha_tilde = y + (1.0 - y) * alpha
        loss_kl = self.kl_divergence(alpha_tilde)
        annealing_coef = min(1.0, float(epoch_num) / float(self.annealing_step))

        per_sample = (bayes_risk + annealing_coef * loss_kl).squeeze(1)
        if sample_weight is not None:
            weights = sample_weight.to(dtype=per_sample.dtype)
            return (per_sample * weights).sum() / weights.sum().clamp_min(1e-8)
        return per_sample.mean()


def edl_outputs(logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """Convert raw classifier logits into Dirichlet evidence, beliefs, probabilities, and vacuity."""
    num_classes = logits.size(1)
    evidence = F.softplus(logits)
    alpha = evidence + 1.0
    strength = torch.sum(alpha, dim=1, keepdim=True)
    beliefs = evidence / strength
    probs = alpha / strength
    vacuity = float(num_classes) / strength.squeeze(1)
    preds = probs.argmax(dim=1)
    return {
        "evidence": evidence,
        "alpha": alpha,
        "strength": strength.squeeze(1),
        "beliefs": beliefs,
        "probs": probs,
        "vacuity": vacuity,
        "preds": preds,
    }


class WarmupCosineScheduler:
    """Linear warmup from start_lr to peak_lr followed by cosine annealing to final_lr."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int,
        start_lr: float = 5e-5,
        peak_lr: float = 1e-4,
        final_lr: float = 1e-5,
    ) -> None:
        self.optimizer = optimizer
        self.total_steps = max(total_steps, 1)
        self.warmup_steps = max(warmup_steps, 1)
        self.start_lr = start_lr
        self.peak_lr = peak_lr
        self.final_lr = final_lr
        self.step_index = 0
        self._set_lr(start_lr)

    def lr_at(self, step_index: int) -> float:
        if step_index < self.warmup_steps:
            if self.warmup_steps == 1:
                return self.peak_lr
            return self.start_lr + (self.peak_lr - self.start_lr) * step_index / (self.warmup_steps - 1)
        denom = max(self.total_steps - self.warmup_steps - 1, 1)
        progress = min(max((step_index - self.warmup_steps) / denom, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.final_lr + (self.peak_lr - self.final_lr) * cosine

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        lr = self.lr_at(self.step_index)
        self._set_lr(lr)
        self.step_index += 1
        return lr
