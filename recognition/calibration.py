"""Validation-set temperature scaling and confidence-calibration metrics."""

from __future__ import annotations

import torch
from torch import nn


def expected_calibration_error(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    bins: int = 15,
) -> float:
    if probabilities.ndim != 2 or labels.ndim != 1 or len(probabilities) != len(labels):
        raise ValueError("Expected probabilities shaped (N, classes) and labels shaped (N,).")
    if bins < 1:
        raise ValueError("bins must be positive.")
    confidence, predicted = probabilities.max(dim=1)
    correct = predicted.eq(labels)
    boundaries = torch.linspace(0, 1, bins + 1, device=probabilities.device)
    error = torch.zeros((), dtype=probabilities.dtype, device=probabilities.device)
    for index in range(bins):
        in_bin = (confidence > boundaries[index]) & (confidence <= boundaries[index + 1])
        if in_bin.any():
            error += in_bin.float().mean() * (
                confidence[in_bin].mean() - correct[in_bin].float().mean()
            ).abs()
    return float(error.item())


def calibration_metrics(logits: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> dict[str, float]:
    if logits.ndim != 2 or labels.ndim != 1 or len(logits) != len(labels):
        raise ValueError("Expected logits shaped (N, classes) and labels shaped (N,).")
    probabilities = logits.softmax(dim=1)
    return {
        "nll": float(nn.functional.cross_entropy(logits, labels).item()),
        "ece": expected_calibration_error(probabilities, labels, bins),
        "accuracy": float(logits.argmax(dim=1).eq(labels).float().mean().item()),
    }


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if logits.ndim != 2 or labels.ndim != 1 or len(logits) != len(labels):
        raise ValueError("Expected logits shaped (N, classes) and labels shaped (N,).")
    if len(labels) == 0:
        raise ValueError("Cannot calibrate on an empty validation set.")
    logits = logits.detach().float()
    labels = labels.detach().long()
    log_temperature = nn.Parameter(torch.zeros((), dtype=logits.dtype))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = nn.functional.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20.0).item())
