"""Training and evaluation for the independent MNIST CNN classifier."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from recognition.model import DigitClassifier
from utils.quality_metrics import classification_metrics


def evaluate_classifier(
    model: DigitClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict, list[int], list[int]]:
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return classification_metrics(targets, predictions), targets, predictions


def train_classifier(
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    seed: int = 42,
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs/classifier",
    device_name: str = "auto",
    resume: bool = False,
    limit: int = 0,
) -> dict:
    if epochs < 1 or batch_size < 2 or learning_rate <= 0 or limit < 0 or limit == 1:
        raise ValueError("epochs and learning_rate must be positive and batch_size must be at least 2.")
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be auto, cpu, or cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(f"{checkpoint_path} exists; pass --resume or choose another output directory.")
    if resume and not checkpoint_path.exists():
        raise FileNotFoundError(f"Cannot resume: {checkpoint_path} does not exist.")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    training_data = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_data = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    if limit:
        indices = torch.randperm(
            len(training_data), generator=torch.Generator().manual_seed(seed)
        )[:limit].tolist()
        training_data = Subset(training_data, indices)
    validation_size = max(1, int(len(training_data) * 0.1))
    train_size = len(training_data) - validation_size
    if train_size < 1:
        raise ValueError("The training split must contain at least one example.")
    train_data, validation_data = random_split(
        training_data,
        (train_size, validation_size),
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DigitClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    start_epoch = 0
    history: list[dict[str, float | int]] = []
    if resume:
        saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["epoch"])
        history = list(saved.get("history", []))

    config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(device),
        "train_size": len(train_data),
        "validation_size": len(validation_data),
        "test_size": len(test_data),
        "limited_run": bool(limit),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Training independent CNN on {device}.", flush=True)

    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.monotonic()
        model.train()
        loss_total = 0.0
        correct = 0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            seen += len(labels)

        validation_metrics, _, _ = evaluate_classifier(model, validation_loader, device)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": loss_total / seen,
            "train_accuracy": correct / seen,
            "validation_accuracy": validation_metrics["accuracy"],
            "seconds": round(time.monotonic() - started, 2),
        }
        history.append(row)
        history_path = output / "history.csv"
        temporary_history = history_path.with_suffix(".csv.tmp")
        with temporary_history.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        temporary_history.replace(history_path)
        temporary_checkpoint = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "config": config,
                "test_accuracy": None,
            },
            temporary_checkpoint,
        )
        temporary_checkpoint.replace(checkpoint_path)
        print(
            f"Epoch {epoch:02d}/{epochs} | train loss {row['train_loss']:.4f} | "
            f"validation accuracy {row['validation_accuracy']:.4f}",
            flush=True,
        )

    metrics, _, _ = evaluate_classifier(model, test_loader, device)
    metrics["test_split"] = "official MNIST test split"
    metrics_path = output / "test_metrics.json"
    temporary_metrics = metrics_path.with_suffix(".json.tmp")
    temporary_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    temporary_metrics.replace(metrics_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    checkpoint["test_accuracy"] = metrics["accuracy"]
    temporary_checkpoint = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint_path)
    return metrics
