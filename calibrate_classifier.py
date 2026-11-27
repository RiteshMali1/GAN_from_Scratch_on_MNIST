"""Fit confidence temperature on the classifier's held-out validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from recognition.calibration import calibration_metrics, fit_temperature
from recognition.model import DigitClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", default="outputs/classifier/checkpoint.pt")
    parser.add_argument("--output", default="outputs/classifier/calibration.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint.get("config", {})
    seed = int(config.get("seed", 42))
    dataset = datasets.MNIST(
        args.data_dir,
        train=True,
        download=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]),
    )
    validation_size = int(config.get("validation_size", round(len(dataset) * 0.1)))
    training_size = len(dataset) - validation_size
    _, validation_data = random_split(
        dataset,
        (training_size, validation_size),
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(validation_data, batch_size=256, shuffle=False, num_workers=0)

    model = DigitClassifier().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    collected_logits = []
    collected_labels = []
    with torch.inference_mode():
        for images, labels in loader:
            collected_logits.append(model(images.to(device)).cpu())
            collected_labels.append(labels)
    logits = torch.cat(collected_logits)
    labels = torch.cat(collected_labels)
    temperature = fit_temperature(logits, labels)
    metrics_before = calibration_metrics(logits, labels)
    metrics_after = calibration_metrics(logits / temperature, labels)
    result = {
        "temperature": temperature,
        "validation_samples": len(labels),
        "validation_seed": seed,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
