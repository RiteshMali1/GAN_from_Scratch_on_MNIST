"""Measure end-to-end digit detection and recognition on official MNIST test images."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.datasets import MNIST

from recognition.calibration import expected_calibration_error
from recognition.image_pipeline import detect_digit_regions
from recognition.predict import load_classifier, predict_digit_batch


def build_labeled_grid(
    samples: list[tuple[Image.Image, int]],
    columns: int,
) -> tuple[Image.Image, list[int]]:
    rows = math.ceil(len(samples) / columns)
    cell, gap, margin, title_height = 36, 5, 20, 32
    width = max(margin * 2 + columns * cell + (columns - 1) * gap, 260)
    height = margin * 2 + title_height + rows * cell + (rows - 1) * gap
    canvas = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 4), "Training Inputs - MNIST grid", fill=0)
    draw.rectangle((2, 2, width - 3, height - 3), outline=0, width=2)
    labels = []
    for index, (image, label) in enumerate(samples):
        x = margin + (index % columns) * (cell + gap) + 4
        y = margin + title_height + (index // columns) * (cell + gap) + 4
        canvas.paste(image.convert("L"), (x, y))
        labels.append(int(label))
    return canvas, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", default="outputs/classifier/checkpoint.pt")
    parser.add_argument("--output", default="outputs/classifier/recognition_metrics.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--limit", type=int, default=0, help="Optional test subset for a quick run.")
    args = parser.parse_args()
    if args.limit < 0:
        raise ValueError("--limit cannot be negative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    dataset = MNIST(args.data_dir, train=False, download=False)
    sample_count = min(len(dataset), args.limit) if args.limit else len(dataset)
    model, checkpoint = load_classifier(args.checkpoint, device)
    temperature = float(checkpoint.get("calibration", {}).get("temperature", 1.0))

    segmented_images = []
    segmented_labels = []
    detected_exactly_one = 0
    detection_errors = 0
    for index in range(sample_count):
        image, label = dataset[index]
        try:
            _, regions = detect_digit_regions(image)
        except ValueError:
            detection_errors += 1
            continue
        if len(regions) == 1:
            detected_exactly_one += 1
            segmented_images.append(regions[0].image)
            segmented_labels.append(int(label))
        else:
            detection_errors += 1

    if segmented_images:
        predictions = predict_digit_batch(
            model,
            segmented_images,
            device,
            temperature=temperature,
        )
        guessed = [item[0] for item in predictions]
        probabilities = torch.tensor([item[2] for item in predictions], dtype=torch.float32)
        labels = torch.tensor(segmented_labels, dtype=torch.long)
        correct = sum(predicted == label for predicted, label in zip(guessed, segmented_labels, strict=True))
        single_metrics = {
            "samples": sample_count,
            "exactly_one_digit_detected": detected_exactly_one,
            "detection_recall": detected_exactly_one / sample_count,
            "detection_failures": detection_errors,
            "classification_accuracy_on_detected": correct / len(segmented_labels),
            "end_to_end_accuracy": correct / sample_count,
            "average_confidence": float(probabilities.max(dim=1).values.mean().item()),
            "ece": expected_calibration_error(probabilities, labels),
        }
    else:
        single_metrics = {
            "samples": sample_count,
            "exactly_one_digit_detected": 0,
            "detection_recall": 0.0,
            "detection_failures": sample_count,
            "classification_accuracy_on_detected": None,
            "end_to_end_accuracy": 0.0,
            "average_confidence": None,
            "ece": None,
        }

    grid_metrics = {}
    for count, columns in ((5, 5), (10, 5), (20, 5), (30, 6), (32, 8)):
        samples = [dataset[index] for index in range(min(count, sample_count))]
        grid_image, labels = build_labeled_grid(samples, columns)
        try:
            _, regions = detect_digit_regions(grid_image)
        except ValueError:
            regions = []
        detected_count = len(regions)
        if regions:
            predictions = predict_digit_batch(
                model,
                [region.image for region in regions],
                device,
                temperature=temperature,
            )
            aligned = min(len(predictions), len(labels))
            correct = sum(
                predictions[index][0] == labels[index]
                for index in range(aligned)
            )
            reading_order = [(region.row, region.column) for region in regions]
            expected_order = [
                (index // columns + 1, index % columns + 1)
                for index in range(len(labels))
            ]
            grid_metrics[str(count)] = {
                "expected": len(labels),
                "detected": detected_count,
                "detection_recall": min(detected_count, len(labels)) / max(len(labels), 1),
                "classification_accuracy_on_aligned_detections": correct / max(aligned, 1),
                "end_to_end_accuracy": correct / max(len(labels), 1),
                "reading_order_correct": reading_order == expected_order,
                "digits_per_row": [
                    sum(region.row == row for region in regions)
                    for row in sorted({region.row for region in regions})
                ],
            }
        else:
            grid_metrics[str(count)] = {
                "expected": len(labels),
                "detected": 0,
                "detection_recall": 0.0,
                "classification_accuracy_on_aligned_detections": None,
                "end_to_end_accuracy": 0.0,
                "reading_order_correct": False,
                "digits_per_row": [],
            }

    result = {
        "test_split": "official MNIST test split",
        "temperature": temperature,
        "single_digit_pipeline": single_metrics,
        "labeled_grid_tests": grid_metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
