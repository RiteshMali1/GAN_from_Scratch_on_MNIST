"""Evaluate available MNIST GAN checkpoints with an independently trained CNN."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from gan.conditional_models import ConditionalGenerator
from gan.models import Generator
from recognition.model import DigitClassifier
from utils.image_processing import make_grid, png_bytes, tensor_to_grayscale
from utils.quality_metrics import feature_frechet_distance


def _features_and_predictions(
    images: torch.Tensor,
    classifier: DigitClassifier,
) -> tuple[torch.Tensor, torch.Tensor]:
    classifier_input = ((images + 1) / 2 - 0.1307) / 0.3081
    return classifier.forward_features(classifier_input), classifier(classifier_input).softmax(dim=1)


def evaluate_gans(
    sample_count: int = 500,
    data_dir: str | Path = "data",
    original_checkpoint: str | Path = "outputs/checkpoint.pt",
    conditional_checkpoint: str | Path = "outputs/conditional_gan/checkpoint.pt",
    classifier_checkpoint: str | Path = "outputs/classifier/checkpoint.pt",
    output_dir: str | Path = "outputs/metrics",
    device_name: str = "auto",
) -> dict:
    if sample_count < 2:
        raise ValueError("sample_count must be at least 2.")
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be auto, cpu, or cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )
    for path in (conditional_checkpoint, classifier_checkpoint):
        if not Path(path).exists():
            raise FileNotFoundError(f"Required trained checkpoint not found: {path}")

    classifier_data = torch.load(classifier_checkpoint, map_location=device, weights_only=True)
    classifier = DigitClassifier().to(device)
    classifier.load_state_dict(classifier_data["model"])
    classifier.eval()

    conditional_data = torch.load(conditional_checkpoint, map_location=device, weights_only=True)
    conditional = ConditionalGenerator(int(conditional_data.get("latent_dim", 100))).to(device)
    conditional.load_state_dict(conditional_data["generator"])
    conditional.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    test_data = datasets.MNIST(data_dir, train=False, download=False, transform=transform)
    sample_indices = torch.randperm(
        len(test_data), generator=torch.Generator().manual_seed(2025)
    )[:min(sample_count, len(test_data))].tolist()
    real_loader = DataLoader(
        Subset(test_data, sample_indices),
        batch_size=min(128, sample_count),
        shuffle=False,
        num_workers=0,
    )
    real_images = torch.cat([images for images, _ in real_loader]).to(device)
    if len(real_images) < sample_count:
        raise ValueError("The MNIST test set does not contain the requested sample count.")
    with torch.inference_mode():
        real_features, _ = _features_and_predictions(real_images, classifier)

    rng = torch.Generator(device="cpu").manual_seed(2026)
    labels = torch.arange(sample_count, device=device) % 10
    noise = torch.randn(sample_count, 100, generator=rng).to(device)
    with torch.inference_mode():
        conditional_images = conditional(noise, labels)
        conditional_features, conditional_probs = _features_and_predictions(
            conditional_images, classifier
        )
    conditional_predictions = conditional_probs.argmax(dim=1)
    conditional_bytes = [
        hashlib.sha256(
            ((image.squeeze().cpu().clamp(-1, 1) + 1) * 127.5)
            .round().to(torch.uint8).numpy().tobytes()
        ).hexdigest()
        for image in conditional_images
    ]
    predicted_distribution = torch.bincount(conditional_predictions, minlength=10).cpu().numpy()
    target_distribution = torch.bincount(labels, minlength=10).cpu().numpy()
    results = {
        "sample_count": sample_count,
        "evaluator": "independent MNIST CNN",
        "conditional_gan": {
            "feature_frechet_distance": feature_frechet_distance(
                real_features.cpu().numpy(), conditional_features.cpu().numpy()
            ),
            "target_label_consistency": float(
                (conditional_predictions == labels).float().mean().item()
            ),
            "target_distribution": target_distribution.tolist(),
            "classifier_predicted_distribution": predicted_distribution.tolist(),
            "duplicate_image_rate": 1 - len(set(conditional_bytes)) / len(conditional_bytes),
            "mean_pixel_diversity": float(
                conditional_images.flatten(1).std(dim=0).mean().item()
            ),
        },
        "classifier_test_accuracy": classifier_data.get("test_accuracy"),
    }

    original_path = Path(original_checkpoint)
    if original_path.exists():
        original_data = torch.load(original_path, map_location=device, weights_only=True)
        original = Generator(int(original_data.get("latent_dim", 100))).to(device)
        original.load_state_dict(original_data["generator"])
        original.eval()
        original_noise = torch.randn(
            sample_count,
            int(original_data.get("latent_dim", 100)),
            generator=torch.Generator(device="cpu").manual_seed(2027),
        ).to(device)
        with torch.inference_mode():
            original_images = original(original_noise)
            original_features, original_probs = _features_and_predictions(original_images, classifier)
        original_hashes = [
            hashlib.sha256(
                ((image.squeeze().cpu().clamp(-1, 1) + 1) * 127.5)
                .round().to(torch.uint8).numpy().tobytes()
            ).hexdigest()
            for image in original_images
        ]
        results["original_gan"] = {
            "feature_frechet_distance": feature_frechet_distance(
                real_features.cpu().numpy(), original_features.cpu().numpy()
            ),
            "classifier_predicted_distribution": torch.bincount(
                original_probs.argmax(dim=1), minlength=10
            ).cpu().tolist(),
            "duplicate_image_rate": 1 - len(set(original_hashes)) / len(original_hashes),
            "mean_pixel_diversity": float(original_images.flatten(1).std(dim=0).mean().item()),
        }
    else:
        results["original_gan"] = None

    metrics_path = Path(output_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)
    comparison_images = [
        tensor_to_grayscale(image)
        for image in torch.cat((real_images[:8], conditional_images[:8]), dim=0)
    ]
    comparison_path = metrics_path / "real_generated_comparison.png"
    comparison_path.write_bytes(png_bytes(make_grid(comparison_images, columns=8)))
    target_path = metrics_path / "gan_evaluation.json"
    temporary_path = target_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    temporary_path.replace(target_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    results = evaluate_gans(sample_count=args.samples, data_dir=args.data_dir, device_name=args.device)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
