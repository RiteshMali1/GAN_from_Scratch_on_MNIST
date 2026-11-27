"""Memory-bounded conditional generation with optional classifier quality filtering."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from PIL import Image

from gan.conditional_models import ConditionalGenerator
from recognition.model import DigitClassifier
from utils.image_processing import tensor_to_grayscale

DatasetEntry = tuple[int, Image.Image, int | None, float | None]


def generate_class_dataset(
    generator: ConditionalGenerator,
    classifier: DigitClassifier | None,
    digits: Sequence[int],
    images_per_digit: int,
    device: torch.device,
    quality_filter: bool = False,
    confidence_threshold: float = 0.8,
    batch_size: int = 64,
    max_attempts_per_image: int = 3,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[DatasetEntry], dict[int, int]]:
    if not digits or len(set(digits)) != len(digits):
        raise ValueError("Select one or more distinct digits.")
    if any(digit < 0 or digit > 9 for digit in digits):
        raise ValueError("Digits must be between 0 and 9.")
    if images_per_digit < 1 or batch_size < 1 or max_attempts_per_image < 1:
        raise ValueError("Image, batch, and retry counts must be positive.")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    if quality_filter and classifier is None:
        raise ValueError("Quality filtering requires a trained independent classifier.")

    generator.eval()
    if classifier is not None:
        classifier.eval()
    entries: list[DatasetEntry] = []
    failures: dict[int, int] = {}
    total_limit = len(digits) * images_per_digit * (
        max_attempts_per_image if quality_filter else 1
    )
    attempts_done = 0

    for digit in digits:
        class_entries = 0
        class_attempts = 0
        class_limit = images_per_digit * (max_attempts_per_image if quality_filter else 1)
        while class_entries < images_per_digit and class_attempts < class_limit:
            remaining = images_per_digit - class_entries
            attempt_room = class_limit - class_attempts
            candidates = min(batch_size, attempt_room, max(1, remaining * 2 if quality_filter else remaining))
            labels = torch.full((candidates,), digit, dtype=torch.long, device=device)
            noise = torch.randn(candidates, generator.latent_dim, device=device)
            with torch.inference_mode():
                generated = generator(noise, labels)
                if classifier is not None:
                    classifier_input = ((generated + 1) / 2 - 0.1307) / 0.3081
                    probabilities = classifier(classifier_input).softmax(dim=1)
                    confidences, predictions = probabilities.max(dim=1)
                else:
                    confidences = torch.zeros(candidates, device=device)
                    predictions = torch.full((candidates,), -1, device=device)

            for index in range(candidates):
                predicted = int(predictions[index].item()) if classifier is not None else None
                confidence = float(confidences[index].item()) if classifier is not None else None
                accepted = (
                    not quality_filter
                    or (
                        predicted == digit
                        and confidence is not None
                        and confidence >= confidence_threshold
                    )
                )
                if accepted and class_entries < images_per_digit:
                    entries.append(
                        (digit, tensor_to_grayscale(generated[index]), predicted, confidence)
                    )
                    class_entries += 1
            class_attempts += candidates
            attempts_done += candidates
            if progress_callback is not None:
                progress_callback(attempts_done, total_limit)

        failures[digit] = images_per_digit - class_entries

    return entries, failures
