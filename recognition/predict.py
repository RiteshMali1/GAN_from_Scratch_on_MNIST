"""Classifier checkpoint loading and independent digit prediction."""

from pathlib import Path
import json

import torch
from PIL import Image

from recognition.model import DigitClassifier
from recognition.preprocessing import normalized_tensor


def load_classifier(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[DigitClassifier, dict]:
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    calibration_path = path.with_name("calibration.json")
    if calibration_path.exists():
        checkpoint["calibration"] = json.loads(calibration_path.read_text(encoding="utf-8"))
    model = DigitClassifier().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def predict_digit(
    model: DigitClassifier,
    image: Image.Image,
    device: torch.device,
    temperature: float = 1.0,
) -> tuple[int, float, list[float]]:
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    model.eval()
    tensor = normalized_tensor(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = (model(tensor) / temperature).softmax(dim=1)[0]
    predicted = int(probabilities.argmax().item())
    return predicted, float(probabilities[predicted].item()), probabilities.cpu().tolist()


def predict_digit_batch(
    model: DigitClassifier,
    images: list[Image.Image],
    device: torch.device,
    batch_size: int = 128,
    temperature: float = 1.0,
) -> list[tuple[int, float, list[float]]]:
    if not images:
        raise ValueError("At least one digit image is required.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.stack(
                [normalized_tensor(image) for image in images[start : start + batch_size]]
            ).to(device)
            probabilities = (model(batch) / temperature).softmax(dim=1).cpu()
            confidences, digits = probabilities.max(dim=1)
            for index in range(len(digits)):
                predictions.append(
                    (
                        int(digits[index].item()),
                        float(confidences[index].item()),
                        probabilities[index].tolist(),
                    )
                )
    return predictions
