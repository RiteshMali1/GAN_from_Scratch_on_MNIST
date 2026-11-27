"""Normalize cropped digit regions for the independent MNIST classifier."""

from __future__ import annotations

import numpy as np
import cv2
from PIL import Image, ImageOps


def prepare_mnist_image(image: Image.Image) -> Image.Image | None:
    grayscale = ImageOps.exif_transpose(image).convert("L")
    pixels = np.asarray(grayscale, dtype=np.uint8)
    if pixels.size == 0:
        return None

    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if float(np.median(border)) > 127:
        pixels = 255 - pixels

    foreground = pixels > 18
    ys, xs = np.where(foreground)
    if len(xs) == 0:
        return None

    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    crop = Image.fromarray(pixels[top:bottom, left:right], mode="L")
    width, height = crop.size
    if width == 0 or height == 0:
        return None

    fit_scale = 20 / max(width, height)
    resized = crop.resize(
        (max(1, round(width * fit_scale)), max(1, round(height * fit_scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(resized, ((28 - resized.width) // 2, (28 - resized.height) // 2))
    centered = np.asarray(canvas, dtype=np.uint8)
    moments = cv2.moments(centered)
    if moments["m00"] > 0:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
        transform = np.asarray(
            [[1, 0, 13.5 - center_x], [0, 1, 13.5 - center_y]],
            dtype=np.float32,
        )
        centered = cv2.warpAffine(
            centered,
            transform,
            (28, 28),
            flags=cv2.INTER_CUBIC,
            borderValue=0,
        )
    return Image.fromarray(centered, mode="L")


def normalized_tensor(image: Image.Image) -> "torch.Tensor":
    import torch

    values = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(values).unsqueeze(0)
    return (tensor - 0.1307) / 0.3081
