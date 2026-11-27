"""Digit image styling, resizing, grid composition and PNG export."""

from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageFilter, ImageOps


def tensor_to_grayscale(image: torch.Tensor) -> Image.Image:
    pixels = ((image.detach().cpu().squeeze().clamp(-1, 1) + 1) * 127.5)
    return Image.fromarray(pixels.round().to(torch.uint8).numpy(), mode="L")


def style_digit(image: Image.Image, style: str) -> Image.Image:
    grayscale = image.convert("L")
    if style == "Natural":
        return grayscale
    if style == "Thin":
        return grayscale.filter(ImageFilter.MinFilter(3))
    if style == "Bold":
        return grayscale.filter(ImageFilter.MaxFilter(3))
    if style == "Slanted":
        width, height = grayscale.size
        return grayscale.transform(
            (width, height),
            Image.Transform.AFFINE,
            (1, -0.22, height * 0.11, 0, 1, 0),
            resample=Image.Resampling.BICUBIC,
            fillcolor=0,
        )
    raise ValueError(f"Unsupported handwriting style: {style}")


def format_digit(
    image: Image.Image,
    style: str = "Natural",
    resolution: int = 28,
    background: str = "Black",
) -> Image.Image:
    if resolution not in {28, 64, 128, 256}:
        raise ValueError("Resolution must be 28, 64, 128, or 256.")
    styled = style_digit(image, style)
    if background == "White":
        styled = ImageOps.invert(styled)
    elif background != "Black":
        raise ValueError("Background must be Black or White.")
    if resolution != 28:
        styled = styled.resize((resolution, resolution), Image.Resampling.LANCZOS)
    return styled


def make_grid(images: Sequence[Image.Image], columns: int = 5, gap: int = 8) -> Image.Image:
    if not images:
        raise ValueError("At least one image is required to build a grid.")
    columns = max(1, min(columns, len(images)))
    rows = math.ceil(len(images) / columns)
    tile_width = max(image.width for image in images)
    tile_height = max(image.height for image in images)
    canvas = Image.new(
        "RGB",
        (columns * tile_width + (columns + 1) * gap, rows * tile_height + (rows + 1) * gap),
        (24, 34, 53),
    )
    for index, image in enumerate(images):
        tile = image.convert("RGB")
        x = gap + (index % columns) * (tile_width + gap) + (tile_width - tile.width) // 2
        y = gap + (index // columns) * (tile_height + gap) + (tile_height - tile.height) // 2
        canvas.paste(tile, (x, y))
    return canvas


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def images_zip(images: Sequence[bytes], prefix: str = "digit") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, image in enumerate(images, start=1):
            archive.writestr(f"{prefix}_{index:04d}.png", image)
    return buffer.getvalue()
