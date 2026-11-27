"""In-memory ZIP export for generated class-organized digit datasets."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence

import pandas as pd
from PIL import Image

from utils.image_processing import png_bytes


def build_dataset_zip(
    entries: Sequence[tuple[int, Image.Image, int | None, float | None]],
    selected_digits: Sequence[int] | None = None,
) -> bytes:
    labels = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for digit in selected_digits or ():
            archive.writestr(f"{digit}/", "")
        for index, (target, image, predicted, confidence) in enumerate(entries, start=1):
            filename = f"{target}/{index:06d}.png"
            archive.writestr(filename, png_bytes(image))
            labels.append({
                "Filename": filename,
                "Target digit": target,
                "Predicted digit": predicted,
                "Classifier confidence": confidence,
                "Image width": image.width,
                "Image height": image.height,
            })
        csv_buffer = io.StringIO()
        pd.DataFrame(
            labels,
            columns=[
                "Filename",
                "Target digit",
                "Predicted digit",
                "Classifier confidence",
                "Image width",
                "Image height",
            ],
        ).to_csv(csv_buffer, index=False)
        archive.writestr("labels.csv", csv_buffer.getvalue())
    return buffer.getvalue()
