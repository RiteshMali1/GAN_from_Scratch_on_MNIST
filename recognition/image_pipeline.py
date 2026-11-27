"""Foreground extraction and ordered digit segmentation for uploaded images."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from recognition.preprocessing import prepare_mnist_image


@dataclass(frozen=True)
class DigitRegion:
    image: Image.Image
    box: tuple[int, int, int, int]
    row: int
    column: int


def _foreground_candidate(binary: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    height, width = binary.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    border_labels = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))
    minimum_area = max(3, round(height * width * 0.000002))
    minimum_side = max(2, round(min(height, width) * 0.008))
    kept = np.zeros_like(binary)
    boxes: list[tuple[int, int, int, int]] = []

    for label in range(1, count):
        x, y, box_width, box_height, area = (int(value) for value in stats[label])
        if area < minimum_area:
            continue
        fill = area / max(box_width * box_height, 1)
        touches_border = label in border_labels
        small_digit_canvas = min(height, width) <= 64
        if touches_border and (
            not small_digit_canvas
            or fill > 0.55
            or area >= height * width * 0.35
        ):
            continue
        if box_width < minimum_side or box_height < minimum_side:
            continue
        if (box_width >= width * 0.8 or box_height >= height * 0.8) and not (
            small_digit_canvas and fill < 0.45
        ):
            continue
        if area >= height * width * 0.35:
            continue
        if area / max(box_width * box_height, 1) > 0.995:
            continue
        kept[labels == label] = 255
        boxes.append((x, y, box_width, box_height))

    if not boxes:
        return kept, []

    contours, _ = cv2.findContours(kept.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_boxes = [cv2.boundingRect(contour) for contour in contours]
    refined: list[tuple[int, int, int, int]] = []
    for x, y, box_width, box_height in boxes:
        matching = [
            contour_box
            for contour_box in contour_boxes
            if x <= contour_box[0] + contour_box[2] // 2 < x + box_width
            and y <= contour_box[1] + contour_box[3] // 2 < y + box_height
        ]
        if matching:
            left = min(box[0] for box in matching)
            top = min(box[1] for box in matching)
            right = max(box[0] + box[2] for box in matching)
            bottom = max(box[1] + box[3] for box in matching)
            refined.append((left, top, right - left, bottom - top))
        else:
            refined.append((x, y, box_width, box_height))
    return kept, refined


def _candidate_score(mask: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> float:
    if not boxes:
        return float("-inf")
    heights = np.asarray([box[3] for box in boxes], dtype=np.float32)
    widths = np.asarray([box[2] for box in boxes], dtype=np.float32)
    aspect = widths / np.maximum(heights, 1)
    height_reference = max(float(np.percentile(heights, 75)), 1.0)
    density = np.asarray([
        np.count_nonzero(mask[y : y + height, x : x + width]) / max(width * height, 1)
        for x, y, width, height in boxes
    ])
    height_weight = np.clip((heights / height_reference - 0.25) / 0.3, 0, 1)
    stroke_weight = np.clip((0.84 - density) / 0.22, 0, 1)
    shape_weight = np.where((aspect >= 0.08) & (aspect <= 2.2), 1.0, 0.5)
    return float(np.sum(height_weight * stroke_weight * shape_weight))


def _cluster_centers(boxes: list[tuple[int, int, int, int]], axis: int) -> list[list[tuple[int, int, int, int]]]:
    dimension = 2 if axis == 0 else 3
    centers = sorted(boxes, key=lambda box: box[axis] + box[dimension] / 2)
    tolerance = float(np.median([box[dimension] for box in boxes])) * 0.45
    clusters: list[list[tuple[int, int, int, int]]] = []
    for box in centers:
        center = box[axis] + box[dimension] / 2
        if not clusters:
            clusters.append([box])
            continue
        latest_center = float(np.median([item[axis] + item[dimension] / 2 for item in clusters[-1]]))
        if abs(center - latest_center) <= tolerance:
            clusters[-1].append(box)
        else:
            clusters.append([box])
    return clusters


def _regular_cell_grid(
    image: Image.Image,
    gray: np.ndarray | None = None,
) -> list[list[tuple[int, int, int, int]]] | None:
    if gray is None:
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    possible_grids = []
    for binary in (bright, cv2.bitwise_not(bright)):
        mask, boxes = _foreground_candidate(binary)
        if len(boxes) < 4:
            continue
        heights = np.asarray([box[3] for box in boxes])
        widths = np.asarray([box[2] for box in boxes])
        typical_height = float(np.median(heights))
        typical_width = float(np.median(widths))
        cell_boxes = []
        for box in boxes:
            x, y, width, height = box
            aspect = width / max(height, 1)
            fill = np.count_nonzero(mask[y : y + height, x : x + width]) / max(width * height, 1)
            if (
                min(width, height) >= 8
                and 0.55 <= aspect <= 1.8
                and fill >= 0.62
                and height >= typical_height * 0.55
                and width >= typical_width * 0.55
            ):
                cell_boxes.append(box)
        if len(cell_boxes) < 4:
            continue
        rows = _cluster_centers(cell_boxes, axis=1)
        columns = _cluster_centers(cell_boxes, axis=0)
        if not rows or len(columns) < 2:
            continue

        def pitch_regular(clusters: list[list[tuple[int, int, int, int]]], axis: int) -> bool:
            dimension = 2 if axis == 0 else 3
            centers = np.asarray([
                np.median([box[axis] + box[dimension] / 2 for box in cluster])
                for cluster in clusters
            ])
            pitches = np.diff(centers)
            return len(pitches) == 0 or float(np.std(pitches) / max(np.mean(pitches), 1)) <= 0.35

        if not pitch_regular(rows, 1) or not pitch_regular(columns, 0):
            continue
        occupancy = len(cell_boxes) / (len(rows) * len(columns))
        if occupancy < 0.6:
            continue

        ordered_rows = []
        for row in rows:
            row_center = float(np.median([box[1] + box[3] / 2 for box in row]))
            matching_columns = []
            for column in columns:
                column_center = float(np.median([box[0] + box[2] / 2 for box in column]))
                matches = [
                    box for box in cell_boxes
                    if abs(box[1] + box[3] / 2 - row_center) <= typical_height * 0.45
                    and abs(box[0] + box[2] / 2 - column_center) <= typical_width * 0.45
                ]
                if matches:
                    matching_columns.append(max(matches, key=lambda box: box[2] * box[3]))
            ordered_rows.append(sorted(matching_columns, key=lambda box: box[0]))
        if min(map(len, ordered_rows), default=0) < 2:
            continue
        possible_grids.append((occupancy, ordered_rows))
    if not possible_grids:
        return None
    return max(possible_grids, key=lambda candidate: candidate[0])[1]


def _segment_grid_cell(
    gray: np.ndarray,
    cell: tuple[int, int, int, int],
) -> tuple[Image.Image, tuple[int, int, int, int]] | None:
    x, y, width, height = cell
    crop = gray[y : y + height, x : x + width]
    if crop.size == 0:
        return None
    blurred = cv2.GaussianBlur(crop, (3, 3), 0)
    threshold, bright = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate((blurred[0], blurred[-1], blurred[:, 0], blurred[:, -1]))
    foreground = cv2.bitwise_not(bright) if float(np.median(border)) > threshold else bright
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    clean = np.zeros_like(foreground)
    minimum_area = max(2, round(width * height * 0.0005))
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= minimum_area:
            clean[labels == label] = 255
    ys, xs = np.where(clean > 0)
    if len(xs) < 3:
        return None
    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1
    prepared = _center_digit(crop)
    if prepared is None:
        return None
    return prepared, (x + left, y + top, right - left, bottom - top)


def _threshold_mask(
    image: Image.Image,
    gray: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    if gray is None:
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    if gray.size == 0:
        raise ValueError("The uploaded image is empty.")
    if gray.shape[0] * gray.shape[1] > 25_000_000:
        raise ValueError("The uploaded image is too large to process.")

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates = []
    for binary in (bright, cv2.bitwise_not(bright)):
        mask, boxes = _foreground_candidate(binary)
        candidates.append((_candidate_score(mask, boxes), mask, boxes))
    _, mask, boxes = max(candidates, key=lambda candidate: candidate[0])
    if not boxes:
        raise ValueError("No handwritten digits were detected.")
    return mask, boxes


def _merge_fragments(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    merged = [list(box) for box in boxes]
    median_height = float(np.median([box[3] for box in boxes]))
    changed = True
    while changed:
        changed = False
        for left_index, left in enumerate(merged):
            x1, y1, width1, height1 = left
            for right_index in range(left_index + 1, len(merged)):
                x2, y2, width2, height2 = merged[right_index]
                overlap_x = min(x1 + width1, x2 + width2) - max(x1, x2)
                overlap_y = min(y1 + height1, y2 + height2) - max(y1, y2)
                horizontal_gap = max(x1 - x2 - width2, x2 - x1 - width1, 0)
                same_digit = (
                    overlap_y >= min(height1, height2) * 0.5
                    and horizontal_gap <= median_height * 0.08
                ) or (
                    overlap_x >= min(width1, width2) * 0.5
                    and abs((y1 + height1 / 2) - (y2 + height2 / 2))
                    <= max(width1, width2) * 1.4
                )
                if not same_digit:
                    continue
                left_edge = min(x1, x2)
                top_edge = min(y1, y2)
                right_edge = max(x1 + width1, x2 + width2)
                bottom_edge = max(y1 + height1, y2 + height2)
                merged[left_index] = [
                    left_edge,
                    top_edge,
                    right_edge - left_edge,
                    bottom_edge - top_edge,
                ]
                merged.pop(right_index)
                changed = True
                break
            if changed:
                break
    return [tuple(box) for box in merged]


def _projection_runs(projection: np.ndarray, threshold: float, max_gap: int) -> list[tuple[int, int]]:
    active = np.flatnonzero(projection >= threshold)
    if not len(active):
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(active[0])
    for value in active[1:]:
        current = int(value)
        if current - previous > max_gap + 1:
            runs.append((start, previous + 1))
            start = current
        previous = current
    runs.append((start, previous + 1))
    return runs


def _projection_grid_boxes(
    mask: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]] | None:
    if len(boxes) < 4:
        return None
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    content = mask[top:bottom, left:right]
    median_height = float(np.median([box[3] for box in boxes]))
    median_width = float(np.median([box[2] for box in boxes]))

    horizontal = np.count_nonzero(content, axis=1)
    vertical = np.count_nonzero(content, axis=0)
    row_runs = _projection_runs(
        horizontal,
        max(1.0, float(horizontal.max()) * 0.012),
        max(1, round(median_height * 0.18)),
    )
    column_runs = _projection_runs(
        vertical,
        max(1.0, float(vertical.max()) * 0.012),
        max(1, round(median_height * 0.12)),
    )
    row_runs = [
        run for run in row_runs
        if median_height * 0.42 <= run[1] - run[0] <= median_height * 2.5
    ]
    if len(row_runs) < 2 or len(column_runs) < 2:
        return None

    def regular_pitch(runs: list[tuple[int, int]]) -> bool:
        centers = np.asarray([(start + end) / 2 for start, end in runs])
        pitches = np.diff(centers)
        return len(pitches) == 0 or float(np.std(pitches) / max(np.mean(pitches), 1)) <= 0.32

    if not regular_pitch(row_runs) or not regular_pitch(column_runs):
        return None

    grid_boxes: list[tuple[int, int, int, int]] = []
    for row_start, row_end in row_runs:
        for column_start, column_end in column_runs:
            cell = content[row_start:row_end, column_start:column_end]
            ys, xs = np.where(cell > 0)
            if len(xs) < 3:
                continue
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            grid_boxes.append((left + column_start + x0, top + row_start + y0, x1 - x0, y1 - y0))

    occupied_cells = len(grid_boxes)
    expected_cells = len(row_runs) * len(column_runs)
    if occupied_cells < max(4, round(expected_cells * 0.55)):
        return None
    if occupied_cells < len(boxes) * 0.65:
        return None
    return grid_boxes


def _split_wide_boxes(
    boxes: list[tuple[int, int, int, int]],
    mask: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    result: list[tuple[int, int, int, int]] = []
    for x, y, width, height in boxes:
        if width <= height * 1.15:
            result.append((x, y, width, height))
            continue
        projection = np.count_nonzero(mask[y : y + height, x : x + width], axis=0).astype(np.float32)
        projection = cv2.GaussianBlur(projection.reshape(1, -1), (5, 1), 0).ravel()
        valley = int(np.argmin(projection[int(width * 0.2) : int(width * 0.8)]) + int(width * 0.2))
        if projection[valley] > projection.max(initial=0) * 0.18:
            result.append((x, y, width, height))
            continue
        left_width = valley
        right_width = width - valley
        if min(left_width, right_width) < max(3, round(height * 0.18)):
            result.append((x, y, width, height))
            continue
        result.extend(((x, y, left_width, height), (x + valley, y, right_width, height)))
    return result


def _group_rows(boxes: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    median_height = float(np.median([box[3] for box in boxes]))
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda item: (item[1] + item[3] / 2, item[0])):
        x, y, width, height = box
        center_y = y + height / 2
        matching_row = None
        nearest = float("inf")
        for row in rows:
            row_top = min(item[1] for item in row)
            row_bottom = max(item[1] + item[3] for item in row)
            row_center = float(np.median([item[1] + item[3] / 2 for item in row]))
            overlap = min(y + height, row_bottom) - max(y, row_top)
            distance = abs(center_y - row_center)
            if overlap >= min(height, row_bottom - row_top) * 0.3 or distance <= median_height * 0.42:
                if distance < nearest:
                    matching_row, nearest = row, distance
        if matching_row is None:
            rows.append([box])
        else:
            matching_row.append(box)
    rows.sort(key=lambda row: float(np.median([item[1] + item[3] / 2 for item in row])))
    for row in rows:
        row.sort(key=lambda item: item[0])
    return rows


def _center_digit(crop: np.ndarray) -> Image.Image | None:
    if crop.size == 0:
        return None
    prepared = prepare_mnist_image(Image.fromarray(crop, mode="L"))
    return prepared


def detect_digit_regions(image: Image.Image) -> tuple[Image.Image, list[DigitRegion]]:
    """Segment original-resolution digits and return normalized crops in reading order."""
    if image.width < 1 or image.height < 1:
        raise ValueError("The uploaded image is empty.")
    if image.width * image.height > 25_000_000:
        raise ValueError("The uploaded image is too large to process.")
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    cell_grid = _regular_cell_grid(image, gray)
    if cell_grid:
        grid_regions = []
        for row_index, row in enumerate(cell_grid, start=1):
            for column_index, cell in enumerate(row, start=1):
                segmented = _segment_grid_cell(gray, cell)
                if segmented is not None:
                    crop, box = segmented
                    grid_regions.append(DigitRegion(crop, box, row_index, column_index))
        if len(grid_regions) >= 4:
            return annotate_digit_regions(image, grid_regions), grid_regions

    mask, boxes = _threshold_mask(image, gray)
    if max(image.size) <= 32:
        ys, xs = np.where(mask > 0)
        if not len(xs):
            raise ValueError("No handwritten digits were detected.")
        box = (
            int(xs.min()),
            int(ys.min()),
            int(xs.max() - xs.min() + 1),
            int(ys.max() - ys.min() + 1),
        )
        normalized = _center_digit(np.asarray(image.convert("L")))
        if normalized is None:
            raise ValueError("No valid digit regions were found.")
        region = DigitRegion(normalized, box, 1, 1)
        return annotate_digit_regions(image, [region]), [region]
    median_height = float(np.median([box[3] for box in boxes]))
    boxes = [
        box for box in boxes
        if box[3] >= max(2, round(median_height * 0.4))
        and box[2] < image.width * 0.8
    ]
    if not boxes:
        raise ValueError("No digit-sized regions were found.")

    boxes = _merge_fragments(boxes)
    grid_boxes = _projection_grid_boxes(mask, boxes)
    if grid_boxes:
        boxes = grid_boxes
    else:
        boxes = _split_wide_boxes(boxes, mask)
    if any(width >= image.width * 0.8 and height >= image.height * 0.8 for _, _, width, height in boxes):
        raise ValueError("The image could not be segmented into individual digits.")
    if len(boxes) > 512:
        raise ValueError("This image contains too many separate regions to recognize safely.")

    rows = _group_rows(boxes)
    regions: list[DigitRegion] = []
    for row_index, row in enumerate(rows, start=1):
        for column_index, (x, y, width, height) in enumerate(row, start=1):
            padding_x = max(1, round(width * 0.08))
            padding_y = max(1, round(height * 0.08))
            left = max(0, x - padding_x)
            top = max(0, y - padding_y)
            right = min(mask.shape[1], x + width + padding_x)
            bottom = min(mask.shape[0], y + height + padding_y)
            normalized = _center_digit(gray[top:bottom, left:right])
            if normalized is not None:
                regions.append(DigitRegion(normalized, (x, y, width, height), row_index, column_index))
    if not regions:
        raise ValueError("No valid digit regions were found.")

    annotated = annotate_digit_regions(image, regions)
    return annotated, regions


def annotate_digit_regions(
    image: Image.Image,
    regions: list[DigitRegion],
    predictions: list[tuple[int, float]] | None = None,
    low_confidence_threshold: float = 0.6,
) -> Image.Image:
    annotated = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    for index, region in enumerate(regions):
        x, y, width, height = region.box
        if predictions is None:
            label = str(index + 1)
            color = (46, 160, 67)
        else:
            digit, confidence = predictions[index]
            label = f"{digit}:{confidence:.0%}"
            color = (0, 165, 255) if confidence < low_confidence_threshold else (46, 160, 67)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        font_scale = max(0.35, min(0.65, min(image.size) / 800))
        (label_width, label_height), baseline_offset = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            1,
        )
        label_x = min(x, max(0, image.width - label_width))
        baseline = max(label_height + baseline_offset, y - 5)
        cv2.putText(
            annotated,
            label,
            (label_x, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            1,
            cv2.LINE_AA,
        )
    return Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
