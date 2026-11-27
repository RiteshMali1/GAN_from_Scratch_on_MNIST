import io
import unittest
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from gan.conditional_models import ConditionalDiscriminator, ConditionalGenerator
from recognition.calibration import calibration_metrics, fit_temperature
from recognition.image_pipeline import annotate_digit_regions, detect_digit_regions
from recognition.model import DigitClassifier
from recognition.predict import predict_digit
from recognition.preprocessing import prepare_mnist_image
from utils.dataset_export import build_dataset_zip
from utils.dataset_generation import generate_class_dataset
from utils.image_processing import format_digit, images_zip, png_bytes
from utils.quality_metrics import classification_metrics, feature_frechet_distance


class CoreFeatureTests(unittest.TestCase):
    def test_conditional_models_return_mnist_shapes(self):
        generator = ConditionalGenerator().eval()
        discriminator = ConditionalDiscriminator().eval()
        noise = torch.randn(2, 100)
        labels = torch.tensor([2, 7])
        with torch.inference_mode():
            images = generator(noise, labels)
            scores = discriminator(images, labels)
        self.assertEqual(tuple(images.shape), (2, 1, 28, 28))
        self.assertEqual(tuple(scores.shape), (2, 1))
        self.assertTrue(torch.all(images >= -1).item())
        self.assertTrue(torch.all(images <= 1).item())

    def test_independent_classifier_output(self):
        model = DigitClassifier().eval()
        with torch.inference_mode():
            result = model(torch.zeros(2, 1, 28, 28))
        self.assertEqual(tuple(result.shape), (2, 10))
        image = prepare_mnist_image(Image.new("L", (28, 28), 0))
        self.assertIsNone(image)

    def test_classifier_prediction_probability_distribution(self):
        image = Image.new("L", (28, 28), 0)
        ImageDraw.Draw(image).line((5, 23, 18, 4), fill=255, width=4)
        prepared = prepare_mnist_image(image)
        prediction, confidence, probabilities = predict_digit(
            DigitClassifier().eval(),
            prepared,
            torch.device("cpu"),
        )
        self.assertIn(prediction, range(10))
        self.assertGreaterEqual(confidence, 0)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=5)

    def test_image_preprocessing_detects_polarity_and_blank_inputs(self):
        dark_background = Image.new("L", (48, 40), 0)
        ImageDraw.Draw(dark_background).line((12, 34, 30, 5), fill=255, width=5)
        light_background = Image.eval(dark_background, lambda value: 255 - value)
        processed_dark = prepare_mnist_image(dark_background)
        processed_light = prepare_mnist_image(light_background)
        self.assertIsNotNone(processed_dark)
        self.assertIsNotNone(processed_light)
        self.assertTrue(np.array_equal(np.asarray(processed_dark), np.asarray(processed_light)))
        self.assertIsNone(prepare_mnist_image(Image.new("L", (28, 28), 0)))
        self.assertIsNone(prepare_mnist_image(Image.new("L", (28, 28), 255)))

    def test_confidence_temperature_is_fitted_without_changing_predictions(self):
        logits = torch.tensor([[3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 3.0]])
        labels = torch.tensor([0, 1, 1, 1])
        temperature = fit_temperature(logits, labels)
        before = calibration_metrics(logits, labels)
        after = calibration_metrics(logits / temperature, labels)
        self.assertGreater(temperature, 1.0)
        self.assertLess(after["nll"], before["nll"])
        self.assertEqual(
            logits.argmax(dim=1).tolist(),
            (logits / temperature).argmax(dim=1).tolist(),
        )

    def test_opencv_recognizes_single_and_multiple_regions_in_reading_order(self):
        image = np.zeros((90, 300), dtype=np.uint8)
        for index, digit in enumerate("12345"):
            cv2.putText(
                image,
                digit,
                (8 + index * 55, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                255,
                3,
                cv2.LINE_AA,
            )
        _, regions = detect_digit_regions(Image.fromarray(image))
        self.assertEqual(len(regions), 5)
        self.assertEqual([region.box[0] for region in regions], sorted(region.box[0] for region in regions))

        one = np.zeros((56, 56), dtype=np.uint8)
        cv2.putText(one, "8", (7, 47), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 3, cv2.LINE_AA)
        _, single_regions = detect_digit_regions(Image.fromarray(one))
        self.assertEqual(len(single_regions), 1)

    def test_opencv_detects_32_digit_grid_and_light_background(self):
        cell = 44
        columns = 8
        rows = 4
        image = np.zeros((rows * cell, columns * cell), dtype=np.uint8)
        for row in range(rows):
            for column in range(columns):
                digit = str((row * columns + column) % 10)
                cv2.putText(
                    image,
                    digit,
                    (column * cell + 9, row * cell + 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    255,
                    2,
                    cv2.LINE_AA,
                )
        _, regions = detect_digit_regions(Image.fromarray(image))
        self.assertEqual(len(regions), 32)
        self.assertEqual(
            [(region.box[1] // cell, region.box[0] // cell) for region in regions],
            [(row, column) for row in range(rows) for column in range(columns)],
        )
        inverted = 255 - image
        _, inverted_regions = detect_digit_regions(Image.fromarray(inverted))
        self.assertEqual(len(inverted_regions), 32)

    def test_titled_white_frame_does_not_merge_a_multi_row_grid(self):
        rows, columns, cell = 4, 8, 44
        image = np.zeros((rows * cell, columns * cell), dtype=np.uint8)
        for index in range(rows * columns):
            row, column = divmod(index, columns)
            cv2.putText(
                image,
                str(index % 10),
                (column * cell + 9, row * cell + 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                255,
                2,
                cv2.LINE_AA,
            )
        framed = Image.new("L", (image.shape[1] + 40, image.shape[0] + 60), 255)
        draw = ImageDraw.Draw(framed)
        draw.text((20, 4), "Training Inputs - 32 digits", fill=0)
        draw.rectangle((2, 2, framed.width - 3, framed.height - 3), outline=0, width=2)
        framed.paste(Image.fromarray(image), (20, 40))

        for source in (framed, Image.eval(framed, lambda value: 255 - value)):
            _, regions = detect_digit_regions(source)
            self.assertEqual(len(regions), 32)
            self.assertEqual(
                [(region.row, region.column) for region in regions],
                [(row, column) for row in range(1, 5) for column in range(1, 9)],
            )

    def test_noise_is_filtered_and_blank_upload_is_rejected(self):
        image = np.zeros((80, 80), dtype=np.uint8)
        cv2.putText(image, "8", (22, 61), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 3, cv2.LINE_AA)
        rng = np.random.default_rng(42)
        for y, x in rng.integers(0, 80, size=(20, 2)):
            image[y, x] = 255
        _, regions = detect_digit_regions(Image.fromarray(image))
        self.assertEqual(len(regions), 1)
        with self.assertRaises(ValueError):
            detect_digit_regions(Image.new("RGB", (240, 160), "white"))

    def test_supported_grid_counts_are_segmented_without_fixed_grid_dimensions(self):
        for count in (5, 10, 20, 30):
            columns = min(8, count)
            rows = (count + columns - 1) // columns
            cell = 44
            image = np.zeros((rows * cell, columns * cell), dtype=np.uint8)
            for index in range(count):
                row, column = divmod(index, columns)
                cv2.putText(
                    image,
                    str(index % 10),
                    (column * cell + 9, row * cell + 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    255,
                    2,
                    cv2.LINE_AA,
                )
            _, regions = detect_digit_regions(Image.fromarray(image))
            self.assertEqual(len(regions), count)

    def test_image_styles_and_resolution(self):
        image = Image.new("L", (28, 28), 0)
        ImageDraw.Draw(image).line((7, 24, 18, 3), fill=255, width=4)
        for style in ("Natural", "Thin", "Bold", "Slanted"):
            result = format_digit(image, style, 64, "White")
            self.assertEqual(result.size, (64, 64))
            self.assertEqual(result.mode, "L")
        with self.assertRaises(ValueError):
            format_digit(image, "Natural", 32, "Black")

    def test_dataset_zip_contains_class_images_and_labels(self):
        image = Image.new("L", (28, 28), 64)
        payload = build_dataset_zip([(3, image, 3, 0.91)], selected_digits=[3, 7])
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"3/", "3/000001.png", "7/", "labels.csv"},
            )
            labels = archive.read("labels.csv").decode("utf-8")
            self.assertIn("Target digit", labels)
            self.assertIn("3/000001.png,3,3,0.91,28,28", labels)

    def test_dataset_generation_returns_exact_count_per_selected_digit(self):
        entries, failures = generate_class_dataset(
            ConditionalGenerator().eval(),
            None,
            [2, 8],
            images_per_digit=2,
            device=torch.device("cpu"),
            batch_size=3,
        )
        self.assertEqual(len(entries), 4)
        self.assertEqual(failures, {2: 0, 8: 0})
        self.assertEqual({entry[0] for entry in entries}, {2, 8})
        self.assertTrue(all(entry[2:] == (None, None) for entry in entries))

    def test_classifier_quality_filter_is_bounded(self):
        class FixedClassifier(nn.Module):
            def forward(self, images):
                logits = torch.zeros(len(images), 10)
                logits[:, 0] = 5
                return logits

        entries, failures = generate_class_dataset(
            ConditionalGenerator().eval(),
            FixedClassifier(),
            [1],
            images_per_digit=2,
            device=torch.device("cpu"),
            quality_filter=True,
            batch_size=2,
            max_attempts_per_image=2,
        )
        self.assertEqual(entries, [])
        self.assertEqual(failures, {1: 2})

    def test_measured_metrics(self):
        metrics = classification_metrics([0, 1, 1], [0, 0, 1])
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertEqual(metrics["sample_count"], 3)
        features = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
        self.assertAlmostEqual(feature_frechet_distance(features, features), 0.0, places=8)

    def test_png_helper_produces_valid_image(self):
        image = Image.new("L", (28, 28), 125)
        with Image.open(io.BytesIO(png_bytes(image))) as decoded:
            self.assertEqual(decoded.size, (28, 28))

    def test_generated_image_zip_contains_every_requested_png(self):
        image_bytes = png_bytes(Image.new("L", (28, 28), 128))
        payload = images_zip([image_bytes] * 5)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(len(archive.namelist()), 5)
            self.assertTrue(all(name.endswith(".png") for name in archive.namelist()))
            with Image.open(io.BytesIO(archive.read("digit_0001.png"))) as image:
                self.assertEqual(image.size, (28, 28))

    def test_recognition_csv_contains_each_detected_digit(self):
        image = np.zeros((70, 130), dtype=np.uint8)
        for index, digit in enumerate("123"):
            cv2.putText(
                image,
                digit,
                (8 + index * 40, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                255,
                3,
                cv2.LINE_AA,
            )
        _, regions = detect_digit_regions(Image.fromarray(image))
        predictions = [(4, 0.9), (2, 0.8), (6, 0.7)]
        annotated = annotate_digit_regions(Image.fromarray(image), regions, predictions)
        self.assertEqual(len(regions), len(predictions))
        self.assertEqual(annotated.size, (130, 70))


if __name__ == "__main__":
    unittest.main()
