"""Streamlit interface for MNIST GAN Studio."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import pickle
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from gan.conditional_models import ConditionalGenerator
from gan.models import Generator
from recognition.model import DigitClassifier
from recognition.image_pipeline import annotate_digit_regions, detect_digit_regions
from recognition.predict import load_classifier, predict_digit_batch
from utils.image_processing import (
    format_digit,
    images_zip,
    make_grid,
    png_bytes,
    tensor_to_grayscale,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
ORIGINAL_CHECKPOINT = OUTPUTS / "checkpoint.pt"
CONDITIONAL_CHECKPOINT = OUTPUTS / "conditional_gan" / "checkpoint.pt"
CLASSIFIER_CHECKPOINT = OUTPUTS / "classifier" / "checkpoint.pt"
CLASSIFIER_CALIBRATION = OUTPUTS / "classifier" / "calibration.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 100
LOW_CONFIDENCE_THRESHOLD = 0.6

def _stretch_kw(widget_fn) -> dict:
    params = inspect.signature(widget_fn).parameters
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


@st.cache_resource
def _load_original(checkpoint_path: str, modified_ns: int, device_name: str):
    device = torch.device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    latent_dim = int(checkpoint.get("latent_dim", LATENT_DIM))
    generator = Generator(latent_dim=latent_dim).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    return generator, latent_dim


@st.cache_resource
def _load_conditional(checkpoint_path: str, modified_ns: int, device_name: str):
    device = torch.device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    latent_dim = int(checkpoint.get("latent_dim", LATENT_DIM))
    generator = ConditionalGenerator(latent_dim=latent_dim).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    return generator, latent_dim


@st.cache_resource
def _load_classifier(
    checkpoint_path: str,
    modified_ns: int,
    calibration_modified_ns: int,
    device_name: str,
):
    return load_classifier(checkpoint_path, torch.device(device_name))


def _load_selected_model(digit: str | int):
    if digit == "Random":
        if not ORIGINAL_CHECKPOINT.exists():
            return None, None, "The digit generator is not available yet."
        try:
            return _load_original(
                str(ORIGINAL_CHECKPOINT), ORIGINAL_CHECKPOINT.stat().st_mtime_ns, str(DEVICE)
            ) + (False,)
        except (EOFError, OSError, RuntimeError, KeyError, ValueError, pickle.UnpicklingError) as error:
            return None, None, f"Unable to load the digit generator: {error}"

    if not CONDITIONAL_CHECKPOINT.exists():
        return None, None, "Specific digit generation is unavailable until its model is trained."
    try:
        return _load_conditional(
            str(CONDITIONAL_CHECKPOINT),
            CONDITIONAL_CHECKPOINT.stat().st_mtime_ns,
            str(DEVICE),
        ) + (True,)
    except (EOFError, OSError, RuntimeError, KeyError, ValueError, pickle.UnpicklingError) as error:
        return None, None, f"Unable to load the digit generator: {error}"


def _get_classifier():
    if not CLASSIFIER_CHECKPOINT.exists():
        return None, None, "Digit recognition is unavailable until its model is trained."
    try:
        model, metadata = _load_classifier(
            str(CLASSIFIER_CHECKPOINT),
            CLASSIFIER_CHECKPOINT.stat().st_mtime_ns,
            CLASSIFIER_CALIBRATION.stat().st_mtime_ns if CLASSIFIER_CALIBRATION.exists() else 0,
            str(DEVICE),
        )
        return model, metadata, None
    except (EOFError, OSError, RuntimeError, KeyError, ValueError, pickle.UnpicklingError) as error:
        return None, None, f"Unable to load the recognition model: {error}"


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --navy: #10254B;
            --blue: #2563EB;
            --blue-dark: #1D4ED8;
            --blue-soft: #EFF6FF;
            --border: #DCE7F9;
        }
        .stApp {
            background: linear-gradient(180deg, #F7FAFF 0%, #F0F6FF 100%);
            color: var(--navy);
            font-family: "Inter", "Segoe UI", sans-serif;
        }
        .block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 3rem; }
        header[data-testid="stHeader"] { background: transparent; }
        section[data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid var(--border);
        }
        .studio-title {
            font-size: 1.35rem;
            font-weight: 750;
            letter-spacing: -0.035em;
            color: var(--navy);
            margin: 0.2rem 0 1.3rem 0.25rem;
        }
        h1, h2, h3 { color: var(--navy) !important; letter-spacing: -0.025em; }
        .page-title { font-size: 1.8rem; font-weight: 720; margin-bottom: 1.1rem; }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: white;
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            box-shadow: 0 4px 18px rgba(16, 37, 75, 0.055);
            padding: 0.35rem 0.5rem;
        }
        [data-testid="stMetric"] {
            background: white;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            box-shadow: 0 4px 18px rgba(16, 37, 75, 0.04);
        }
        button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB, #1D4ED8) !important;
            border: 0 !important;
            border-radius: 10px !important;
            font-weight: 650 !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 13px rgba(37, 99, 235, 0.2);
        }
        button[kind="primary"] p,
        button[kind="primary"] span { color: #FFFFFF !important; }
        button[kind="secondary"], [data-testid="stDownloadButton"] button {
            border: 1px solid #BFDBFE !important;
            border-radius: 10px !important;
            color: #1D4ED8 !important;
            font-weight: 600 !important;
        }
        [data-testid="stImage"] img { max-width: 100%; height: auto; border-radius: 10px; }
        [data-testid="stSegmentedControl"] [role="radiogroup"] {
            display: flex !important;
            width: 100%;
            gap: 0.35rem;
        }
        [data-testid="stSegmentedControl"] [role="radio"] {
            flex: 1 1 0;
            min-width: 0;
            justify-content: center;
            border-radius: 8px;
            font-weight: 650;
        }
        .muted-note { color: #64748B; font-size: 0.9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _generate_images(
    generator,
    latent_dim: int,
    count: int,
    digit: str | int,
    conditional: bool,
    style: str,
    resolution: int,
    background: str,
) -> list[bytes]:
    generator.eval()
    noise = torch.randn(count, latent_dim, device=DEVICE)
    with torch.inference_mode():
        if conditional:
            labels = torch.full((count,), int(digit), dtype=torch.long, device=DEVICE)
            generated = generator(noise, labels)
        else:
            generated = generator(noise)
    return [
        png_bytes(format_digit(tensor_to_grayscale(image), style, resolution, background))
        for image in generated
    ]


def render_generate_page() -> None:
    st.markdown('<h1 class="page-title">Generate Digits</h1>', unsafe_allow_html=True)
    with st.container(border=True):
        digit_col, _ = st.columns([1.1, 1.4], gap="medium")
        with digit_col:
            digit = st.selectbox("Digit", ["Random", *range(10)], key="generate_digit")
        count = st.segmented_control(
            "Number of images",
            options=[0, 5, 10, 20, 30],
            default=0,
            key="generate_count",
        )
        style_col, resolution_col, background_col = st.columns(3, gap="medium")
        with style_col:
            style = st.selectbox(
                "Handwriting style",
                ["Natural", "Thin", "Bold", "Slanted"],
                key="generate_style",
            )
        with resolution_col:
            resolution_label = st.selectbox(
                "Image resolution",
                ["28 × 28", "64 × 64", "128 × 128", "256 × 256"],
                key="generate_resolution",
            )
        with background_col:
            background = st.selectbox(
                "Background",
                ["Black", "White"],
                key="generate_background",
            )

        quantity = int(count) if count is not None else 0
        generator, latent_dim, conditional_or_error = _load_selected_model(digit)
        model_error = conditional_or_error if isinstance(conditional_or_error, str) else None
        available = generator is not None
        if model_error:
            st.info(model_error)

        generate_col, clear_col = st.columns(2, gap="small")
        with generate_col:
            generate_clicked = st.button(
                "Generate Digits",
                type="primary",
                disabled=quantity == 0 or not available,
                key="generate_action",
                **_stretch_kw(st.button),
            )
        with clear_col:
            clear_clicked = st.button(
                "Clear",
                key="clear_generation",
                **_stretch_kw(st.button),
            )

    if clear_clicked:
        st.session_state.pop("generated_images", None)
    elif generate_clicked:
        resolution = int(resolution_label.split()[0])
        is_conditional = digit != "Random"
        with st.spinner("Generating images..."):
            try:
                images = _generate_images(
                    generator,
                    latent_dim,
                    quantity,
                    digit,
                    is_conditional,
                    style,
                    resolution,
                    background,
                )
                st.session_state["generation_preview"] = 1
                st.session_state["generated_images"] = {
                    "images": images,
                    "digit": digit,
                    "count": quantity,
                    "style": style,
                    "resolution": resolution,
                    "background": background,
                }
            except (RuntimeError, ValueError, OSError) as error:
                st.error(f"Image generation failed: {error}")

    result = st.session_state.get("generated_images")
    if not result:
        return
    images = result["images"]
    decoded = [Image.open(io.BytesIO(image)).copy() for image in images]
    with st.container(border=True):
        st.caption(
            f"{len(images)} images · {result['style']} · "
            f"{result['resolution']} × {result['resolution']}"
        )
        grid = make_grid(decoded, columns=5)
        st.image(grid, **_stretch_kw(st.image))
        preview_col, grid_download_col, zip_download_col = st.columns([1.3, 1, 1], gap="medium")
        with preview_col:
            selected_preview = st.selectbox(
                "Full-size preview",
                options=list(range(1, len(images) + 1)),
                format_func=lambda index: f"Image {index}",
                key="generation_preview",
            )
            st.image(decoded[selected_preview - 1], **_stretch_kw(st.image))
        with grid_download_col:
            st.download_button(
                "Download image grid",
                data=png_bytes(grid),
                file_name="mnist_generated_grid.png",
                mime="image/png",
                key="download_generated_grid",
                **_stretch_kw(st.download_button),
            )
        with zip_download_col:
            st.download_button(
                "Download all images",
                data=images_zip(images),
                file_name="mnist_generated_images.zip",
                mime="application/zip",
                key="download_generated_zip",
                **_stretch_kw(st.download_button),
            )
        with st.expander("Individual PNG downloads"):
            download_columns = st.columns(5, gap="small")
            for index, image in enumerate(images, start=1):
                with download_columns[(index - 1) % len(download_columns)]:
                    st.download_button(
                        f"Image {index}",
                        data=image,
                        file_name=f"digit_{index:03d}.png",
                        mime="image/png",
                        key=f"download_generated_{index}",
                        **_stretch_kw(st.download_button),
                    )


def _track_recognition_input(state_key: str, signature: str) -> None:
    previous_signature = st.session_state.get(state_key)
    if previous_signature is not None and previous_signature != signature:
        st.session_state.pop("recognition_result", None)
    st.session_state[state_key] = signature


def _recognize_uploaded_image(
    image: Image.Image,
    model: DigitClassifier,
    temperature: float = 1.0,
) -> dict:
    _, regions = detect_digit_regions(image)
    predictions = predict_digit_batch(
        model,
        [region.image for region in regions],
        DEVICE,
        temperature=temperature,
    )
    annotated = annotate_digit_regions(
        image,
        regions,
        [(digit, confidence) for digit, confidence, _ in predictions],
        low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
    )
    rows = [
        {
            "Digit number": index,
            "Row": region.row,
            "Column": region.column,
            "Predicted digit": digit,
            "Confidence": confidence,
            "Status": (
                "Low confidence"
                if confidence < LOW_CONFIDENCE_THRESHOLD
                else "Recognized"
            ),
            "X": region.box[0],
            "Y": region.box[1],
            "Width": region.box[2],
            "Height": region.box[3],
        }
        for index, (region, (digit, confidence, _)) in enumerate(
            zip(regions, predictions, strict=True),
            start=1,
        )
    ]
    return {
        "annotated": png_bytes(annotated),
        "regions": regions,
        "predictions": predictions,
        "rows": rows,
        "text": "".join(str(row["Predicted digit"]) for row in rows),
        "digits_by_row": [
            " ".join(
                str(row["Predicted digit"])
                for row in rows
                if row["Row"] == row_number
            )
            for row_number in sorted({row["Row"] for row in rows})
        ],
        "average_confidence": float(np.mean([row["Confidence"] for row in rows])),
    }


def _render_recognition_result(original: Image.Image) -> None:
    result = st.session_state.get("recognition_result")
    if not result:
        return
    with st.container(border=True):
        image_col, annotated_col = st.columns(2, gap="medium")
        with image_col:
            st.image(original, caption="Uploaded image", **_stretch_kw(st.image))
        with annotated_col:
            with Image.open(io.BytesIO(result["annotated"])) as opened_image:
                annotated = opened_image.copy()
            st.image(annotated, caption="Detected digits", **_stretch_kw(st.image))

        total_col, average_col = st.columns(2)
        total_col.metric("Detected digits", len(result["rows"]))
        average_col.metric("Average confidence", f"{result['average_confidence']:.1%}")
        low_count = sum(row["Status"] == "Low confidence" for row in result["rows"])
        st.metric("Low-confidence predictions", low_count)
        if low_count:
            st.warning(f"{low_count} prediction(s) have confidence below 60%.")
        if len(result["rows"]) == 1:
            row = result["rows"][0]
            st.image(
                result["regions"][0].image,
                caption="Digit preview",
                width=168,
            )
            st.metric("Prediction", row["Predicted digit"])
            st.metric("Confidence", f"{row['Confidence']:.1%}")
        else:
            st.markdown("#### Recognized digits")
            for row_number, digits in enumerate(result["digits_by_row"], start=1):
                st.caption(f"Row {row_number}: {digits}")
            for row_number in sorted({region.row for region in result["regions"]}):
                row_regions = [
                    (region, prediction)
                    for region, prediction in zip(
                        result["regions"],
                        result["predictions"],
                        strict=True,
                    )
                    if region.row == row_number
                ]
                st.caption(f"Row {row_number}")
                for start in range(0, len(row_regions), 8):
                    current = row_regions[start : start + 8]
                    preview_columns = st.columns(len(current), gap="small")
                    for column, (region, prediction) in zip(
                        preview_columns,
                        current,
                        strict=True,
                    ):
                        digit, confidence, _ = prediction
                        with column:
                            st.image(region.image, **_stretch_kw(st.image))
                            st.caption(f"{digit} · {confidence:.1%}")
        st.markdown("#### Recognition details")
        st.dataframe(
            pd.DataFrame(result["rows"]),
            hide_index=True,
            **_stretch_kw(st.dataframe),
        )
        csv_data = pd.DataFrame(result["rows"]).to_csv(index=False).encode("utf-8")
        download_columns = st.columns(3)
        with download_columns[0]:
            st.download_button(
                "Download recognition CSV",
                data=csv_data,
                file_name="digit_recognition.csv",
                mime="text/csv",
                key="download_recognition_csv",
                **_stretch_kw(st.download_button),
            )
        with download_columns[1]:
            st.download_button(
                "Download annotated image",
                data=result["annotated"],
                file_name="digit_recognition_annotated.png",
                mime="image/png",
                key="download_recognition_annotated",
                **_stretch_kw(st.download_button),
            )
        with download_columns[2]:
            crops = [png_bytes(region.image) for region in result["regions"]]
            st.download_button(
                "Download digit crops",
                data=images_zip(crops, prefix="recognized_digit"),
                file_name="recognized_digit_crops.zip",
                mime="application/zip",
                key="download_recognition_crops",
                **_stretch_kw(st.download_button),
            )


def render_recognize_page() -> None:
    st.markdown('<h1 class="page-title">Recognize Digits</h1>', unsafe_allow_html=True)
    model, metadata, classifier_error = _get_classifier()
    if classifier_error:
        st.info(classifier_error)
    uploaded = st.file_uploader(
        "Upload a digit or digit grid",
        type=["png", "jpg", "jpeg"],
        key="recognition_upload",
    )
    original = None
    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        _track_recognition_input(
            "recognition_upload_signature",
            hashlib.sha256(upload_bytes).hexdigest(),
        )
        try:
            with Image.open(io.BytesIO(upload_bytes)) as opened_image:
                original = opened_image.convert("RGB")
            st.image(original, caption="Uploaded image", **_stretch_kw(st.image))
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            OSError,
            ValueError,
        ) as error:
            st.session_state.pop("recognition_result", None)
            st.error(f"Unable to read this image: {error}")
    else:
        st.session_state.pop("recognition_result", None)

    recognize = st.button(
        "Recognize Digits",
        type="primary",
        disabled=original is None or model is None,
        key="recognize_upload",
    )
    if recognize and original is not None and model is not None:
        try:
            with st.spinner("Finding and recognizing digits..."):
                temperature = float(
                    (metadata or {}).get("calibration", {}).get("temperature", 1.0)
                )
                result = _recognize_uploaded_image(original, model, temperature)
                st.session_state["recognition_result"] = result
        except (cv2.error, OSError, ValueError, RuntimeError) as error:
            st.session_state.pop("recognition_result", None)
            st.error(f"Recognition failed: {error}")
    if original is not None and st.session_state.get("recognition_result"):
        if st.button("Clear results", key="clear_recognition_results"):
            st.session_state.pop("recognition_result", None)
            st.rerun()
        _render_recognition_result(original)


def _loss_chart(path: Path, label: str) -> alt.Chart | None:
    if not path.exists():
        return None
    history = pd.read_csv(path)
    required = {"epoch", "g_loss", "d_loss"}
    if not required.issubset(history.columns) or history.empty:
        return None
    long_history = history.melt(
        id_vars=["epoch"],
        value_vars=["g_loss", "d_loss"],
        var_name="Network",
        value_name="Loss",
    )
    long_history["Network"] = long_history["Network"].map(
        {"g_loss": "Generator", "d_loss": "Discriminator"}
    )
    return (
        alt.Chart(long_history)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("Loss:Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Network:N",
                scale=alt.Scale(domain=["Generator", "Discriminator"], range=["#2563EB", "#0F1E3D"]),
            ),
            tooltip=["epoch:Q", "Network:N", alt.Tooltip("Loss:Q", format=".4f")],
        )
        .properties(title=label, height=280)
    )


def _display_classifier_metrics(metrics_path: Path) -> None:
    if not metrics_path.exists():
        st.info("Recognition metrics will appear after the classifier is trained.")
        return
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Unable to read recognition metrics: {error}")
        return
    if not isinstance(metrics.get("accuracy"), (int, float)):
        st.info("No measured test accuracy is available yet.")
        return
    pipeline_path = metrics_path.with_name("recognition_metrics.json")
    pipeline_metrics = None
    if pipeline_path.exists():
        try:
            pipeline_metrics = json.loads(pipeline_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            st.error(f"Unable to read end-to-end recognition metrics: {error}")
    accuracy_col, detection_col, end_to_end_col = st.columns(3)
    accuracy_col.metric("CNN test accuracy", f"{metrics['accuracy']:.2%}")
    if pipeline_metrics:
        single_metrics = pipeline_metrics.get("single_digit_pipeline", {})
        detection_col.metric(
            "Digit detection recall",
            f"{single_metrics.get('detection_recall', 0):.2%}",
        )
        end_to_end_col.metric(
            "End-to-end accuracy",
            f"{single_metrics.get('end_to_end_accuracy', 0):.2%}",
        )
    st.caption(f"Measured on {metrics.get('sample_count', 'the')} official test images.")
    confusion = pd.DataFrame(
        metrics["confusion_matrix"],
        index=[str(i) for i in range(10)],
        columns=[str(i) for i in range(10)],
    )
    st.caption("Confusion matrix")
    st.dataframe(confusion, **_stretch_kw(st.dataframe))
    class_metrics = pd.DataFrame({
        "Digit": list(range(10)),
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1-score": metrics["f1"],
    })
    st.dataframe(class_metrics, hide_index=True, **_stretch_kw(st.dataframe))


def render_analytics_page() -> None:
    st.markdown('<h1 class="page-title">Analytics</h1>', unsafe_allow_html=True)
    chart_paths = [
        (OUTPUTS / "history.csv", "Vanilla GAN training"),
        (OUTPUTS / "conditional_gan" / "history.csv", "Conditional GAN training"),
    ]
    for history_path, label in chart_paths:
        chart = _loss_chart(history_path, label)
        if chart is not None:
            with st.container(border=True):
                st.altair_chart(chart, theme=None, **_stretch_kw(st.altair_chart))

    with st.container(border=True):
        st.subheader("Recognition evaluation")
        _display_classifier_metrics(OUTPUTS / "classifier" / "test_metrics.json")

    st.subheader("GAN evaluation")
    has_eval_models = CONDITIONAL_CHECKPOINT.exists() and CLASSIFIER_CHECKPOINT.exists()
    if not has_eval_models:
        st.info("GAN evaluation requires trained conditional GAN and recognition checkpoints.")
    sample_count = st.selectbox("Evaluation images per model", [100, 500, 1000], key="evaluation_count")
    evaluate_clicked = st.button(
        "Evaluate models",
        type="primary",
        disabled=not has_eval_models,
        key="evaluate_models",
    )
    if evaluate_clicked:
        from evaluate import evaluate_gans

        with st.spinner("Evaluating available models..."):
            try:
                results = evaluate_gans(
                    sample_count=int(sample_count),
                    data_dir=ROOT / "data",
                    output_dir=OUTPUTS / "metrics",
                )
                st.session_state["gan_evaluation"] = results
            except (OSError, RuntimeError, KeyError, ValueError, np.linalg.LinAlgError) as error:
                st.error(f"Evaluation failed: {error}")

    results = st.session_state.get("gan_evaluation")
    saved_results = OUTPUTS / "metrics" / "gan_evaluation.json"
    if results is None and saved_results.exists():
        try:
            results = json.loads(saved_results.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            st.error(f"Saved evaluation results are invalid: {error}")
    if results:
        conditional = results["conditional_gan"]
        st.caption("Classifier-based label consistency is not GAN classification accuracy.")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Feature-space Fréchet distance", f"{conditional['feature_frechet_distance']:.2f}")
        metric_cols[1].metric("Conditional label consistency", f"{conditional['target_label_consistency']:.1%}")
        metric_cols[2].metric("Duplicate image rate", f"{conditional['duplicate_image_rate']:.1%}")
        metric_cols[3].metric("Mean pixel diversity", f"{conditional['mean_pixel_diversity']:.3f}")
        distribution_rows = []
        for model_name in ("original_gan", "conditional_gan"):
            result = results.get(model_name)
            if result:
                distribution_rows.extend(
                    {"Digit": digit, "Model": model_name.replace("_", " ").title(), "Count": count}
                    for digit, count in enumerate(result["classifier_predicted_distribution"])
                )
        if distribution_rows:
            distribution = pd.DataFrame(distribution_rows)
            chart = (
                alt.Chart(distribution)
                .mark_bar()
                .encode(
                    x=alt.X("Digit:O"),
                    y=alt.Y("Count:Q"),
                    color=alt.Color("Model:N"),
                    xOffset="Model:N",
                    tooltip=["Digit:O", "Model:N", "Count:Q"],
                )
            )
            st.altair_chart(chart, theme=None, **_stretch_kw(st.altair_chart))
        comparison_path = OUTPUTS / "metrics" / "real_generated_comparison.png"
        if comparison_path.exists():
            st.image(str(comparison_path), caption="Top row: real digits · Bottom row: generated digits.")
        st.download_button(
            "Download evaluation results",
            data=json.dumps(results, indent=2),
            file_name="gan_evaluation.json",
            mime="application/json",
            key="download_evaluation",
        )


def main() -> None:
    st.set_page_config(
        page_title="MNIST GAN Studio",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    with st.sidebar:
        st.markdown('<div class="studio-title">MNIST GAN Studio</div>', unsafe_allow_html=True)
        selected_page = st.radio(
            "Navigation",
            ["Generate Digits", "Recognize Digits", "Analytics"],
            key="navigation",
        )
    if selected_page == "Generate Digits":
        render_generate_page()
    elif selected_page == "Recognize Digits":
        render_recognize_page()
    else:
        render_analytics_page()
