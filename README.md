# MNIST GAN Studio

A local Streamlit app for generating MNIST-style digits, recognizing single digits and multi-digit grids, and viewing measured training/evaluation results.

The original Vanilla GAN checkpoint remains at `outputs/checkpoint.pt`. The conditional GAN and independent CNN classifier are separate models and are not considered trained until their own checkpoints exist. Missing checkpoints are reported in the app rather than replaced by dummy predictions or metrics.

## Windows setup

Open the project folder in VS Code and run:

```bat
setup_windows.bat
run_windows.bat
```

Or create an environment manually:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The project also supports a compatible installed Python environment. The included MNIST files are reused; the training scripts download the dataset only if it is missing. CPU works, while CUDA is selected automatically when available.

## Train the separate models

Train the class-conditioned convolutional GAN from random initialization:

```powershell
.\.venv\Scripts\python.exe train_conditional_gan.py --epochs 50 --batch-size 128
```

Train the independent CNN classifier:

```powershell
.\.venv\Scripts\python.exe train_classifier.py --epochs 10 --batch-size 128
```

Fit confidence temperature on the held-out validation split and measure upload-to-prediction performance:

```powershell
.\.venv\Scripts\python.exe calibrate_classifier.py --device auto
.\.venv\Scripts\python.exe evaluate_recognition.py --device auto
```

Calibration and end-to-end results are saved under `outputs/classifier/`. Evaluation uses the official MNIST test split and labelled image grids; it does not modify model weights.

Both training scripts support `--device auto|cpu|cuda`, `--resume`, and separate output folders. Their defaults save to `outputs/conditional_gan/` and `outputs/classifier/`; neither overwrites the original Vanilla GAN checkpoint. Each epoch is checkpointed to support recovery. To use a Colab GPU, run the same scripts in a compatible project environment, then copy the corresponding output folders back into `outputs/`.

For a quick pipeline smoke test, both scripts accept `--limit N` to train on a deterministic MNIST subset. This is not a full training run and its metrics should not be used as final evaluation.

The conditional generator requires its trained checkpoint for digit-specific generation and synthetic dataset export. Recognition, classifier-based filtering, and measured classifier evaluation require the independent classifier checkpoint.

## App pages

- **Generate Digits** — random or class-conditioned digits, 0/5/10/20/30 images, optional appearance and resolution settings, image/grid/ZIP downloads.
- **Recognize Digits** — PNG/JPG/JPEG upload, OpenCV-based ordered multi-digit detection, calibrated confidence, annotated previews, and CSV/PNG/ZIP downloads.
- **Analytics** — available training curves, measured classifier metrics, and optional feature-space GAN evaluation.

The recognition model uses separate MNIST training, validation, and official test splits. Classifier-based GAN label consistency is an evaluation signal, not GAN classification accuracy. Feature-space Fréchet distance uses the independently trained CNN; it is not shown until calculated.

## Original Vanilla GAN

`train.py` and `gan/models.py` retain the original unconditional MLP GAN implementation. The existing `outputs/checkpoint.pt`, training history, and sample images are preserved. To start a new Vanilla GAN run, use a separate output directory so the existing checkpoint is not overwritten:

```powershell
.\.venv\Scripts\python.exe train.py --epochs 30 --output outputs/vanilla_new
```

The original GAN is trained from random initialization; the frontend only loads its saved checkpoint.

Run focused code checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
