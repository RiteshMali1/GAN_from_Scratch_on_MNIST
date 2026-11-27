"""Image grids with a consistent conversion from [-1, 1] to grayscale."""
import math
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def grid_image(images, columns=8, scale=3, gap=2):
    a = ((images.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().to(dtype=__import__('torch').uint8).numpy()
    n = len(a)
    rows = math.ceil(n / columns)
    canvas = Image.new('L', (columns * (28 + gap) - gap, rows * (28 + gap) - gap), 42)
    for i, arr in enumerate(a):
        canvas.paste(Image.fromarray(arr.squeeze()), ((i % columns) * (28 + gap), (i // columns) * (28 + gap)))
    return canvas.resize((canvas.width * scale, canvas.height * scale), Image.Resampling.NEAREST)

def save_loss_plot(history, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot([r['epoch'] for r in history], [r['g_loss'] for r in history], label='Generator', linewidth=2)
    ax.plot([r['epoch'] for r in history], [r['d_loss'] for r in history], label='Discriminator (mean real/fake)', linewidth=2)
    ax.set(xlabel='Epoch', ylabel='Mean BCE loss', title='Adversarial training history')
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)

def save_evolution(samples, path, max_panels=6):
    paths = sorted(samples.glob('epoch_*.png'))
    if not paths: return
    indices = np.unique(np.linspace(0, len(paths)-1, min(len(paths), max_panels), dtype=int))
    chosen = [paths[i] for i in indices]
    cols = min(3, len(chosen)); rows = math.ceil(len(chosen)/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.3, rows*3.5), squeeze=False)
    for ax in axes.flat: ax.axis('off')
    for ax, p in zip(axes.flat, chosen):
        with Image.open(p) as im: ax.imshow(im, cmap='gray', vmin=0, vmax=255)
        ax.set_title(f'Epoch {int(p.stem.split("_")[-1])}')
    fig.suptitle('Fixed latent vectors across training'); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)
