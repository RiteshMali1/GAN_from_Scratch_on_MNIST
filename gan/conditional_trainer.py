"""Training utilities for the separate conditional MNIST GAN."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from gan.conditional_models import ConditionalDiscriminator, ConditionalGenerator
from gan.visuals import grid_image


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def _write_history(history: list[dict[str, float | int]], path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "g_loss", "d_loss", "seconds"])
        writer.writeheader()
        writer.writerows(history)
    temporary_path.replace(path)


def _save_conditioned_samples(
    generator: ConditionalGenerator,
    latent_dim: int,
    device: torch.device,
    seed: int,
    path: Path,
) -> None:
    generator.eval()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    labels = torch.arange(10, device=device).repeat_interleave(5)
    noise = torch.randn(len(labels), latent_dim, generator=rng).to(device)
    with torch.inference_mode():
        images = generator(noise, labels)
    grid_image(images, columns=10, scale=4, gap=2).save(path)


def train_conditional_gan(
    epochs: int = 50,
    batch_size: int = 128,
    latent_dim: int = 100,
    learning_rate: float = 0.0002,
    seed: int = 42,
    sample_every: int = 5,
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs/conditional_gan",
    device_name: str = "auto",
    resume: bool = False,
    limit: int = 0,
) -> list[dict[str, float | int]]:
    if (
        epochs < 1
        or batch_size < 2
        or latent_dim != 100
        or learning_rate <= 0
        or sample_every < 1
        or limit < 0
        or limit == 1
    ):
        raise ValueError("Use positive epochs/rate/sample interval, batch_size >= 2, and latent_dim = 100.")
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device_name must be auto, cpu, or cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(f"{checkpoint_path} exists; pass --resume or choose another output directory.")
    if resume and not checkpoint_path.exists():
        raise FileNotFoundError(f"Cannot resume: {checkpoint_path} does not exist.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    if limit:
        indices = torch.randperm(
            len(dataset), generator=torch.Generator().manual_seed(seed)
        )[:limit].tolist()
        dataset = Subset(dataset, indices)
    effective_batch = min(batch_size, len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=effective_batch,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )

    generator = ConditionalGenerator(latent_dim).to(device)
    discriminator = ConditionalDiscriminator().to(device)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    start_epoch = 0
    history: list[dict[str, float | int]] = []
    if resume:
        saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
        generator.load_state_dict(saved["generator"])
        discriminator.load_state_dict(saved["discriminator"])
        optimizer_g.load_state_dict(saved["optimizer_g"])
        optimizer_d.load_state_dict(saved["optimizer_d"])
        start_epoch = int(saved["epoch"])
        history = list(saved.get("history", []))
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"].cpu())

    config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "latent_dim": latent_dim,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(device),
        "dataset": "MNIST",
        "dataset_size": len(dataset),
        "limited_run": bool(limit),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    samples_dir = output / "samples"
    samples_dir.mkdir(exist_ok=True)
    criterion = nn.BCEWithLogitsLoss()
    print(f"Training conditional GAN on {device}; {len(dataset)} MNIST images.", flush=True)

    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.monotonic()
        generator.train()
        discriminator.train()
        g_total = 0.0
        d_total = 0.0
        seen = 0
        for real_images, labels in loader:
            real_images = real_images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = real_images.shape[0]
            real_targets = torch.ones(batch, 1, device=device)
            fake_targets = torch.zeros(batch, 1, device=device)

            optimizer_d.zero_grad(set_to_none=True)
            noise = torch.randn(batch, latent_dim, device=device)
            fake_images = generator(noise, labels)
            real_logits = discriminator(real_images, labels)
            fake_logits = discriminator(fake_images.detach(), labels)
            d_loss = (
                criterion(real_logits, real_targets) + criterion(fake_logits, fake_targets)
            ) / 2
            d_loss.backward()
            optimizer_d.step()

            discriminator.requires_grad_(False)
            optimizer_g.zero_grad(set_to_none=True)
            noise = torch.randn(batch, latent_dim, device=device)
            generated = generator(noise, labels)
            g_loss = criterion(discriminator(generated, labels), real_targets)
            g_loss.backward()
            optimizer_g.step()
            discriminator.requires_grad_(True)

            g_total += g_loss.item() * batch
            d_total += d_loss.item() * batch
            seen += batch

        row: dict[str, float | int] = {
            "epoch": epoch,
            "g_loss": g_total / seen,
            "d_loss": d_total / seen,
            "seconds": round(time.monotonic() - started, 2),
        }
        history.append(row)
        _write_history(history, output / "history.csv")
        if epoch % sample_every == 0 or epoch == epochs:
            _save_conditioned_samples(
                generator, latent_dim, device, seed + epoch, samples_dir / f"epoch_{epoch:04d}.png"
            )
        _atomic_save(
            {
                "epoch": epoch,
                "latent_dim": latent_dim,
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "optimizer_g": optimizer_g.state_dict(),
                "optimizer_d": optimizer_d.state_dict(),
                "history": history,
                "config": config,
                "torch_rng_state": torch.get_rng_state(),
            },
            checkpoint_path,
        )
        print(
            f"Epoch {epoch:03d}/{epochs} | G {row['g_loss']:.4f} | "
            f"D {row['d_loss']:.4f} | {row['seconds']:.1f}s",
            flush=True,
        )

    return history
