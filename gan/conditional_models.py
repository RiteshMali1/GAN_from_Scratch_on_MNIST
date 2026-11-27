"""Class-conditioned convolutional GAN models for 28x28 MNIST images."""

import torch
from torch import nn


class ConditionalGenerator(nn.Module):
    def __init__(self, latent_dim: int = 100, num_classes: int = 10) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.label_embedding = nn.Embedding(num_classes, latent_dim)
        self.project = nn.Sequential(
            nn.Linear(latent_dim * 2, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.network = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError(f"noise must have shape (batch, {self.latent_dim})")
        if labels.ndim != 1 or labels.shape[0] != noise.shape[0]:
            raise ValueError("labels must be a one-dimensional tensor matching the batch size")
        embedded = self.label_embedding(labels.long())
        projected = self.project(torch.cat((noise, embedded), dim=1))
        return self.network(projected.reshape(-1, 128, 7, 7))


class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.label_embedding = nn.Embedding(num_classes, 28 * 28)
        self.features = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 4 * 4, 1)

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("images must have shape (batch, 1, 28, 28)")
        if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
            raise ValueError("labels must be a one-dimensional tensor matching the batch size")
        label_map = self.label_embedding(labels.long()).reshape(-1, 1, 28, 28)
        return self.classifier(self.features(torch.cat((images, label_map), dim=1)))
