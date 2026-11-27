"""Train the separate class-conditioned convolutional MNIST GAN."""

import argparse

from gan.conditional_trainer import train_conditional_gan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/conditional_gan")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Optional subset for a smoke run; 0 uses all MNIST.")
    args = parser.parse_args()
    train_conditional_gan(
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        learning_rate=args.lr,
        seed=args.seed,
        sample_every=args.sample_every,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_name=args.device,
        resume=args.resume,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
