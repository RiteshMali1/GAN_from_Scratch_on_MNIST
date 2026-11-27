"""Train the independent CNN digit classifier."""

import argparse

from recognition.training import train_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/classifier")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Optional training subset for a smoke run.")
    args = parser.parse_args()
    metrics = train_classifier(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device_name=args.device,
        resume=args.resume,
        limit=args.limit,
    )
    print(f"Official MNIST test accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
