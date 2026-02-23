"""
End-to-end training script.

Usage (from the repository root)
---------------------------------
    python train.py \
        --data_root ./nuscenes_data \
        --version   v1.0-mini \
        --epochs    20 \
        --hidden_dim 128 \
        --dropout   0.1 \
        --batch_size 32 \
        --lr        0.001 \
        --output_dir ./outputs

All arguments are optional; sensible defaults are provided.
"""

import argparse
import os

import torch
from nuscenes import NuScenes
from nuscenes.prediction import PredictHelper
from sklearn.model_selection import train_test_split

from src.data.dataset import build_loaders, get_valid_tokens
from src.evaluation.evaluate import compute_ade, plot_loss_curves, plot_trajectories
from src.models.seq2seq import build_model
from src.training.trainer import evaluate, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an Attention Seq2Seq model on NuScenes non-car agents."
    )
    parser.add_argument("--data_root", default="./nuscenes_data",
                        help="Path to the NuScenes data root directory.")
    parser.add_argument("--version", default="v1.0-mini",
                        help="NuScenes dataset version (default: v1.0-mini).")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Number of training epochs (default: 20).")
    parser.add_argument("--hidden_dim", type=int, default=128,
                        help="LSTM hidden dimension (default: 128).")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout probability (default: 0.1).")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Mini-batch size (default: 32).")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Initial learning rate for Adam (default: 1e-3).")
    parser.add_argument("--output_dir", default="./outputs",
                        help="Directory to save figures and model checkpoints.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ------------------------------------------------------------------
    # 1. Load NuScenes and collect valid tokens
    # ------------------------------------------------------------------
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=True)
    helper = PredictHelper(nusc)

    all_tokens = get_valid_tokens(nusc, helper)
    print(f"Total valid non-car samples: {len(all_tokens)}")

    # ------------------------------------------------------------------
    # 2. Split dataset 70 / 15 / 15
    # ------------------------------------------------------------------
    train_tokens, temp_tokens = train_test_split(all_tokens, test_size=0.3, random_state=42)
    val_tokens, test_tokens = train_test_split(temp_tokens, test_size=0.5, random_state=42)

    train_loader, val_loader, test_loader = build_loaders(
        helper, train_tokens, val_tokens, test_tokens, batch_size=args.batch_size
    )

    # ------------------------------------------------------------------
    # 3. Build model
    # ------------------------------------------------------------------
    model = build_model(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        device=device,
    )

    # ------------------------------------------------------------------
    # 4. Train
    # ------------------------------------------------------------------
    train_losses, val_losses = train(
        model, train_loader, val_loader, device,
        num_epochs=args.epochs, lr=args.lr,
    )

    # Save checkpoint
    ckpt_path = os.path.join(args.output_dir, "model_final.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Model checkpoint saved to {ckpt_path}")

    # ------------------------------------------------------------------
    # 5. Evaluate on test set
    # ------------------------------------------------------------------
    import torch.nn as nn
    criterion = nn.HuberLoss()
    test_loss = evaluate(model, test_loader, criterion, device)
    ade, all_past, all_future, all_pred = compute_ade(model, test_loader, device)

    print(f"\nTest Huber Loss : {test_loss:.6f}")
    print(f"Test ADE        : {ade:.6f} m / step")

    # ------------------------------------------------------------------
    # 6. Visualise
    # ------------------------------------------------------------------
    plot_loss_curves(
        train_losses, val_losses,
        save_path=os.path.join(args.output_dir, "loss_curves.png"),
    )
    plot_trajectories(
        all_past, all_future, all_pred, n_samples=12,
        save_path=os.path.join(args.output_dir, "trajectories.png"),
    )


if __name__ == "__main__":
    main()
