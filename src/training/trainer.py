"""
Training and evaluation utilities for the Seq2Seq trajectory predictor.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.models.seq2seq import Seq2Seq


def train_one_epoch(
    model: Seq2Seq,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    teacher_forcing_ratio: float,
    max_grad_norm: float = 1.0,
) -> float:
    """Run one training epoch and return the average loss."""
    model.train()
    total_loss = 0.0

    for past_batch, future_batch in loader:
        past_batch = past_batch.to(device)
        future_batch = future_batch.to(device)

        optimizer.zero_grad()
        predictions = model(past_batch, target=future_batch,
                            teacher_forcing_ratio=teacher_forcing_ratio)
        loss = criterion(predictions, future_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: Seq2Seq,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate the model on *loader* and return the average loss."""
    model.eval()
    total_loss = 0.0

    for past_batch, future_batch in loader:
        past_batch = past_batch.to(device)
        future_batch = future_batch.to(device)
        predictions = model(past_batch, target=future_batch, teacher_forcing_ratio=0)
        total_loss += criterion(predictions, future_batch).item()

    return total_loss / len(loader)


def train(
    model: Seq2Seq,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 20,
    lr: float = 1e-3,
) -> tuple[list[float], list[float]]:
    """
    Full training loop with:
      - HuberLoss (robust to outliers).
      - Adam optimiser.
      - Linear teacher-forcing decay (0.5 → 0.0 over *num_epochs*).
      - ReduceLROnPlateau scheduler (patience=3, factor=0.5).

    Parameters
    ----------
    model        : Seq2Seq model to train.
    train_loader : DataLoader for the training set.
    val_loader   : DataLoader for the validation set.
    device       : Computation device.
    num_epochs   : Number of training epochs (default 20).
    lr           : Initial learning rate for Adam (default 1e-3).

    Returns
    -------
    (train_losses, val_losses) – per-epoch average losses.
    """
    criterion = nn.HuberLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    train_losses: list[float] = []
    val_losses: list[float] = []

    print(f"Starting training for {num_epochs} epochs…")
    for epoch in range(num_epochs):
        # Linear teacher-forcing decay: 0.5 at epoch 0, 0.0 at epoch num_epochs.
        tf_ratio = 0.5 * (1 - epoch / num_epochs)

        avg_train = train_one_epoch(
            model, train_loader, criterion, optimizer, device, tf_ratio
        )
        avg_val = evaluate(model, val_loader, criterion, device)

        train_losses.append(avg_train)
        val_losses.append(avg_val)
        scheduler.step(avg_val)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch + 1:>2}/{num_epochs}] | "
            f"TF: {tf_ratio:.2f} | "
            f"Train Loss: {avg_train:.6f} | "
            f"Val Loss: {avg_val:.6f} | "
            f"LR: {current_lr}"
        )

    print("Training complete.")
    return train_losses, val_losses
