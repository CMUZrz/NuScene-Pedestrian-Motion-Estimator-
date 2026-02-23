"""
Evaluation metrics and visualisation helpers for trajectory prediction.
"""

from __future__ import annotations

import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.seq2seq import Seq2Seq


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_ade(
    model: Seq2Seq,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Average Displacement Error (ADE) on *loader*.

    ADE = mean Euclidean distance between predicted and ground-truth positions
          across all time steps and all samples.

    Returns
    -------
    ade               : scalar ADE value.
    all_past_np       : (N, 4,  2) array of past trajectories.
    all_future_np     : (N, 12, 2) array of ground-truth futures.
    all_pred_np       : (N, 12, 2) array of predicted futures.
    """
    model.eval()
    total_displacement = 0.0
    total_points = 0

    vis_past: list[np.ndarray] = []
    vis_future: list[np.ndarray] = []
    vis_pred: list[np.ndarray] = []

    for past_batch, future_batch in loader:
        past_batch = past_batch.to(device)
        future_batch = future_batch.to(device)

        predictions = model(past_batch, target=None, teacher_forcing_ratio=0)

        diff = predictions - future_batch
        dist = torch.norm(diff, dim=2)           # (B, 12)
        total_displacement += dist.sum().item()
        total_points += dist.numel()

        vis_past.append(past_batch.cpu().numpy())
        vis_future.append(future_batch.cpu().numpy())
        vis_pred.append(predictions.cpu().numpy())

    ade = total_displacement / total_points
    all_past_np = np.concatenate(vis_past, axis=0)
    all_future_np = np.concatenate(vis_future, axis=0)
    all_pred_np = np.concatenate(vis_pred, axis=0)

    return ade, all_past_np, all_future_np, all_pred_np


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_loss_curves(
    train_losses: list[float],
    val_losses: list[float],
    save_path: str | None = None,
) -> None:
    """Plot training and validation loss curves."""
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Loss curve saved to {save_path}")
    plt.show()


def plot_trajectories(
    all_past_np: np.ndarray,
    all_future_np: np.ndarray,
    all_pred_np: np.ndarray,
    n_samples: int = 12,
    save_path: str | None = None,
) -> None:
    """
    Visualise random samples showing past, ground-truth future and prediction.

    Parameters
    ----------
    all_past_np   : (N, 4,  2) past trajectories (agent frame, origin = current pos).
    all_future_np : (N, 12, 2) ground-truth future trajectories.
    all_pred_np   : (N, 12, 2) predicted future trajectories.
    n_samples     : Number of samples to plot (default 12).
    save_path     : Optional path to save the figure.
    """
    num_total = all_past_np.shape[0]
    indices = random.sample(range(num_total), min(n_samples, num_total))

    cols = 4
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).flatten()

    for plot_i, idx in enumerate(indices):
        ax = axes[plot_i]
        past = all_past_np[idx]
        future = all_future_np[idx]
        pred = all_pred_np[idx]

        ax.plot(past[:, 0], past[:, 1], "b.-", label="Past (GT)", markersize=7, alpha=0.8)
        ax.plot(future[:, 0], future[:, 1], "g.-", label="Future (GT)", markersize=7, alpha=0.8)
        ax.plot(pred[:, 0], pred[:, 1], "r.-", label="Predicted", markersize=7, alpha=0.8)
        ax.plot(0, 0, "ko", label="Current", markersize=10)

        ax.set_title(f"Sample {idx}")
        ax.set_xlabel("Metres (Lateral)")
        ax.set_ylabel("Metres (Longitudinal)")
        ax.grid(True, alpha=0.3)
        ax.axis("equal")

        all_x = np.concatenate([past[:, 0], future[:, 0], pred[:, 0]])
        all_y = np.concatenate([past[:, 1], future[:, 1], pred[:, 1]])
        margin = 2.0
        ax.set_xlim([all_x.min() - margin, all_x.max() + margin])
        ax.set_ylim([all_y.min() - margin, all_y.max() + margin])

    axes[0].legend()

    # Hide unused subplots
    for ax in axes[len(indices):]:
        ax.set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Trajectory plot saved to {save_path}")
    plt.show()
