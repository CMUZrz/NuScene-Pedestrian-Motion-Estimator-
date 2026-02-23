# Non-Car Path Estimation

> **Trajectory prediction for pedestrians, cyclists, and other non-car agents using an Attention-based Seq2Seq model trained on the NuScenes dataset.**

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quickstart](#quickstart)
  - [1. Download Data](#1-download-data)
  - [2. Train](#2-train)
- [Training Details](#training-details)
- [Results](#results)
- [Configuration Reference](#configuration-reference)
- [License](#license)

---

## Overview

This project trains a **sequence-to-sequence recurrent neural network with additive attention** to predict the future motion of non-car road agents — pedestrians, cyclists, motorcyclists, animals, and more — using the [NuScenes](https://www.nuscenes.org/) autonomous-driving benchmark.

Given **4 seconds of an agent's past trajectory** (represented as (x, y) displacements in the agent's own reference frame), the model predicts the next **6 seconds** of motion at 2 Hz — producing 12 future waypoints.

---

## Architecture

The model is a classic **Bahdanau-attention Encoder–Decoder** built with PyTorch.

```
  Past trajectory          Future trajectory
  (B, 4, 2) ───────►  Encoder (LSTM)
                              │
                        encoder_outputs          ┌── teacher-forcing ──┐
                        hidden / cell            │                     │
                              │                  ▼                     │
                        Decoder step t ─── Attention ─── context ──► LSTM ──► (x_t, y_t)
                              │                                            │
                              └────────────── next input ◄────────────────┘
                                             (predicted or GT)

  Output: (B, 12, 2)
```

| Component     | Detail                                            |
| ------------- | ------------------------------------------------- |
| **Encoder**   | 1-layer LSTM, hidden dim 128, dropout 0.1         |
| **Attention** | Additive (Bahdanau) over all encoder outputs      |
| **Decoder**   | 1-layer LSTM, hidden dim 128, dropout 0.1         |
| **Loss**      | Huber (Smooth L1) — robust to trajectory outliers |
| **Metric**    | Average Displacement Error (ADE) in metres        |

---

## Dataset

**NuScenes v1.0-mini** is used for development and experimentation.

| Property           | Value                        |
| ------------------ | ---------------------------- |
| Scenes             | 10                           |
| Frames             | 404                          |
| Annotations        | 18 538                       |
| Agent filter       | Everything **except** cars   |
| History window     | 4 s (past)                   |
| Prediction horizon | 6 s (future · 12 waypoints)  |
| Reference frame    | Agent-centric (origin = now) |

Agents with fewer than 1 history step or 1 future step are discarded.  
The retained tokens are split **70 / 15 / 15** into train / val / test sets.

---

## Project Structure

```
non_carr_path_estimation/
│
├── download_data.py          # CLI: download & extract NuScenes mini
├── train.py                  # CLI: full training + evaluation pipeline
├── requirements.txt
├── .gitignore
│
└── src/
    ├── data/
    │   ├── downloader.py     # NuScenes authentication & download helpers
    │   └── dataset.py        # TrajectoryDataset, token filtering, DataLoaders
    │
    ├── models/
    │   └── seq2seq.py        # Encoder / Attention / Decoder / Seq2Seq
    │
    ├── training/
    │   └── trainer.py        # train(), train_one_epoch(), evaluate()
    │
    └── evaluation/
        └── evaluate.py       # compute_ade(), plot_loss_curves(), plot_trajectories()
```

---

## Installation

> **Python ≥ 3.10** is recommended. A CUDA-capable GPU is strongly encouraged but not required.

```bash
# 1. Clone the repository
git clone https://github.com/<your-org>/non-car-path-estimation.git
cd non-car-path-estimation

# 2. Create and activate a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Quickstart

### 1. Download Data

```bash
python download_data.py \
    --email    your@email.com \
    --password yourpassword \
    --output   ./nuscenes_data \
    --region   us
```

This logs in to the NuScenes portal, downloads `v1.0-mini.tgz` (~4 GB), and extracts it under `./nuscenes_data/v1.0-mini/`.

> ⚠️ **Never hard-code credentials.** Pass them at runtime as shown above.

### 2. Train

```bash
python train.py \
    --data_root  ./nuscenes_data \
    --version    v1.0-mini \
    --epochs     20 \
    --hidden_dim 128 \
    --dropout    0.1 \
    --batch_size 32 \
    --lr         0.001 \
    --output_dir ./outputs
```

After training, the following artefacts are written to `./outputs/`:

| File               | Content                                   |
| ------------------ | ----------------------------------------- |
| `model_final.pt`   | Final model weights (PyTorch state dict)  |
| `loss_curves.png`  | Train / val Huber loss per epoch          |
| `trajectories.png` | 12 random test samples (past · GT · pred) |

---

## Training Details

| Hyperparameter           | Value                                |
| ------------------------ | ------------------------------------ |
| Optimiser                | Adam                                 |
| Initial learning rate    | 1 × 10⁻³                             |
| LR scheduler             | ReduceLROnPlateau (patience=3, ×0.5) |
| Loss function            | Huber (δ = 1)                        |
| Gradient clipping        | max norm = 1.0                       |
| Teacher-forcing schedule | Linear decay 0.50 → 0.00 over epochs |
| Batch size               | 32                                   |
| Epochs                   | 20                                   |
| Dropout                  | 0.1 (applied to LSTM outputs)        |

**Teacher-forcing decay** is the key technique used to close the gap between training (where ground-truth tokens are fed back) and inference (where the model's own predictions are fed back). The ratio is computed at each epoch as:

```
tf_ratio = 0.5 × (1 − epoch / num_epochs)
```

---

## Results

Results on the **NuScenes v1.0-mini** test split after 20 epochs:

| Metric          | Value |
| --------------- | ----- |
| Test Huber Loss | ~0.39 |
| ADE (m / step)  | ~0.94 |

> These numbers are indicative for the mini split. Scaling to the full NuScenes dataset is expected to improve generalisation significantly.

---

## Configuration Reference

All CLI flags for `train.py`:

| Flag           | Default           | Description                                 |
| -------------- | ----------------- | ------------------------------------------- |
| `--data_root`  | `./nuscenes_data` | Path to the NuScenes data root              |
| `--version`    | `v1.0-mini`       | NuScenes dataset version                    |
| `--epochs`     | `20`              | Number of training epochs                   |
| `--hidden_dim` | `128`             | LSTM hidden state dimensionality            |
| `--dropout`    | `0.1`             | Dropout probability on LSTM outputs         |
| `--batch_size` | `32`              | Mini-batch size                             |
| `--lr`         | `0.001`           | Initial Adam learning rate                  |
| `--output_dir` | `./outputs`       | Directory for saved figures and checkpoints |

---

## License

This project is released under the [MIT License](LICENSE).  
NuScenes data is subject to the [NuScenes Terms of Use](https://www.nuscenes.org/terms-of-use).
