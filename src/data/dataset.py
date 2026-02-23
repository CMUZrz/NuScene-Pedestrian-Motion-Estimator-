"""
NuScenes dataset utilities: token filtering and PyTorch Dataset/DataLoader creation.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


def get_valid_tokens(nusc, helper) -> List[str]:
    """
    Iterate through all NuScenes samples and collect valid non-car agent tokens.

    An entry is considered valid when:
      - The agent category does NOT contain 'vehicle.car'.
      - Both past (2 s) and future (6 s) trajectory data are non-empty.

    Returns
    -------
    List of strings with the format ``"<instance_token>_<sample_token>"``.
    """
    valid_tokens: List[str] = []
    skipped_count = 0

    for sample in nusc.sample:
        sample_tok = sample["token"]
        for ann_tok in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_tok)

            if "vehicle.car" not in ann["category_name"]:
                instance_tok = ann["instance_token"]

                past = helper.get_past_for_agent(
                    instance_tok, sample_tok, seconds=2, in_agent_frame=True
                )
                future = helper.get_future_for_agent(
                    instance_tok, sample_tok, seconds=6, in_agent_frame=True
                )

                if past.shape[0] > 0 and future.shape[0] > 0:
                    valid_tokens.append(f"{instance_tok}_{sample_tok}")
                else:
                    skipped_count += 1

    print(f"Skipped {skipped_count} incomplete trajectories.")
    return valid_tokens


class TrajectoryDataset(Dataset):
    """
    PyTorch Dataset wrapping NuScenes past/future trajectory pairs.

    Each sample returns:
      - past_tensor  : float32 tensor of shape (4, 2) – 4 seconds of history.
      - future_tensor: float32 tensor of shape (12, 2) – 6 seconds of future.

    Zero-padding is applied when fewer time-steps are available; the
    most-recent history steps are kept when more than 4 are available.
    """

    def __init__(self, helper, token_list: List[str]) -> None:
        self.helper = helper
        self.token_list = token_list

    def __len__(self) -> int:
        return len(self.token_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        instance_token, sample_token = self.token_list[idx].split("_")

        past = self.helper.get_past_for_agent(
            instance_token, sample_token, seconds=4, in_agent_frame=True
        )
        future = self.helper.get_future_for_agent(
            instance_token, sample_token, seconds=6, in_agent_frame=True
        )

        # --- Past (target shape: 4 × 2) ---
        past_tensor = torch.zeros(4, 2)
        p_len = past.shape[0]
        if p_len > 0:
            take_p = min(4, p_len)
            past_tensor[-take_p:] = torch.from_numpy(past[-take_p:]).float()

        # --- Future (target shape: 12 × 2) ---
        future_tensor = torch.zeros(12, 2)
        f_len = future.shape[0]
        if f_len > 0:
            take_f = min(12, f_len)
            future_tensor[:take_f] = torch.from_numpy(future[:take_f]).float()

        return past_tensor, future_tensor


def build_loaders(
    helper,
    train_tokens: List[str],
    val_tokens: List[str],
    test_tokens: List[str],
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for train, validation, and test splits.

    Parameters
    ----------
    helper      : NuScenes PredictHelper instance.
    train_tokens: Token list for the training split.
    val_tokens  : Token list for the validation split.
    test_tokens : Token list for the test split.
    batch_size  : Mini-batch size (default 32).

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    train_ds = TrajectoryDataset(helper, train_tokens)
    val_ds = TrajectoryDataset(helper, val_tokens)
    test_ds = TrajectoryDataset(helper, test_tokens)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"Training Set   : {len(train_ds):>6} samples")
    print(f"Validation Set : {len(val_ds):>6} samples")
    print(f"Test Set       : {len(test_ds):>6} samples")

    return train_loader, val_loader, test_loader
