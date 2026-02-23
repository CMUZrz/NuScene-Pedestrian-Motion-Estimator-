"""
Attention-based Sequence-to-Sequence model for trajectory prediction.

Architecture
------------
  Encoder   – single-layer LSTM that encodes a 4-step history.
  Attention – additive (Bahdanau-style) attention over encoder outputs.
  Decoder   – single-layer LSTM that autoregressively generates a 12-step future.
  Seq2Seq   – top-level module wiring the above together with teacher forcing.

Input shape : (B, 4,  2)  – B trajectories, 4 time steps, (x, y) coords.
Output shape: (B, 12, 2)  – B trajectories, 12 future steps.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Single-layer LSTM encoder with explicit dropout on its output sequence."""

    def __init__(
        self, input_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        outputs, (hidden, cell) = self.lstm(x)
        outputs = self.dropout(outputs)
        return outputs, hidden, cell


class Attention(nn.Module):
    """Additive (Bahdanau-style) attention mechanism."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden: torch.Tensor, encoder_outputs: torch.Tensor) -> torch.Tensor:
        src_len = encoder_outputs.shape[1]
        hidden = hidden[-1].unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)
        return torch.softmax(attention, dim=1)


class Decoder(nn.Module):
    """Single-layer LSTM decoder with attention and explicit dropout."""

    def __init__(
        self,
        output_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.attention = Attention(hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim + output_dim, hidden_dim, num_layers, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        input: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
    ):
        input = input.unsqueeze(1)
        a = self.attention(hidden, encoder_outputs).unsqueeze(1)
        weighted = torch.bmm(a, encoder_outputs)
        rnn_input = torch.cat((input, weighted), dim=2)
        output, (hidden, cell) = self.lstm(rnn_input, (hidden, cell))
        output = self.dropout(output)
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell


class Seq2Seq(nn.Module):
    """
    Full encoder-decoder model with teacher forcing support.

    Parameters
    ----------
    encoder : Encoder module.
    decoder : Decoder module.
    device  : torch.device on which tensors live.
    """

    TARGET_LEN = 12
    OUTPUT_DIM = 2

    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(
        self,
        source: torch.Tensor,
        target: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        source                : (B, 4, 2)  encoder input.
        target                : (B, 12, 2) ground-truth future (used for teacher forcing).
        teacher_forcing_ratio : probability of using ground-truth token at each step.

        Returns
        -------
        outputs : (B, 12, 2) predicted future trajectory.
        """
        batch_size = source.shape[0]
        outputs = torch.zeros(batch_size, self.TARGET_LEN, self.OUTPUT_DIM, device=self.device)

        encoder_outputs, hidden, cell = self.encoder(source)
        input_ = source[:, -1, :]

        for t in range(self.TARGET_LEN):
            output, hidden, cell = self.decoder(input_, hidden, cell, encoder_outputs)
            outputs[:, t, :] = output
            if target is not None and random.random() < teacher_forcing_ratio:
                input_ = target[:, t, :]
            else:
                input_ = output

        return outputs


def build_model(
    input_dim: int = 2,
    output_dim: int = 2,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    device: torch.device | None = None,
) -> Seq2Seq:
    """
    Convenience factory that constructs a Seq2Seq model and moves it to *device*.

    Parameters
    ----------
    input_dim  : Dimensionality of each time step (default 2 – x/y position).
    output_dim : Dimensionality of each predicted step (default 2).
    hidden_dim : LSTM hidden state size (default 128).
    dropout    : Dropout probability applied to LSTM outputs (default 0.1).
    device     : Target device; defaults to CUDA when available, else CPU.

    Returns
    -------
    Seq2Seq model on *device*.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    enc = Encoder(input_dim, hidden_dim, dropout=dropout).to(device)
    dec = Decoder(output_dim, hidden_dim, dropout=dropout).to(device)
    model = Seq2Seq(enc, dec, device).to(device)

    print(f"Model built with hidden_dim={hidden_dim}, dropout={dropout} on {device}.")
    return model
