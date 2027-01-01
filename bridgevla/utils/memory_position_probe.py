"""Decode recent projected end-effector positions from recurrent memory."""

import os

import numpy as np
import torch
from torch import nn


def probe_history_steps():
    steps = int(os.environ.get("BRIDGEVLA_MEMORY_POSITION_PROBE_HISTORY_STEPS", "5"))
    if steps != 5:
        raise ValueError("The memory-position query probe predicts exactly five past steps")
    return steps


class MemoryPositionProbe(nn.Module):
    """Twelve view/arm/axis queries decode five past positions from memory."""

    history_steps = 5
    query_count = 3 * 2 * 2

    def __init__(self, hidden_dim=512, memory_dim=256):
        super().__init__()
        self.history_steps = probe_history_steps()
        self.random_input = os.environ.get(
            "BRIDGEVLA_MEMORY_POSITION_PROBE_RANDOM_INPUT", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.memory_projection = nn.Linear(memory_dim, hidden_dim)
        if self.random_input:
            # Fixed, input-independent control tokens. They are deliberately a
            # buffer so the probe cannot learn an episode-specific signal.
            self.register_buffer(
                "random_memory_tokens",
                torch.randn(1, 1, memory_dim),
                persistent=True,
            )
        self.queries = nn.Parameter(torch.empty(1, self.query_count, hidden_dim))
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(3)
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, self.history_steps)

    def forward(self, memory_state):
        if memory_state.ndim == 4:
            memory_state = memory_state.flatten(1, 2)
        if memory_state.ndim != 3:
            raise ValueError(
                "Probe expects recurrent memory shaped [batch, tokens, dim] "
                "or [batch, tokens, slots, dim]"
            )
        if memory_state.shape[-1] != self.memory_projection.in_features:
            raise ValueError(
                "Probe memory dimension mismatch: expected "
                f"{self.memory_projection.in_features}, got {memory_state.shape[-1]}"
            )

        if self.random_input:
            memory_state = self.random_memory_tokens.expand(
                memory_state.shape[0], memory_state.shape[1], -1
            )
        memory = self.memory_projection(
            memory_state.detach().to(self.memory_projection.weight.dtype)
        )
        queries = self.queries.expand(memory.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(tgt=queries, memory=memory)
        coords = torch.sigmoid(self.head(self.norm(queries)))
        # Query order is view, arm, xy; each query predicts that coordinate
        # across five history lags.
        coords = coords.view(memory.shape[0], 3, 2, 2, self.history_steps)
        return coords.permute(0, 4, 2, 1, 3).contiguous().float()


def past_keyframe_positions(left_positions, right_positions, sample_frame):
    """Newest first: reached keyframes t, t-1, ...; exclude target t+1 and init 0."""
    positions = torch.as_tensor(np.stack((left_positions, right_positions), axis=1))
    indices = int(sample_frame) - torch.arange(probe_history_steps())
    valid = indices >= 1
    history = positions[indices.clamp(min=0), :, :3].clone().float()
    history[~valid] = 0
    return history.numpy(), valid.numpy()


def masked_position_loss(prediction, target, valid):
    valid = valid.to(device=prediction.device, dtype=torch.bool)
    mask = valid[..., None].expand_as(prediction)
    error = (prediction.float() - target.float()).masked_fill(~mask, 0)
    return error.square().sum() / mask.sum().clamp_min(1)


def position_probe_metrics(prediction, target, valid, scale):
    """Report normalized L2 loss and pixel Manhattan/RMSE metrics per lag."""
    error = (prediction.detach().float() - target.float()).masked_fill(
        ~valid[..., None], 0
    )

    def summarize(errors, mask):
        count = mask.sum()
        denominator = count.clamp_min(1)
        distance = errors.abs().sum() / denominator
        mse = errors.square().sum() / (2 * denominator)
        rmse = mse.sqrt() * scale
        return mse.item(), distance.item() * scale, rmse.item(), count.item()

    loss, l1_px, rmse_px, count = summarize(error, valid)
    metrics = {
        "memory_position_loss": loss,
        "memory_position_manhattan_px": l1_px,
        "memory_position_rmse_px": rmse_px,
        "memory_position_valid_points": count,
    }
    for index in range(prediction.shape[1]):
        loss, l1_px, rmse_px, count = summarize(error[:, index], valid[:, index])
        prefix = f"memory_position_lag{index + 1}"
        metrics.update({
            f"{prefix}_loss": loss,
            f"{prefix}_manhattan_px": l1_px,
            f"{prefix}_rmse_px": rmse_px,
            f"{prefix}_valid_points": count,
        })
    return metrics
