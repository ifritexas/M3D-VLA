"""Heatmap probe for decoding a previous end-effector position from memory."""

import os
import copy

import torch
from torch import nn
import torch.nn.functional as F


class MemoryHeatmapProbe(nn.Module):
    """Cross-attend memory queries to current image patches and emit heatmaps."""

    def __init__(self, hidden_dim=512, memory_dim=256, image_dim=2048, layers=3, arms=2):
        super().__init__()
        self.arms = int(arms)
        self.random_input = os.environ.get(
            "BRIDGEVLA_MEMORY_HEATMAP_PROBE_RANDOM", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.memory_projection = nn.Linear(memory_dim, hidden_dim)
        if self.random_input:
            self.register_buffer(
                "random_memory_tokens", torch.randn(1, 1, memory_dim), persistent=True
            )
        self.image_projection = nn.Linear(image_dim, hidden_dim, bias=False)
        self.query = nn.Parameter(torch.empty(1, self.arms, hidden_dim))
        nn.init.normal_(self.query, mean=0.0, std=0.02)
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
            for _ in range(int(layers))
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.heatmap_head = None

    def attach_heatmap_head(self, source_head):
        """Reuse the pretrained BridgeVLA waypoint heatmap head as the base."""
        self.heatmap_head = copy.deepcopy(source_head).eval()
        for parameter in self.heatmap_head.parameters():
            parameter.requires_grad_(False)

    def forward(self, memory_state, image_tokens):
        # image_tokens: [B, views, patches, hidden]
        if memory_state.ndim == 4:
            memory_state = memory_state.flatten(1, 2)
        if memory_state.ndim != 3:
            raise ValueError("memory_state must be [B,tokens,dim]")
        if self.random_input:
            memory_state = self.random_memory_tokens.expand(
                memory_state.shape[0], memory_state.shape[1], -1
            )
        memory = self.memory_projection(
            memory_state.detach().to(self.memory_projection.weight.dtype)
        )
        raw_image_tokens = image_tokens
        image_tokens = image_tokens.to(memory.dtype)
        image_memory = self.image_projection(image_tokens).reshape(
            image_tokens.shape[0], -1, self.image_projection.out_features
        )
        queries = self.query.expand(image_memory.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(tgt=queries, memory=torch.cat((memory, image_memory), dim=1))
        queries = self.norm(queries)
        residual = torch.einsum(
            "bah,bvph->bavp",
            queries,
            image_memory.view(
                image_tokens.shape[0], image_tokens.shape[1],
                image_tokens.shape[2], -1
            ),
        )
        residual = residual.view(
            image_tokens.shape[0], self.arms, image_tokens.shape[1],
            int(image_tokens.shape[2] ** 0.5), int(image_tokens.shape[2] ** 0.5)
        )
        if self.heatmap_head is None:
            return residual.float()

        batch, views, patches, hidden = raw_image_tokens.shape
        side = int(patches ** 0.5)
        image_map = raw_image_tokens.view(batch * views, side, side, hidden).permute(0, 3, 1, 2)
        with torch.no_grad():
            base = self.heatmap_head(image_map).view(batch, views, image_map.shape[-2] * self.heatmap_head.up_ratio, image_map.shape[-1] * self.heatmap_head.up_ratio)
        residual = F.interpolate(
            residual.reshape(batch * self.arms * views, 1, side, side),
            size=base.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).view(batch, self.arms, views, base.shape[-2], base.shape[-1])
        return (base.unsqueeze(1) + residual).float()


def heatmap_target(coords, height, width, sigma=1.5):
    """Create normalized Gaussian heatmaps from [B,arms,views,2] pixel coords."""
    device = coords.device
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    x = coords[..., 0].unsqueeze(-1).unsqueeze(-1)
    y = coords[..., 1].unsqueeze(-1).unsqueeze(-1)
    return torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma * sigma))


def heatmap_loss_and_coords(logits, target_coords, valid=None):
    b, arms, views, height, width = logits.shape
    target = heatmap_target(target_coords, height, width)
    if valid is None:
        loss = F.binary_cross_entropy_with_logits(logits, target)
    else:
        valid = valid.to(device=logits.device, dtype=logits.dtype)
        valid = valid[..., None, None].expand_as(logits)
        per_pixel = F.binary_cross_entropy_with_logits(
            logits, target, reduction="none"
        )
        loss = (per_pixel * valid).sum() / valid.sum().clamp_min(1.0)
    probs = logits.flatten(-2).softmax(-1).view(b, arms, views, height, width)
    xs = torch.arange(width, device=logits.device, dtype=logits.dtype)
    ys = torch.arange(height, device=logits.device, dtype=logits.dtype)
    pred_x = (probs.sum(-2) * xs).sum(-1)
    pred_y = (probs.sum(-1) * ys).sum(-1)
    return loss, torch.stack((pred_x, pred_y), dim=-1)
