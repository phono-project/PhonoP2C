import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtV2Block1d(nn.Module):
    """Length-preserving ConvNeXt V2 block with optional channel-wise scales."""

    def __init__(self, model_dim: int, ffn_dim: int, kernel_sizes: list[int]):
        super().__init__()
        channels, remainder = divmod(model_dim, len(kernel_sizes))
        self.channel_sizes = [channels + (idx < remainder) for idx in range(len(kernel_sizes))]
        self.depthwise = nn.ModuleList(
            nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
            for width, kernel in zip(self.channel_sizes, kernel_sizes)
        )
        self.norm = nn.LayerNorm(model_dim)
        self.up_proj = nn.Linear(model_dim, ffn_dim)
        self.down_proj = nn.Linear(ffn_dim, model_dim)
        self.grn_scale = nn.Parameter(torch.zeros(ffn_dim))
        self.grn_bias = nn.Parameter(torch.zeros(ffn_dim))

    def forward(self, hidden, valid=None):
        residual = hidden
        channels_first = hidden.transpose(1, 2)
        if len(self.depthwise) == 1:
            hidden = self.depthwise[0](channels_first)
        else:
            hidden = torch.cat([
                conv(chunk.contiguous())
                for conv, chunk in zip(self.depthwise, channels_first.split(self.channel_sizes, dim=1))
            ], dim=1)
        hidden = F.gelu(self.up_proj(self.norm(hidden.transpose(1, 2))))
        response = hidden.float()
        if valid is not None:
            response = response.masked_fill(~valid[..., None], 0)
        magnitude = torch.linalg.vector_norm(response, dim=1, keepdim=True)
        gain = magnitude / (magnitude.mean(dim=-1, keepdim=True) + 1e-6)
        hidden = hidden + hidden * gain.to(hidden.dtype) * self.grn_scale.to(hidden.dtype)
        hidden = hidden + self.grn_bias.to(hidden.dtype)
        hidden = residual + self.down_proj(hidden)
        if valid is not None:
            hidden = hidden.masked_fill(~valid[..., None], 0)
        return hidden
