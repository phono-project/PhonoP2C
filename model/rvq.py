"""Residual vector quantization of term keys and values before cross-attention RoPE."""

import math

import torch
import torch.distributed as dist
from torch import nn


def nearest(x, centers):
    # Squared Euclidean distance without the constant ||x||^2.
    return (centers.square().sum(1) - 2 * (x @ centers.T)).argmin(1)


class ResidualQuantizer(nn.Module):
    """One independent stack of residual codebooks. EMA buffers never enter the optimizer."""

    def __init__(self, width, codebook_sizes, decay, commitment_weight, v_refine_sizes=None):
        super().__init__()
        if not codebook_sizes or any(type(k) is not int or k < 2 or k & (k - 1) for k in codebook_sizes):
            raise ValueError("RVQ requires power-of-two codebook sizes >= 2")
        if not 0 <= decay < 1 or not 0 < commitment_weight < math.inf:
            raise ValueError("Invalid RVQ decay or commitment weight")
        self.sizes = tuple(codebook_sizes)
        self.decay = decay
        self.commitment_weight = commitment_weight
        self.v_refine = None
        self.code_sizes = self.sizes
        if v_refine_sizes is not None:
            if width % 2:
                raise ValueError("V refinement needs equally sized K and V")
            self.v_refine = ResidualQuantizer(width // 2, v_refine_sizes, decay, commitment_weight)
            self.code_sizes += self.v_refine.sizes
        self.bits = sum(k.bit_length() - 1 for k in self.code_sizes)
        self.register_buffer("centers", torch.zeros(sum(self.sizes), width))
        self.register_buffer("ema_sum", torch.zeros_like(self.centers))
        self.register_buffer("ema_count", torch.zeros(sum(self.sizes)))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def _initialize(self, x, distributed):
        # Seed each successive codebook on the residual of a small real-token sample.
        if distributed:
            rank = dist.get_rank()
            owner = x.new_tensor(rank if len(x) else dist.get_world_size(), dtype=torch.long)
            dist.all_reduce(owner, op=dist.ReduceOp.MIN)
            src = int(owner)
            if src == dist.get_world_size():
                return
        if not distributed or rank == src:
            if not len(x):
                return
            residual = x[torch.linspace(0, len(x) - 1, min(len(x), 4096), device=x.device).long()]
            for book in self.centers.split(self.sizes):
                book.copy_(
                    residual[
                        torch.randperm(len(residual), device=x.device)[
                            torch.arange(len(book), device=x.device) % len(residual)
                        ]
                    ]
                )
                for _ in range(5):
                    ids = nearest(residual, book)
                    mask = (ids[:, None] == torch.arange(len(book), device=x.device)).float()
                    n = mask.sum(0)[:, None]
                    book.copy_(torch.where(n > 0, (mask.T @ residual) / n.clamp_min(1), book))
                residual = residual - book[ids]
        if distributed:
            dist.broadcast(self.centers, src)
        self.initialized.fill_(True)

    @torch.no_grad()
    def _quantize(self, x, update):
        distributed = update and dist.is_initialized()
        if update and not self.initialized:
            self._initialize(x, distributed)
        residual = x
        codes, totals = [], []
        for book in self.centers.split(self.sizes):
            ids = nearest(residual, book)
            codes.append(ids)
            if update:
                membership = (ids[:, None] == torch.arange(len(book), device=x.device)).float()
                totals.append(torch.cat((membership.sum(0)[:, None], membership.T @ residual), 1))
            residual = residual - book[ids]
        indices = torch.stack(codes, dim=1)
        reconstruction = self._decode_main(indices)
        if self.v_refine is not None:
            # Use the pre-EMA reconstruction. The outer forward applies STE and
            # commitment once, after both the joint and V-only stages.
            key, value = reconstruction.chunk(2, dim=-1)
            extra, delta = self.v_refine._quantize(x[:, value.size(1):] - value, update)
            indices = torch.cat((indices, extra), dim=-1)
            reconstruction = torch.cat((key, value + delta), dim=-1)
        if update:
            stats = torch.cat(totals)
            if distributed:
                dist.all_reduce(stats)
            if len(x) or distributed:
                self.ema_count.lerp_(stats[:, 0], 1 - self.decay)
                self.ema_sum.lerp_(stats[:, 1:], 1 - self.decay)
                means = self.ema_sum / self.ema_count[:, None].clamp_min(1e-8)
                self.centers.copy_(torch.where(self.ema_count[:, None] > 1e-8, means, self.centers))
        return indices, reconstruction

    @torch.no_grad()
    def encode(self, vectors):
        with torch.autocast(vectors.device.type, enabled=False):
            return self._quantize(vectors.float(), False)[0]

    def _decode_main(self, indices):
        return sum(
            book[ids.long()]
            for book, ids in zip(self.centers.split(self.sizes), indices.unbind(-1), strict=True)
        )

    def decode(self, indices):
        if self.v_refine is None:
            return self._decode_main(indices)
        main, extra = indices.split((len(self.sizes), len(self.v_refine.sizes)), dim=-1)
        key, value = self._decode_main(main).chunk(2, dim=-1)
        return torch.cat((key, value + self.v_refine.decode(extra)), dim=-1)

    def _codes_per_block(self):
        # Pack independent 24-bit blocks so long cascades never overflow int64.
        if self.code_sizes == (8,) * len(self.code_sizes) and self.bits % 24 == 0:
            return 8
        if self.code_sizes == (64,) * len(self.code_sizes) and self.bits % 24 == 0:
            return 4
        raise ValueError("Expected whole 24-bit blocks of uniform 3-bit or 6-bit codes")

    def pack_codes(self, indices):
        """Low bits first, with each token starting on a byte boundary."""
        n = self._codes_per_block()
        if indices.shape[-1] != len(self.code_sizes):
            raise ValueError(f"Expected {len(self.code_sizes)} indices")
        shifts = (24 // n) * torch.arange(n, device=indices.device)
        value = (indices.long().unflatten(-1, (self.bits // 24, n)) << shifts).sum(-1)
        data = value[..., None] >> (8 * torch.arange(3, device=indices.device))
        return data.to(torch.uint8).flatten(-2)

    def unpack_codes(self, data):
        n = self._codes_per_block()
        if data.shape[-1] != self.bits // 8 or data.dtype != torch.uint8:
            raise ValueError(f"Expected {self.bits // 8} bytes per token")
        blocks = data.long().unflatten(-1, (self.bits // 24, 3))
        value = (blocks << (8 * torch.arange(3, device=data.device))).sum(-1)
        shifts = (24 // n) * torch.arange(n, device=data.device)
        return ((value[..., None] >> shifts) & (self.sizes[0] - 1)).flatten(-2)

    def utilization(self):
        # Geometric mean of stage perplexities relative to their capacities.
        entropies = []
        for counts in self.ema_count.split(self.sizes):
            p = counts / counts.sum().clamp_min(1e-8)
            entropies.append(-(p * p.clamp_min(1e-8).log()).sum() - math.log(len(p)))
        return torch.stack(entropies).mean().exp()

    @torch.compiler.disable
    def forward(self, vectors, dummy_indices=None):
        with torch.autocast(vectors.device.type, enabled=False):
            real = torch.ones(len(vectors), device=vectors.device, dtype=torch.bool)
            if dummy_indices is not None:
                real[dummy_indices] = False
            x = vectors[real].float()
            _, q = self._quantize(x.detach(), self.training and torch.is_grad_enabled())
            # One STE for the whole cascade, independent of the number of stages.
            y = q + (x - x.detach())
            result = torch.zeros_like(vectors)
            result[real] = y.to(vectors.dtype)
            mse = (x - q).square().sum() / max(1, x.numel())
            return result, self.commitment_weight * mse


class TermRVQ(nn.Module):
    """Quantize all heads per token, optionally selecting one joint K/V code per stage."""

    def __init__(self, width, bundled_kv=False, **config):
        super().__init__()
        if not bundled_kv and config.get("v_refine_sizes") is not None:
            raise ValueError("V refinement requires bundled KV")
        self.width = width
        self.joint = ResidualQuantizer(2 * width, **config) if bundled_kv else None
        if self.joint is None:
            self.key = ResidualQuantizer(width, **config)
            self.value = ResidualQuantizer(width, **config)

    def forward(self, k, v, dummy_indices=None):
        keys, values = k.reshape(-1, self.width), v.reshape(-1, self.width)
        if self.joint is not None:
            kv, loss = self.joint(torch.cat((keys, values), dim=-1), dummy_indices)
            qk, qv = kv.chunk(2, dim=-1)
            return (qk.contiguous().view_as(k), qv.contiguous().view_as(v)), loss
        qk, k_loss = self.key(keys, dummy_indices)
        qv, v_loss = self.value(values, dummy_indices)
        return (qk.view_as(k), qv.view_as(v)), (k_loss + v_loss) * 0.5
