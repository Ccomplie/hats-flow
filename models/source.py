from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class SourceState:
    """Parameters of the history-adaptive joint Gaussian trajectory source N(mean, diag(std^2) + factor factor^T)."""

    mean: torch.Tensor
    std: torch.Tensor
    factor: torch.Tensor

    @property
    def variance(self) -> torch.Tensor:
        return self.std.square() + self.factor.square().sum(dim=-1)

    def sample(self, num_samples: int = 1) -> torch.Tensor:
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        batch_size, pred_len, num_variates = self.mean.shape
        rank = self.factor.size(-1)
        noise = torch.randn(
            batch_size,
            num_samples,
            pred_len,
            num_variates,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        eta = torch.randn(
            batch_size,
            num_samples,
            rank,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        samples = (
            self.mean.unsqueeze(1)
            + self.std.unsqueeze(1) * noise
            + torch.einsum("bpcr,bnr->bnpc", self.factor, eta)
        )
        return samples[:, 0] if num_samples == 1 else samples

    @staticmethod
    def _low_rank_nll(
        error: torch.Tensor, std: torch.Tensor, factor: torch.Tensor
    ) -> torch.Tensor:
        inverse_variance = std.square().reciprocal()
        weighted_error = inverse_variance * error
        weighted_factor = inverse_variance.unsqueeze(-1) * factor
        capacitance = torch.eye(
            factor.size(-1), device=factor.device, dtype=factor.dtype
        ) + torch.matmul(factor.transpose(-2, -1), weighted_factor)
        rhs = torch.matmul(weighted_factor.transpose(-2, -1), error.unsqueeze(-1))
        correction = torch.linalg.solve(capacitance, rhs).squeeze(-1)
        quadratic = (weighted_error * error).sum(dim=-1) - (
            rhs.squeeze(-1) * correction
        ).sum(dim=-1)
        logdet = 2.0 * std.log().sum(dim=-1) + torch.linalg.slogdet(capacitance)[1]
        dimension = error.size(-1)
        return 0.5 * (quadratic + logdet + dimension * math.log(2.0 * math.pi))

    def nll(self, target: torch.Tensor) -> torch.Tensor:
        if target.shape != self.mean.shape:
            raise ValueError("target must have the same shape as the source mean")
        error = (target - self.mean).flatten(1)
        std = self.std.flatten(1)
        factor = self.factor.flatten(1, 2)
        return self._low_rank_nll(error, std, factor).mean()

    def decoupled_nll(self, target: torch.Tensor) -> torch.Tensor:
        """Decoupled source objective: joint NLL updates covariance parameters with mean detached,
        while marginal Gaussian NLL updates the mean with marginal variance detached."""
        covariance_loss = replace(self, mean=self.mean.detach()).nll(target)
        error = target - self.mean
        mean_loss = (
            0.5 * (error.square() / self.variance.detach()).flatten(1).sum(dim=-1).mean()
        )
        return covariance_loss + mean_loss


class DLinearSource(nn.Module):
    """Decomposition-driven history-adaptive trajectory Gaussian source with low-rank factor covariance."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_variates: int,
        rank: int,
        factor_hidden: int,
        min_std: float,
        max_std: float,
        trend_kernel: int,
    ) -> None:
        super().__init__()
        if trend_kernel < 1 or trend_kernel % 2 == 0:
            raise ValueError("trend_kernel must be a positive odd integer")
        if rank < 1:
            raise ValueError("rank must be positive")
        if factor_hidden < 1:
            raise ValueError("factor_hidden must be positive")
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_variates = num_variates
        self.rank = rank
        self.min_std = min_std
        self.max_std = max_std
        self.trend_kernel = trend_kernel

        self.mean_trend = nn.Linear(seq_len, pred_len)
        self.mean_seasonal = nn.Linear(seq_len, pred_len)
        self.std_head = nn.Linear(seq_len, pred_len)
        self.factor_head = nn.Sequential(
            nn.Linear(seq_len, factor_hidden),
            nn.GELU(),
            nn.Linear(factor_hidden, pred_len * rank),
        )

    def _moving_average(self, history: torch.Tensor) -> torch.Tensor:
        left = self.trend_kernel // 2
        right = self.trend_kernel - 1 - left
        padded = F.pad(history, (left, right), mode="replicate")
        return F.avg_pool1d(padded, self.trend_kernel, stride=1)

    def forward(self, normalized_history: torch.Tensor) -> SourceState:
        history = normalized_history.transpose(1, 2)
        trend = self._moving_average(history)
        seasonal = history - trend

        mean = (self.mean_trend(trend) + self.mean_seasonal(seasonal)).transpose(1, 2)
        volatility = torch.log1p(seasonal.abs())
        std = (
            (F.softplus(self.std_head(volatility)) + self.min_std)
            .clamp(max=self.max_std)
            .transpose(1, 2)
        )
        factor = (
            self.factor_head(seasonal)
            .reshape(history.size(0), self.num_variates, self.pred_len, self.rank)
            .transpose(1, 2)
        )
        return SourceState(mean=mean, std=std, factor=factor)
