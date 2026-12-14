from __future__ import annotations

import math

import torch


def _validate_inputs(samples: torch.Tensor, target: torch.Tensor) -> None:
    if samples.ndim != 4 or target.ndim != 3:
        raise ValueError("samples must have shape [B, N, P, C] and target [B, P, C]")
    if samples.shape[0] != target.shape[0] or samples.shape[2:] != target.shape[1:]:
        raise ValueError("samples and target have incompatible shapes")


def _crps_per_coordinate(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    sorted_samples = samples.sort(dim=1).values
    n = sorted_samples.size(1)
    weights = torch.arange(1, n + 1, device=samples.device, dtype=samples.dtype).view(1, n, 1, 1)
    absolute_error = (sorted_samples - target.unsqueeze(1)).abs().mean(dim=1)
    pairwise = ((2 * weights - n - 1) * sorted_samples).sum(dim=1) / (n * n)
    return absolute_error - pairwise


@torch.no_grad()
def energy_score(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    _validate_inputs(samples, target)
    flat_samples = samples.reshape(samples.size(0), samples.size(1), -1).float()
    flat_target = target.reshape(target.size(0), -1).float()
    target_term = torch.linalg.vector_norm(flat_samples - flat_target.unsqueeze(1), dim=-1).mean(dim=1)
    n = flat_samples.size(1)
    pairwise_sum = torch.cdist(flat_samples, flat_samples, p=2.0).sum(dim=(-2, -1))
    return (target_term - 0.5 * pairwise_sum / (n * n)).mean()


@torch.no_grad()
def variogram_score(samples: torch.Tensor, target: torch.Tensor, power: float = 0.5) -> torch.Tensor:
    _validate_inputs(samples, target)
    num_variates = target.size(-1)
    if num_variates < 2:
        return samples.new_zeros(())
    left, right = torch.triu_indices(num_variates, num_variates, offset=1, device=samples.device)
    chunk_size = max(1, int(2**24 / max(1, samples.size(0) * samples.size(1) * target.size(1))))
    total = torch.zeros((), dtype=torch.float64, device=samples.device)
    for start in range(0, left.numel(), chunk_size):
        pair_left = left[start : start + chunk_size]
        pair_right = right[start : start + chunk_size]
        target_diff = (target[..., pair_left] - target[..., pair_right]).abs().pow(power)
        sample_diff = (samples[..., pair_left] - samples[..., pair_right]).abs().pow(power)
        total += (sample_diff - target_diff.unsqueeze(1)).square().sum().double()
    return (total / (samples.size(0) * samples.size(1) * target.size(1) * left.numel())).to(samples.dtype)


class MetricAccumulator:
    """Streaming standardized probabilistic and point metrics using single-sort quantiles and vectorized ES."""

    def __init__(
        self,
        num_bins: int = 10,
        interval_levels: tuple[float, ...] | list[float] = (0.8, 0.95),
        variogram_power: float = 0.5,
    ) -> None:
        self.num_bins = int(num_bins)
        self.interval_levels = tuple(float(level) for level in interval_levels)
        self.variogram_power = float(variogram_power)
        self._qice_counts = torch.zeros(self.num_bins, dtype=torch.int64)
        self._crps_sum = 0.0
        self._crps_aggregate_num = 0.0
        self._crps_aggregate_den = 0.0
        self._mse_sum = 0.0
        self._mae_sum = 0.0
        self._energy_sum = 0.0
        self._variogram_sum = 0.0
        self._interval_sums = {level: [0.0, 0.0] for level in self.interval_levels}
        self._point_count = 0
        self._series_count = 0

    @torch.no_grad()
    def update(self, samples: torch.Tensor, target: torch.Tensor) -> None:
        _validate_inputs(samples, target)
        point_count = target.numel()
        batch_size = target.size(0)
        mean = samples.mean(dim=1)
        error = mean - target

        # Sort once along sample axis and reuse for CRPS, QICE, and interval quantiles.
        sorted_samples = samples.sort(dim=1).values
        n = sorted_samples.size(1)
        weights = torch.arange(1, n + 1, device=samples.device, dtype=samples.dtype).view(1, n, 1, 1)
        abs_err = (sorted_samples - target.unsqueeze(1)).abs().mean(dim=1)
        pairwise = ((2 * weights - n - 1) * sorted_samples).sum(dim=1) / (n * n)
        self._crps_sum += (abs_err - pairwise).sum().item()

        summed_samples = samples.sum(dim=-1, keepdim=True)
        summed_target = target.sum(dim=-1, keepdim=True)
        self._crps_aggregate_num += _crps_per_coordinate(summed_samples, summed_target).sum().item()
        self._crps_aggregate_den += summed_target.abs().sum().item()
        self._mse_sum += error.square().sum().item()
        self._mae_sum += error.abs().sum().item()

        def _quantile(q_val: float) -> torch.Tensor:
            pos = q_val * (n - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            if lo == hi:
                return sorted_samples[:, lo]
            frac = pos - lo
            return sorted_samples[:, lo] + frac * (sorted_samples[:, hi] - sorted_samples[:, lo])

        bin_idx = torch.zeros_like(target, dtype=torch.int64)
        for k in range(1, self.num_bins):
            bin_idx += (target > _quantile(k / self.num_bins)).to(torch.int64)
        self._qice_counts += torch.bincount(bin_idx.reshape(-1).cpu(), minlength=self.num_bins)

        for level in self.interval_levels:
            alpha = 1.0 - level
            lower = _quantile(alpha / 2.0)
            upper = _quantile(1.0 - alpha / 2.0)
            self._interval_sums[level][0] += ((target >= lower) & (target <= upper)).sum().item()
            self._interval_sums[level][1] += (upper - lower).sum().item()

        self._energy_sum += (energy_score(samples, target) * batch_size).item()
        self._variogram_sum += (variogram_score(samples, target, self.variogram_power) * batch_size).item()
        self._point_count += point_count
        self._series_count += batch_size

    @property
    def num_origins(self) -> int:
        return self._series_count

    def finalize(self) -> dict[str, float]:
        if self._series_count == 0:
            raise ValueError("cannot finalize without any updates")
        frequencies = self._qice_counts.to(torch.float64) / self._qice_counts.sum()
        qice_val = (frequencies - 1.0 / self.num_bins).abs().mean().item()
        result = {
            "crps": self._crps_sum / self._point_count,
            "crps_sum": self._crps_aggregate_num / self._crps_aggregate_den if self._crps_aggregate_den else 0.0,
            "qice": qice_val,
            "qice_x100": 100.0 * qice_val,
            "energy_score": self._energy_sum / self._series_count,
            "variogram_score": self._variogram_sum / self._series_count,
            "mse": self._mse_sum / self._point_count,
            "mae": self._mae_sum / self._point_count,
        }
        for level, (covered, width) in self._interval_sums.items():
            label = f"{100 * level:g}"
            result[f"coverage_{label}"] = covered / self._point_count
            result[f"width_{label}"] = width / self._point_count
        return result


class OriginalScaleMetrics:
    """Original-scale GluonTS-style normalized metrics for PEMS04, PEMS08, Taxi, and Wikipedia."""

    def __init__(self) -> None:
        self.num_origins = 0
        self.count = 0
        self.sum_count = 0
        self.nonzero = 0
        self.abs_error = 0.0
        self.sq_error = 0.0
        self.percentage_error = 0.0
        self.denominator = 0.0
        self.sum_denominator = 0.0
        self.sum_sq_error = 0.0
        self.crps = 0.0
        self.crps_sum = 0.0

    @staticmethod
    def _quantile_numerator(samples: torch.Tensor, target: torch.Tensor) -> float:
        q = torch.arange(1, 20, device=samples.device, dtype=samples.dtype) / 20.0
        forecast = torch.quantile(samples, q, dim=1, interpolation="linear")
        q = q.reshape((19,) + (1,) * target.ndim)
        error = target.unsqueeze(0) - forecast
        return (2.0 * torch.maximum(q * error, (q - 1.0) * error)).sum().item() / 19.0

    def update(self, samples: torch.Tensor, target: torch.Tensor) -> None:
        samples = samples.detach().cpu().double()
        target = target.detach().cpu().double()
        if not torch.isfinite(samples).all() or not torch.isfinite(target).all():
            raise FloatingPointError("nonfinite evaluation values")
        error = samples.mean(dim=1) - target
        mask = target.abs() > 1e-3

        self.num_origins += len(target)
        self.count += target.numel()
        self.nonzero += mask.sum().item()
        self.abs_error += error.abs().sum().item()
        self.sq_error += error.square().sum().item()
        self.percentage_error += (error[mask] / target[mask]).abs().sum().item()
        self.denominator += target.abs().sum().item()
        self.crps += self._quantile_numerator(samples, target)

        summed, actual = samples.sum(dim=-1), target.sum(dim=-1)
        self.sum_count += actual.numel()
        self.sum_denominator += actual.abs().sum().item()
        self.sum_sq_error += (summed.mean(dim=1) - actual).square().sum().item()
        self.crps_sum += self._quantile_numerator(summed, actual)

    def finalize(self) -> dict[str, float]:
        if not self.count or not self.denominator or not self.sum_denominator:
            raise ValueError("empty or zero-denominator evaluation")
        return {
            "benchmark_mae": self.abs_error / self.count,
            "benchmark_rmse": math.sqrt(self.sq_error / self.count),
            "benchmark_mape_percent": (100.0 * self.percentage_error / self.nonzero) if self.nonzero else 0.0,
            "benchmark_crps_normalized": self.crps / self.denominator,
            "benchmark_crps_sum": self.crps_sum / self.sum_denominator,
            "benchmark_nrmse_sum": math.sqrt(self.sum_sq_error / self.sum_count)
            / (self.sum_denominator / self.sum_count),
        }
