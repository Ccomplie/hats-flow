from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from .source import DLinearSource
from .velocity_field import VelocityField


class HATSFlow(nn.Module):
    """History-Adaptive Trajectory Source with Conditional Flow Refinement (HATS-Flow)."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_variates: int,
        time_dim: int,
        config: dict,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_variates = num_variates

        model = config["model"]
        source = config["source"]
        flow = config["flow"]

        self.min_scale = float(config["data"]["min_scale"])
        self.nfe = int(flow["nfe"])
        self.ab2_nfe = int(flow["ab2_nfe"])
        self.path_sigma = float(flow["path_sigma"])
        if self.nfe < 1 or self.ab2_nfe < 1:
            raise ValueError("flow.nfe and flow.ab2_nfe must be positive")
        if self.path_sigma < 0.0:
            raise ValueError("flow.path_sigma must be non-negative")

        self.source = DLinearSource(
            seq_len=seq_len,
            pred_len=pred_len,
            num_variates=num_variates,
            rank=source["rank"],
            factor_hidden=source["factor_hidden"],
            min_std=source["min_std"],
            max_std=source["max_std"],
            trend_kernel=source["trend_kernel"],
        )
        self.velocity_field = VelocityField(
            seq_len=seq_len,
            pred_len=pred_len,
            num_variates=num_variates,
            time_dim=time_dim,
            d_model=model["d_model"],
            n_layers=model["n_layers"],
            n_heads=model["n_heads"],
            d_ff=model["d_ff"],
            dropout=model["dropout"],
            patch_len=model["patch_len"],
            hist_patch_len=model["hist_patch_len"],
        )

    def _normalize(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        history = batch["x_history"]
        location = history.mean(dim=1, keepdim=True)
        scale = history.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.min_scale)
        normalized_history = (history - location) / scale
        normalized_future = (batch["x_future"] - location) / scale
        return normalized_history, normalized_future, location, scale

    def source_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        normalized_history, normalized_future, _, _ = self._normalize(batch)
        state = self.source(normalized_history)
        if self.training:
            return state.decoupled_nll(normalized_future)
        return state.nll(normalized_future)

    def cfm_loss(
        self,
        batch: dict[str, torch.Tensor],
        velocity_field: VelocityField | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        vf = self.velocity_field if velocity_field is None else velocity_field
        with torch.no_grad():
            normalized_history, normalized_future, _, _ = self._normalize(batch)
            state = self.source(normalized_history)
            source_sample = state.sample()
            t = torch.rand(
                normalized_future.size(0),
                device=normalized_future.device,
                dtype=normalized_future.dtype,
            )
            x_t = (1.0 - t[:, None, None]) * source_sample + t[:, None, None] * normalized_future
            if self.path_sigma > 0.0:
                x_t = x_t + self.path_sigma * torch.randn_like(x_t)
            target_velocity = normalized_future - source_sample

        use_amp = amp_dtype is not None and normalized_future.is_cuda
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
        )
        with amp_ctx:
            prediction = vf.forward_train(
                x_t,
                t,
                batch["time_future"],
                normalized_history,
                batch["time_history"],
                state.mean,
                state.variance,
            )
            return F.mse_loss(prediction.float(), target_velocity.float())

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.cfm_loss(batch)

    @torch.no_grad()
    def sample(
        self,
        batch: dict[str, torch.Tensor],
        num_samples: int = 1,
        use_flow: bool = True,
        solver: str = "euler",
        nfe: int | None = None,
        chunk_size: int | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        steps = (self.ab2_nfe if solver == "ab2" else self.nfe) if nfe is None else int(nfe)
        if steps < 1:
            raise ValueError("nfe must be positive")

        history = batch["x_history"]
        location = history.mean(dim=1, keepdim=True)
        scale = history.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.min_scale)
        normalized_history = (history - location) / scale
        state = self.source(normalized_history)

        use_amp = amp_dtype is not None and history.is_cuda
        amp_ctx = (
            (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if use_amp else nullcontext
        )

        cache = None
        if use_flow:
            with amp_ctx():
                cache = self.velocity_field.prepare_eval_cache(
                    batch["time_future"],
                    normalized_history,
                    batch["time_history"],
                    state.mean,
                    state.variance,
                )

        step_chunk = num_samples if chunk_size is None else max(1, int(chunk_size))
        parts = []
        remaining = num_samples
        while remaining > 0:
            cnt = min(remaining, step_chunk)
            x0 = state.sample(cnt)
            if cnt == 1:
                x0 = x0.unsqueeze(1)
            if use_flow:
                assert cache is not None
                if self.path_sigma > 0.0:
                    x0 = x0 + self.path_sigma * torch.randn_like(x0)
                with amp_ctx():
                    end = self.velocity_field.sample_from_cache(
                        x0.contiguous(), cache, solver=solver, nfe=steps
                    )
            else:
                end = x0.float()
            parts.append(end)
            remaining -= cnt

        value = torch.cat(parts, dim=1)
        return value * scale.unsqueeze(1) + location.unsqueeze(1)
