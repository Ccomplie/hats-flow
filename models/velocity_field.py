from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _sdpa_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    max_batch: int = 32768,
) -> torch.Tensor:
    """Chunked SDPA so batch dimension never exceeds CUDA Flash/cuDNN gridDim.z limits."""
    n = q.size(0)
    if n <= max_batch:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
    chunks = [
        F.scaled_dot_product_attention(
            q[start : start + max_batch],
            k[start : start + max_batch],
            v[start : start + max_batch],
            dropout_p=dropout_p,
        )
        for start in range(0, n, max_batch)
    ]
    return torch.cat(chunks, dim=0)


def _linear_elu_attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, max_batch: int = 32768
) -> torch.Tensor:
    """O(C * head_dim^2) ELU+1 kernel linear attention.
    Uses native BF16 Tensor Cores when inputs are BF16 (with FP32 key-sum reduction)
    and FP32 otherwise to avoid FP16 overflow on high-dimensional or heavy-tailed series."""
    n = q.size(0)
    out_dtype = q.dtype
    use_native_bf16 = out_dtype == torch.bfloat16

    def _run(qc: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
        if use_native_bf16:
            qf = F.elu(qc) + 1.0
            kf = F.elu(kc) + 1.0
            kv = torch.matmul(kf.transpose(-2, -1), vc)
            k_sum = kf.sum(dim=-2, dtype=torch.float32).to(torch.bfloat16).unsqueeze(-1)
            z = (1.0 / (torch.matmul(qf, k_sum).float() + 1e-6)).to(torch.bfloat16)
            return torch.matmul(qf, kv) * z
        qf = F.elu(qc.float()) + 1.0
        kf = F.elu(kc.float()) + 1.0
        vf = vc.float()
        kv = torch.matmul(kf.transpose(-2, -1), vf)
        z = 1.0 / (torch.matmul(qf, kf.sum(dim=-2, keepdim=True).transpose(-2, -1)) + 1e-6)
        return (torch.matmul(qf, kv) * z).to(out_dtype)

    if n <= max_batch:
        return _run(q, k, v)
    return torch.cat(
        [
            _run(q[s : s + max_batch], k[s : s + max_batch], v[s : s + max_batch])
            for s in range(0, n, max_batch)
        ],
        dim=0,
    )


class SinusoidalFlowTime(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        freqs = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        self.register_buffer("frequencies", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.reshape(-1)
        angles = t[:, None] * self.frequencies.to(dtype=t.dtype)[None, :]
        emb = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2)
        return emb[:, : self.d_model]


class TemporalSelfAttention(nn.Module):
    """Multi-head softmax self-attention along forecast patches with exact length-1 fast path."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, length, d = x.shape
        if length == 1:
            v = F.linear(x, self.qkv.weight[2 * d :], self.qkv.bias[2 * d :])
            if self.training and self.dropout > 0.0:
                v_h = v.reshape(n, 1, self.n_heads, self.head_dim)
                mask = F.dropout(
                    torch.ones((n, 1, self.n_heads, 1), device=x.device, dtype=x.dtype),
                    p=self.dropout,
                    training=True,
                )
                v = (v_h * mask).reshape(n, 1, d)
            return self.out_proj(v)

        qkv = self.qkv(x).reshape(n, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        out = _sdpa_safe(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(out.transpose(1, 2).reshape(n, length, d))


class LinearVariateAttention(nn.Module):
    """O(C * head_dim^2) ELU+1 kernel linear cross-variate attention."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, length, d = x.shape
        qkv = self.qkv(x).reshape(n, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        out = _linear_elu_attn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.out_proj(out.transpose(1, 2).reshape(n, length, d))


class PerVariateCrossAttention(nn.Module):
    """Per-variate history cross-attention with precomputed K/V and zero-repeat sample folding."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def project_kv(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, l_ctx, _ = ctx.shape
        kv = self.kv_proj(ctx).reshape(n, l_ctx, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        return k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()

    def forward_with_kv(
        self, q_in: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        n, q_len, d = q_in.shape
        q = self.q_proj(q_in).reshape(n, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        out = _sdpa_safe(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(out.transpose(1, 2).reshape(n, q_len, d))


class VelocityBlock(nn.Module):
    """Transformer velocity block with broadcast-first AdaLN-Zero modulation across four sublayers."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.t_ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.t_mod = nn.Linear(d_model, 3 * d_model)
        nn.init.zeros_(self.t_mod.weight)
        nn.init.zeros_(self.t_mod.bias)
        self.t_attn = TemporalSelfAttention(d_model, n_heads, dropout)

        self.v_ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.v_mod = nn.Linear(d_model, 3 * d_model)
        nn.init.zeros_(self.v_mod.weight)
        nn.init.zeros_(self.v_mod.bias)
        self.v_attn = LinearVariateAttention(d_model, n_heads)

        self.h_ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.h_mod = nn.Linear(d_model, 3 * d_model)
        nn.init.zeros_(self.h_mod.weight)
        nn.init.zeros_(self.h_mod.bias)
        self.h_attn = PerVariateCrossAttention(d_model, n_heads, dropout)

        self.f_ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.f_mod = nn.Linear(d_model, 3 * d_model)
        nn.init.zeros_(self.f_mod.weight)
        nn.init.zeros_(self.f_mod.bias)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _modulate(
        ln: nn.LayerNorm, x: torch.Tensor, mod: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, shift, gate = mod.chunk(3, dim=-1)
        return (1.0 + scale) * ln(x) + shift, gate

    def forward_train(
        self, hidden: torch.Tensor, k_h: torch.Tensor, v_h: torch.Tensor, fc: torch.Tensor
    ) -> torch.Tensor:
        b, np_, c, d = hidden.shape

        normed, gate = self._modulate(self.t_ln, hidden, self.t_mod(fc))
        t_in = normed.permute(0, 2, 1, 3).reshape(b * c, np_, d)
        att = self.t_attn(t_in).reshape(b, c, np_, d).permute(0, 2, 1, 3)
        hidden = hidden + self.drop(gate * att)

        normed, gate = self._modulate(self.v_ln, hidden, self.v_mod(fc))
        att = self.v_attn(normed.reshape(b * np_, c, d)).reshape(b, np_, c, d)
        hidden = hidden + self.drop(gate * att)

        normed, gate = self._modulate(self.h_ln, hidden, self.h_mod(fc))
        q_in = normed.permute(0, 2, 1, 3).reshape(b * c, np_, d)
        att = self.h_attn.forward_with_kv(q_in, k_h, v_h).reshape(b, c, np_, d).permute(0, 2, 1, 3)
        hidden = hidden + self.drop(gate * att)

        normed, gate = self._modulate(self.f_ln, hidden, self.f_mod(fc))
        hidden = hidden + self.drop(gate * self.ffn(normed))
        return hidden

    def forward_eval(
        self, hidden: torch.Tensor, k_h: torch.Tensor, v_h: torch.Tensor, fc: torch.Tensor
    ) -> torch.Tensor:
        # hidden: [B, S, Np, C, D]; k_h, v_h: [B*C, H, Nh, hd]; fc: [1, 1, 1, 1, D]
        b, s, np_, c, d = hidden.shape

        normed, gate = self._modulate(self.t_ln, hidden, self.t_mod(fc))
        t_in = normed.permute(0, 1, 3, 2, 4).reshape(b * s * c, np_, d)
        att = self.t_attn(t_in).reshape(b, s, c, np_, d).permute(0, 1, 3, 2, 4)
        hidden = hidden + gate * att

        normed, gate = self._modulate(self.v_ln, hidden, self.v_mod(fc))
        att = self.v_attn(normed.reshape(b * s * np_, c, d)).reshape(b, s, np_, c, d)
        hidden = hidden + gate * att

        normed, gate = self._modulate(self.h_ln, hidden, self.h_mod(fc))
        # Fold S samples into query length per (B, C) so history K/V is never repeated across S.
        q_in = normed.permute(0, 3, 1, 2, 4).reshape(b * c, s * np_, d)
        att = (
            self.h_attn.forward_with_kv(q_in, k_h, v_h)
            .reshape(b, c, s, np_, d)
            .permute(0, 2, 3, 1, 4)
        )
        hidden = hidden + gate * att

        normed, gate = self._modulate(self.f_ln, hidden, self.f_mod(fc))
        hidden = hidden + gate * self.ffn(normed)
        return hidden


class VelocityField(nn.Module):
    """Conditional Transformer velocity network with per-variate patched history conditioning,
    zero-initialized direct history residual, and O(C) ELU+1 linear cross-variate attention."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        num_variates: int,
        time_dim: int,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        d_ff: int = 512,
        dropout: float = 0.05,
        patch_len: int = 12,
        hist_patch_len: int = 12,
    ) -> None:
        super().__init__()
        if patch_len < 1 or hist_patch_len < 1:
            raise ValueError("patch_len and hist_patch_len must be positive")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_variates = num_variates
        self.time_dim = time_dim
        self.d_model = d_model
        self.patch_len = patch_len
        self.hist_patch_len = hist_patch_len
        self.num_patches = math.ceil(pred_len / patch_len)
        self.padded_len = self.num_patches * patch_len
        self.num_hist_patches = math.ceil(seq_len / hist_patch_len)
        self.hist_padded_len = self.num_hist_patches * hist_patch_len

        self.input_proj = nn.Linear(patch_len * (3 + time_dim), d_model)
        self.position = nn.Parameter(torch.randn(1, self.num_patches, 1, d_model) * 0.02)
        self.variate_embedding = nn.Embedding(num_variates, d_model)

        # Parameter-shared per-variate patched history encoder + zero-init direct history residual.
        self.hist_patch_proj = nn.Linear(hist_patch_len * (1 + time_dim), d_model)
        self.hist_pos = nn.Parameter(torch.randn(1, self.num_hist_patches, d_model) * 0.02)
        self.direct_hist_mlp = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.direct_hist_mlp[-1].weight)
        nn.init.zeros_(self.direct_hist_mlp[-1].bias)

        self.flow_time = SinusoidalFlowTime(d_model)
        self.flow_time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.blocks = nn.ModuleList(
            VelocityBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, patch_len)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def encode_history(
        self, norm_history: torch.Tensor, time_history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, l_seq, c = norm_history.shape
        pad = self.hist_padded_len - l_seq
        xh = F.pad(norm_history, (0, 0, pad, 0), mode="replicate") if pad else norm_history
        th = F.pad(time_history, (0, 0, pad, 0)) if pad else time_history
        xh_p = (
            xh.reshape(b, self.num_hist_patches, self.hist_patch_len, c)
            .permute(0, 3, 1, 2)
            .unsqueeze(-1)
        )
        th_p = (
            th.reshape(b, self.num_hist_patches, self.hist_patch_len, -1)[:, None, :, :, :]
            .expand(-1, c, -1, -1, -1)
        )
        feat = torch.cat([xh_p, th_p], dim=-1).flatten(-2).reshape(b * c, self.num_hist_patches, -1)
        ctx = self.hist_patch_proj(feat) + self.hist_pos
        direct = self.direct_hist_mlp(norm_history.transpose(1, 2)).unsqueeze(1)
        return ctx, direct

    def forward_train(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        time_future: torch.Tensor,
        norm_history: torch.Tensor,
        time_history: torch.Tensor,
        source_mean: torch.Tensor,
        source_variance: torch.Tensor,
    ) -> torch.Tensor:
        b, pred_len, c = x_t.shape
        pad = self.padded_len - pred_len
        signals = torch.stack([x_t, source_mean, source_variance], dim=-1)
        tf = time_future
        if pad:
            signals = F.pad(signals, (0, 0, 0, 0, 0, pad))
            tf = F.pad(tf, (0, 0, 0, pad))
        signals = signals.reshape(b, self.num_patches, self.patch_len, c, 3).permute(0, 1, 3, 2, 4)
        tf = tf.reshape(b, self.num_patches, self.patch_len, -1)[:, :, None, :, :].expand(
            -1, -1, c, -1, -1
        )
        patch_features = torch.cat([signals, tf], dim=-1).flatten(-2)

        ctx, direct = self.encode_history(norm_history, time_history)
        hidden = (
            self.input_proj(patch_features)
            + self.position
            + self.variate_embedding.weight[None, None, :, :]
            + direct
        )
        fc = self.flow_time_mlp(self.flow_time(t))[:, None, None, :]
        for blk in self.blocks:
            k_h, v_h = blk.h_attn.project_kv(ctx)
            hidden = blk.forward_train(hidden, k_h, v_h, fc)

        patches = self.output_proj(self.final_norm(hidden))
        velocity = patches.permute(0, 1, 3, 2).reshape(b, self.padded_len, c)
        return velocity[:, :pred_len]

    @torch.no_grad()
    def prepare_eval_cache(
        self,
        time_future: torch.Tensor,
        norm_history: torch.Tensor,
        time_history: torch.Tensor,
        source_mean: torch.Tensor,
        source_variance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Precompute origin-level static patch embeddings and history (K, V) across all layers."""
        b, pred_len, c = source_mean.shape
        pad = self.padded_len - pred_len
        feat_per_step = 3 + self.time_dim
        w = self.input_proj.weight.reshape(self.d_model, self.patch_len, feat_per_step)
        w_x = w[:, :, 0].contiguous()
        w_static = w[:, :, 1:].reshape(self.d_model, self.patch_len * (feat_per_step - 1)).contiguous()

        static_sig = torch.stack([source_mean, source_variance], dim=-1)
        tf = time_future
        if pad:
            static_sig = F.pad(static_sig, (0, 0, 0, 0, 0, pad))
            tf = F.pad(tf, (0, 0, 0, pad))
        static_sig = static_sig.reshape(b, self.num_patches, self.patch_len, c, 2).permute(
            0, 1, 3, 2, 4
        )
        tf = tf.reshape(b, self.num_patches, self.patch_len, -1)[:, :, None, :, :].expand(
            -1, -1, c, -1, -1
        )
        static_feat = torch.cat([static_sig, tf], dim=-1).flatten(-2)

        ctx, direct = self.encode_history(norm_history, time_history)
        static_embed = (
            F.linear(static_feat, w_static, self.input_proj.bias)
            + self.position
            + self.variate_embedding.weight[None, None, :, :]
            + direct
        ).unsqueeze(1).contiguous()
        flat_kvs = tuple(t for blk in self.blocks for t in blk.h_attn.project_kv(ctx))
        return w_x, static_embed, flat_kvs

    def _eval_velocity(
        self,
        val: torch.Tensor,
        w_x: torch.Tensor,
        static_embed: torch.Tensor,
        fc: torch.Tensor,
        flat_kvs: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        b, s, pred_len, c = val.shape
        pad = self.padded_len - pred_len
        x_in = F.pad(val, (0, 0, 0, pad)) if pad else val
        x_p = x_in.reshape(b, s, self.num_patches, self.patch_len, c).permute(0, 1, 2, 4, 3)
        hidden = F.linear(x_p, w_x) + static_embed
        for i, blk in enumerate(self.blocks):
            hidden = blk.forward_eval(hidden, flat_kvs[2 * i], flat_kvs[2 * i + 1], fc)
        patches = self.output_proj(self.final_norm(hidden))
        return patches.permute(0, 1, 2, 4, 3).reshape(b, s, self.padded_len, c)[:, :, :pred_len, :]

    @torch.no_grad()
    def sample_from_cache(
        self,
        x0: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]],
        solver: str = "euler",
        nfe: int = 16,
    ) -> torch.Tensor:
        w_x, static_embed, flat_kvs = cache
        dt = 1.0 / nfe
        t_grid = torch.arange(nfe, device=x0.device, dtype=x0.dtype) * dt
        fcs = self.flow_time_mlp(self.flow_time(t_grid))

        val = x0
        if solver == "euler":
            for step in range(nfe):
                fc = fcs[step : step + 1, None, None, None, :]
                vel = self._eval_velocity(val, w_x, static_embed, fc, flat_kvs)
                val = val + dt * vel
            return val.float()

        if solver == "ab2":
            prev_vel = None
            for step in range(nfe):
                fc = fcs[step : step + 1, None, None, None, :]
                vel = self._eval_velocity(val, w_x, static_embed, fc, flat_kvs)
                if prev_vel is None:
                    val = val + dt * vel
                else:
                    val = val + dt * (1.5 * vel - 0.5 * prev_vel)
                prev_vel = vel
            return val.float()

        raise ValueError(f"Unsupported solver: {solver!r} (expected 'euler' or 'ab2')")


class EMAShadow:
    """Exponential moving average shadow weights for stable flow-matching training."""

    def __init__(self, module: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.names = [k for k, _ in module.named_parameters()]
        self.live_params = [p for _, p in module.named_parameters()]
        self.shadow_params = [p.detach().float().clone() for p in self.live_params]

    @torch.no_grad()
    def update(self) -> None:
        live_fp32 = [p.detach().float() for p in self.live_params]
        torch._foreach_lerp_(self.shadow_params, live_fp32, 1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, module: nn.Module) -> None:
        target_dict = dict(module.named_parameters())
        for name, sh in zip(self.names, self.shadow_params):
            target_dict[name].copy_(sh.to(dtype=target_dict[name].dtype))
