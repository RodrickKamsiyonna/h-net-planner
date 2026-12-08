"""
Pure-PyTorch Chunked SSD Mamba-2 implementation with exact `seq_idx` packed-sequence
state resetting. Used automatically when `mamba_ssm` / `causal_conv1d` are unavailable
(e.g. CPU testing or Kaggle T4 without compiled CUDA extensions) or when requested.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class RMSNormGated(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5, group_size: Optional[int] = None, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.ones(d, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_dtype = x.dtype
        if z is not None:
            x = x * F.silu(z)
        x_fp32 = x.float()
        if self.group_size is not None and self.group_size < x.shape[-1]:
            g = x_fp32.view(*x_fp32.shape[:-1], -1, self.group_size)
            inv_rms = torch.rsqrt(g.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y = (g * inv_rms).view_as(x_fp32)
        else:
            inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            y = x_fp32 * inv_rms
        return (y.to(self.weight.dtype) * self.weight).to(orig_dtype)


def _causal_depthwise_conv1d_with_seq_idx(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    seq_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Causal depthwise 1D convolution over x of shape (B, L, C) with kernel weight (C, 1, K).
    When `seq_idx` (B, L) is provided, taps crossing a sequence boundary are zeroed out.
    """
    B, L, C = x.shape
    K = weight.shape[-1]
    if seq_idx is None:
        # Fast standard Conv1d path
        y = F.conv1d(x.transpose(1, 2), weight, bias=bias, padding=K - 1, groups=C)[..., :L]
        return y.transpose(1, 2)

    # Exact sequence-boundary-respecting causal depthwise conv (small K, typically K=4)
    w = weight.squeeze(1)  # (C, K), w[:, K-1] is current step (offset 0), w[:, 0] is offset K-1
    out = x * w[:, K - 1]
    for offset in range(1, K):
        if offset >= L:
            break
        same_seq = (seq_idx[:, offset:] == seq_idx[:, :-offset]).unsqueeze(-1)  # (B, L-offset, 1)
        shifted = x[:, :-offset, :] * same_seq.to(x.dtype)
        tap_weight = w[:, K - 1 - offset]
        out = out.clone() if offset == 1 else out
        out[:, offset:, :] = out[:, offset:, :] + shifted * tap_weight
    if bias is not None:
        out = out + bias
    return out


def _segsum_masked(x: torch.Tensor, seq_idx_chunks: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Stable segment sum exp(sum_{k=j+1}^{i} x_k) for i >= j inside each chunk.
    x: (..., Q)
    seq_idx_chunks: optional (B, 1, C, Q) integer sequence ids.
    Returns: (..., Q, Q) lower-triangular decay matrix, zeroed where seq_idx_i != seq_idx_j.
    """
    Q = x.shape[-1]
    x_cumsum = torch.cumsum(x, dim=-1)
    # diff[..., i, j] = cumsum[i] - cumsum[j] = sum_{k=j+1}^{i} x_k
    diff = x_cumsum.unsqueeze(-1) - x_cumsum.unsqueeze(-2)
    tril_mask = torch.tril(torch.ones(Q, Q, dtype=torch.bool, device=x.device))
    if seq_idx_chunks is not None:
        same_seq = seq_idx_chunks.unsqueeze(-1) == seq_idx_chunks.unsqueeze(-2)  # (B, 1, C, Q, Q)
        valid = tril_mask & same_seq
    else:
        valid = tril_mask
    # Replace masked entries with 0 before exp, then zero them out to prevent NaN gradients
    diff = diff.masked_fill(~valid, 0.0)
    # Clamp upper bound at 0.0 (since A < 0, valid diffs are <= 0)
    diff = diff.clamp(max=0.0)
    return torch.exp(diff) * valid.to(x.dtype)


def ssd_chunked_scan(
    X: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    chunk_size: int = 128,
    D_skip: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact Mamba-2 Structured State Space Duality (SSD) chunked scan in pure PyTorch,
    with exact `seq_idx` state resetting across packed sequences.

    Args:
        X: (B, L, H, P)
        dt: (B, L, H)
        A: (H,) negative log-decay rates
        B_ssm: (B, L, G, N)
        C_ssm: (B, L, G, N)
        chunk_size: Q
        D_skip: optional (H,)
        seq_idx: optional (B, L) int32/long monotonic non-decreasing sequence IDs

    Returns:
        Y: (B, L, H, P)
    """
    orig_dtype = X.dtype
    B, L, H, P = X.shape
    G, N = B_ssm.shape[2], B_ssm.shape[3]
    assert H % G == 0, f"nheads ({H}) must be divisible by ngroups ({G})"
    heads_per_group = H // G

    # Compute scan in float32 for numerical stability (especially important for fp16 on T4)
    X_f = X.float()
    dt_f = dt.float()
    A_f = A.float()
    B_f = B_ssm.float()
    C_f = C_ssm.float()

    # Expand B, C from G groups to H heads if needed
    if heads_per_group > 1:
        B_f = repeat(B_f, "b l g n -> b l (g r) n", r=heads_per_group)
        C_f = repeat(C_f, "b l g n -> b l (g r) n", r=heads_per_group)

    # Pad L to a multiple of chunk_size
    Q = min(chunk_size, max(1, L))
    pad_len = (Q - (L % Q)) % Q
    if pad_len > 0:
        X_f = F.pad(X_f, (0, 0, 0, 0, 0, pad_len))
        dt_f = F.pad(dt_f, (0, 0, 0, pad_len))
        B_f = F.pad(B_f, (0, 0, 0, 0, 0, pad_len))
        C_f = F.pad(C_f, (0, 0, 0, 0, 0, pad_len))
        if seq_idx is not None:
            # Give padded tail a fresh dummy seq_idx so it never leaks
            pad_id = seq_idx[:, -1:].to(torch.long) + 1
            seq_idx_pad = torch.cat([seq_idx.to(torch.long), pad_id.expand(B, pad_len)], dim=1)
        else:
            seq_idx_pad = None
    else:
        seq_idx_pad = seq_idx.to(torch.long) if seq_idx is not None else None

    L_pad = X_f.shape[1]
    n_chunks = L_pad // Q

    # Scale X by dt and compute log-decay a = dt * A
    X_scaled = X_f * dt_f.unsqueeze(-1)  # (B, L_pad, H, P)
    a = dt_f * A_f.view(1, 1, H)  # (B, L_pad, H)

    # Reshape into chunks
    Xc = rearrange(X_scaled, "b (c q) h p -> b c q h p", q=Q)
    Bc = rearrange(B_f, "b (c q) h n -> b c q h n", q=Q)
    Cc = rearrange(C_f, "b (c q) h n -> b c q h n", q=Q)
    ac = rearrange(a, "b (c q) h -> b h c q", q=Q)

    if seq_idx_pad is not None:
        seq_c = rearrange(seq_idx_pad, "b (c q) -> b 1 c q", q=Q)  # (B, 1, C, Q)
    else:
        seq_c = None

    # 1. Intra-chunk (diagonal blocks): Y_diag = (C B^T * L_mask) X
    L_mat = _segsum_masked(ac, seq_c)  # (B, H, C, Q, Q)
    # CB: (B, C, H, Q, Q)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", Cc, Bc, L_mat, Xc)

    # 2. Chunk final states (for the sequence active at the END of each chunk)
    a_cumsum = torch.cumsum(ac, dim=-1)  # (B, H, C, Q)
    decay_to_end = (a_cumsum[..., -1:] - a_cumsum).clamp(max=0.0)
    decay_states = torch.exp(decay_to_end)  # (B, H, C, Q)
    if seq_c is not None:
        # Only tokens belonging to the chunk's ending sequence contribute to the chunk's final state
        end_seq_mask = (seq_c == seq_c[..., -1:]).to(decay_states.dtype)  # (B, 1, C, Q)
        decay_states = decay_states * end_seq_mask

    chunk_states = torch.einsum("bclhn,bhcl,bclhp->bchpn", Bc, decay_states, Xc)  # (B, C, H, P, N)

    # 3. Inter-chunk recurrence (sequential over n_chunks — typically tiny, e.g., 4-16 chunks!)
    # State entering chunk c: prev_states[:, c]
    if n_chunks == 1:
        prev_states = torch.zeros_like(chunk_states)
    else:
        prev_list = [torch.zeros(B, H, P, N, device=X.device, dtype=torch.float32)]
        curr_state = prev_list[0]
        # Full-chunk decay across chunk c
        chunk_decay = torch.exp(a_cumsum[..., -1].clamp(max=0.0))  # (B, H, C)
        for c in range(n_chunks - 1):
            if seq_c is not None:
                if c == 0:
                    cont = torch.zeros(B, 1, device=X.device, dtype=torch.float32)
                else:
                    # Previous chunk's ending seq continues cleanly through ENTIRE chunk c
                    prev_end_seq = seq_c[:, 0, c - 1, -1]  # (B,)
                    same_start = seq_c[:, 0, c, 0] == prev_end_seq
                    same_end = seq_c[:, 0, c, -1] == prev_end_seq
                    cont = (same_start & same_end).float().unsqueeze(-1)  # (B, 1)
                d_c = (chunk_decay[:, :, c] * cont).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            else:
                d_c = chunk_decay[:, :, c].unsqueeze(-1).unsqueeze(-1)
            curr_state = d_c * curr_state + chunk_states[:, c]
            prev_list.append(curr_state)
        prev_states = torch.stack(prev_list, dim=1)  # (B, C, H, P, N)

    # 4. Off-diagonal contribution (incoming state into each chunk)
    state_decay_out = torch.exp(a_cumsum.clamp(max=0.0))  # (B, H, C, Q)
    if seq_c is not None:
        # Incoming state for chunk c belongs to seq_c[:, :, c-1, -1]; only tokens in chunk c
        # with that same seq_id receive it (chunk 0 receives nothing).
        prev_end_seqs = torch.cat(
            [torch.full((B, 1, 1, 1), -1, device=X.device, dtype=torch.long), seq_c[:, :, :-1, -1:]],
            dim=2,
        )  # (B, 1, C, 1)
        recv_mask = (seq_c == prev_end_seqs).to(state_decay_out.dtype)  # (B, 1, C, Q)
        state_decay_out = state_decay_out * recv_mask

    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", Cc, prev_states, state_decay_out)

    Y = rearrange(Y_diag + Y_off, "b c q h p -> b (c q) h p")
    if pad_len > 0:
        Y = Y[:, :L]

    if D_skip is not None:
        Y = Y + X_f[:, :L] * D_skip.float().view(1, 1, H, 1)

    return Y.to(orig_dtype)


class PureMamba2(nn.Module):
    """
    Pure-PyTorch drop-in implementation of Mamba2 with exact `seq_idx` support.
    Matches the constructor signature and parameter structure of `mamba_ssm.modules.mamba2.Mamba2`.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        d_conv: int = 4,
        conv_init=None,
        expand: int = 2,
        headdim: int = 64,
        d_ssm=None,
        ngroups: int = 1,
        A_init_range=(1, 16),
        D_has_hdim: bool = False,
        rmsnorm: bool = True,
        norm_before_gate: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        dt_limit=(0.0, float("inf")),
        bias: bool = False,
        conv_bias: bool = True,
        chunk_size: int = 128,
        use_mem_eff_path: bool = True,
        layer_idx: Optional[int] = None,
        process_group=None,
        sequence_parallel: bool = True,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.headdim = headdim
        assert self.d_inner % self.headdim == 0, (
            f"d_inner ({self.d_inner}) must be divisible by headdim ({self.headdim})"
        )
        self.nheads = self.d_inner // self.headdim
        self.ngroups = ngroups
        assert self.nheads % self.ngroups == 0
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx
        self.rmsnorm = rmsnorm
        self.dt_limit = dt_limit

        # Order: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias, **factory_kwargs)

        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        if conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -conv_init, conv_init)

        self.act = nn.SiLU()

        # Initialize log dt bias
        dt = torch.exp(
            torch.rand(self.nheads, device=device, dtype=torch.float32)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # A parameter
        A = torch.empty(self.nheads, dtype=torch.float32, device=device).uniform_(*A_init_range)
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.nheads, device=device, dtype=torch.float32))
        self.D._no_weight_decay = True

        if self.rmsnorm:
            self.norm = RMSNormGated(
                self.d_inner,
                eps=1e-5,
                group_size=self.d_inner // self.ngroups,
                **factory_kwargs,
            )

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def forward(
        self,
        u: torch.Tensor,
        seqlen=None,
        seq_idx: Optional[torch.Tensor] = None,
        cu_seqlens=None,
        inference_params=None,
    ) -> torch.Tensor:
        zxbcdt = self.in_proj(u)  # (B, L, d_in_proj)
        d_mlp = 0
        z, xBC, dt = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads],
            dim=-1,
        )

        # Causal depthwise conv1d + SiLU (respecting seq_idx boundaries)
        xBC = self.act(
            _causal_depthwise_conv1d_with_seq_idx(
                xBC, self.conv1d.weight, self.conv1d.bias, seq_idx=seq_idx
            )
        )
        x, B_ssm, C_ssm = torch.split(
            xBC,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        dt = F.softplus(dt.float() + self.dt_bias.float())
        if self.dt_limit != (0.0, float("inf")):
            dt = dt.clamp(min=self.dt_limit[0], max=self.dt_limit[1])
        A = -torch.exp(self.A_log.float())

        y = ssd_chunked_scan(
            rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
            dt,
            A,
            rearrange(B_ssm, "b l (g n) -> b l g n", g=self.ngroups),
            rearrange(C_ssm, "b l (g n) -> b l g n", g=self.ngroups),
            chunk_size=self.chunk_size,
            D_skip=self.D,
            seq_idx=seq_idx,
        )
        y = rearrange(y, "b l h p -> b l (h p)")

        if self.rmsnorm:
            y = self.norm(y, z)
        else:
            y = y * self.act(z)

        return self.out_proj(y)
