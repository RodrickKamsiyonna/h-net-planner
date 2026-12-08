"""
H-Net Planner: 2-Stage Hierarchical Predictive Tokenizer with SIGReg (arXiv:2511.08544).

Architecture (context-free encoder targets -> no temporal oscillator/shortcut):
  1. Stage 1 Byte Encoder: encodes each byte x_t independently into z^(1)_t (d=512).
     SIGReg is applied directly on z^(1).
  2. Stage 1 Mamba-2 + Predictor: Mamba processes z^(1) in packed mode (cu_seqlens/seq_idx)
     to produce causal context h^(1), and Predictor(h^(1)_{t-1}) predicts the NEXT byte's
     encoder representation z^(1)_t via MSE.
  3. Stage 1 Boundary Detection: position t starts a new section iff MSE_t >= mean(MSE)
     (plus sequence starts are always boundaries).
  4. Position-Aware Intra-Boundary Combiner + Stage 2 Encoder:
     Combines ONLY the Stage-1 encoder outputs z^(1) strictly within each boundary [s, e]
     using dual start/end Rotary Positional Binding (RoPE) + nonlinear SwiGLU + learned
     segment attention & scaled-sum pooling, then encodes to z^(2)_k (d=768).
     SIGReg is applied directly on z^(2).
  5. Stage 2 Mamba-2 + Predictor: Mamba processes packed variable-length z^(2) sequences
     (with next_cu_seqlens / seq_idx, matching H-Net) to produce h^(2), and
     Predictor(h^(2)_{k-1}) predicts the NEXT section's encoder representation z^(2)_k
     via MSE, producing Stage 2 boundaries.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnet.models.config_planner import HNetPlannerConfig
from hnet.modules.block import create_block
from hnet.modules.mlp import SwiGLU
from hnet.modules.rmsnorm import RMSNorm
from hnet.modules.sigreg import SIGReg
from hnet.modules.utils import get_seq_idx


@dataclass
class StageOutput:
    encoder_states: torch.Tensor       # (T, D) context-free encoder representations z
    mamba_states: torch.Tensor         # (T, D) causal Mamba hidden states h
    cu_seqlens: torch.Tensor           # (B + 1,)
    max_seqlen: int
    mse_loss: torch.Tensor             # scalar (fp32)
    sigreg_loss: torch.Tensor          # scalar (fp32)
    total_loss: torch.Tensor           # scalar (fp32)
    token_mse: torch.Tensor            # (T,) detached fp32 per-token MSE (0 at seq starts)
    boundary_mask: torch.Tensor        # (T,) bool (True where new section starts)
    boundary_rate: torch.Tensor        # scalar float
    z_std: torch.Tensor                # scalar float (SIGReg target diagnostic on encoder output z)
    z_norm: torch.Tensor               # scalar float (mean L2 norm of z)
    cos_sim_adj: torch.Tensor          # scalar float (mean cosine sim between z_t and z_{t-1})


@dataclass
class HNetPlannerOutput:
    total_loss: torch.Tensor
    stage1: StageOutput
    stage2: StageOutput


class ByteMLPEncoder(nn.Module):
    """Encodes each byte ID independently into a d_model vector (embedding + residual MLP)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        mult: int = 2,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)
        self.norm = RMSNorm(d_model, eps=1e-5, **factory_kwargs)
        self.mlp = SwiGLU(
            d_model,
            d_intermediate=d_model * mult,
            bias=False,
            multiple_of=64,
            **factory_kwargs,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        return x + self.mlp(self.norm(x))


class NextTokenPredictor(nn.Module):
    """Predicts next token's encoder representation z_t from causal Mamba state h_{t-1}."""

    def __init__(
        self,
        d_model: int,
        mult: int = 1,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        d_hidden = d_model * mult
        self.norm = RMSNorm(d_model, eps=1e-5, **factory_kwargs)
        self.fc1 = nn.Linear(d_model, d_hidden, bias=True, **factory_kwargs)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hidden, d_model, bias=True, **factory_kwargs)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(h))))


class MambaBackbone(nn.Module):
    """
    Stack of Mamba-2 blocks operating in H-Net's packed mode `(T, D)` with `cu_seqlens`
    and `seq_idx`, matching `hnet.modules.isotropic.Isotropic` for Mamba-only stages.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        ssm_cfg: dict,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.n_layers = n_layers
        self.layers = nn.ModuleList(
            [
                create_block(
                    arch="m",
                    d_model=d_model,
                    d_intermediate=0,
                    ssm_cfg=ssm_cfg,
                    attn_cfg={},
                    layer_idx=i,
                    residual_in_fp32=True,
                    **factory_kwargs,
                )
                for i in range(n_layers)
            ]
        )
        self.rmsnorm = RMSNorm(d_model, eps=1e-5, **factory_kwargs)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        seq_idx = get_seq_idx(cu_seqlens, device=hidden_states.device)
        mixer_kwargs = {"seq_idx": seq_idx}

        # Mamba expects (1, T, D) in packed mode
        h = hidden_states.unsqueeze(0)
        residual = None
        for layer in self.layers:
            h, residual = layer(h, residual, mixer_kwargs=mixer_kwargs)

        h = self.rmsnorm(h, residual=residual, prenorm=False, residual_in_fp32=True)
        return h.squeeze(0)


def _apply_rotary_1d(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """
    Applies 1D Rotary Positional Embedding (RoPE) to x of shape (T, D_half) using
    integer positions (T,) and inverse frequencies (D_half // 2,).
    """
    angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # (T, D_half // 2)
    cos = torch.cos(angles).to(x.dtype)
    sin = torch.sin(angles).to(x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class PositionAwareBoundaryEncoder(nn.Module):
    """
    Combines all Stage-1 ENCODER outputs z^(1) strictly within each detected boundary
    [s, e] into a single Stage-2 token representation z^(2) while preserving exact
    token order and length information:

      1. Compute within-section forward position `rel_pos` (0, 1, ..., L-1) and
         reverse position `rev_pos` (L-1, ..., 1, 0) for every token.
      2. Bind positions multiplicatively via dual RoPE (forward RoPE on first half
         of channels, reverse RoPE on second half) so order ("cat" vs "act") and
         prefix/suffix positions are preserved with zero cross-boundary leakage.
      3. Apply a per-token nonlinear SwiGLU mixer so position-bound features interact
         nonlinearly before aggregation.
      4. Aggregate tokens within each boundary via BOTH learned segment attention
         pooling AND length-scaled sum pooling (`sum / sqrt(len)`), preserving
         token-count distinctions ("a" vs "aa").
      5. Project (2 * d_in -> d_out) and apply a residual Stage-2 Encoder MLP.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        encoder_mult: int = 2,
        rope_base: float = 10000.0,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        assert d_in % 4 == 0, f"d_in ({d_in}) must be divisible by 4 for dual RoPE"
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_in = d_in
        self.d_out = d_out

        # Inverse frequencies for dual RoPE (each half has d_in // 2 dims -> d_in // 4 pairs)
        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, d_in // 2, 2, device=device, dtype=torch.float32) / (d_in // 2))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Per-token position-bound nonlinear feature mixer (strictly per-token, zero cross-boundary leakage)
        self.pre_norm = RMSNorm(d_in, eps=1e-5, **factory_kwargs)
        self.token_mlp = SwiGLU(
            d_in,
            d_intermediate=d_in * 2,
            bias=False,
            multiple_of=64,
            **factory_kwargs,
        )

        # Learned attention-pooling scorer within each boundary
        self.attn_score = nn.Linear(d_in, 1, bias=True, **factory_kwargs)

        # Combine [attn_pool, scaled_sum_pool] -> Stage-2 dimension + Stage-2 Encoder MLP
        self.combine_proj = nn.Linear(2 * d_in, d_out, bias=True, **factory_kwargs)
        self.enc_norm = RMSNorm(d_out, eps=1e-5, **factory_kwargs)
        self.enc_mlp = SwiGLU(
            d_out,
            d_intermediate=d_out * encoder_mult,
            bias=False,
            multiple_of=64,
            **factory_kwargs,
        )

    def forward(
        self,
        z_in: torch.Tensor,
        boundary_mask: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """
        Args:
            z_in: (T, d_in) packed Stage-1 encoder representations (NOT Mamba states).
            boundary_mask: (T,) bool mask; True at start of every section (and every sequence start).
            cu_seqlens: (B + 1,) int/long cumulative sequence lengths.

        Returns:
            z_out: (T_next, d_out) packed Stage-2 encoder representations.
            next_cu_seqlens: (B + 1,) cumulative sequence lengths after combining.
            next_max_seqlen: int maximum section count in the batch.
        """
        T, D = z_in.shape
        device = z_in.device

        # Map each token to its section ID in [0, T_next - 1]
        section_id = boundary_mask.cumsum(dim=0) - 1  # (T,)
        section_starts = torch.nonzero(boundary_mask, as_tuple=False).squeeze(-1)  # (T_next,)
        T_next = int(section_starts.shape[0])

        # Compute section lengths and next_cu_seqlens (exact H-Net packed convention)
        section_ends = torch.cat(
            [section_starts[1:], torch.tensor([T], device=device, dtype=torch.long)],
            dim=0,
        )
        section_lens = section_ends - section_starts  # (T_next,) >= 1

        next_cu_seqlens = F.pad(
            boundary_mask.cumsum(dim=0)[cu_seqlens[1:] - 1],
            (1, 0),
        )
        next_max_seqlen = int((next_cu_seqlens[1:] - next_cu_seqlens[:-1]).max().item())

        # Within-section forward & reverse positions (strictly local to each boundary)
        token_idx = torch.arange(T, device=device, dtype=torch.long)
        rel_pos = token_idx - section_starts[section_id]                      # 0, 1, ..., L_k - 1
        rev_pos = (section_lens[section_id] - 1) - rel_pos                    # L_k - 1, ..., 1, 0

        # Dual RoPE position binding on z_in
        inv_freq = self.inv_freq.to(device=device)
        z_fwd, z_bwd = z_in.chunk(2, dim=-1)
        z_pos = torch.cat(
            [
                _apply_rotary_1d(z_fwd, rel_pos, inv_freq),
                _apply_rotary_1d(z_bwd, rev_pos, inv_freq),
            ],
            dim=-1,
        )

        # Nonlinear per-token transform so order-bound features mix before pooling
        u = z_pos + self.token_mlp(self.pre_norm(z_pos))  # (T, D)

        # Numerically stable segment attention pooling in fp32 (out-of-place index_add for autograd)
        scores = self.attn_score(u).squeeze(-1).float()  # (T,)
        sec_max = torch.full((T_next,), -1e9, device=device, dtype=torch.float32)
        sec_max.scatter_reduce_(0, section_id, scores.detach(), reduce="amax", include_self=True)
        exp_scores = torch.exp(scores - sec_max[section_id])
        sec_sum_exp = torch.zeros(T_next, device=device, dtype=torch.float32).index_add(
            0, section_id, exp_scores
        )
        attn_weights = exp_scores / sec_sum_exp[section_id].clamp(min=1e-8)

        u_fp32 = u.float()
        attn_pool = torch.zeros(T_next, D, device=device, dtype=torch.float32).index_add(
            0, section_id, u_fp32 * attn_weights.unsqueeze(-1)
        )
        sum_pool = torch.zeros(T_next, D, device=device, dtype=torch.float32).index_add(
            0, section_id, u_fp32
        )
        scaled_sum_pool = sum_pool / section_lens.float().clamp(min=1.0).sqrt().unsqueeze(-1)

        # Combine pooled features and run Stage-2 Encoder MLP
        combined = torch.cat([attn_pool, scaled_sum_pool], dim=-1).to(z_in.dtype)  # (T_next, 2 * D)
        proj = self.combine_proj(combined)
        z_out = proj + self.enc_mlp(self.enc_norm(proj))

        return z_out, next_cu_seqlens, next_max_seqlen


class HNetPlannerStage(nn.Module):
    """
    One hierarchical JEPA stage:
      - Applies SIGReg on the context-free encoder representations `z`.
      - Runs Mamba-2 on `z` to produce causal context `h`.
      - Predicts the NEXT token's encoder representation `z_t` from `h_{t-1}` via MSE.
      - Marks a boundary at `t` iff per-token MSE `e_t >= mean(e)` (plus sequence starts).
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        ssm_cfg: dict,
        predictor_mult: int = 1,
        sigreg_slices: int = 256,
        sigreg_points: int = 17,
        sigreg_t_max: float = 3.0,
        sigreg_scale_by_n: bool = False,
        sigreg_slice_chunk_size: int = 128,
        sigreg_weight: float = 5.0,
        detach_targets: bool = False,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.sigreg_weight = sigreg_weight
        self.detach_targets = detach_targets

        self.backbone = MambaBackbone(
            d_model=d_model,
            n_layers=n_layers,
            ssm_cfg=ssm_cfg,
            **factory_kwargs,
        )
        self.predictor = NextTokenPredictor(
            d_model=d_model,
            mult=predictor_mult,
            **factory_kwargs,
        )
        self.sigreg = SIGReg(
            num_slices=sigreg_slices,
            num_points=sigreg_points,
            t_max=sigreg_t_max,
            scale_by_n=sigreg_scale_by_n,
            slice_chunk_size=sigreg_slice_chunk_size,
        )

    def forward(
        self,
        z: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> StageOutput:
        T, D = z.shape
        device = z.device

        # SIGReg applied on the ENCODER representations z (prevents representation collapse)
        sigreg_loss = self.sigreg(z)

        # Causal Mamba processes z -> hidden states h
        h = self.backbone(z, cu_seqlens=cu_seqlens)  # (T, D)

        # Sequence starts have no previous token in the same sequence; all other tokens
        # across all sequences in the batch are predicted from h_{t-1} against z_t.
        is_seq_start = torch.zeros(T, dtype=torch.bool, device=device)
        is_seq_start[cu_seqlens[:-1]] = True
        valid_mask = ~is_seq_start
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)

        token_mse = torch.zeros(T, device=device, dtype=torch.float32)
        boundary_mask = is_seq_start.clone()

        if valid_idx.numel() > 0:
            h_prev = h[valid_idx - 1]
            z_target = z[valid_idx].detach() if self.detach_targets else z[valid_idx]
            pred_z = self.predictor(h_prev)

            # Per-token MSE predicting next encoder representation z_t (in fp32 for T4 stability)
            per_token_mse = (pred_z.float() - z_target.float()).square().mean(dim=-1)
            mse_loss = per_token_mse.mean()

            # Boundary detection: e_t >= average token MSE -> boundary, else no boundary
            threshold = mse_loss.detach()
            per_token_mse_det = per_token_mse.detach()
            token_mse[valid_idx] = per_token_mse_det
            boundary_mask[valid_idx] = per_token_mse_det >= threshold

            with torch.no_grad():
                z_f = z.float()
                z_std = z_f.std()
                z_norm = z_f.norm(dim=-1).mean()
                cos_sim_adj = F.cosine_similarity(
                    z[valid_idx].float(), z[valid_idx - 1].float(), dim=-1
                ).mean()
        else:
            # Degenerate case where every sequence has length 1:
            # keep predictor & backbone in graph so DDP never sees unused params.
            dummy_pred = self.predictor(h)
            mse_loss = (dummy_pred.float().sum() + h.float().sum()) * 0.0
            with torch.no_grad():
                z_f = z.float()
                z_std = z_f.std() if T > 1 else torch.zeros((), device=device, dtype=torch.float32)
                z_norm = z_f.norm(dim=-1).mean()
            cos_sim_adj = torch.zeros((), device=device, dtype=torch.float32)

        total_loss = mse_loss + self.sigreg_weight * sigreg_loss
        boundary_rate = boundary_mask.float().mean().detach()

        return StageOutput(
            encoder_states=z,
            mamba_states=h,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            mse_loss=mse_loss,
            sigreg_loss=sigreg_loss,
            total_loss=total_loss,
            token_mse=token_mse,
            boundary_mask=boundary_mask,
            boundary_rate=boundary_rate,
            z_std=z_std,
            z_norm=z_norm,
            cos_sim_adj=cos_sim_adj,
        )


class HNetPlanner(nn.Module):
    """
    2-stage H-Net-inspired hierarchical JEPA predictive tokenizer.
    """

    def __init__(
        self,
        config: HNetPlannerConfig,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        factory_kwargs = {"device": device, "dtype": dtype}

        d1, d2 = config.d_model
        n1, n2 = config.n_layers
        ssm_dict = {
            "d_conv": config.ssm_cfg.d_conv,
            "expand": config.ssm_cfg.expand,
            "d_state": config.ssm_cfg.d_state,
            "headdim": config.ssm_cfg.headdim,
            "chunk_size": config.ssm_cfg.chunk_size,
            "use_mamba_ssm": config.ssm_cfg.use_mamba_ssm,
        }

        # Stage 1: Byte Encoder -> SIGReg(z_1) -> Mamba-2 -> Predictor(h_1 -> next z_1)
        self.byte_encoder = ByteMLPEncoder(
            vocab_size=config.vocab_size,
            d_model=d1,
            mult=config.byte_encoder_mult,
            **factory_kwargs,
        )
        self.stage1 = HNetPlannerStage(
            d_model=d1,
            n_layers=n1,
            ssm_cfg=ssm_dict,
            predictor_mult=config.predictor_mult,
            sigreg_slices=config.sigreg_slices,
            sigreg_points=config.sigreg_points,
            sigreg_t_max=config.sigreg_t_max,
            sigreg_scale_by_n=config.sigreg_scale_by_n,
            sigreg_slice_chunk_size=config.sigreg_slice_chunk_size,
            sigreg_weight=config.sigreg_weight_stage1,
            detach_targets=config.detach_targets,
            **factory_kwargs,
        )

        # Position-aware intra-boundary combiner + Stage-2 Encoder (combines z_1, NOT h_1!)
        self.stage2_encoder = PositionAwareBoundaryEncoder(
            d_in=d1,
            d_out=d2,
            encoder_mult=config.stage2_encoder_mult,
            **factory_kwargs,
        )

        # Stage 2: SIGReg(z_2) -> Mamba-2 -> Predictor(h_2 -> next z_2)
        self.stage2 = HNetPlannerStage(
            d_model=d2,
            n_layers=n2,
            ssm_cfg=ssm_dict,
            predictor_mult=config.predictor_mult,
            sigreg_slices=config.sigreg_slices,
            sigreg_points=config.sigreg_points,
            sigreg_t_max=config.sigreg_t_max,
            sigreg_scale_by_n=config.sigreg_scale_by_n,
            sigreg_slice_chunk_size=config.sigreg_slice_chunk_size,
            sigreg_weight=config.sigreg_weight_stage2,
            detach_targets=config.detach_targets,
            **factory_kwargs,
        )

        self.init_weights()

    def init_weights(self, initializer_range: float = 0.02) -> None:
        nn.init.normal_(self.byte_encoder.embedding.weight, mean=0.0, std=1.0)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if getattr(m.weight, "_no_reinit", False):
                    continue
                if "out_proj" in name or "fc2" in name:
                    n_res = max(1, sum(self.config.n_layers))
                    nn.init.normal_(m.weight, mean=0.0, std=initializer_range / (n_res ** 0.5))
                else:
                    nn.init.normal_(m.weight, mean=0.0, std=initializer_range)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def mamba_backend(self) -> str:
        return self.stage1.backbone.layers[0].mixer.backend

    def forward(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> HNetPlannerOutput:
        """
        Args:
            input_ids: Either (B, L) byte IDs (0..255), or packed (T,) byte IDs when
                `cu_seqlens` is explicitly passed.
            cu_seqlens: Optional (B + 1,) cumulative lengths for packed 1D input_ids.
        """
        if input_ids.dim() == 2:
            B, L = input_ids.shape
            z1 = self.byte_encoder(input_ids).reshape(B * L, -1)
            cu_seqlens = torch.arange(B + 1, device=input_ids.device, dtype=torch.long) * L
            max_seqlen = L
        elif input_ids.dim() == 1:
            assert cu_seqlens is not None, "cu_seqlens required for 1D packed input_ids"
            z1 = self.byte_encoder(input_ids)
            cu_seqlens = cu_seqlens.to(device=input_ids.device, dtype=torch.long)
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        else:
            raise ValueError(f"Expected 1D or 2D input_ids, got shape {input_ids.shape}")

        # Stage 1: SIGReg(z1) + Mamba(z1) -> predict next z1 + MSE-threshold boundaries
        stage1_out = self.stage1(z1, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)

        # Combine Stage-1 ENCODER outputs z1 strictly within each boundary -> Stage-2 Encoder -> z2
        z1_for_stage2 = z1.detach() if self.config.detach_between_stages else z1
        z2, stage2_cu_seqlens, stage2_max_seqlen = self.stage2_encoder(
            z1_for_stage2,
            stage1_out.boundary_mask,
            cu_seqlens=cu_seqlens,
        )

        # Stage 2: SIGReg(z2) + Mamba(z2) -> predict next z2 + Stage-2 boundaries
        stage2_out = self.stage2(
            z2,
            cu_seqlens=stage2_cu_seqlens,
            max_seqlen=stage2_max_seqlen,
        )

        total_loss = stage1_out.total_loss + self.config.stage2_loss_weight * stage2_out.total_loss

        return HNetPlannerOutput(
            total_loss=total_loss,
            stage1=stage1_out,
            stage2=stage2_out,
        )
