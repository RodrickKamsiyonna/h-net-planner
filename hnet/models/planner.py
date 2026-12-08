"""
H-Net Planner: 2-Stage Predictive Tokenizer with SIGReg (arXiv:2511.08544).

Architecture:
  1. ByteMLPEncoder: encodes each raw byte (0..255) into a d_model[0] (512) vector.
  2. Stage 1 Mamba-2 stack (packed mode with cu_seqlens / seq_idx): produces h^(1)_t.
  3. Stage 1 Predictor: predicts next representation h^(1)_t directly from h^(1)_{t-1} via MSE.
     SIGReg is applied directly on h^(1) to prevent representation collapse.
  4. Boundary Detection: position t starts a new section if MSE_t >= mean(MSE)
     (and always at the first token of each sequence).
  5. DeltaHPoolLayer: pools each section [s, e] as the change in h across the section:
         h_section = h^(1)_e - h^(1)_{s-1}
     (with h^(1)_{-1} = 0 for the first section of a sequence) and packs the resulting
     variable-length section sequences via `cu_seqlens` just like H-Net.
  6. Projection (512 -> 768) -> Stage 2 Mamba-2 stack -> Stage 2 Predictor (predicts h^(2)_k
     directly from h^(2)_{k-1}) + SIGReg on h^(2) + Stage 2 boundary detection.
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
    hidden_states: torch.Tensor        # (T, D)
    cu_seqlens: torch.Tensor           # (B + 1,)
    max_seqlen: int
    mse_loss: torch.Tensor             # scalar (fp32)
    sigreg_loss: torch.Tensor          # scalar (fp32)
    anchor_loss: torch.Tensor          # scalar (fp32, 0 when anchor_weight == 0)
    total_loss: torch.Tensor           # scalar (fp32)
    token_mse: torch.Tensor            # (T,) detached fp32 per-token MSE (0 at seq starts)
    boundary_mask: torch.Tensor        # (T,) bool (True where new section starts)
    boundary_rate: torch.Tensor        # scalar float
    h_std: torch.Tensor                # scalar float (SIGReg target diagnostic, ~1.0)
    h_norm: torch.Tensor               # scalar float (mean L2 norm of h)
    delta_h_std: torch.Tensor          # scalar float (std of h_t - h_{t-1}, slow-drift diagnostic)
    delta_h_norm: torch.Tensor         # scalar float (mean L2 norm of h_t - h_{t-1})
    cos_sim_adj: torch.Tensor          # scalar float (mean cosine sim between h_t and h_{t-1})


@dataclass
class HNetPlannerOutput:
    total_loss: torch.Tensor
    stage1: StageOutput
    stage2: StageOutput


class ByteMLPEncoder(nn.Module):
    """Encodes each byte ID into a d_model vector using an embedding + residual MLP."""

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


class NextStatePredictor(nn.Module):
    """Predicts next-step representation h_t directly from h_{t-1}."""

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


# Backwards-compatible alias
DeltaHPredictor = NextStatePredictor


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
        """
        Args:
            hidden_states: Packed tensor of shape (T, D).
            cu_seqlens: Cumulative sequence lengths of shape (B + 1,).
        Returns:
            Packed tensor of shape (T, D).
        """
        seq_idx = get_seq_idx(cu_seqlens, device=hidden_states.device)
        mixer_kwargs = {"seq_idx": seq_idx}

        # Mamba expects (1, T, D) in packed mode
        h = hidden_states.unsqueeze(0)
        residual = None
        for layer in self.layers:
            h, residual = layer(h, residual, mixer_kwargs=mixer_kwargs)

        h = self.rmsnorm(h, residual=residual, prenorm=False, residual_in_fp32=True)
        return h.squeeze(0)


class DeltaHPoolLayer(nn.Module):
    """
    Pools each detected section [s, e] as the telescoping Mamba hidden-state difference:
        h_section = h[e] - h[s - 1]
    where s is the start token of the section, e is the end token of the section, and
    h[-1] = 0 for the first section of each sequence.

    Handles variable post-pooling sequence lengths across the batch using H-Net's
    packed `cu_seqlens` representation.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        boundary_mask: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """
        Args:
            hidden_states: (T, D) packed Mamba outputs.
            boundary_mask: (T,) bool mask; True at start of every section (and every sequence start).
            cu_seqlens: (B + 1,) int/long cumulative sequence lengths.

        Returns:
            pooled_delta_h: (T_next, D) pooled section representations.
            next_cu_seqlens: (B + 1,) cumulative sequence lengths after pooling.
            next_max_seqlen: int maximum section count in the batch.
        """
        T = hidden_states.shape[0]
        device = hidden_states.device

        # A section ends at t iff (t + 1) starts a new section (or a new sequence), or t == T - 1.
        # Because boundary_mask[cu_seqlens[1:-1]] is guaranteed True, the last token of every
        # sequence is automatically marked as a section end.
        end_mask = torch.zeros(T, dtype=torch.bool, device=device)
        if T > 1:
            end_mask[:-1] = boundary_mask[1:]
        end_mask[-1] = True

        h_ends = hidden_states[end_mask]  # (T_next, D)
        next_cu_seqlens = F.pad(
            end_mask.cumsum(dim=0)[cu_seqlens[1:] - 1],
            (1, 0),
        )
        next_max_seqlen = int((next_cu_seqlens[1:] - next_cu_seqlens[:-1]).max().item())

        # Byte just before start byte of section k is the end byte of section (k - 1),
        # except for the first section of each sequence where it is zeros.
        T_next = h_ends.shape[0]
        if T_next > 1:
            h_prev_shifted = torch.cat([torch.zeros_like(h_ends[:1]), h_ends[:-1]], dim=0)
        else:
            h_prev_shifted = torch.zeros_like(h_ends)

        next_is_seq_start = torch.zeros(T_next, dtype=torch.bool, device=device)
        next_is_seq_start[next_cu_seqlens[:-1]] = True

        h_prev = torch.where(
            next_is_seq_start.unsqueeze(-1),
            torch.zeros_like(h_prev_shifted),
            h_prev_shifted,
        )
        pooled_delta_h = h_ends - h_prev

        return pooled_delta_h, next_cu_seqlens, next_max_seqlen


class HNetPlannerStage(nn.Module):
    """
    One hierarchical stage:
      Mamba-2 backbone -> Predictor(h_{t-1}) predicts h_t directly (MSE)
      -> SIGReg applied on h -> MSE-threshold boundary detection.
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
        sigreg_weight: float = 1.0,
        anchor_weight: float = 0.0,
        anchor_vocab_size: Optional[int] = None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.sigreg_weight = sigreg_weight
        self.anchor_weight = anchor_weight
        self.anchor_vocab_size = anchor_vocab_size

        self.backbone = MambaBackbone(
            d_model=d_model,
            n_layers=n_layers,
            ssm_cfg=ssm_cfg,
            **factory_kwargs,
        )
        self.predictor = NextStatePredictor(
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

        # Optional linear current-token anchor (only instantiated when anchor_weight > 0
        # so DDP has zero unused parameters when disabled).
        if anchor_weight > 0.0:
            if anchor_vocab_size is not None:
                self.anchor_head = nn.Linear(d_model, anchor_vocab_size, bias=True, **factory_kwargs)
            else:
                self.anchor_head = nn.Linear(d_model, d_model, bias=True, **factory_kwargs)
        else:
            self.anchor_head = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        anchor_target: Optional[torch.Tensor] = None,
    ) -> StageOutput:
        h = self.backbone(hidden_states, cu_seqlens=cu_seqlens)  # (T, D)
        T, D = h.shape
        device = h.device

        # SIGReg applied directly on Mamba representations h to prevent collapse
        sigreg_loss = self.sigreg(h)

        # Sequence starts have no previous token in the same sequence; all other tokens
        # across all sequences in the batch are included in MSE(pred(h_{t-1}), h_t).
        is_seq_start = torch.zeros(T, dtype=torch.bool, device=device)
        is_seq_start[cu_seqlens[:-1]] = True
        valid_mask = ~is_seq_start
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)

        token_mse = torch.zeros(T, device=device, dtype=torch.float32)
        boundary_mask = is_seq_start.clone()

        if valid_idx.numel() > 0:
            h_prev = h[valid_idx - 1]
            h_curr = h[valid_idx]
            pred_h = self.predictor(h_prev)

            # Per-token MSE predicting h_t directly from h_{t-1} (in fp32 for T4 stability)
            per_token_mse = (pred_h.float() - h_curr.float()).square().mean(dim=-1)
            mse_loss = per_token_mse.mean()

            # Boundary detection: e_t >= average token MSE -> boundary, else no boundary
            threshold = mse_loss.detach()
            per_token_mse_det = per_token_mse.detach()
            token_mse[valid_idx] = per_token_mse_det
            boundary_mask[valid_idx] = per_token_mse_det >= threshold

            with torch.no_grad():
                h_f = h.float()
                h_std = h_f.std()
                h_norm = h_f.norm(dim=-1).mean()
                delta_h_f = (h_curr - h_prev).float()
                delta_h_std = delta_h_f.std()
                delta_h_norm = delta_h_f.norm(dim=-1).mean()
                cos_sim_adj = F.cosine_similarity(h_curr.float(), h_prev.float(), dim=-1).mean()
        else:
            # Degenerate case where every sequence in the batch has length 1:
            # keep predictor connected to loss graph so DDP never sees unused params.
            dummy_pred = self.predictor(h)
            mse_loss = (dummy_pred.float().sum() + h.float().sum()) * 0.0
            with torch.no_grad():
                h_f = h.float()
                h_std = h_f.std() if T > 1 else torch.zeros((), device=device, dtype=torch.float32)
                h_norm = h_f.norm(dim=-1).mean()
            delta_h_std = torch.zeros((), device=device, dtype=torch.float32)
            delta_h_norm = torch.zeros((), device=device, dtype=torch.float32)
            cos_sim_adj = torch.zeros((), device=device, dtype=torch.float32)

        # Optional current-token anchor to prevent input-ignoring / slow-drift shortcuts
        if self.anchor_head is not None and anchor_target is not None:
            if self.anchor_vocab_size is not None:
                logits = self.anchor_head(h).float()
                anchor_loss = F.cross_entropy(logits, anchor_target.long())
            else:
                recon = self.anchor_head(h).float()
                anchor_loss = (recon - anchor_target.detach().float()).square().mean()
        else:
            anchor_loss = torch.zeros((), device=device, dtype=torch.float32)

        total_loss = (
            mse_loss
            + self.sigreg_weight * sigreg_loss
            + self.anchor_weight * anchor_loss
        )
        boundary_rate = boundary_mask.float().mean().detach()

        return StageOutput(
            hidden_states=h,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            mse_loss=mse_loss,
            sigreg_loss=sigreg_loss,
            anchor_loss=anchor_loss,
            total_loss=total_loss,
            token_mse=token_mse,
            boundary_mask=boundary_mask,
            boundary_rate=boundary_rate,
            h_std=h_std,
            h_norm=h_norm,
            delta_h_std=delta_h_std,
            delta_h_norm=delta_h_norm,
            cos_sim_adj=cos_sim_adj,
        )


class HNetPlanner(nn.Module):
    """
    2-stage H-Net-inspired predictive tokenizer.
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

        # Stage 1: Byte MLP Encoder -> Mamba-2 -> Predictor (h_t) + SIGReg (h)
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
            anchor_weight=config.anchor_weight,
            anchor_vocab_size=config.vocab_size,
            **factory_kwargs,
        )

        # Delta-H Pooling across detected word sections + Stage 2 Projection (d1 -> d2)
        self.pool_layer = DeltaHPoolLayer()
        self.stage2_proj = nn.Linear(d1, d2, bias=True, **factory_kwargs)

        # Stage 2: Mamba-2 -> Predictor (h_k) + SIGReg (h)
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
            anchor_weight=config.anchor_weight,
            anchor_vocab_size=None,
            **factory_kwargs,
        )

        self.init_weights()

    def init_weights(self, initializer_range: float = 0.02) -> None:
        nn.init.normal_(self.byte_encoder.embedding.weight, mean=0.0, std=0.5)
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
            flat_ids = input_ids.reshape(B * L)
            x = self.byte_encoder(input_ids).reshape(B * L, -1)
            cu_seqlens = torch.arange(B + 1, device=input_ids.device, dtype=torch.long) * L
            max_seqlen = L
        elif input_ids.dim() == 1:
            assert cu_seqlens is not None, "cu_seqlens required for 1D packed input_ids"
            flat_ids = input_ids
            x = self.byte_encoder(input_ids)
            cu_seqlens = cu_seqlens.to(device=input_ids.device, dtype=torch.long)
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        else:
            raise ValueError(f"Expected 1D or 2D input_ids, got shape {input_ids.shape}")

        # Stage 1: Byte-level Mamba + Direct h_t MSE + SIGReg(h) + Boundary Detection
        stage1_out = self.stage1(
            x,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            anchor_target=flat_ids,
        )

        # Delta-H Pooling across detected Stage 1 sections -> variable-length packed sequences
        pooled_delta_h, stage2_cu_seqlens, stage2_max_seqlen = self.pool_layer(
            stage1_out.hidden_states,
            stage1_out.boundary_mask,
            cu_seqlens=cu_seqlens,
        )

        # Project Stage 1 pooled word deltas to Stage 2 dimension (512 -> 768)
        stage2_in = pooled_delta_h.detach() if self.config.detach_between_stages else pooled_delta_h
        stage2_in = self.stage2_proj(stage2_in)

        # Stage 2: Section-level Mamba + Direct h_k MSE + SIGReg(h) + Stage 2 Boundaries
        stage2_out = self.stage2(
            stage2_in,
            cu_seqlens=stage2_cu_seqlens,
            max_seqlen=stage2_max_seqlen,
            anchor_target=stage2_in,
        )

        total_loss = stage1_out.total_loss + self.config.stage2_loss_weight * stage2_out.total_loss

        return HNetPlannerOutput(
            total_loss=total_loss,
            stage1=stage1_out,
            stage2=stage2_out,
        )
