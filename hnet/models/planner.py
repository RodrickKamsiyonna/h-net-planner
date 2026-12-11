"""
H-Net Visual World Model Planner.

Architecture:
  1. Character Image Encoder (`CharImageEncoder`):
     Encodes each rendered character image `(3, H, W)` independently into a latent
     representation `z_t in R^{d_enc}`.
  2. SIGReg (`arXiv:2511.08544`):
     Applied directly to encoder representations `z` to enforce an isotropic standard
     Gaussian distribution `N(0, I)` and prevent representation collapse without
     stop-gradients or EMA target encoders.
  3. Variational Latent Action Encoder (`LatentActionEncoder`):
     Takes consecutive character representations `(z_t, z_{t+1})` and predicts `(mu_t, std_t)`
     of a 128-dim latent action `a_t ~ N(mu_t, std_t^2)`. Minimizes analytical KL divergence
     `D_KL(q(a_t | z_t, z_{t+1}) || N(0, I))`.
  4. Action Concatenation + H-Net Chunker / Compressor (`HNet`):
     Concatenates `[z_t; a_t]` before sending the sequence into H-Net's hierarchical
     encoder -> dynamic chunker/compressor -> main network -> dechunker -> decoder.
  5. Next-State Representation Predictor (`NextStatePredictor`):
     Predicts the next character's encoder representation `z_{t+1}` using MSE loss.
  6. Gradient-Based Planning (`plan_to_goal`):
     Given an encoded prompt and an encoded goal sequence (in the same font/style),
     autoregessively rolls out a horizon of latent states, optimizes the horizon's latent
     action variables to minimize goal MSE, and decodes intermediate/goal states via
     nearest-neighbor lookup against all 95 ASCII characters encoded in that exact font/style.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnet.models.char_encoder import ResNet18CharEncoder
from hnet.models.config_planner import HNetWorldModelConfig
from hnet.models.hnet import HNet
from hnet.modules.block import Mamba2Wrapper
from hnet.modules.dc import RoutingModuleOutput
from hnet.modules.rmsnorm import RMSNorm
from hnet.modules.sigreg import SIGReg
from hnet.utils.char_render import ids_to_text, normalize_image_batch


def _load_balancing_loss(router_output: RoutingModuleOutput, N: float) -> torch.Tensor:
    """H-Net dynamic chunking ratio / load-balancing loss."""
    tokenized_prob = router_output.boundary_prob[..., -1].float()
    boundary_mask = router_output.boundary_mask
    true_ratio = boundary_mask.float().mean()
    average_prob = tokenized_prob.mean()
    return (
        (1.0 - true_ratio) * (1.0 - average_prob)
        + true_ratio * average_prob * (N - 1.0)
    ) * (N / (N - 1.0))


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


@dataclass
class WorldModelOutput:
    total_loss: torch.Tensor
    mse_loss: torch.Tensor
    sigreg_loss: torch.Tensor
    kl_loss: torch.Tensor            # scalar KL loss used in optimization (nats)
    kl_nats_raw: torch.Tensor        # raw analytical KL in nats (sum over d_action)
    kl_per_dim: torch.Tensor         # mean analytical KL per action dim
    ratio_loss: torch.Tensor         # H-Net load-balancing ratio loss
    effective_kl_weight: float
    pred_z_next: torch.Tensor        # (B, L - 1, d_enc)
    z_all: torch.Tensor              # (B, L, d_enc)
    actions: torch.Tensor            # (B, L - 1, d_action)
    action_mu: torch.Tensor          # (B, L - 1, d_action)
    action_std: torch.Tensor         # (B, L - 1, d_action)
    bpred_outputs: List[RoutingModuleOutput]
    boundary_rates: List[torch.Tensor]
    z_std: torch.Tensor
    z_norm: torch.Tensor
    cos_sim_adj: torch.Tensor
    action_mu_norm: torch.Tensor
    action_std_mean: torch.Tensor


@dataclass
class PlanningEvalResult:
    goal_mse_init: float
    goal_mse_final: float
    goal_mse_per_sample_init: List[float]
    goal_mse_per_sample_final: List[float]
    inter_mse_init: Optional[float]
    inter_mse_final: Optional[float]
    pred_ids_init: torch.Tensor          # (B, H) long
    pred_ids_final: torch.Tensor         # (B, H) long
    decoded_inter_init: List[str]
    decoded_inter_final: List[str]
    decoded_goal_init: List[str]
    decoded_goal_final: List[str]
    action_norm_final: float
    loss_curve: List[float]


class _ConvResBlock(nn.Module):
    """Lightweight GroupNorm + GELU residual conv block preserving spatial structure."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        g = _gn_groups(channels)
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class CharImageEncoder(nn.Module):
    """
    Encodes individual character images `(N, 3, H, W)` into latent representations
    `z in R^{d_enc}`.

    Preserves a `4 x 4` spatial feature grid before flattening (no global average pooling)
    so spatial orientation and vertical baseline distinctions (`b`/`d`/`p`/`q`, `,`/`'`,
    `-`/`_`) remain cleanly separable in latent space. Output is intentionally unnormalized
    so SIGReg shapes the full isotropic Gaussian distribution `N(0, I)`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: Tuple[int, int, int] = (64, 128, 256),
        d_enc: int = 384,
        spatial_bottleneck: int = 128,
    ) -> None:
        super().__init__()
        c0, c1, c2 = channels
        self.d_enc = d_enc

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c0), c0),
            nn.GELU(),
            _ConvResBlock(c0),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c1), c1),
            nn.GELU(),
            _ConvResBlock(c1),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c2), c2),
            nn.GELU(),
            _ConvResBlock(c2),
        )
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c2, spatial_bottleneck, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(spatial_bottleneck), spatial_bottleneck),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        flat_dim = spatial_bottleneck * 16
        mlp_hidden = max(d_enc * 2, 512)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(flat_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, d_enc),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, C, H, W) float in [-1, 1] -> (N, d_enc)"""
        h = self.stem(x)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.spatial_proj(h)
        return self.head(h)


class LatentActionEncoder(nn.Module):
    """
    Variational latent action encoder q(a_t | z_t, z_{t+1}).

    Takes two consecutive character representations `(z_t, z_{t+1})`, predicts
    `(mu_t, logvar_t)` in `R^{d_action}` (default 128), samples `a_t` via the
    reparameterization trick, and computes analytical KL(q || N(0, I)).
    """

    def __init__(
        self,
        d_enc: int,
        d_action: int = 128,
        hidden_dim: int = 512,
        logvar_min: float = -10.0,
        logvar_max: float = 4.0,
        free_bits: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_enc = d_enc
        self.d_action = d_action
        self.logvar_min = logvar_min
        self.logvar_max = logvar_max
        self.free_bits = free_bits

        self.in_norm = RMSNorm(2 * d_enc, eps=1e-5)
        self.fc1 = nn.Linear(2 * d_enc, hidden_dim)
        self.act1 = nn.GELU()
        self.mid_norm = RMSNorm(hidden_dim, eps=1e-5)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act2 = nn.GELU()
        self.mu_head = nn.Linear(hidden_dim, d_action)
        self.logvar_head = nn.Linear(hidden_dim, d_action)

    def encode_params(
        self, z_curr: torch.Tensor, z_next: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pair = torch.cat([z_curr, z_next], dim=-1)
        h = self.act1(self.fc1(self.in_norm(pair)))
        h = h + self.act2(self.fc2(self.mid_norm(h)))
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(min=self.logvar_min, max=self.logvar_max)
        return mu, logvar

    def encode_mean(self, z_curr: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode_params(z_curr, z_next)
        return mu

    def forward(
        self,
        z_curr: torch.Tensor,
        z_next: torch.Tensor,
        sample: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_params(z_curr, z_next)

        # Compute std, reparameterization, and KL in fp32 for T4 fp16 stability
        mu_f = mu.float()
        lv_f = logvar.float()
        std_f = torch.exp(0.5 * lv_f)

        if sample:
            eps = torch.randn_like(std_f)
            action = (mu_f + std_f * eps).to(z_curr.dtype)
        else:
            action = mu

        kl_elem = 0.5 * (mu_f.square() + lv_f.exp() - 1.0 - lv_f)  # (..., d_action)
        kl_nats_raw = kl_elem.sum(dim=-1).mean()
        kl_per_dim = kl_elem.mean()
        if self.free_bits > 0.0:
            kl_loss = kl_elem.clamp(min=self.free_bits).sum(dim=-1).mean()
        else:
            kl_loss = kl_nats_raw

        return action, mu_f, std_f, kl_loss, kl_nats_raw, kl_per_dim


class NextStatePredictor(nn.Module):
    """Maps H-Net output state `h_t` (d_model[0]) to predicted next character state `z_{t+1}` (d_enc)."""

    def __init__(self, d_in: int, d_out: int, mult: int = 2) -> None:
        super().__init__()
        d_hidden = d_in * mult
        self.norm = RMSNorm(d_in, eps=1e-5)
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm(h))))


class HNetWorldModel(nn.Module):
    """
    H-Net Visual World Model with Latent Actions, SIGReg, and Gradient-Based Planning.
    """

    def __init__(
        self,
        config: HNetWorldModelConfig,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        factory_kwargs = {"device": device, "dtype": dtype}

        if config.encoder_type == "resnet18":
            self.char_encoder: nn.Module = ResNet18CharEncoder(
                in_channels=config.img_channels,
                d_enc=config.d_enc,
                proj_hidden_dim=config.proj_hidden_dim,
            )
        else:
            self.char_encoder = CharImageEncoder(
                in_channels=config.img_channels,
                channels=tuple(config.enc_channels),  # type: ignore[arg-type]
                d_enc=config.d_enc,
            )
        self.sigreg = SIGReg(
            num_slices=config.sigreg_slices,
            num_points=config.sigreg_points,
            t_max=config.sigreg_t_max,
            scale_by_n=config.sigreg_scale_by_n,
            slice_chunk_size=config.sigreg_slice_chunk_size,
        )
        self.action_encoder = LatentActionEncoder(
            d_enc=config.d_enc,
            d_action=config.d_action,
            hidden_dim=config.action_hidden_dim,
            logvar_min=config.action_logvar_min,
            logvar_max=config.action_logvar_max,
            free_bits=config.kl_free_bits,
        )

        # Concatenate [z_t; a_t] before feeding into the H-Net chunker/compressor.
        # When d_enc + d_action == d_model[0] (default: 384 + 128 = 512), no projection is needed.
        concat_dim = config.d_enc + config.d_action
        d_hnet_in = config.d_model[0]
        if concat_dim == d_hnet_in:
            self.input_proj: nn.Module = nn.Identity()
        else:
            self.input_proj = nn.Linear(concat_dim, d_hnet_in)

        hnet_cfg = config.to_hnet_config()
        self.backbone = HNet(
            config=hnet_cfg,
            stage_idx=0,
            **factory_kwargs,
        )
        self.predictor = NextStatePredictor(
            d_in=d_hnet_in,
            d_out=config.d_enc,
            mult=config.predictor_mult,
        )

        self._encoder_frozen = False
        self.init_weights()

    def init_weights(self, initializer_range: float = 0.02) -> None:
        self.backbone._init_weights(initializer_range=initializer_range)
        # Initialize action logvar head near 0 so initial q(a|z_t, z_{t+1}) starts close to N(0, I)
        nn.init.normal_(self.action_encoder.mu_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.action_encoder.mu_head.bias)
        nn.init.normal_(self.action_encoder.logvar_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.action_encoder.logvar_head.bias)

    def load_pretrained_char_encoder(self, ckpt_path: str, freeze: bool = False) -> dict:
        """
        Loads a LeJEPA-pretrained ResNet-18 character encoder checkpoint produced by
        `train_char_encoder.py` into `self.char_encoder` and optionally freezes it.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["encoder"] if "encoder" in ckpt else ckpt
        self.char_encoder.load_state_dict(state, strict=True)
        if freeze:
            self._encoder_frozen = True
            self.char_encoder.eval()
            for p in self.char_encoder.parameters():
                p.requires_grad_(False)
        return ckpt

    def train(self, mode: bool = True) -> "HNetWorldModel":
        super().train(mode)
        if self._encoder_frozen:
            self.char_encoder.eval()
        return self

    def mamba_backend(self) -> str:
        for m in self.backbone.modules():
            if isinstance(m, Mamba2Wrapper):
                return m.backend
        return "attn_only"

    def encode_images(self, images: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
        """
        Encodes character images of shape `(..., C, H, W)` into `(..., d_enc)`.
        Accepts uint8 `[0, 255]` or float `[-1, 1]` tensors.
        """
        orig_shape = images.shape[:-3]
        C, H, W = images.shape[-3:]
        flat = normalize_image_batch(images.reshape(-1, C, H, W))
        N = flat.shape[0]

        ctx = torch.no_grad() if self._encoder_frozen else torch.enable_grad()
        with ctx:
            if N <= chunk_size:
                z = self.char_encoder(flat)
            else:
                parts = [self.char_encoder(flat[i : i + chunk_size]) for i in range(0, N, chunk_size)]
                z = torch.cat(parts, dim=0)
        return z.reshape(*orig_shape, self.config.d_enc)

    def predict_sequence(
        self,
        z_seq: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[RoutingModuleOutput]]:
        """
        Concatenates `[z_seq; actions]` and runs H-Net (encoder -> chunker/compressor ->
        main_network -> dechunker -> decoder) + NextStatePredictor to predict the next
        character representation for every step.

        Args:
            z_seq: `(B, T, d_enc)`
            actions: `(B, T, d_action)`

        Returns:
            pred_z_next: `(B, T, d_enc)`
            bpred_outputs: list of `RoutingModuleOutput` from each H-Net chunking stage
        """
        B, T, _ = z_seq.shape
        device = z_seq.device

        # Concatenate state representation with the latent action before sending to H-Net
        u = torch.cat([z_seq, actions.to(dtype=z_seq.dtype)], dim=-1)  # (B, T, d_enc + d_action)
        u = self.input_proj(u)                                          # (B, T, d_model[0])

        u_packed = u.reshape(B * T, -1)
        cu_seqlens = torch.arange(B + 1, device=device, dtype=torch.long) * T
        h_out, bpred_outputs = self.backbone(
            u_packed,
            cu_seqlens=cu_seqlens,
            max_seqlen=int(T),
        )
        h_out = h_out.reshape(B, T, -1)
        pred_z_next = self.predictor(h_out)
        return pred_z_next, bpred_outputs

    def forward(
        self,
        images: torch.Tensor,
        kl_weight_override: Optional[float] = None,
    ) -> WorldModelOutput:
        """
        Training forward pass.

        Args:
            images: `(B, L, 3, H, W)` rendered character sequence images (`L >= 2`),
                uint8 `[0, 255]` or float `[-1, 1]`.
            kl_weight_override: Optional scheduled KL weight (for KL warmup).
        """
        assert images.dim() == 5, f"Expected (B, L, C, H, W), got {tuple(images.shape)}"
        B, L = images.shape[:2]
        assert L >= 2, f"Sequence length must be >= 2 for next-state prediction, got {L}"

        # 1. Encode every character image independently
        z = self.encode_images(images)  # (B, L, d_enc)

        # 2. SIGReg on encoder representations z to prevent collapse (diagnostic-only when encoder is frozen)
        if self._encoder_frozen:
            with torch.no_grad():
                sigreg_loss = self.sigreg(z)
        else:
            sigreg_loss = self.sigreg(z)

        # 3. Extract variational latent actions from consecutive pairs (z_t, z_{t+1})
        z_curr = z[:, :-1]  # (B, L-1, d_enc)
        z_next = z[:, 1:]   # (B, L-1, d_enc)
        actions, action_mu, action_std, kl_loss, kl_nats_raw, kl_per_dim = self.action_encoder(
            z_curr, z_next, sample=self.training
        )

        # 4. Concatenate [z_t; a_t] -> H-Net chunker/compressor -> predict next representation z_{t+1}
        pred_z_next, bpred_outputs = self.predict_sequence(z_curr, actions)

        # 5. MSE loss (computed in fp32 for T4 numerical stability)
        z_target = z_next.detach() if self.config.detach_targets else z_next
        mse_loss = (pred_z_next.float() - z_target.float()).square().mean()

        # 6. H-Net load balancing / target compression ratio loss
        if bpred_outputs:
            ratio_losses = []
            boundary_rates = []
            for idx, bp in enumerate(bpred_outputs):
                target_n = self.config.target_compression[
                    min(idx, len(self.config.target_compression) - 1)
                ]
                ratio_losses.append(_load_balancing_loss(bp, N=target_n))
                boundary_rates.append(bp.boundary_mask.float().mean().detach())
            ratio_loss = torch.stack(ratio_losses).mean()
        else:
            ratio_loss = torch.zeros((), device=z.device, dtype=torch.float32)
            boundary_rates = []

        eff_kl_weight = (
            float(kl_weight_override)
            if kl_weight_override is not None
            else float(self.config.kl_weight)
        )
        total_loss = (
            mse_loss
            + (0.0 if self._encoder_frozen else self.config.sigreg_weight * sigreg_loss)
            + eff_kl_weight * kl_loss
            + self.config.ratio_loss_weight * ratio_loss
        )

        # Collapse & action health diagnostics
        with torch.no_grad():
            z_f = z.float()
            z_std = z_f.std()
            z_norm = z_f.norm(dim=-1).mean()
            cos_sim_adj = F.cosine_similarity(
                z_next.float(), z_curr.float(), dim=-1
            ).mean()
            action_mu_norm = action_mu.norm(dim=-1).mean()
            action_std_mean = action_std.mean()

        return WorldModelOutput(
            total_loss=total_loss,
            mse_loss=mse_loss,
            sigreg_loss=sigreg_loss,
            kl_loss=kl_loss,
            kl_nats_raw=kl_nats_raw,
            kl_per_dim=kl_per_dim,
            ratio_loss=ratio_loss,
            effective_kl_weight=eff_kl_weight,
            pred_z_next=pred_z_next,
            z_all=z,
            actions=actions,
            action_mu=action_mu,
            action_std=action_std,
            bpred_outputs=bpred_outputs,
            boundary_rates=boundary_rates,
            z_std=z_std,
            z_norm=z_norm,
            cos_sim_adj=cos_sim_adj,
            action_mu_norm=action_mu_norm,
            action_std_mean=action_std_mean,
        )

    def rollout(
        self,
        z_prompt: torch.Tensor,
        a_prompt: torch.Tensor,
        a_plan: torch.Tensor,
    ) -> torch.Tensor:
        """
        Differentiable autoregressive rollout over a horizon `H = a_plan.shape[1]`.

        At rollout step `k = 0..H-1`:
          - Feeds known prompt states + previously predicted states `[z_0..z_{P+k-1}]`
            concatenated with `[a_prompt, a_plan[:, :k+1]]` through H-Net.
          - Extracts the predicted next state `z_hat_{P+k}` from the final timestep.

        Args:
            z_prompt: `(B, P, d_enc)` encoded initial prompt sequence (`P >= 1`).
            a_prompt: `(B, P - 1, d_action)` latent actions for prompt transitions.
            a_plan: `(B, H, d_action)` optimizable latent action variables for horizon `H`.

        Returns:
            pred_traj: `(B, H, d_enc)` predicted latent states over the horizon (differentiable w.r.t. `a_plan`).
        """
        H = a_plan.shape[1]
        z_seq = z_prompt
        preds: List[torch.Tensor] = []

        for k in range(H):
            if a_prompt.shape[1] > 0:
                a_seq = torch.cat([a_prompt, a_plan[:, : k + 1]], dim=1)
            else:
                a_seq = a_plan[:, : k + 1]
            pred_all, _ = self.predict_sequence(z_seq, a_seq)
            z_next_hat = pred_all[:, -1:, :]  # (B, 1, d_enc)
            preds.append(z_next_hat)
            z_seq = torch.cat([z_seq, z_next_hat], dim=1)

        return torch.cat(preds, dim=1)  # (B, H, d_enc)

    @staticmethod
    def decode_nearest_neighbor(
        pred_states: torch.Tensor,
        z_codebook: torch.Tensor,
    ) -> torch.Tensor:
        """
        Decodes predicted latent states `(B, T, d_enc)` to character indices `(B, T)`
        by Euclidean nearest-neighbor search against each sample's same-font codebook
        `z_codebook` of shape `(B, V, d_enc)`.
        """
        dists = torch.cdist(pred_states.float(), z_codebook.float(), p=2.0)  # (B, T, V)
        return dists.argmin(dim=-1)  # (B, T)

    def plan_to_goal(
        self,
        prompt_images: torch.Tensor,
        goal_images: torch.Tensor,
        codebook_images: torch.Tensor,
        inter_len: int,
        inter_images: Optional[torch.Tensor] = None,
        plan_steps: Optional[int] = None,
        plan_lr: Optional[float] = None,
        plan_prior_weight: Optional[float] = None,
    ) -> PlanningEvalResult:
        """
        Gradient-based latent-action planning evaluation:
          1. Encode prompt, goal, and the 95-character same-font codebook.
          2. Initialize horizon actions `a_plan in R^{B x (inter_len + goal_len) x d_action}`.
          3. Optimize `a_plan` via Adam through the autoregressive H-Net rollout to minimize
             MSE between the final `goal_len` predicted states and the encoded goal sequence.
          4. Decode both intermediate and goal predicted states via nearest-neighbor lookup
             against the same-font encoded codebook.
        """
        steps = int(plan_steps if plan_steps is not None else self.config.plan_steps)
        lr = float(plan_lr if plan_lr is not None else self.config.plan_lr)
        prior_w = float(
            plan_prior_weight if plan_prior_weight is not None else self.config.plan_prior_weight
        )

        B, P = prompt_images.shape[:2]
        G = goal_images.shape[1]
        H = inter_len + G
        device = next(self.parameters()).device

        was_training = self.training
        saved_req_grad = [p.requires_grad for p in self.parameters()]

        try:
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

            with torch.no_grad():
                z_prompt = self.encode_images(prompt_images.to(device=device)).float()
                z_goal = self.encode_images(goal_images.to(device=device)).float()
                z_codebook = self.encode_images(codebook_images.to(device=device)).float()
                z_inter_true = (
                    self.encode_images(inter_images.to(device=device)).float()
                    if inter_images is not None
                    else None
                )

                if P >= 2:
                    a_prompt = self.action_encoder.encode_mean(
                        z_prompt[:, :-1], z_prompt[:, 1:]
                    ).float()
                else:
                    a_prompt = torch.empty(
                        B, 0, self.config.d_action, device=device, dtype=torch.float32
                    )

            # Initialize optimizable action variables at prior mean 0
            a_plan = torch.zeros(
                B, H, self.config.d_action, device=device, dtype=torch.float32, requires_grad=True
            )

            # Baseline rollout before action optimization
            with torch.no_grad():
                pred_init = self.rollout(z_prompt, a_prompt, a_plan).float()
                goal_sq_init = (pred_init[:, inter_len:] - z_goal).square().mean(dim=(1, 2))
                goal_mse_per_sample_init = [float(v) for v in goal_sq_init.tolist()]
                goal_mse_init = float(goal_sq_init.mean().item())
                inter_mse_init = (
                    float((pred_init[:, :inter_len] - z_inter_true).square().mean().item())
                    if (z_inter_true is not None and inter_len > 0)
                    else None
                )
                pred_ids_init = self.decode_nearest_neighbor(pred_init, z_codebook)

            # Optimize latent actions with gradient descent (Adam) in fp32
            plan_opt = torch.optim.Adam([a_plan], lr=lr)
            loss_curve: List[float] = [goal_mse_init]

            with torch.enable_grad():
                for _ in range(steps):
                    plan_opt.zero_grad(set_to_none=True)
                    pred_traj = self.rollout(z_prompt, a_prompt, a_plan)
                    goal_loss = (pred_traj[:, inter_len:].float() - z_goal).square().mean()
                    prior_loss = 0.5 * a_plan.square().mean()
                    obj = goal_loss + prior_w * prior_loss
                    obj.backward()
                    plan_opt.step()
                    loss_curve.append(float(goal_loss.item()))

            # Final rollout & nearest-neighbor decoding in the exact same font/style
            with torch.no_grad():
                pred_final = self.rollout(z_prompt, a_prompt, a_plan).float()
                goal_sq_final = (pred_final[:, inter_len:] - z_goal).square().mean(dim=(1, 2))
                goal_mse_per_sample_final = [float(v) for v in goal_sq_final.tolist()]
                goal_mse_final = float(goal_sq_final.mean().item())
                inter_mse_final = (
                    float((pred_final[:, :inter_len] - z_inter_true).square().mean().item())
                    if (z_inter_true is not None and inter_len > 0)
                    else None
                )
                pred_ids_final = self.decode_nearest_neighbor(pred_final, z_codebook)
                action_norm_final = float(a_plan.detach().norm(dim=-1).mean().item())

            ids_init_cpu = pred_ids_init.cpu().tolist()
            ids_final_cpu = pred_ids_final.cpu().tolist()

            decoded_inter_init = [ids_to_text(seq[:inter_len]) for seq in ids_init_cpu]
            decoded_inter_final = [ids_to_text(seq[:inter_len]) for seq in ids_final_cpu]
            decoded_goal_init = [ids_to_text(seq[inter_len:]) for seq in ids_init_cpu]
            decoded_goal_final = [ids_to_text(seq[inter_len:]) for seq in ids_final_cpu]

            return PlanningEvalResult(
                goal_mse_init=goal_mse_init,
                goal_mse_final=goal_mse_final,
                goal_mse_per_sample_init=goal_mse_per_sample_init,
                goal_mse_per_sample_final=goal_mse_per_sample_final,
                inter_mse_init=inter_mse_init,
                inter_mse_final=inter_mse_final,
                pred_ids_init=pred_ids_init.cpu(),
                pred_ids_final=pred_ids_final.cpu(),
                decoded_inter_init=decoded_inter_init,
                decoded_inter_final=decoded_inter_final,
                decoded_goal_init=decoded_goal_init,
                decoded_goal_final=decoded_goal_final,
                action_norm_final=action_norm_final,
                loss_curve=loss_curve,
            )
        finally:
            for p, rg in zip(self.parameters(), saved_req_grad):
                p.requires_grad_(rg)
            self.train(was_training)

    @torch.no_grad()
    def evaluate_one_step(
        self,
        full_images: torch.Tensor,
        full_char_ids: torch.Tensor,
        codebook_images: torch.Tensor,
    ) -> dict[str, float]:
        """
        Teacher-forced 1-step diagnostics on eval sequences:
          - 1-step MSE and nearest-neighbor char accuracy WITH inferred latent action `mu(z_t, z_{t+1})`
          - 1-step MSE and nearest-neighbor char accuracy WITH zero prior action `a_t = 0`
          - Codebook self-decoding accuracy (verifies the image encoder separates characters cleanly)
        """
        was_training = self.training
        self.eval()
        try:
            device = next(self.parameters()).device
            z = self.encode_images(full_images.to(device=device)).float()
            z_cb = self.encode_images(codebook_images.to(device=device)).float()
            target_ids = full_char_ids[:, 1:].to(device=device)

            z_curr, z_next = z[:, :-1], z[:, 1:]
            a_mean = self.action_encoder.encode_mean(z_curr, z_next).float()
            a_zero = torch.zeros_like(a_mean)

            pred_with_act, _ = self.predict_sequence(z_curr, a_mean)
            pred_zero_act, _ = self.predict_sequence(z_curr, a_zero)

            mse_act = float((pred_with_act.float() - z_next).square().mean().item())
            mse_zero = float((pred_zero_act.float() - z_next).square().mean().item())

            nn_act = self.decode_nearest_neighbor(pred_with_act, z_cb)
            nn_zero = self.decode_nearest_neighbor(pred_zero_act, z_cb)
            nn_enc = self.decode_nearest_neighbor(z, z_cb)

            acc_act = float((nn_act == target_ids).float().mean().item())
            acc_zero = float((nn_zero == target_ids).float().mean().item())
            acc_enc = float((nn_enc == full_char_ids.to(device=device)).float().mean().item())

            return {
                "eval/one_step_mse_with_action": mse_act,
                "eval/one_step_mse_zero_action": mse_zero,
                "eval/one_step_nn_acc_with_action": acc_act,
                "eval/one_step_nn_acc_zero_action": acc_zero,
                "eval/encoder_codebook_acc": acc_enc,
            }
        finally:
            self.train(was_training)


# Backward-compatible alias
HNetPlanner = HNetWorldModel
