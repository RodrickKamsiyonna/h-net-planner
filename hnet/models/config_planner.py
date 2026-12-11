from dataclasses import dataclass, field, asdict
from typing import List, Optional, Union
import json

from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig


@dataclass
class WorldModelSSMConfig:
    d_conv: int = 4
    expand: int = 2
    d_state: int = 64
    headdim: int = 64
    chunk_size: int = 128
    use_mamba_ssm: Optional[bool] = None  # None = auto (mamba_ssm on CUDA if installed, else PureMamba2)


@dataclass
class WorldModelAttnConfig:
    num_heads: List[int] = field(default_factory=lambda: [6, 8])
    rotary_emb_dim: List[int] = field(default_factory=lambda: [32, 32])
    window_size: List[int] = field(default_factory=lambda: [-1, -1])


@dataclass
class HNetWorldModelConfig:
    """
    Configuration for the H-Net Visual World Model Planner.

    Pipeline:
      1. CharImageEncoder: encodes each rendered character image `(3, img_size, img_size)`
         independently into `z_t in R^{d_enc}`.
      2. SIGReg (arXiv:2511.08544): regularizes encoder outputs `z` toward N(0, I) to prevent collapse.
      3. LatentActionEncoder: maps consecutive pairs `(z_t, z_{t+1})` to `(mu_t, logvar_t)` of dim
         `d_action = 128`, samples `a_t ~ N(mu_t, std_t^2)`, and applies KL(q || N(0, I)).
      4. Concat `[z_t; a_t]` -> H-Net hierarchical compressor/chunker + main network + dechunker
         (`arch_layout`, `d_model`, `d_intermediate`).
      5. NextStatePredictor: predicts next character representation `z_{t+1}` via MSE loss.
    """

    # Character image encoder ("cnn" or "resnet18")
    vocab_size: int = 95
    img_size: int = 32
    img_channels: int = 3
    encoder_type: str = "cnn"
    enc_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    proj_hidden_dim: int = 512
    d_enc: int = 256

    # Latent action encoder
    d_action: int = 128
    action_hidden_dim: int = 320
    action_logvar_min: float = -10.0
    action_logvar_max: float = 4.0

    # H-Net hierarchical backbone (~18M main / ~20M total)
    arch_layout: List[Union[str, List]] = field(default_factory=lambda: ["m2", ["T4"], "m2"])
    d_model: List[int] = field(default_factory=lambda: [384, 512])
    d_intermediate: List[int] = field(default_factory=lambda: [0, 1536])
    ssm_cfg: WorldModelSSMConfig = field(default_factory=WorldModelSSMConfig)
    attn_cfg: WorldModelAttnConfig = field(default_factory=WorldModelAttnConfig)

    # Next-state representation predictor
    predictor_mult: int = 1

    # SIGReg (arXiv:2511.08544) settings applied on encoder representations z
    sigreg_slices: int = 256
    sigreg_points: int = 17
    sigreg_t_max: float = 3.0
    sigreg_scale_by_n: bool = False
    sigreg_slice_chunk_size: int = 128

    # Loss weights
    sigreg_weight: float = 1.0
    kl_weight: float = 0.005
    kl_warmup_steps: int = 500
    kl_free_bits: float = 0.0
    ratio_loss_weight: float = 0.03
    target_compression: List[float] = field(default_factory=lambda: [4.0])
    detach_targets: bool = False

    # Planning evaluation defaults
    prompt_len: int = 16
    inter_len: int = 6
    goal_len: int = 6
    plan_steps: int = 60
    plan_lr: float = 0.05
    plan_prior_weight: float = 1e-4

    def num_stages(self) -> int:
        return len(self.d_model)

    def num_chunking_stages(self) -> int:
        return max(0, len(self.d_model) - 1)

    def validate(self) -> None:
        assert self.encoder_type in ("cnn", "resnet18"), (
            f"encoder_type must be 'cnn' or 'resnet18', got {self.encoder_type!r}"
        )
        assert self.img_size >= 16 and self.img_size % 8 == 0, (
            f"img_size ({self.img_size}) must be >= 16 and divisible by 8"
        )
        assert len(self.enc_channels) == 3, (
            f"enc_channels must have 3 stage widths, got {self.enc_channels}"
        )
        assert self.d_action > 0 and self.d_enc > 0
        assert len(self.d_model) == len(self.d_intermediate), (
            f"d_model ({len(self.d_model)}) and d_intermediate ({len(self.d_intermediate)}) must match"
        )
        assert len(self.attn_cfg.num_heads) == len(self.d_model), (
            f"attn_cfg.num_heads ({len(self.attn_cfg.num_heads)}) must match d_model ({len(self.d_model)})"
        )
        for stage, d in enumerate(self.d_model):
            assert d % 32 == 0, f"Stage {stage}: d_model ({d}) must be divisible by 32 (for DeChunkLayer)"
            d_inner = d * self.ssm_cfg.expand
            assert d_inner % self.ssm_cfg.headdim == 0, (
                f"Stage {stage}: d_model * expand ({d_inner}) must be divisible by "
                f"headdim ({self.ssm_cfg.headdim})"
            )
            nh = self.attn_cfg.num_heads[stage]
            assert d % nh == 0, f"Stage {stage}: d_model ({d}) must be divisible by num_heads ({nh})"
        n_chunk = self.num_chunking_stages()
        if n_chunk > 0:
            assert len(self.target_compression) == n_chunk, (
                f"target_compression ({self.target_compression}) must have length {n_chunk}"
            )
            for n in self.target_compression:
                assert n > 1.0, f"target_compression entries must be > 1.0, got {n}"

    def to_hnet_config(self) -> HNetConfig:
        return HNetConfig(
            arch_layout=self.arch_layout,
            d_model=list(self.d_model),
            d_intermediate=list(self.d_intermediate),
            vocab_size=self.vocab_size,
            ssm_cfg=SSMConfig(
                d_conv=self.ssm_cfg.d_conv,
                expand=self.ssm_cfg.expand,
                d_state=self.ssm_cfg.d_state,
                headdim=self.ssm_cfg.headdim,
                chunk_size=self.ssm_cfg.chunk_size,
                use_mamba_ssm=self.ssm_cfg.use_mamba_ssm,
            ),
            attn_cfg=AttnConfig(
                num_heads=list(self.attn_cfg.num_heads),
                rotary_emb_dim=list(self.attn_cfg.rotary_emb_dim),
                window_size=list(self.attn_cfg.window_size),
            ),
            tie_embeddings=False,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str) -> "HNetWorldModelConfig":
        with open(path, "r") as f:
            raw = json.load(f)
        ssm_raw = raw.pop("ssm_cfg", {})
        attn_raw = raw.pop("attn_cfg", {})
        ssm_cfg = WorldModelSSMConfig(**ssm_raw)
        attn_cfg = WorldModelAttnConfig(**attn_raw)
        cfg = cls(ssm_cfg=ssm_cfg, attn_cfg=attn_cfg, **raw)
        cfg.validate()
        return cfg


# Backward-compatible alias
HNetPlannerConfig = HNetWorldModelConfig
