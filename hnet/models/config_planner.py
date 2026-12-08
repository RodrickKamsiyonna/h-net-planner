from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json


@dataclass
class PlannerSSMConfig:
    d_conv: int = 4
    expand: int = 2
    d_state: int = 128
    headdim: int = 64
    chunk_size: int = 128
    use_mamba_ssm: Optional[bool] = None  # None = auto (mamba_ssm on CUDA if installed, else PureMamba2)


@dataclass
class HNetPlannerConfig:
    """
    Configuration for the 2-stage Delta-H Predictive Tokenizer (H-Net Planner).
    """

    vocab_size: int = 256
    d_model: List[int] = field(default_factory=lambda: [512, 768])
    n_layers: List[int] = field(default_factory=lambda: [4, 4])
    byte_encoder_mult: int = 2
    predictor_mult: int = 1
    ssm_cfg: PlannerSSMConfig = field(default_factory=PlannerSSMConfig)

    # SIGReg (arXiv:2511.08544) settings
    sigreg_slices: int = 256
    sigreg_points: int = 17
    sigreg_t_max: float = 3.0
    sigreg_scale_by_n: bool = False
    sigreg_slice_chunk_size: int = 128

    # Loss weights & gradient flow
    sigreg_weight_stage1: float = 1.0
    sigreg_weight_stage2: float = 1.0
    stage2_loss_weight: float = 1.0
    anchor_weight: float = 0.0  # Optional current-token anchor (0.0 = disabled)
    detach_between_stages: bool = False

    def validate(self) -> None:
        assert len(self.d_model) == 2, f"Expected 2 stages in d_model, got {self.d_model}"
        assert len(self.n_layers) == 2, f"Expected 2 stages in n_layers, got {self.n_layers}"
        for stage, d in enumerate(self.d_model):
            d_inner = d * self.ssm_cfg.expand
            assert d_inner % self.ssm_cfg.headdim == 0, (
                f"Stage {stage + 1}: d_model * expand ({d_inner}) must be divisible by "
                f"headdim ({self.ssm_cfg.headdim})"
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str) -> "HNetPlannerConfig":
        with open(path, "r") as f:
            raw = json.load(f)
        ssm_raw = raw.pop("ssm_cfg", {})
        ssm_cfg = PlannerSSMConfig(**ssm_raw)
        cfg = cls(ssm_cfg=ssm_cfg, **raw)
        cfg.validate()
        return cfg
