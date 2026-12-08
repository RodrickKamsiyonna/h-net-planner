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
    Configuration for the 2-stage Hierarchical JEPA Predictive Tokenizer (H-Net Planner).

    Stage 1: ByteMLPEncoder -> z^(1) (SIGReg on z^(1)) -> Mamba-2 -> Predictor predicts z^(1)_t from h^(1)_{t-1}
    Boundary: MSE_t >= mean(MSE)
    Combiner: Position-aware intra-boundary combiner on z^(1) -> Stage-2 Encoder -> z^(2) (SIGReg on z^(2))
    Stage 2: Mamba-2 -> Predictor predicts z^(2)_k from h^(2)_{k-1} -> Stage-2 boundaries
    """

    vocab_size: int = 256
    d_model: List[int] = field(default_factory=lambda: [512, 768])
    n_layers: List[int] = field(default_factory=lambda: [4, 4])
    byte_encoder_mult: int = 2
    stage2_encoder_mult: int = 2
    predictor_mult: int = 1
    ssm_cfg: PlannerSSMConfig = field(default_factory=PlannerSSMConfig)

    # SIGReg (arXiv:2511.08544) settings (applied on encoder outputs z^(1) and z^(2))
    sigreg_slices: int = 256
    sigreg_points: int = 17
    sigreg_t_max: float = 3.0
    sigreg_scale_by_n: bool = False
    sigreg_slice_chunk_size: int = 128

    # Loss weights & gradient flow
    sigreg_weight_stage1: float = 5.0
    sigreg_weight_stage2: float = 5.0
    stage2_loss_weight: float = 1.0
    detach_between_stages: bool = False
    detach_targets: bool = False

    def validate(self) -> None:
        assert len(self.d_model) == 2, f"Expected 2 stages in d_model, got {self.d_model}"
        assert len(self.n_layers) == 2, f"Expected 2 stages in n_layers, got {self.n_layers}"
        for stage, d in enumerate(self.d_model):
            assert d % 4 == 0, f"Stage {stage + 1}: d_model ({d}) must be divisible by 4 for dual RoPE"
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
