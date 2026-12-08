# Base code imported from
# https://github.com/state-spaces/mamba
from functools import partial
from typing import Optional

import torch
from torch import nn, Tensor

from .rmsnorm import RMSNorm
from .mamba2_fallback import PureMamba2
from .mlp import SwiGLU

try:
    from mamba_ssm.modules.mamba2 import Mamba2 as _Mamba2SSM
    import causal_conv1d  # noqa: F401
    HAS_MAMBA_SSM = True
except Exception:
    _Mamba2SSM = None
    HAS_MAMBA_SSM = False


def _select_mamba2_cls(use_mamba_ssm: Optional[bool] = None):
    """
    Use `mamba_ssm.modules.mamba2.Mamba2` when CUDA + mamba_ssm + causal_conv1d
    are available (full `seq_idx` support), otherwise fall back to `PureMamba2`.
    """
    if use_mamba_ssm is False:
        return PureMamba2
    if HAS_MAMBA_SSM and torch.cuda.is_available():
        return _Mamba2SSM
    return PureMamba2


class Mamba2Wrapper(nn.Module):
    """
    Mamba2 wrapper class with unified interface across `mamba_ssm.Mamba2` and `PureMamba2`.
    """

    def __init__(self, d_model, use_mamba_ssm: Optional[bool] = None, **kwargs):
        super().__init__()
        mamba_cls = _select_mamba2_cls(use_mamba_ssm=use_mamba_ssm)
        self.layer_idx = kwargs.get("layer_idx", None)
        self.backend = "mamba_ssm" if mamba_cls is _Mamba2SSM else "pytorch_ssd"
        self.mamba = mamba_cls(d_model, **kwargs)

    def forward(self, hidden_states, inference_params=None, **mixer_kwargs):
        return self.mamba(hidden_states, inference_params=inference_params, **mixer_kwargs)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mamba.allocate_inference_cache(
            batch_size, max_seqlen, dtype=dtype, **kwargs
        )

    def step(self, hidden_states, inference_params):
        conv_state, ssm_state = inference_params.key_value_memory_dict[
            self.layer_idx
        ]
        result, conv_state, ssm_state = self.mamba.step(
            hidden_states, conv_state, ssm_state
        )
        inference_params.key_value_memory_dict[self.layer_idx][0].copy_(conv_state)
        inference_params.key_value_memory_dict[self.layer_idx][1].copy_(ssm_state)
        return result


def create_block(
    arch,
    d_model,
    d_intermediate=None,
    ssm_cfg=dict(),
    attn_cfg=dict(),
    norm_epsilon=1e-5,
    layer_idx=None,
    residual_in_fp32=True,
    device=None,
    dtype=None,
):
    factory_kwargs = {"device": device, "dtype": dtype}

    # Mixer
    if arch in ("t", "T"):
        from .mha import CausalMHA

        mixer_cls = partial(
            CausalMHA, **attn_cfg, **factory_kwargs, layer_idx=layer_idx
        )
    elif arch in ("m", "M"):
        mixer_cls = partial(
            Mamba2Wrapper, **ssm_cfg, **factory_kwargs, layer_idx=layer_idx
        )
    else:
        raise NotImplementedError

    # MLP
    if arch in ("T", "M"):
        mlp_cls = partial(
            SwiGLU,
            d_intermediate=d_intermediate,
            **factory_kwargs,
        )
    elif arch in ("t", "m"):
        mlp_cls = nn.Identity
    else:
        raise NotImplementedError

    # Normalization
    norm_cls = partial(RMSNorm, eps=norm_epsilon, **factory_kwargs)

    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        residual_in_fp32=residual_in_fp32,
    )
    return block


class Block(nn.Module):
    def __init__(
        self,
        d_model,
        mixer_cls=None,
        mlp_cls=None,
        norm_cls=None,
        residual_in_fp32=True,
    ):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.norm1 = norm_cls(d_model)
        self.mixer = mixer_cls(d_model)
        if mlp_cls is not nn.Identity:
            self.norm2 = norm_cls(d_model)
            self.mlp = mlp_cls(d_model)
        else:
            self.mlp = None

        assert RMSNorm is not None, "RMSNorm is not available"

    def forward(
        self,
        hidden_states: Tensor,
        residual: Optional[Tensor] = None,
        inference_params=None,
        mixer_kwargs=None,
    ):
        hidden_states, residual = self.norm1(
            hidden_states,
            residual=residual,
            prenorm=True,
            residual_in_fp32=self.residual_in_fp32,
        )

        if mixer_kwargs is None:
            mixer_kwargs = {}
        hidden_states = self.mixer(
            hidden_states, inference_params=inference_params, **mixer_kwargs
        )

        if self.mlp is not None:
            hidden_states, residual = self.norm2(
                hidden_states,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
            )
            hidden_states = self.mlp(hidden_states)

        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(
            batch_size, max_seqlen, dtype=dtype, **kwargs
        )

    def step(self, hidden_states, inference_params, residual=None):
        hidden_states, residual = self.norm1(
            hidden_states,
            residual=residual,
            prenorm=True,
            residual_in_fp32=self.residual_in_fp32,
        )
        hidden_states = self.mixer.step(hidden_states, inference_params)
        if self.mlp is not None:
            hidden_states, residual = self.norm2(
                hidden_states,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
            )
            hidden_states = self.mlp(hidden_states)

        return hidden_states, residual
