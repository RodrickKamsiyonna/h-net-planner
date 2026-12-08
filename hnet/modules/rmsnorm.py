import torch
import torch.nn as nn

try:
    from flash_attn.ops.triton.layer_norm import RMSNorm as _FlashRMSNorm
except Exception:
    _FlashRMSNorm = None


class PyTorchRMSNorm(nn.Module):
    """
    Pure-PyTorch RMSNorm matching the flash_attn.ops.triton.layer_norm.RMSNorm
    interface (including fused residual addition, prenorm, and residual_in_fp32)
    so the codebase runs cleanly on T4 (SM 7.5) and CPU without flash_attn.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ):
        orig_dtype = x.dtype
        if residual is not None:
            if residual_in_fp32:
                updated_residual = x.float() + residual.float()
            else:
                updated_residual = x + residual
        else:
            updated_residual = x.float() if residual_in_fp32 else x

        x_fp32 = updated_residual.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * inv_rms).to(self.weight.dtype) * self.weight
        normed = normed.to(orig_dtype)

        if prenorm:
            return normed, updated_residual
        return normed


def _can_use_flash_rmsnorm() -> bool:
    if _FlashRMSNorm is None or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


RMSNorm = _FlashRMSNorm if _can_use_flash_rmsnorm() else PyTorchRMSNorm
