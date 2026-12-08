"""
SIGReg: Sketched Isotropic Gaussian Regularization (Balestriero & LeCun, LeJEPA, arXiv:2511.08544).

Enforces that the empirical distribution of a batch of embeddings X in R^{N x D}
matches an isotropic standard normal N(0, I_D) via the Cramer-Wold theorem:
  1. Project X onto M random unit directions A in S^{D-1} (synchronized across DDP ranks).
  2. Evaluate the 1D Epps-Pulley characteristic-function test on each slice using
     real cos/sin transforms and trapezoidal integration over [-t_max, t_max].
  3. Synchronize empirical characteristic function sums & counts across DDP ranks
     so variable per-rank sample counts (e.g. Stage 2 pooled sequences) are exact.
"""

import torch
import torch.distributed as dist
import torch.nn as nn


class _DDPAllReduceSum(torch.autograd.Function):
    """
    Sums a tensor across DDP ranks in the forward pass, and scales the local
    backward gradient by `world_size` so that DDP's 1/world_size gradient average
    recovers the exact global gradient of a global-batch statistic.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized()):
            ctx.world_size = 1
            return x
        world_size = dist.get_world_size()
        ctx.world_size = world_size
        if world_size == 1:
            return x
        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        if ctx.world_size == 1:
            return grad_output
        return grad_output * ctx.world_size


class SIGReg(nn.Module):
    """
    Sketched Isotropic Gaussian Regularizer (Epps-Pulley test over random 1D slices).

    Args:
        num_slices: Number of random unit projection vectors M per forward pass.
        num_points: Number of quadrature points on [0, t_max] (exploits even symmetry
            of the integrand over [-t_max, t_max]).
        t_max: Upper integration limit for the characteristic function frequency t.
        scale_by_n: If True, returns the raw Epps-Pulley test statistic N * integral;
            if False (default), returns the sample-size-invariant integral whose
            per-element gradient matches MSE's O(1 / (N * D)) scaling across
            varying batch sizes, sequence lengths, and hierarchical stages.
        slice_chunk_size: Process slices in chunks of this size to keep peak VRAM
            low on 16GB T4 GPUs when N (B * L) is large.
    """

    def __init__(
        self,
        num_slices: int = 256,
        num_points: int = 17,
        t_max: float = 3.0,
        scale_by_n: bool = False,
        slice_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.num_points = num_points
        self.t_max = t_max
        self.scale_by_n = scale_by_n
        self.slice_chunk_size = slice_chunk_size

        # Quadrature points on [0, t_max]
        t = torch.linspace(0.0, t_max, num_points, dtype=torch.float32)
        dt = t_max / max(num_points - 1, 1)

        # Trapezoidal weights on [0, t_max] doubled to integrate over [-t_max, t_max]
        # using even symmetry: f(-t) = f(t).
        trapz_weights = torch.full((num_points,), 2.0 * dt, dtype=torch.float32)
        trapz_weights[0] = dt
        trapz_weights[-1] = dt

        # Gaussian characteristic function phi(t) = exp(-0.5 * t^2) and weight w(t) = phi(t)
        phi = torch.exp(-0.5 * t.square())
        weighted_quad = trapz_weights * phi

        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("weighted_quad", weighted_quad, persistent=False)

    def _should_sync_ddp(self) -> bool:
        return (
            self.training
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )

    def _sample_unit_slices(self, dim: int, device: torch.device, sync_ddp: bool) -> torch.Tensor:
        A = torch.randn(dim, self.num_slices, device=device, dtype=torch.float32)
        if sync_ddp:
            dist.broadcast(A, src=0)
        A = A / (A.norm(p=2, dim=0, keepdim=True) + 1e-8)
        return A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Embeddings tensor of shape (N, D) (or (..., D), flattened to (N, D)).
        Returns:
            Scalar SIGReg loss (fp32).
        """
        x_fp32 = x.reshape(-1, x.shape[-1]).float()
        N_local, D = x_fp32.shape
        device = x_fp32.device
        sync_ddp = self._should_sync_ddp()

        # Compute global sample count N_global across DDP ranks (only during training)
        n_tensor = torch.tensor(float(N_local), device=device, dtype=torch.float32)
        if sync_ddp:
            dist.all_reduce(n_tensor, op=dist.ReduceOp.SUM)
        N_global = n_tensor.clamp(min=1.0)

        if N_global.item() == 0:
            return x_fp32.sum() * 0.0

        # Sample random unit projection directions (synchronized across ranks in training)
        A = self._sample_unit_slices(D, device=device, sync_ddp=sync_ddp)  # (D, M)

        # Accumulate slice losses in chunks to keep memory small on T4 GPUs
        t = self.t.to(device=device)
        phi = self.phi.to(device=device)
        w_quad = self.weighted_quad.to(device=device)

        total_slice_loss = torch.zeros((), device=device, dtype=torch.float32)
        M = self.num_slices
        step = max(1, self.slice_chunk_size)

        for start in range(0, M, step):
            end = min(start + step, M)
            A_chunk = A[:, start:end]  # (D, m)

            if N_local > 0:
                proj = x_fp32 @ A_chunk  # (N_local, m)
                args = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (N_local, m, K)
                cos_sum = torch.cos(args).sum(dim=0)  # (m, K)
                sin_sum = torch.sin(args).sum(dim=0)  # (m, K)
            else:
                cos_sum = torch.zeros(end - start, self.num_points, device=device, dtype=torch.float32)
                sin_sum = torch.zeros(end - start, self.num_points, device=device, dtype=torch.float32)

            if sync_ddp:
                # Differentiable global sum across DDP ranks -> exact global ECF
                cos_mean = _DDPAllReduceSum.apply(cos_sum) / N_global
                sin_mean = _DDPAllReduceSum.apply(sin_sum) / N_global
            else:
                cos_mean = cos_sum / N_global
                sin_mean = sin_sum / N_global

            # |ecf(t) - phi(t)|^2 = (cos_mean - phi)^2 + sin_mean^2
            diff_sq = (cos_mean - phi.unsqueeze(0)).square() + sin_mean.square()
            # Weighted integral over [-t_max, t_max] for each slice in chunk
            slice_integrals = (diff_sq * w_quad.unsqueeze(0)).sum(dim=-1)  # (m,)
            total_slice_loss = total_slice_loss + slice_integrals.sum()

        loss = total_slice_loss / M
        if self.scale_by_n:
            loss = loss * N_global
        return loss
