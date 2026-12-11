"""
LeJEPA (arXiv:2511.08544) ResNet-18 Character Encoder & Linear Probe Evaluator.

Architecture:
  - `ResNet18Backbone`: CIFAR/32x32-adapted ResNet-18 (3x3 stride-1 stem, no destructive
    initial maxpool, [2, 2, 2, 2] BasicBlock stages with channels [64, 128, 256, 512],
    ~11.17M params) outputting 512-dim backbone representations `h`.
  - `ResNet18CharEncoder`: `ResNet18Backbone` + 2-layer LeJEPA MLP projector (`512 -> proj_hidden -> d_enc`)
    producing unnormalized embeddings `z in R^{d_enc}` shaped by SIGReg toward `N(0, I)`.
  - `LeJEPACharModel`: Pulls multiple augmented views of each character toward their
    view centroid (invariance MSE loss) while applying per-view SIGReg (Epps-Pulley)
    to prevent representation collapse without stop-gradients or EMA encoders.
  - `train_linear_probe`: Trains a linear classification head on frozen encoder features
    to estimate character recognition accuracy across all 95 ASCII characters.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnet.modules.sigreg import SIGReg
from hnet.utils.char_render import VOCAB_SIZE, normalize_image_batch


class _BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    planes * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * self.expansion),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet18Backbone(nn.Module):
    """
    Standard ResNet-18 adapted for 32x32 character images (3x3 stride-1 conv stem,
    no initial 7x7/maxpool downsampling), outputting 512-dim features.
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.in_planes = 64
        self.out_dim = 512

        # 32x32-preserving stem (standard CIFAR / 32x32 SSL ResNet-18)
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)   # 32x32
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)  # 16x16
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)  # 8x8
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)  # 4x4
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes * _BasicBlock.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.avgpool(h)
        return torch.flatten(h, 1)  # (N, 512)


class ResNet18CharEncoder(nn.Module):
    """
    ResNet-18 character image encoder with a 2-layer LeJEPA projector head.

    - `forward(x)` returns projected embedding `z in R^{d_enc}` (drop-in compatible
      with `HNetWorldModel`).
    - `forward(x, return_features=True)` returns `(h, z)` where `h in R^{512}` is the
      ResNet-18 backbone representation (used for linear probing) and `z in R^{d_enc}`
      is the SIGReg-regularized LeJEPA embedding.
    """

    def __init__(
        self,
        in_channels: int = 3,
        d_enc: int = 256,
        proj_hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.d_enc = d_enc
        self.feat_dim = 512
        self.proj_hidden_dim = proj_hidden_dim

        self.backbone = ResNet18Backbone(in_channels=in_channels)
        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, proj_hidden_dim, bias=False),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.GELU(),
            nn.Linear(proj_hidden_dim, d_enc, bias=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        x = normalize_image_batch(x)
        h = self.backbone(x)
        z = self.projector(h)
        if return_features:
            return h, z
        return z


@dataclass
class LeJEPAOutput:
    total_loss: torch.Tensor
    inv_loss: torch.Tensor
    sigreg_loss: torch.Tensor
    z: torch.Tensor              # (N, V, d_enc)
    h: torch.Tensor              # (N, V, 512)
    z_std: torch.Tensor
    z_norm: torch.Tensor
    view_cos_sim: torch.Tensor
    cross_char_cos_sim: torch.Tensor


class LeJEPACharModel(nn.Module):
    """
    LeJEPA (arXiv:2511.08544) self-supervised character encoder pretraining wrapper.

    Given `N` characters with `V` independent augmented views each `(N, V, 3, H, W)`:
      1. Encodes all `N * V` views with `ResNet18CharEncoder`.
      2. Invariance loss pulls each character's `V` views to their centroid:
            inv_loss = mean((z - z.mean(dim=1, keepdim=True))^2)
      3. Per-view SIGReg forces each view's batch embedding distribution to N(0, I):
            sigreg_loss = (1/V) * sum_v SIGReg(z[:, v])
      4. Total loss = inv_loss + sigreg_weight * sigreg_loss
    """

    def __init__(
        self,
        d_enc: int = 256,
        proj_hidden_dim: int = 512,
        sigreg_weight: float = 1.0,
        sigreg_slices: int = 256,
        sigreg_points: int = 17,
        sigreg_t_max: float = 3.0,
        sigreg_scale_by_n: bool = False,
        sigreg_slice_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.sigreg_weight = sigreg_weight
        self.encoder = ResNet18CharEncoder(
            in_channels=3,
            d_enc=d_enc,
            proj_hidden_dim=proj_hidden_dim,
        )
        self.sigreg = SIGReg(
            num_slices=sigreg_slices,
            num_points=sigreg_points,
            t_max=sigreg_t_max,
            scale_by_n=sigreg_scale_by_n,
            slice_chunk_size=sigreg_slice_chunk_size,
        )

    def forward(self, views: torch.Tensor) -> LeJEPAOutput:
        """
        Args:
            views: `(N, V, 3, H, W)` float tensor in `[-1, 1]` (or uint8 `[0, 255]`).
        """
        assert views.dim() == 5, f"Expected (N, V, C, H, W), got {tuple(views.shape)}"
        N, V, C, H, W = views.shape
        assert V >= 2, f"LeJEPA requires at least 2 augmented views per character, got {V}"

        flat = views.reshape(N * V, C, H, W)
        h_flat, z_flat = self.encoder(flat, return_features=True)
        h = h_flat.view(N, V, -1)
        z = z_flat.view(N, V, -1)

        # LeJEPA invariance loss: pull all V augmented views of each character to their centroid
        z_fp32 = z.float()
        centers = z_fp32.mean(dim=1, keepdim=True)
        inv_loss = (z_fp32 - centers).square().mean()

        # Per-view SIGReg (exact LeJEPA formulation: keeps each view's batch isotropic N(0, I))
        sigreg_views = [self.sigreg(z_fp32[:, v]) for v in range(V)]
        sigreg_loss = torch.stack(sigreg_views).mean()

        total_loss = inv_loss + self.sigreg_weight * sigreg_loss

        with torch.no_grad():
            z_std = z_fp32.std()
            z_norm = z_fp32.norm(dim=-1).mean()
            # Alignment: cosine similarity between view 0 and view 1 of the SAME character
            view_cos_sim = F.cosine_similarity(z_fp32[:, 0], z_fp32[:, 1], dim=-1).mean()
            # Separation: cosine similarity between view 0 and shifted different characters
            cross_char_cos_sim = F.cosine_similarity(
                z_fp32[:, 0], torch.roll(z_fp32[:, 0], shifts=1, dims=0), dim=-1
            ).mean()

        return LeJEPAOutput(
            total_loss=total_loss,
            inv_loss=inv_loss,
            sigreg_loss=sigreg_loss,
            z=z,
            h=h,
            z_std=z_std,
            z_norm=z_norm,
            view_cos_sim=view_cos_sim,
            cross_char_cos_sim=cross_char_cos_sim,
        )


@dataclass
class LinearProbeResult:
    top1_acc: float
    top5_acc: float
    val_loss: float
    train_top1_acc: float


def train_linear_probe(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int = VOCAB_SIZE,
    epochs: int = 120,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
) -> LinearProbeResult:
    """
    Trains a single linear classification head `nn.Linear(D, num_classes)` on top of
    frozen encoder features to estimate representation quality.
    Runs cleanly in fp32 on the feature tensors' device (<0.5s for ~2k samples).
    """
    device = train_feats.device
    x_tr = train_feats.detach().float()
    y_tr = train_labels.detach().long().to(device)
    x_va = val_feats.detach().float().to(device)
    y_va = val_labels.detach().long().to(device)

    # Standardize features using train statistics only
    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
    x_tr = (x_tr - mean) / std
    x_va = (x_va - mean) / std

    head = nn.Linear(x_tr.shape[1], num_classes, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    with torch.enable_grad():
        head.train()
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            logits = head(x_tr)
            loss = F.cross_entropy(logits, y_tr)
            loss.backward()
            opt.step()
            sched.step()

    with torch.no_grad():
        head.eval()
        tr_logits = head(x_tr)
        train_top1 = float((tr_logits.argmax(dim=-1) == y_tr).float().mean().item())

        va_logits = head(x_va)
        val_loss = float(F.cross_entropy(va_logits, y_va).item())
        top1 = float((va_logits.argmax(dim=-1) == y_va).float().mean().item())
        k = min(5, num_classes)
        top5_idx = va_logits.topk(k, dim=-1).indices
        top5 = float((top5_idx == y_va.unsqueeze(-1)).any(dim=-1).float().mean().item())

    return LinearProbeResult(
        top1_acc=top1,
        top5_acc=top5,
        val_loss=val_loss,
        train_top1_acc=train_top1,
    )
