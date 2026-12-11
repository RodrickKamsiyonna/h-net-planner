#!/usr/bin/env python3
"""
Stage 1: LeJEPA (arXiv:2511.08544) ResNet-18 Character Encoder Pretraining.

Trains a 32x32-adapted ResNet-18 encoder + projector on all 95 printable ASCII characters
by pulling multiple independently augmented views (random font, bg/fg colors, gradient,
scale, rotation, shear, shift, stroke, blur, noise) of each character together while
applying per-view SIGReg to prevent representation collapse.

Batch rule:
  Every single batch contains ALL 95 characters in the dataset (`batch_mult * 95`), where
  `--batch-mult` can ONLY scale by multiples of 2 (1, 2, 4, 8, ... -> 95, 190, 380, 760 chars).

Linear Probe Evaluation:
  Every 10 epochs (`--probe-interval 10`), freezes the ResNet-18 encoder and trains a
  linear classification head on top of the frozen representations (both 512-dim ResNet-18
  backbone features and `d_enc`-dim SIGReg embeddings) to estimate accuracy across all
  95 characters, plus same-font and cross-font nearest-neighbor accuracy.

Example (Kaggle 1x or 2x T4 GPU):
    NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 train_char_encoder.py \
        --epochs 200 \
        --batch-mult 2 \
        --num-views 4 \
        --steps-per-epoch 50 \
        --d-enc 256 \
        --sigreg-weight 1.0 \
        --probe-interval 10 \
        --wandb-project hnet-char-lejepa
"""

import argparse
import contextlib
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from hnet.models.char_encoder import LeJEPACharModel, train_linear_probe
from hnet.utils.char_render import (
    VOCAB_SIZE,
    CharImageRenderer,
    FontLibrary,
    GlyphBank,
    validate_batch_mult,
)
from hnet.utils.viz import make_char_sequence_strip_image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pretrain ResNet-18 Character Encoder with LeJEPA + SIGReg")

    # Architecture & LeJEPA / SIGReg
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--d-enc", type=int, default=256, help="Output embedding dim (matches HNetWorldModel d_enc)")
    p.add_argument("--proj-hidden-dim", type=int, default=512, help="LeJEPA projector hidden dim")
    p.add_argument("--sigreg-weight", type=float, default=1.0, help="Weight on SIGReg loss")
    p.add_argument("--sigreg-slices", type=int, default=256)
    p.add_argument("--sigreg-points", type=int, default=17)
    p.add_argument("--sigreg-t-max", type=float, default=3.0)
    p.add_argument("--sigreg-slice-chunk-size", type=int, default=128)

    # Multi-view batch & schedule
    p.add_argument(
        "--batch-mult",
        type=int,
        default=1,
        help="Power-of-2 multiplier of all 95 chars per batch per GPU (1->95, 2->190, 4->380, ...)",
    )
    p.add_argument("--num-views", type=int, default=4, help="Augmented views per character pushed together")
    p.add_argument("--epochs", type=int, default=200, help="Total training epochs")
    p.add_argument("--steps-per-epoch", type=int, default=50, help="Gradient steps per epoch")
    p.add_argument("--lr", type=float, default=1e-3, help="Peak AdamW learning rate")
    p.add_argument("--min-lr", type=float, default=1e-5, help="Final cosine learning rate")
    p.add_argument("--warmup-epochs", type=int, default=10, help="Linear LR warmup epochs")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--precision", type=str, choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--seed", type=int, default=42)

    # Fonts
    p.add_argument("--fonts-dir", type=str, nargs="*", default=None, help="Optional extra font directories")

    # Linear probe evaluation (every 10 epochs)
    p.add_argument("--probe-interval", type=int, default=10, help="Train linear probe every N epochs")
    p.add_argument("--probe-train-per-char", type=int, default=24, help="Labeled train samples per char for probe")
    p.add_argument("--probe-val-per-char", type=int, default=12, help="Labeled val samples per char for probe")
    p.add_argument("--probe-epochs", type=int, default=120, help="Linear head optimization epochs")
    p.add_argument("--probe-lr", type=float, default=1e-2, help="Linear head learning rate")
    p.add_argument("--probe-same-font-num", type=int, default=6, help="Number of same-font codebooks to eval")

    # Checkpoints & WandB
    p.add_argument("--save-dir", type=str, default="checkpoints_encoder")
    p.add_argument("--save-interval", type=int, default=50, help="Save periodic checkpoint every N epochs")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--wandb-project", type=str, default="hnet-char-lejepa")
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--no-wandb", action="store_true")

    return p.parse_args()


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def resolve_precision(precision: str, device: torch.device) -> tuple[torch.dtype, bool]:
    if device.type != "cuda":
        return torch.float32, False
    if precision == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        return (torch.bfloat16, False) if major >= 8 else (torch.float16, True)
    if precision == "fp16":
        return torch.float16, True
    if precision == "bf16":
        return torch.bfloat16, False
    return torch.float32, False


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def reduce_metrics_dict(metrics: dict[str, float], device: torch.device, world_size: int) -> dict[str, float]:
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return metrics
    keys = sorted(metrics.keys())
    vals = torch.tensor([metrics[k] for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    vals /= float(world_size)
    return {k: float(v) for k, v in zip(keys, vals.tolist())}


@torch.no_grad()
def _extract_features(
    encoder: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_list, z_list = [], []
    for i in range(0, images.shape[0], batch_size):
        chunk = images[i : i + batch_size].to(device=device)
        h, z = encoder(chunk, return_features=True)
        h_list.append(h.float())
        z_list.append(z.float())
    return torch.cat(h_list, dim=0), torch.cat(z_list, dim=0)


def run_linear_probe_eval(
    raw_model: LeJEPACharModel,
    probe_tr_imgs: torch.Tensor,
    probe_tr_labels: torch.Tensor,
    probe_va_imgs: torch.Tensor,
    probe_va_labels: torch.Tensor,
    same_font_codebooks: list[torch.Tensor],
    same_font_queries: list[torch.Tensor],
    device: torch.device,
    probe_epochs: int = 120,
    probe_lr: float = 1e-2,
) -> dict[str, float]:
    """
    Freezes the ResNet-18 encoder and evaluates:
      1. Linear probe top-1 & top-5 accuracy on 512-dim ResNet-18 backbone features `h`.
      2. Linear probe top-1 & top-5 accuracy on `d_enc`-dim SIGReg embeddings `z`.
      3. Cross-font nearest-centroid accuracy (1-NN to character class means in `z`).
      4. Same-font codebook nearest-neighbor accuracy (matching world-model decoding).
    """
    was_training = raw_model.training
    raw_model.eval()
    try:
        h_tr, z_tr = _extract_features(raw_model.encoder, probe_tr_imgs, device=device)
        h_va, z_va = _extract_features(raw_model.encoder, probe_va_imgs, device=device)

        res_h = train_linear_probe(
            h_tr, probe_tr_labels, h_va, probe_va_labels,
            num_classes=VOCAB_SIZE, epochs=probe_epochs, lr=probe_lr,
        )
        res_z = train_linear_probe(
            z_tr, probe_tr_labels, z_va, probe_va_labels,
            num_classes=VOCAB_SIZE, epochs=probe_epochs, lr=probe_lr,
        )

        # Cross-font nearest-centroid accuracy in z space
        with torch.no_grad():
            y_tr = probe_tr_labels.to(device=device)
            y_va = probe_va_labels.to(device=device)
            centroids = torch.zeros(VOCAB_SIZE, z_tr.shape[1], device=device, dtype=torch.float32)
            counts = torch.zeros(VOCAB_SIZE, 1, device=device, dtype=torch.float32)
            centroids.index_add_(0, y_tr, z_tr)
            counts.index_add_(0, y_tr, torch.ones(y_tr.shape[0], 1, device=device))
            centroids = centroids / counts.clamp(min=1.0)
            cross_nn_pred = torch.cdist(z_va, centroids, p=2.0).argmin(dim=-1)
            cross_nn_acc = float((cross_nn_pred == y_va).float().mean().item())

            # Same-font nearest-neighbor accuracy on PIL-rendered codebooks (world-model regime)
            same_correct = 0
            same_total = 0
            all_ids = torch.arange(VOCAB_SIZE, device=device)
            for cb_img, q_img in zip(same_font_codebooks, same_font_queries):
                _, z_cb = raw_model.encoder(cb_img.to(device=device), return_features=True)
                _, z_q = raw_model.encoder(q_img.to(device=device), return_features=True)
                preds = torch.cdist(z_q.float(), z_cb.float(), p=2.0).argmin(dim=-1)
                same_correct += int((preds == all_ids).sum().item())
                same_total += VOCAB_SIZE
            same_font_nn_acc = float(same_correct) / float(max(1, same_total))

        return {
            "probe/backbone_top1_acc": res_h.top1_acc,
            "probe/backbone_top5_acc": res_h.top5_acc,
            "probe/backbone_val_loss": res_h.val_loss,
            "probe/backbone_train_top1_acc": res_h.train_top1_acc,
            "probe/proj_top1_acc": res_z.top1_acc,
            "probe/proj_top5_acc": res_z.top5_acc,
            "probe/proj_val_loss": res_z.val_loss,
            "probe/cross_font_centroid_acc": cross_nn_acc,
            "probe/same_font_nn_acc": same_font_nn_acc,
        }
    finally:
        raw_model.train(was_training)


def save_encoder_checkpoint(
    path: Path,
    raw_model: LeJEPACharModel,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    best_acc: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_acc": best_acc,
            "encoder_type": "resnet18",
            "img_size": args.img_size,
            "d_enc": args.d_enc,
            "proj_hidden_dim": args.proj_hidden_dim,
            "encoder": raw_model.encoder.state_dict(),
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    validate_batch_mult(args.batch_mult)

    rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    amp_dtype, use_scaler = resolve_precision(args.precision, device)

    # Discover fonts & build fast multi-font GlyphBank
    font_lib = FontLibrary(extra_font_dirs=args.fonts_dir)
    t_bank = time.perf_counter()
    glyph_bank = GlyphBank(img_size=args.img_size, font_library=font_lib)
    bank_sec = time.perf_counter() - t_bank

    raw_model = LeJEPACharModel(
        d_enc=args.d_enc,
        proj_hidden_dim=args.proj_hidden_dim,
        sigreg_weight=args.sigreg_weight,
        sigreg_slices=args.sigreg_slices,
        sigreg_points=args.sigreg_points,
        sigreg_t_max=args.sigreg_t_max,
        sigreg_slice_chunk_size=args.sigreg_slice_chunk_size,
    ).to(device)

    if world_size > 1:
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)

    n_params = sum(p.numel() for p in raw_model.parameters())
    n_backbone = sum(p.numel() for p in raw_model.encoder.backbone.parameters())
    chars_per_batch_local = args.batch_mult * VOCAB_SIZE
    imgs_per_batch_local = chars_per_batch_local * args.num_views

    if is_main:
        print(
            f"[LeJEPA ResNet-18] Params: {n_params / 1e6:.2f}M total "
            f"(ResNet-18 backbone={n_backbone / 1e6:.2f}M, d_enc={args.d_enc}) | "
            f"batch={args.batch_mult}x{VOCAB_SIZE}={chars_per_batch_local} chars/gpu "
            f"({imgs_per_batch_local} views/gpu) | epochs={args.epochs} x {args.steps_per_epoch} steps | "
            f"world_size={world_size} | device={device} | amp={amp_dtype}"
        )
        print(
            f"[GlyphBank] {font_lib.summary(max_show=15)} | "
            f"{glyph_bank.num_variants} font-stroke variants built in {bank_sec:.2f}s"
        )

    model: nn.Module = raw_model
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model = DDP(raw_model, find_unused_parameters=False, **ddp_kwargs)

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    start_epoch = 0
    best_acc = 0.0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_acc = float(ckpt.get("best_acc", 0.0))
        if is_main:
            print(f"[LeJEPA ResNet-18] Resumed from {args.resume} at epoch {start_epoch} (best_acc={best_acc*100:.2f}%)")

    # Build fixed held-out linear probe datasets on rank 0 (deterministic across all eval epochs)
    probe_tr_imgs = probe_tr_labels = probe_va_imgs = probe_va_labels = None
    same_font_codebooks: list[torch.Tensor] = []
    same_font_queries: list[torch.Tensor] = []

    if is_main and args.probe_interval > 0:
        torch.manual_seed(args.seed + 7777)
        probe_tr_imgs, probe_tr_labels = glyph_bank.sample_labeled_set(
            samples_per_char=args.probe_train_per_char, device=torch.device("cpu"), apply_noise=True
        )
        probe_va_imgs, probe_va_labels = glyph_bank.sample_labeled_set(
            samples_per_char=args.probe_val_per_char, device=torch.device("cpu"), apply_noise=True
        )
        # Also build 6 same-font PIL codebooks + noisy queries to match HNetWorldModel decoding
        pil_renderer = CharImageRenderer(img_size=args.img_size, font_library=font_lib)
        eval_rng = np.random.default_rng(args.seed + 8888)
        all_ids_np = np.arange(VOCAB_SIZE, dtype=np.int64)
        for _ in range(args.probe_same_font_num):
            st = pil_renderer.sample_style(eval_rng, for_eval=False)
            same_font_codebooks.append(pil_renderer.render_codebook(st))
            same_font_queries.append(pil_renderer.render_sequence(all_ids_np, style=st, rng=eval_rng, return_uint8=False))
        # Reset training RNG seed
        torch.manual_seed(args.seed + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + rank)

    if world_size > 1:
        dist.barrier()

    wandb_run = None
    if is_main and not args.no_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config={
                "encoder_type": "resnet18",
                "img_size": args.img_size,
                "d_enc": args.d_enc,
                "proj_hidden_dim": args.proj_hidden_dim,
                "sigreg_weight": args.sigreg_weight,
                "sigreg_slices": args.sigreg_slices,
                "batch_mult": args.batch_mult,
                "chars_per_batch_per_gpu": chars_per_batch_local,
                "global_chars_per_batch": chars_per_batch_local * world_size,
                "num_views": args.num_views,
                "epochs": args.epochs,
                "steps_per_epoch": args.steps_per_epoch,
                "lr": args.lr,
                "min_lr": args.min_lr,
                "warmup_epochs": args.warmup_epochs,
                "probe_interval": args.probe_interval,
                "num_params": n_params,
                "num_fonts": len(font_lib),
                "world_size": world_size,
                "precision": str(amp_dtype),
            },
        )
        # Log a preview strip of augmented multi-view character tiles
        sample_views, _ = glyph_bank.sample_multiview_batch(batch_mult=1, num_views=args.num_views, device=torch.device("cpu"))
        # Show 8 characters across their V augmented views -> (V, 8, 3, H, W)
        preview = sample_views[:24].transpose(0, 1)  # (V, 24, 3, H, W)
        strip = make_char_sequence_strip_image(preview, max_rows=args.num_views, max_cols=24)
        wandb_run.log({"train/sample_augmented_views": wandb.Image(strip, caption="Rows = views of same chars")}, step=0)

    save_dir = Path(args.save_dir) if args.save_dir else None
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = args.warmup_epochs * args.steps_per_epoch
    global_step = start_epoch * args.steps_per_epoch

    # Epoch-0 baseline linear probe
    if start_epoch == 0 and args.probe_interval > 0:
        if is_main and probe_tr_imgs is not None:
            probe_m = run_linear_probe_eval(
                raw_model, probe_tr_imgs, probe_tr_labels, probe_va_imgs, probe_va_labels,
                same_font_codebooks, same_font_queries, device=device,
                probe_epochs=args.probe_epochs, probe_lr=args.probe_lr,
            )
            print(
                f"[Probe @ epoch   0] "
                f"backbone_top1={probe_m['probe/backbone_top1_acc']*100:.2f}% "
                f"(top5={probe_m['probe/backbone_top5_acc']*100:.2f}%) | "
                f"proj_top1={probe_m['probe/proj_top1_acc']*100:.2f}% | "
                f"cross_nn={probe_m['probe/cross_font_centroid_acc']*100:.2f}% | "
                f"same_font_nn={probe_m['probe/same_font_nn_acc']*100:.2f}%",
                flush=True,
            )
            if wandb_run is not None:
                wandb_run.log({"epoch": 0, **probe_m}, step=0)
        if world_size > 1:
            dist.barrier()

    model.train()
    try:
        for epoch in range(start_epoch + 1, args.epochs + 1):
            t_ep = time.perf_counter()
            ep_scalars = {
                "loss/total": 0.0,
                "loss/invariance": 0.0,
                "loss/sigreg": 0.0,
                "stats/z_std": 0.0,
                "stats/z_norm": 0.0,
                "stats/view_cos_sim": 0.0,
                "stats/cross_char_cos_sim": 0.0,
            }

            for _ in range(args.steps_per_epoch):
                lr = get_cosine_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                views, _ = glyph_bank.sample_multiview_batch(
                    batch_mult=args.batch_mult,
                    num_views=args.num_views,
                    device=device,
                )

                optimizer.zero_grad(set_to_none=True)
                autocast_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                    if (device.type == "cuda" and amp_dtype != torch.float32)
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    out = model(views)
                    loss = out.total_loss

                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                    optimizer.step()

                inv_s = 1.0 / float(args.steps_per_epoch)
                ep_scalars["loss/total"] += float(out.total_loss.item()) * inv_s
                ep_scalars["loss/invariance"] += float(out.inv_loss.item()) * inv_s
                ep_scalars["loss/sigreg"] += float(out.sigreg_loss.item()) * inv_s
                ep_scalars["stats/z_std"] += float(out.z_std.item()) * inv_s
                ep_scalars["stats/z_norm"] += float(out.z_norm.item()) * inv_s
                ep_scalars["stats/view_cos_sim"] += float(out.view_cos_sim.item()) * inv_s
                ep_scalars["stats/cross_char_cos_sim"] += float(out.cross_char_cos_sim.item()) * inv_s
                global_step += 1

            dt_ep = max(time.perf_counter() - t_ep, 1e-6)
            reduced = reduce_metrics_dict(ep_scalars, device=device, world_size=world_size)
            reduced["epoch"] = float(epoch)
            reduced["train/lr"] = lr
            reduced["train/imgs_per_sec"] = (imgs_per_batch_local * world_size * args.steps_per_epoch) / dt_ep

            if is_main:
                print(
                    f"epoch {epoch:3d}/{args.epochs} | "
                    f"tot={reduced['loss/total']:.4f} | "
                    f"inv={reduced['loss/invariance']:.4f} | "
                    f"sig={reduced['loss/sigreg']:.4f} | "
                    f"z_std={reduced['stats/z_std']:.2f} | "
                    f"cos(same/diff)={reduced['stats/view_cos_sim']:.2f}/{reduced['stats/cross_char_cos_sim']:.2f} | "
                    f"lr={lr:.2e} | {dt_ep:.1f}s",
                    flush=True,
                )
                if wandb_run is not None:
                    wandb_run.log(reduced, step=global_step)

            # Every 10 epochs (and final epoch): train linear probe on frozen representations
            if args.probe_interval > 0 and (epoch % args.probe_interval == 0 or epoch == args.epochs):
                if is_main and probe_tr_imgs is not None:
                    probe_m = run_linear_probe_eval(
                        raw_model, probe_tr_imgs, probe_tr_labels, probe_va_imgs, probe_va_labels,
                        same_font_codebooks, same_font_queries, device=device,
                        probe_epochs=args.probe_epochs, probe_lr=args.probe_lr,
                    )
                    acc = probe_m["probe/backbone_top1_acc"]
                    is_best = acc >= best_acc
                    if is_best:
                        best_acc = acc
                    print(
                        f"[Probe @ epoch {epoch:3d}] "
                        f"backbone_top1={acc*100:.2f}% (best={best_acc*100:.2f}%, top5={probe_m['probe/backbone_top5_acc']*100:.2f}%) | "
                        f"proj_top1={probe_m['probe/proj_top1_acc']*100:.2f}% | "
                        f"cross_nn={probe_m['probe/cross_font_centroid_acc']*100:.2f}% | "
                        f"same_font_nn={probe_m['probe/same_font_nn_acc']*100:.2f}%",
                        flush=True,
                    )
                    if wandb_run is not None:
                        wandb_run.log({"epoch": epoch, "probe/best_backbone_top1_acc": best_acc, **probe_m}, step=global_step)
                    if save_dir is not None and is_best:
                        save_encoder_checkpoint(
                            save_dir / "best_char_encoder.pt",
                            raw_model, optimizer, scaler, epoch, best_acc, args,
                        )
                if world_size > 1:
                    dist.barrier()

            # Periodic checkpointing
            if save_dir is not None and args.save_interval > 0 and (
                epoch % args.save_interval == 0 or epoch == args.epochs
            ):
                if is_main:
                    ckpt_path = save_dir / f"char_encoder_epoch_{epoch:04d}.pt"
                    save_encoder_checkpoint(ckpt_path, raw_model, optimizer, scaler, epoch, best_acc, args)
                    save_encoder_checkpoint(save_dir / "latest_char_encoder.pt", raw_model, optimizer, scaler, epoch, best_acc, args)
                    print(f"[Checkpoint] Saved to {ckpt_path}", flush=True)
                if world_size > 1:
                    dist.barrier()
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed()


if __name__ == "__main__":
    main()
