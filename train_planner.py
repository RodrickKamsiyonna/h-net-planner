#!/usr/bin/env python3
"""
DDP + WandB training script for H-Net Planner (2-Stage Delta-H Predictive Tokenizer
with SIGReg on FineWeb-Edu), targeting Kaggle 2x T4 GPUs (as well as single-GPU / CPU).

Example (Kaggle 2x T4 DDP):
    torchrun --standalone --nproc_per_node=2 train_planner.py \
        --config configs/hnet_planner_2stage.json \
        --seq-len 1024 \
        --batch-size 4 \
        --grad-accum-steps 4 \
        --max-steps 20000 \
        --viz-interval 500 \
        --wandb-project hnet-planner
"""

import argparse
import contextlib
import math
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from hnet.models.config_planner import HNetPlannerConfig
from hnet.models.planner import HNetPlanner
from hnet.utils.data import (
    FineWebEduByteDataset,
    SyntheticByteDataset,
    collect_probe_sequences,
)
from hnet.utils.viz import render_tokenization_ansi, render_tokenization_html


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train H-Net Planner (2-stage Delta-H tokenizer)")

    # Model & config
    p.add_argument("--config", type=str, default="configs/hnet_planner_2stage.json")
    p.add_argument("--d-stage1", type=int, default=None, help="Override Stage 1 d_model")
    p.add_argument("--d-stage2", type=int, default=None, help="Override Stage 2 d_model")
    p.add_argument("--n-layers-stage1", type=int, default=None, help="Override Stage 1 layers")
    p.add_argument("--n-layers-stage2", type=int, default=None, help="Override Stage 2 layers")
    p.add_argument("--sigreg-weight-stage1", type=float, default=None)
    p.add_argument("--sigreg-weight-stage2", type=float, default=None)
    p.add_argument("--sigreg-slices", type=int, default=None)
    p.add_argument("--stage2-loss-weight", type=float, default=None)
    p.add_argument("--anchor-weight", type=float, default=None, help="Optional current-token anchor weight (default 0.0)")
    p.add_argument("--detach-between-stages", action="store_true", default=False)
    p.add_argument(
        "--mamba-backend",
        type=str,
        choices=["auto", "mamba_ssm", "pytorch"],
        default="auto",
        help="Force Mamba-2 backend ('auto' uses mamba_ssm on CUDA if installed, else PureMamba2)",
    )

    # Data
    p.add_argument("--dataset-name", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", type=str, default="sample-10BT")
    p.add_argument("--seq-len", type=int, default=1024, help="Training byte sequence length")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--synthetic-data", action="store_true", help="Use offline synthetic text")

    # Optimization
    p.add_argument("--batch-size", type=int, default=4, help="Per-GPU micro-batch size")
    p.add_argument("--grad-accum-steps", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--max-steps", type=int, default=20000, help="Total optimizer steps")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--precision", type=str, choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--seed", type=int, default=42)

    # Logging, visualization & checkpoints
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--viz-interval", type=int, default=500, help="Log tokenization HTML every N steps")
    p.add_argument("--viz-num-seqs", type=int, default=10, help="Number of corpus sequences to visualize")
    p.add_argument(
        "--viz-print-seqs",
        type=int,
        default=2,
        help="Number of probe sequences to print with ANSI colors in terminal (0=all, -1=disable)",
    )
    p.add_argument(
        "--viz-print-bytes",
        type=int,
        default=0,
        help="Max bytes per sequence printed in terminal (0=full sequence)",
    )
    p.add_argument("--save-interval", type=int, default=2000)
    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")

    # WandB
    p.add_argument("--wandb-project", type=str, default="hnet-planner")
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--no-wandb", action="store_true", help="Disable WandB logging")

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
    """
    Returns (autocast_dtype, use_grad_scaler).
    T4 GPUs (compute capability 7.5) default to fp16 + GradScaler.
    Ampere+ GPUs (compute capability >= 8.0) default to bf16.
    """
    if device.type != "cuda":
        return torch.float32, False

    if precision == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            return torch.bfloat16, False
        return torch.float16, True
    if precision == "fp16":
        return torch.float16, True
    if precision == "bf16":
        return torch.bfloat16, False
    return torch.float32, False


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or getattr(param, "_no_weight_decay", False)
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def get_cosine_lr(step: int, max_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def reduce_metrics_dict(metrics: dict[str, float], device: torch.device, world_size: int) -> dict[str, float]:
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return metrics
    keys = sorted(metrics.keys())
    vals = torch.tensor([metrics[k] for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    vals /= float(world_size)
    return {k: float(v) for k, v in zip(keys, vals.tolist())}


@torch.no_grad()
def run_probe_visualization(
    raw_model: HNetPlanner,
    probe_ids: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
    step: int,
    wandb_run,
    save_dir: Optional[Path] = None,
    print_seqs: int = 2,
    print_bytes: int = 0,
) -> dict:
    raw_model.eval()
    probe_dev = probe_ids.to(device=device, non_blocking=True)

    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if (device.type == "cuda" and amp_dtype != torch.float32)
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        out = raw_model(probe_dev)

    stage1_html, stage2_html, probe_stats = render_tokenization_html(
        input_ids=probe_ids,
        stage1_boundary_mask=out.stage1.boundary_mask,
        stage1_cu_seqlens=out.stage1.cu_seqlens,
        stage2_boundary_mask=out.stage2.boundary_mask,
        stage2_cu_seqlens=out.stage2.cu_seqlens,
        stage1_token_mse=out.stage1.token_mse,
        step=step,
    )

    if print_seqs >= 0:
        ansi_text = render_tokenization_ansi(
            input_ids=probe_ids,
            stage1_boundary_mask=out.stage1.boundary_mask,
            stage1_cu_seqlens=out.stage1.cu_seqlens,
            stage2_boundary_mask=out.stage2.boundary_mask,
            stage2_cu_seqlens=out.stage2.cu_seqlens,
            step=step,
            num_seqs=print_seqs,
            max_bytes=print_bytes,
        )
        print(ansi_text, flush=True)

    if save_dir is not None:
        viz_dir = save_dir / "viz"
        viz_dir.mkdir(parents=True, exist_ok=True)
        (viz_dir / f"stage1_step_{step:07d}.html").write_text(stage1_html, encoding="utf-8")
        (viz_dir / f"stage2_step_{step:07d}.html").write_text(stage2_html, encoding="utf-8")

    if wandb_run is not None:
        import wandb

        wandb_run.log(
            {
                "viz/stage1_tokenization": wandb.Html(stage1_html, inject=False),
                "viz/stage2_tokenization": wandb.Html(stage2_html, inject=False),
                **probe_stats,
                "probe/stage1_mse": float(out.stage1.mse_loss.item()),
                "probe/stage1_sigreg": float(out.stage1.sigreg_loss.item()),
                "probe/stage2_mse": float(out.stage2.mse_loss.item()),
                "probe/stage2_sigreg": float(out.stage2.sigreg_loss.item()),
            },
            step=step,
        )

    raw_model.train()
    return probe_stats


def save_checkpoint(
    path: Path,
    raw_model: HNetPlanner,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    config: HNetPlannerConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "config": config.to_dict(),
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    # Load & optionally override config
    config = HNetPlannerConfig.from_json(args.config)
    if args.d_stage1 is not None:
        config.d_model[0] = args.d_stage1
    if args.d_stage2 is not None:
        config.d_model[1] = args.d_stage2
    if args.n_layers_stage1 is not None:
        config.n_layers[0] = args.n_layers_stage1
    if args.n_layers_stage2 is not None:
        config.n_layers[1] = args.n_layers_stage2
    if args.sigreg_weight_stage1 is not None:
        config.sigreg_weight_stage1 = args.sigreg_weight_stage1
    if args.sigreg_weight_stage2 is not None:
        config.sigreg_weight_stage2 = args.sigreg_weight_stage2
    if args.sigreg_slices is not None:
        config.sigreg_slices = args.sigreg_slices
    if args.stage2_loss_weight is not None:
        config.stage2_loss_weight = args.stage2_loss_weight
    if args.anchor_weight is not None:
        config.anchor_weight = args.anchor_weight
    if args.detach_between_stages:
        config.detach_between_stages = True
    if args.mamba_backend == "mamba_ssm":
        config.ssm_cfg.use_mamba_ssm = True
    elif args.mamba_backend == "pytorch":
        config.ssm_cfg.use_mamba_ssm = False
    config.validate()

    amp_dtype, use_scaler = resolve_precision(args.precision, device)

    # Build model
    raw_model = HNetPlanner(config=config).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    if is_main:
        print(
            f"[H-Net Planner] Params: {n_params / 1e6:.2f}M | "
            f"d_model={config.d_model} | n_layers={config.n_layers} | "
            f"backend={raw_model.mamba_backend()} | world_size={world_size} | "
            f"device={device} | amp={amp_dtype}"
        )

    model: torch.nn.Module = raw_model
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model = DDP(raw_model, find_unused_parameters=False, **ddp_kwargs)

    optimizer = build_optimizer(raw_model, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    start_step = 0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        if is_main:
            print(f"[H-Net Planner] Resumed from {args.resume} at step {start_step}")

    # Collect held-out corpus probe sequences on rank 0 for WandB tokenization visualization
    probe_ids: Optional[torch.Tensor] = None
    if is_main and args.viz_interval > 0:
        print(f"[H-Net Planner] Collecting {args.viz_num_seqs} probe sequences (len={args.seq_len})...")
        probe_ids = collect_probe_sequences(
            num_seqs=args.viz_num_seqs,
            seq_len=args.seq_len,
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config,
            synthetic=args.synthetic_data,
        )

    if world_size > 1:
        dist.barrier()

    # Streaming training dataset
    if args.synthetic_data:
        dataset = SyntheticByteDataset(
            seq_len=args.seq_len,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
        )
    else:
        dataset = FineWebEduByteDataset(
            seq_len=args.seq_len,
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config,
            rank=rank,
            world_size=world_size,
            skip_docs=max(64, args.viz_num_seqs * 4),
            seed=args.seed,
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    data_iter = iter(loader)

    # WandB init (rank 0 only)
    wandb_run = None
    if is_main and not args.no_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config={
                **config.to_dict(),
                "seq_len": args.seq_len,
                "batch_size_per_gpu": args.batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "global_batch_size": args.batch_size * args.grad_accum_steps * world_size,
                "lr": args.lr,
                "min_lr": args.min_lr,
                "warmup_steps": args.warmup_steps,
                "max_steps": args.max_steps,
                "world_size": world_size,
                "precision": str(amp_dtype),
                "mamba_backend": raw_model.mamba_backend(),
                "num_params": n_params,
            },
        )

    save_dir = Path(args.save_dir) if args.save_dir else None
    model.train()

    # Initial visualization at step 0 (if starting fresh)
    if start_step == 0 and args.viz_interval > 0:
        if is_main and probe_ids is not None:
            run_probe_visualization(
                raw_model=raw_model,
                probe_ids=probe_ids,
                device=device,
                amp_dtype=amp_dtype,
                step=0,
                wandb_run=wandb_run,
                save_dir=save_dir,
                print_seqs=args.viz_print_seqs,
                print_bytes=args.viz_print_bytes,
            )
        if world_size > 1:
            dist.barrier()

    t0 = time.perf_counter()
    bytes_since_log = 0

    try:
        for step in range(start_step + 1, args.max_steps + 1):
            lr = get_cosine_lr(step - 1, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            # Accumulate logging scalars over microsteps
            accum_scalars = {
                "loss/total": 0.0,
                "loss/stage1_mse": 0.0,
                "loss/stage1_sigreg": 0.0,
                "loss/stage1_anchor": 0.0,
                "loss/stage1_total": 0.0,
                "loss/stage2_mse": 0.0,
                "loss/stage2_sigreg": 0.0,
                "loss/stage2_anchor": 0.0,
                "loss/stage2_total": 0.0,
                "tokenizer/stage1_boundary_rate": 0.0,
                "tokenizer/stage2_boundary_rate": 0.0,
                "tokenizer/stage1_compression_ratio": 0.0,
                "tokenizer/stage2_compression_ratio": 0.0,
                "tokenizer/stage2_total_compression_ratio": 0.0,
                "stats/stage1_h_std": 0.0,
                "stats/stage1_h_norm": 0.0,
                "stats/stage1_delta_h_std": 0.0,
                "stats/stage1_delta_h_norm": 0.0,
                "stats/stage1_cos_sim_adj": 0.0,
                "stats/stage2_h_std": 0.0,
                "stats/stage2_h_norm": 0.0,
                "stats/stage2_delta_h_std": 0.0,
                "stats/stage2_delta_h_norm": 0.0,
                "stats/stage2_cos_sim_adj": 0.0,
            }

            for micro in range(args.grad_accum_steps):
                input_ids = next(data_iter).to(device=device, non_blocking=True)
                bytes_since_log += input_ids.numel() * world_size

                sync_ctx = (
                    model.no_sync()
                    if (world_size > 1 and micro < args.grad_accum_steps - 1)
                    else contextlib.nullcontext()
                )
                autocast_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                    if (device.type == "cuda" and amp_dtype != torch.float32)
                    else contextlib.nullcontext()
                )

                with sync_ctx:
                    with autocast_ctx:
                        out = model(input_ids)
                        loss = out.total_loss / float(args.grad_accum_steps)

                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                inv_accum = 1.0 / float(args.grad_accum_steps)
                s1_rate = max(float(out.stage1.boundary_rate.item()), 1e-6)
                s2_rate = max(float(out.stage2.boundary_rate.item()), 1e-6)
                s1_comp = 1.0 / s1_rate
                s2_comp = 1.0 / s2_rate

                accum_scalars["loss/total"] += float(out.total_loss.item()) * inv_accum
                accum_scalars["loss/stage1_mse"] += float(out.stage1.mse_loss.item()) * inv_accum
                accum_scalars["loss/stage1_sigreg"] += float(out.stage1.sigreg_loss.item()) * inv_accum
                accum_scalars["loss/stage1_anchor"] += float(out.stage1.anchor_loss.item()) * inv_accum
                accum_scalars["loss/stage1_total"] += float(out.stage1.total_loss.item()) * inv_accum
                accum_scalars["loss/stage2_mse"] += float(out.stage2.mse_loss.item()) * inv_accum
                accum_scalars["loss/stage2_sigreg"] += float(out.stage2.sigreg_loss.item()) * inv_accum
                accum_scalars["loss/stage2_anchor"] += float(out.stage2.anchor_loss.item()) * inv_accum
                accum_scalars["loss/stage2_total"] += float(out.stage2.total_loss.item()) * inv_accum
                accum_scalars["tokenizer/stage1_boundary_rate"] += s1_rate * inv_accum
                accum_scalars["tokenizer/stage2_boundary_rate"] += s2_rate * inv_accum
                accum_scalars["tokenizer/stage1_compression_ratio"] += s1_comp * inv_accum
                accum_scalars["tokenizer/stage2_compression_ratio"] += s2_comp * inv_accum
                accum_scalars["tokenizer/stage2_total_compression_ratio"] += (s1_comp * s2_comp) * inv_accum
                accum_scalars["stats/stage1_h_std"] += float(out.stage1.h_std.item()) * inv_accum
                accum_scalars["stats/stage1_h_norm"] += float(out.stage1.h_norm.item()) * inv_accum
                accum_scalars["stats/stage1_delta_h_std"] += float(out.stage1.delta_h_std.item()) * inv_accum
                accum_scalars["stats/stage1_delta_h_norm"] += float(out.stage1.delta_h_norm.item()) * inv_accum
                accum_scalars["stats/stage1_cos_sim_adj"] += float(out.stage1.cos_sim_adj.item()) * inv_accum
                accum_scalars["stats/stage2_h_std"] += float(out.stage2.h_std.item()) * inv_accum
                accum_scalars["stats/stage2_h_norm"] += float(out.stage2.h_norm.item()) * inv_accum
                accum_scalars["stats/stage2_delta_h_std"] += float(out.stage2.delta_h_std.item()) * inv_accum
                accum_scalars["stats/stage2_delta_h_norm"] += float(out.stage2.delta_h_norm.item()) * inv_accum
                accum_scalars["stats/stage2_cos_sim_adj"] += float(out.stage2.cos_sim_adj.item()) * inv_accum

            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())

            if scaler is not None and scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            # Logging
            if step % args.log_interval == 0 or step == 1 or step == args.max_steps:
                reduced = reduce_metrics_dict(accum_scalars, device=device, world_size=world_size)
                dt = max(time.perf_counter() - t0, 1e-6)
                bytes_per_sec = bytes_since_log / dt
                t0 = time.perf_counter()
                bytes_since_log = 0

                reduced["train/lr"] = lr
                reduced["train/grad_norm"] = grad_norm
                reduced["train/bytes_per_sec"] = bytes_per_sec

                if is_main:
                    print(
                        f"step {step:6d}/{args.max_steps} | "
                        f"loss {reduced['loss/total']:.4f} | "
                        f"s1(mse={reduced['loss/stage1_mse']:.4f}, sig={reduced['loss/stage1_sigreg']:.4f}, "
                        f"comp={reduced['tokenizer/stage1_compression_ratio']:.2f}x, "
                        f"h_std={reduced['stats/stage1_h_std']:.2f}, cos={reduced['stats/stage1_cos_sim_adj']:.2f}) | "
                        f"s2(mse={reduced['loss/stage2_mse']:.4f}, sig={reduced['loss/stage2_sigreg']:.4f}, "
                        f"comp={reduced['tokenizer/stage2_total_compression_ratio']:.2f}x, "
                        f"h_std={reduced['stats/stage2_h_std']:.2f}, cos={reduced['stats/stage2_cos_sim_adj']:.2f}) | "
                        f"lr={lr:.2e} | {bytes_per_sec / 1e3:.1f} kB/s"
                    )
                    if wandb_run is not None:
                        wandb_run.log(reduced, step=step)

            # Tokenization visualization every 500 steps
            if args.viz_interval > 0 and step % args.viz_interval == 0:
                if is_main and probe_ids is not None:
                    probe_stats = run_probe_visualization(
                        raw_model=raw_model,
                        probe_ids=probe_ids,
                        device=device,
                        amp_dtype=amp_dtype,
                        step=step,
                        wandb_run=wandb_run,
                        save_dir=save_dir,
                        print_seqs=args.viz_print_seqs,
                        print_bytes=args.viz_print_bytes,
                    )
                    print(
                        f"[Viz @ step {step}] Stage 1: {probe_stats['probe/stage1_bytes_per_section']:.2f} B/sec | "
                        f"Stage 2: {probe_stats['probe/stage2_bytes_per_section']:.2f} B/sec"
                    )
                if world_size > 1:
                    dist.barrier()

            # Checkpointing
            if save_dir is not None and args.save_interval > 0 and (
                step % args.save_interval == 0 or step == args.max_steps
            ):
                if is_main:
                    ckpt_path = save_dir / f"hnet_planner_step_{step:07d}.pt"
                    save_checkpoint(ckpt_path, raw_model, optimizer, scaler, step, config)
                    print(f"[Checkpoint] Saved to {ckpt_path}")
                if world_size > 1:
                    dist.barrier()
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed()


if __name__ == "__main__":
    main()
