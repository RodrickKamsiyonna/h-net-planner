#!/usr/bin/env python3
"""
DDP + WandB training and gradient-based planning evaluation script for the
H-Net Visual World Model Planner on FineWeb-Edu, targeting Kaggle 2x T4 GPUs
(as well as single-GPU / A100 / CPU).

Example (Kaggle 2x T4 DDP):
    NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 train_planner.py \
        --config configs/hnet_world_model.json \
        --seq-len 128 \
        --batch-size 4 \
        --grad-accum-steps 4 \
        --max-steps 20000 \
        --eval-interval 500 \
        --wandb-log-interval 500 \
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

from hnet.models.config_planner import HNetWorldModelConfig
from hnet.models.planner import HNetWorldModel
from hnet.utils.char_render import FontLibrary
from hnet.utils.data import (
    EvalPlanningBatch,
    FineWebEduCharImageDataset,
    SyntheticCharImageDataset,
    collect_eval_planning_batch,
)
from hnet.utils.viz import (
    compute_planning_metrics,
    make_char_sequence_strip_image,
    render_planning_html,
    render_planning_terminal,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train H-Net Visual World Model Planner")

    # Model & config
    p.add_argument("--config", type=str, default="configs/hnet_world_model.json")
    p.add_argument("--encoder-type", type=str, choices=["cnn", "resnet18"], default=None, help="Character encoder type")
    p.add_argument("--pretrained-encoder", type=str, default=None, help="Path to LeJEPA pretrained char encoder ckpt")
    p.add_argument(
        "--freeze-encoder",
        action="store_true",
        default=False,
        help="Freeze character encoder (automatically enabled by default when --pretrained-encoder is set)",
    )
    p.add_argument(
        "--unfreeze-encoder",
        action="store_true",
        default=False,
        help="Allow gradients into a --pretrained-encoder during H-Net training (fine-tuning)",
    )
    p.add_argument("--img-size", type=int, default=None, help="Override character image size (default 32)")
    p.add_argument("--d-enc", type=int, default=None, help="Override character encoder embedding dim")
    p.add_argument("--d-action", type=int, default=None, help="Override latent action dim (default 128)")
    p.add_argument("--sigreg-weight", type=float, default=None)
    p.add_argument("--sigreg-slices", type=int, default=None)
    p.add_argument("--kl-weight", type=float, default=None)
    p.add_argument("--kl-warmup-steps", type=int, default=None)
    p.add_argument("--kl-free-bits", type=float, default=None)
    p.add_argument("--ratio-loss-weight", type=float, default=None)
    p.add_argument("--detach-targets", action="store_true", default=False)
    p.add_argument(
        "--mamba-backend",
        type=str,
        choices=["auto", "mamba_ssm", "pytorch"],
        default="auto",
        help="Force Mamba-2 backend ('auto' uses mamba_ssm on CUDA if installed, else PureMamba2)",
    )

    # Data & visual augmentations
    p.add_argument("--dataset-name", type=str, default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", type=str, default="sample-10BT")
    p.add_argument("--seq-len", type=int, default=128, help="Training character sequence length")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--fonts-dir", type=str, nargs="*", default=None, help="Optional extra font directories")
    p.add_argument("--pixel-noise-std", type=float, default=0.015, help="Optional GPU Gaussian pixel noise std")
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

    # Planning evaluation (every 500 steps by default)
    p.add_argument("--eval-interval", type=int, default=500, help="Run planning eval every N steps")
    p.add_argument("--eval-num-seqs", type=int, default=6, help="Number of held-out sequences for planning eval")
    p.add_argument("--prompt-len", type=int, default=None, help="Prompt length for planning eval")
    p.add_argument("--inter-len", type=int, default=None, help="Intermediate horizon length to plan")
    p.add_argument("--goal-len", type=int, default=None, help="Goal sequence length to achieve")
    p.add_argument("--plan-steps", type=int, default=None, help="Action optimization iterations during eval")
    p.add_argument("--plan-lr", type=float, default=None, help="Action optimization learning rate during eval")
    p.add_argument("--plan-prior-weight", type=float, default=None, help="Prior L2 regularization on planned actions")

    # Logging & checkpoints
    p.add_argument("--log-interval", type=int, default=50, help="Stdout print interval (steps)")
    p.add_argument("--wandb-log-interval", type=int, default=500, help="WandB scalar logging interval (steps)")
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


def get_kl_weight(step: int, target_kl_weight: float, kl_warmup_steps: int) -> float:
    if kl_warmup_steps <= 0 or step >= kl_warmup_steps:
        return target_kl_weight
    # Ramp smoothly from 10% to 100% of target KL weight (avoids step-0 copying AND posterior collapse)
    frac = 0.1 + 0.9 * (float(step) / float(max(1, kl_warmup_steps)))
    return target_kl_weight * frac


def reduce_metrics_dict(metrics: dict[str, float], device: torch.device, world_size: int) -> dict[str, float]:
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return metrics
    keys = sorted(metrics.keys())
    vals = torch.tensor([metrics[k] for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    vals /= float(world_size)
    return {k: float(v) for k, v in zip(keys, vals.tolist())}


def run_planning_eval(
    raw_model: HNetWorldModel,
    eval_batch: EvalPlanningBatch,
    config: HNetWorldModelConfig,
    step: int,
    wandb_run,
    save_dir: Optional[Path] = None,
) -> dict[str, float]:
    """
    Runs:
      1. Teacher-forced 1-step next-state prediction & nearest-neighbor accuracy
      2. Autoregressive rollout + gradient-based latent action optimization toward the goal
      3. Same-font nearest-neighbor decoding of intermediate & goal states
      4. WandB logging (metrics, HTML table, WandB Table, rendered char-tile preview)
    """
    one_step_metrics = raw_model.evaluate_one_step(
        full_images=eval_batch.full_images,
        full_char_ids=eval_batch.full_char_ids,
        codebook_images=eval_batch.codebook_images,
    )

    plan_res = raw_model.plan_to_goal(
        prompt_images=eval_batch.prompt_images,
        goal_images=eval_batch.goal_images,
        codebook_images=eval_batch.codebook_images,
        inter_len=config.inter_len,
        inter_images=eval_batch.inter_images,
        plan_steps=config.plan_steps,
        plan_lr=config.plan_lr,
        plan_prior_weight=config.plan_prior_weight,
    )

    plan_metrics = compute_planning_metrics(eval_batch, plan_res)
    all_metrics = {**one_step_metrics, **plan_metrics}

    print(
        render_planning_terminal(eval_batch, plan_res, all_metrics, step=step, max_show=4),
        flush=True,
    )
    print(
        f"[1-Step Eval @ step {step}] "
        f"MSE(act)={one_step_metrics['eval/one_step_mse_with_action']:.4f} | "
        f"MSE(zero)={one_step_metrics['eval/one_step_mse_zero_action']:.4f} | "
        f"NN_Acc(act)={one_step_metrics['eval/one_step_nn_acc_with_action'] * 100:.1f}% | "
        f"NN_Acc(zero)={one_step_metrics['eval/one_step_nn_acc_zero_action'] * 100:.1f}% | "
        f"Enc_Codebook_Acc={one_step_metrics['eval/encoder_codebook_acc'] * 100:.1f}%",
        flush=True,
    )

    html_report = render_planning_html(eval_batch, plan_res, all_metrics, step=step)
    if save_dir is not None:
        eval_dir = save_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / f"plan_step_{step:07d}.html").write_text(html_report, encoding="utf-8")

    if wandb_run is not None:
        import wandb

        table = wandb.Table(
            columns=[
                "sample",
                "font",
                "prompt",
                "true_inter",
                "plan_inter_init",
                "plan_inter_opt",
                "true_goal",
                "plan_goal_init",
                "plan_goal_opt",
                "goal_mse_init",
                "goal_mse_final",
            ]
        )
        for i in range(len(eval_batch.prompt_texts)):
            table.add_data(
                i,
                eval_batch.styles[i].font_name,
                eval_batch.prompt_texts[i],
                eval_batch.inter_texts[i],
                plan_res.decoded_inter_init[i],
                plan_res.decoded_inter_final[i],
                eval_batch.goal_texts[i],
                plan_res.decoded_goal_init[i],
                plan_res.decoded_goal_final[i],
                plan_res.goal_mse_per_sample_init[i],
                plan_res.goal_mse_per_sample_final[i],
            )

        payload = {
            **all_metrics,
            "eval/planning_report": wandb.Html(html_report, inject=False),
            "eval/planning_table": table,
        }
        if step == 0:
            strip_img = make_char_sequence_strip_image(eval_batch.full_images, max_rows=4, max_cols=24)
            payload["eval/sample_char_images"] = wandb.Image(
                strip_img, caption="Eval rendered character sequences (multi-font + visual augmentations)"
            )
        wandb_run.log(payload, step=step)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return all_metrics


def save_checkpoint(
    path: Path,
    raw_model: HNetWorldModel,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    config: HNetWorldModelConfig,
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

    # Load & apply CLI overrides to config
    config = HNetWorldModelConfig.from_json(args.config)
    if args.encoder_type is not None:
        config.encoder_type = args.encoder_type
    if args.pretrained_encoder is not None and args.encoder_type is None:
        # Auto-detect encoder_type & d_enc from LeJEPA checkpoint metadata
        _meta = torch.load(args.pretrained_encoder, map_location="cpu", weights_only=False)
        if "encoder_type" in _meta:
            config.encoder_type = _meta["encoder_type"]
        if "proj_hidden_dim" in _meta:
            config.proj_hidden_dim = int(_meta["proj_hidden_dim"])
    if args.img_size is not None:
        config.img_size = args.img_size
    if args.d_enc is not None:
        config.d_enc = args.d_enc
    if args.d_action is not None:
        config.d_action = args.d_action
    if args.sigreg_weight is not None:
        config.sigreg_weight = args.sigreg_weight
    if args.sigreg_slices is not None:
        config.sigreg_slices = args.sigreg_slices
    if args.kl_weight is not None:
        config.kl_weight = args.kl_weight
    if args.kl_warmup_steps is not None:
        config.kl_warmup_steps = args.kl_warmup_steps
    if args.kl_free_bits is not None:
        config.kl_free_bits = args.kl_free_bits
    if args.ratio_loss_weight is not None:
        config.ratio_loss_weight = args.ratio_loss_weight
    if args.detach_targets:
        config.detach_targets = True
    if args.prompt_len is not None:
        config.prompt_len = args.prompt_len
    if args.inter_len is not None:
        config.inter_len = args.inter_len
    if args.goal_len is not None:
        config.goal_len = args.goal_len
    if args.plan_steps is not None:
        config.plan_steps = args.plan_steps
    if args.plan_lr is not None:
        config.plan_lr = args.plan_lr
    if args.plan_prior_weight is not None:
        config.plan_prior_weight = args.plan_prior_weight
    if args.mamba_backend == "mamba_ssm":
        config.ssm_cfg.use_mamba_ssm = True
    elif args.mamba_backend == "pytorch":
        config.ssm_cfg.use_mamba_ssm = False
    config.validate()

    amp_dtype, use_scaler = resolve_precision(args.precision, device)

    # Discover available fonts (rank 0 reports summary)
    font_lib = FontLibrary(extra_font_dirs=args.fonts_dir)

    # Build model
    raw_model = HNetWorldModel(config=config).to(device)
    if args.pretrained_encoder is not None:
        should_freeze = not args.unfreeze_encoder
        ckpt_meta = raw_model.load_pretrained_char_encoder(
            args.pretrained_encoder, freeze=should_freeze
        )
        if is_main:
            print(
                f"[H-Net World Model] Loaded pretrained {config.encoder_type} encoder from "
                f"{args.pretrained_encoder} (epoch={ckpt_meta.get('epoch')}, "
                f"best_acc={ckpt_meta.get('best_acc', 0.0)*100:.2f}%, frozen={should_freeze})"
            )
    elif args.freeze_encoder:
        raw_model._encoder_frozen = True
        raw_model.char_encoder.eval()
        for p in raw_model.char_encoder.parameters():
            p.requires_grad_(False)
    n_params = sum(p.numel() for p in raw_model.parameters())
    n_params_main = sum(p.numel() for p in raw_model.backbone.parameters()) + sum(
        p.numel() for p in raw_model.predictor.parameters()
    )
    n_params_enc = sum(p.numel() for p in raw_model.char_encoder.parameters()) + sum(
        p.numel() for p in raw_model.action_encoder.parameters()
    )
    if is_main:
        print(
            f"[H-Net World Model] Params: {n_params / 1e6:.2f}M total "
            f"(main={n_params_main / 1e6:.2f}M, encoders={n_params_enc / 1e6:.2f}M) | "
            f"img={config.img_size}x{config.img_size} | d_enc={config.d_enc} | d_action={config.d_action} | "
            f"arch={config.arch_layout} | d_model={config.d_model} | "
            f"backend={raw_model.mamba_backend()} | world_size={world_size} | "
            f"device={device} | amp={amp_dtype}"
        )
        print(f"[FontLibrary] {font_lib.summary(max_show=15)}")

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
            print(f"[H-Net World Model] Resumed from {args.resume} at step {start_step}")

    # Collect held-out planning evaluation batch on rank 0
    eval_batch: Optional[EvalPlanningBatch] = None
    if is_main and args.eval_interval > 0:
        print(
            f"[H-Net World Model] Collecting {args.eval_num_seqs} held-out planning eval sequences "
            f"(prompt={config.prompt_len}, inter={config.inter_len}, goal={config.goal_len})..."
        )
        eval_batch = collect_eval_planning_batch(
            num_seqs=args.eval_num_seqs,
            prompt_len=config.prompt_len,
            inter_len=config.inter_len,
            goal_len=config.goal_len,
            img_size=config.img_size,
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config,
            synthetic=args.synthetic_data,
            seed=args.seed + 999,
            extra_font_dirs=args.fonts_dir,
            font_library=font_lib,
        )

    if world_size > 1:
        dist.barrier()

    # Streaming training dataset
    if args.synthetic_data:
        dataset = SyntheticCharImageDataset(
            seq_len=args.seq_len,
            img_size=config.img_size,
            rank=rank,
            world_size=world_size,
            seed=args.seed,
            extra_font_dirs=args.fonts_dir,
        )
    else:
        dataset = FineWebEduCharImageDataset(
            seq_len=args.seq_len,
            img_size=config.img_size,
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config,
            rank=rank,
            world_size=world_size,
            skip_docs=max(64, args.eval_num_seqs * 6),
            seed=args.seed,
            extra_font_dirs=args.fonts_dir,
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
                "num_params_main": n_params_main,
                "num_params_encoders": n_params_enc,
                "num_fonts": len(font_lib),
                "font_names": font_lib.font_names[:30],
            },
        )

    save_dir = Path(args.save_dir) if args.save_dir else None
    model.train()

    # Initial step-0 planning evaluation (fresh runs)
    if start_step == 0 and args.eval_interval > 0:
        if is_main and eval_batch is not None:
            run_planning_eval(
                raw_model=raw_model,
                eval_batch=eval_batch,
                config=config,
                step=0,
                wandb_run=wandb_run,
                save_dir=save_dir,
            )
        if world_size > 1:
            dist.barrier()

    t0 = time.perf_counter()
    chars_since_log = 0
    wandb_window_scalars: dict[str, float] = {}
    wandb_window_count = 0

    try:
        for step in range(start_step + 1, args.max_steps + 1):
            lr = get_cosine_lr(step - 1, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
            eff_kl_w = get_kl_weight(step - 1, config.kl_weight, config.kl_warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            n_chunk = config.num_chunking_stages()
            accum_scalars: dict[str, float] = {
                "loss/total": 0.0,
                "loss/mse": 0.0,
                "loss/sigreg": 0.0,
                "loss/sigreg_weighted": 0.0,
                "loss/kl": 0.0,
                "loss/kl_nats_raw": 0.0,
                "loss/kl_per_dim": 0.0,
                "loss/kl_weighted": 0.0,
                "loss/ratio": 0.0,
                "loss/ratio_weighted": 0.0,
                "stats/z_std": 0.0,
                "stats/z_norm": 0.0,
                "stats/cos_sim_adj": 0.0,
                "stats/action_mu_norm": 0.0,
                "stats/action_std": 0.0,
            }
            for s_idx in range(n_chunk):
                accum_scalars[f"hnet/stage{s_idx + 1}_boundary_rate"] = 0.0
                accum_scalars[f"hnet/stage{s_idx + 1}_compression_ratio"] = 0.0

            for micro in range(args.grad_accum_steps):
                images_u8, _char_ids = next(data_iter)
                images = images_u8.to(device=device, non_blocking=True)
                # Normalize uint8 -> [-1, 1] float on GPU + optional light pixel noise augmentation
                images = images.float().div_(127.5).sub_(1.0)
                if args.pixel_noise_std > 0.0:
                    images = (images + torch.randn_like(images) * args.pixel_noise_std).clamp_(-1.0, 1.0)

                chars_since_log += int(images.shape[0] * images.shape[1] * world_size)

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
                        out = model(images, kl_weight_override=eff_kl_w)
                        loss = out.total_loss / float(args.grad_accum_steps)

                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                inv_accum = 1.0 / float(args.grad_accum_steps)
                mse_v = float(out.mse_loss.item())
                sig_v = float(out.sigreg_loss.item())
                kl_v = float(out.kl_loss.item())
                kl_raw_v = float(out.kl_nats_raw.item())
                kl_pd_v = float(out.kl_per_dim.item())
                rat_v = float(out.ratio_loss.item())

                accum_scalars["loss/total"] += float(out.total_loss.item()) * inv_accum
                accum_scalars["loss/mse"] += mse_v * inv_accum
                accum_scalars["loss/sigreg"] += sig_v * inv_accum
                accum_scalars["loss/sigreg_weighted"] += (config.sigreg_weight * sig_v) * inv_accum
                accum_scalars["loss/kl"] += kl_v * inv_accum
                accum_scalars["loss/kl_nats_raw"] += kl_raw_v * inv_accum
                accum_scalars["loss/kl_per_dim"] += kl_pd_v * inv_accum
                accum_scalars["loss/kl_weighted"] += (eff_kl_w * kl_v) * inv_accum
                accum_scalars["loss/ratio"] += rat_v * inv_accum
                accum_scalars["loss/ratio_weighted"] += (config.ratio_loss_weight * rat_v) * inv_accum
                accum_scalars["stats/z_std"] += float(out.z_std.item()) * inv_accum
                accum_scalars["stats/z_norm"] += float(out.z_norm.item()) * inv_accum
                accum_scalars["stats/cos_sim_adj"] += float(out.cos_sim_adj.item()) * inv_accum
                accum_scalars["stats/action_mu_norm"] += float(out.action_mu_norm.item()) * inv_accum
                accum_scalars["stats/action_std"] += float(out.action_std_mean.item()) * inv_accum

                for s_idx, br in enumerate(out.boundary_rates):
                    rate = max(float(br.item()), 1e-6)
                    accum_scalars[f"hnet/stage{s_idx + 1}_boundary_rate"] += rate * inv_accum
                    accum_scalars[f"hnet/stage{s_idx + 1}_compression_ratio"] += (1.0 / rate) * inv_accum

            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())

            if scaler is not None and scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            # Track rolling average for WandB logging interval
            for k, v in accum_scalars.items():
                wandb_window_scalars[k] = wandb_window_scalars.get(k, 0.0) + v
            wandb_window_count += 1

            # Stdout progress logging
            if step % args.log_interval == 0 or step == 1 or step == args.max_steps:
                reduced = reduce_metrics_dict(accum_scalars, device=device, world_size=world_size)
                dt = max(time.perf_counter() - t0, 1e-6)
                chars_per_sec = chars_since_log / dt
                t0 = time.perf_counter()
                chars_since_log = 0

                if is_main:
                    comp_str = ", ".join(
                        f"s{i + 1}={reduced[f'hnet/stage{i + 1}_compression_ratio']:.2f}x"
                        for i in range(n_chunk)
                    )
                    print(
                        f"step {step:6d}/{args.max_steps} | "
                        f"tot={reduced['loss/total']:.4f} | "
                        f"mse={reduced['loss/mse']:.4f} | "
                        f"sig={reduced['loss/sigreg']:.4f} | "
                        f"kl={reduced['loss/kl_nats_raw']:.2f}n (w={eff_kl_w:.4f}) | "
                        f"rat={reduced['loss/ratio']:.4f} ({comp_str}) | "
                        f"z_std={reduced['stats/z_std']:.2f} | "
                        f"a_std={reduced['stats/action_std']:.2f} | "
                        f"lr={lr:.2e} | {chars_per_sec:.0f} ch/s",
                        flush=True,
                    )

            # WandB scalar logging (every --wandb-log-interval steps, default 500, plus step 1 & final)
            should_log_wandb = (
                args.wandb_log_interval > 0
                and (step % args.wandb_log_interval == 0 or step == 1 or step == args.max_steps)
            )
            if should_log_wandb:
                avg_window = {k: v / float(max(1, wandb_window_count)) for k, v in wandb_window_scalars.items()}
                reduced_wb = reduce_metrics_dict(avg_window, device=device, world_size=world_size)
                reduced_wb["train/lr"] = lr
                reduced_wb["train/kl_weight"] = eff_kl_w
                reduced_wb["train/grad_norm"] = grad_norm
                wandb_window_scalars.clear()
                wandb_window_count = 0
                if is_main and wandb_run is not None:
                    wandb_run.log(reduced_wb, step=step)

            # Planning evaluation every 500 steps
            if args.eval_interval > 0 and step % args.eval_interval == 0:
                if is_main and eval_batch is not None:
                    run_planning_eval(
                        raw_model=raw_model,
                        eval_batch=eval_batch,
                        config=config,
                        step=step,
                        wandb_run=wandb_run,
                        save_dir=save_dir,
                    )
                if world_size > 1:
                    dist.barrier()

            # Checkpointing
            if save_dir is not None and args.save_interval > 0 and (
                step % args.save_interval == 0 or step == args.max_steps
            ):
                if is_main:
                    ckpt_path = save_dir / f"hnet_world_model_step_{step:07d}.pt"
                    save_checkpoint(ckpt_path, raw_model, optimizer, scaler, step, config)
                    print(f"[Checkpoint] Saved to {ckpt_path}", flush=True)
                if world_size > 1:
                    dist.barrier()
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed()


if __name__ == "__main__":
    main()
