"""
Planning evaluation metrics, HTML/terminal visualizers, and character-tile strip renderers
for Weights & Biases logging in the H-Net Visual World Model Planner.
"""

import html
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch

from hnet.models.planner import PlanningEvalResult
from hnet.utils.data import EvalPlanningBatch


def _char_accuracy(preds: List[str], targets: List[str]) -> float:
    total = 0
    correct = 0
    for p, t in zip(preds, targets):
        n = min(len(p), len(t))
        total += n
        correct += sum(1 for i in range(n) if p[i] == t[i])
    return float(correct) / float(max(1, total))


def compute_planning_metrics(
    batch: EvalPlanningBatch,
    result: PlanningEvalResult,
) -> dict[str, float]:
    """Computes scalar planning metrics for logging to WandB and stdout."""
    goal_acc_init = _char_accuracy(result.decoded_goal_init, batch.goal_texts)
    goal_acc_final = _char_accuracy(result.decoded_goal_final, batch.goal_texts)
    inter_acc_init = _char_accuracy(result.decoded_inter_init, batch.inter_texts)
    inter_acc_final = _char_accuracy(result.decoded_inter_final, batch.inter_texts)

    full_preds = [i + g for i, g in zip(result.decoded_inter_final, result.decoded_goal_final)]
    full_targets = [i + g for i, g in zip(batch.inter_texts, batch.goal_texts)]
    full_acc_final = _char_accuracy(full_preds, full_targets)

    reduction_pct = (
        100.0 * (result.goal_mse_init - result.goal_mse_final) / max(result.goal_mse_init, 1e-8)
    )

    metrics = {
        "eval/goal_mse_init": result.goal_mse_init,
        "eval/goal_mse_final": result.goal_mse_final,
        "eval/goal_mse_reduction_pct": reduction_pct,
        "eval/goal_char_acc_init": goal_acc_init,
        "eval/goal_char_acc_final": goal_acc_final,
        "eval/inter_char_acc_init": inter_acc_init,
        "eval/inter_char_acc_final": inter_acc_final,
        "eval/full_horizon_char_acc_final": full_acc_final,
        "eval/plan_action_norm": result.action_norm_final,
    }
    if result.inter_mse_init is not None:
        metrics["eval/inter_mse_init"] = result.inter_mse_init
    if result.inter_mse_final is not None:
        metrics["eval/inter_mse_final"] = result.inter_mse_final
    return metrics


def render_planning_html(
    batch: EvalPlanningBatch,
    result: PlanningEvalResult,
    metrics: dict[str, float],
    step: int,
) -> str:
    """Renders an HTML planning comparison table for WandB."""
    rows: List[str] = []
    for idx in range(len(batch.prompt_texts)):
        st = batch.styles[idx]
        mse0 = result.goal_mse_per_sample_init[idx]
        mse1 = result.goal_mse_per_sample_final[idx]
        red = 100.0 * (mse0 - mse1) / max(mse0, 1e-8)

        swatch = (
            f'<span style="display:inline-block; padding:2px 6px; border-radius:4px; '
            f'background:{st.hex_bg()}; color:{st.hex_fg()}; border:1px solid #cbd5e1; '
            f'font-size:11px; font-weight:600;">{html.escape(st.font_name)} '
            f'({st.font_size}px, {st.angle:+.1f}&deg;)</span>'
        )
        rows.append(
            f'<tr style="border-bottom:1px solid #e2e8f0;">'
            f'<td style="padding:8px; vertical-align:top;">#{idx + 1}<br>{swatch}</td>'
            f'<td style="padding:8px; font-family:monospace; white-space:pre-wrap;">'
            f'<b>Prompt:</b> {html.escape(repr(batch.prompt_texts[idx]))}<br>'
            f'<b>True Mid:</b> <span style="background:#dcfce7;padding:1px 3px;">{html.escape(repr(batch.inter_texts[idx]))}</span><br>'
            f'<b>Plan Mid (init):</b> <span style="background:#f1f5f9;padding:1px 3px;">{html.escape(repr(result.decoded_inter_init[idx]))}</span><br>'
            f'<b>Plan Mid (opt):</b> <span style="background:#dbeafe;padding:1px 3px;">{html.escape(repr(result.decoded_inter_final[idx]))}</span>'
            f'</td>'
            f'<td style="padding:8px; font-family:monospace; white-space:pre-wrap;">'
            f'<b>True Goal:</b> <span style="background:#dcfce7;padding:1px 3px;">{html.escape(repr(batch.goal_texts[idx]))}</span><br>'
            f'<b>Goal (init):</b> <span style="background:#f1f5f9;padding:1px 3px;">{html.escape(repr(result.decoded_goal_init[idx]))}</span><br>'
            f'<b>Goal (opt):</b> <span style="background:#fef3c7;padding:1px 3px;">{html.escape(repr(result.decoded_goal_final[idx]))}</span>'
            f'</td>'
            f'<td style="padding:8px; font-family:monospace; white-space:nowrap;">'
            f'{mse0:.4f} &rarr; <b>{mse1:.4f}</b><br>({red:+.1f}%)'
            f'</td>'
            f'</tr>'
        )

    header = (
        f'<div style="background:#f8fafc; padding:12px; border-radius:8px; font-family:system-ui,sans-serif; color:#0f172a;">'
        f'<h3 style="margin:0 0 8px 0;">H-Net World Model Planning Eval @ Step {step}</h3>'
        f'<div style="font-size:13px; margin-bottom:10px; color:#334155;">'
        f'Goal MSE: <b>{metrics["eval/goal_mse_init"]:.4f} &rarr; {metrics["eval/goal_mse_final"]:.4f}</b> '
        f'({metrics["eval/goal_mse_reduction_pct"]:+.1f}%) &middot; '
        f'Goal Char Acc: <b>{metrics["eval/goal_char_acc_final"] * 100:.1f}%</b> &middot; '
        f'Mid Char Acc: <b>{metrics["eval/inter_char_acc_final"] * 100:.1f}%</b>'
        f'</div>'
        f'<table style="width:100%; border-collapse:collapse; background:#ffffff; border:1px solid #cbd5e1; font-size:12px;">'
        f'<thead><tr style="background:#f1f5f9; text-align:left;">'
        f'<th style="padding:8px;">Sample / Style</th>'
        f'<th style="padding:8px;">Prompt &amp; Planned Intermediate</th>'
        f'<th style="padding:8px;">Target &amp; Achieved Goal</th>'
        f'<th style="padding:8px;">Goal MSE</th>'
        f'</tr></thead><tbody>'
    )
    return header + "".join(rows) + "</tbody></table></div>"


def render_planning_terminal(
    batch: EvalPlanningBatch,
    result: PlanningEvalResult,
    metrics: dict[str, float],
    step: int,
    max_show: int = 4,
) -> str:
    """Formats a crisp terminal summary of planning evaluation for Kaggle stdout."""
    lines = [
        f"\n{'=' * 78}",
        f" Planning Eval @ Step {step} | "
        f"Goal MSE: {metrics['eval/goal_mse_init']:.4f} -> {metrics['eval/goal_mse_final']:.4f} "
        f"({metrics['eval/goal_mse_reduction_pct']:+.1f}%) | "
        f"Goal Acc: {metrics['eval/goal_char_acc_final'] * 100:.1f}% | "
        f"Mid Acc: {metrics['eval/inter_char_acc_final'] * 100:.1f}%",
        f"{'=' * 78}",
    ]
    n_show = min(max_show, len(batch.prompt_texts))
    for i in range(n_show):
        st = batch.styles[i]
        m0 = result.goal_mse_per_sample_init[i]
        m1 = result.goal_mse_per_sample_final[i]
        lines.append(
            f"[{i + 1}] Font={st.font_name} ({st.font_size}px, rot={st.angle:+.1f}deg) | "
            f"GoalMSE: {m0:.4f} -> {m1:.4f}"
        )
        lines.append(f"    Prompt   : {batch.prompt_texts[i]!r}")
        lines.append(
            f"    True Mid : {batch.inter_texts[i]!r}  |  Plan Mid (opt): {result.decoded_inter_final[i]!r}"
        )
        lines.append(
            f"    True Goal: {batch.goal_texts[i]!r}  |  Achieved Goal : {result.decoded_goal_final[i]!r}"
        )
    lines.append("=" * 78 + "\n")
    return "\n".join(lines)


def make_char_sequence_strip_image(
    images: torch.Tensor,
    max_rows: int = 4,
    max_cols: int = 24,
    pad: int = 2,
) -> Image.Image:
    """
    Creates a visual RGB strip grid from a batch of rendered character-sequence images
    `(B, L, 3, H, W)` (uint8 or float in [-1, 1]) for visual verification in WandB.
    """
    B, L, C, H, W = images.shape
    rows = min(B, max_rows)
    cols = min(L, max_cols)
    sub = images[:rows, :cols].detach().cpu()
    if sub.dtype != torch.uint8:
        sub = ((sub.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)

    grid_h = rows * H + (rows + 1) * pad
    grid_w = cols * W + (cols + 1) * pad
    canvas = np.full((grid_h, grid_w, 3), 240, dtype=np.uint8)

    arr = sub.permute(0, 1, 3, 4, 2).numpy()  # (rows, cols, H, W, 3)
    for r in range(rows):
        y0 = pad + r * (H + pad)
        for c in range(cols):
            x0 = pad + c * (W + pad)
            canvas[y0 : y0 + H, x0 : x0 + W] = arr[r, c]

    return Image.fromarray(canvas, mode="RGB")
