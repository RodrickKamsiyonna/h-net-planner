"""
Colored HTML tokenization visualization for WandB logging.

Renders Stage-1 (byte -> section) and Stage-2 (section -> higher-level section)
segmentations of corpus sequences using alternating pastel highlight colors so
every distinct tokenized section is visually clear in WandB.
"""

import html
from typing import List, Tuple

import torch

# 12 high-contrast, colorblind-friendly pastel background colors (paired with dark text)
SECTION_COLORS = [
    "#ffd6a5",  # peach
    "#caffbf",  # mint
    "#9bf6ff",  # sky
    "#bdb2ff",  # lavender
    "#ffc6ff",  # pink
    "#fdffb6",  # butter
    "#ffadad",  # coral
    "#a0c4ff",  # periwinkle
    "#d8f3dc",  # sage
    "#fde4cf",  # apricot
    "#e2ece9",  # seafoam
    "#f1c0e8",  # orchid
]

# Matching 256-color ANSI pastel background codes (paired with black text \033[30m)
ANSI_BG_COLORS = [
    223,  # peach
    194,  # mint
    159,  # sky
    183,  # lavender
    219,  # pink
    229,  # butter
    217,  # coral
    153,  # periwinkle
    157,  # sage
    224,  # apricot
    195,  # seafoam
    218,  # orchid
]
ANSI_RESET = "\033[0m"
ANSI_FG_DARK = "\033[30m"


def _extract_spans_from_boundaries(boundary_mask: List[bool]) -> List[Tuple[int, int]]:
    """
    Given a boolean boundary mask for one sequence (length L, boundary_mask[0] == True),
    returns list of half-open spans [(s_0, e_0), (s_1, e_1), ...] covering [0, L).
    """
    L = len(boundary_mask)
    if L == 0:
        return []
    starts = [i for i, b in enumerate(boundary_mask) if b]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    spans = []
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else L
        if e > s:
            spans.append((s, e))
    return spans


def _map_stage2_to_byte_spans(
    s1_byte_spans: List[Tuple[int, int]],
    s2_boundary_mask: List[bool],
) -> List[Tuple[int, int]]:
    """
    Maps Stage-2 chunk boundaries (defined over Stage-1 chunks) back to byte spans [start_byte, end_byte).
    """
    s2_chunk_spans = _extract_spans_from_boundaries(s2_boundary_mask)
    byte_spans: List[Tuple[int, int]] = []
    for c_start, c_end in s2_chunk_spans:
        b_start = s1_byte_spans[c_start][0]
        b_end = s1_byte_spans[c_end - 1][1]
        byte_spans.append((b_start, b_end))
    return byte_spans


def _render_sequence_html(
    seq_bytes: List[int],
    spans: List[Tuple[int, int]],
    seq_idx: int,
    stage_label: str,
    token_mse: List[float] | None = None,
) -> str:
    """
    Renders a single sequence's byte spans as colored HTML inline spans.
    """
    n_bytes = len(seq_bytes)
    n_sections = len(spans)
    compression = n_bytes / max(1, n_sections)

    parts = [
        f'<div style="margin-bottom:14px; padding:10px 12px; border:1px solid #d0d7de; '
        f'border-radius:6px; background:#ffffff; color:#1f2328;">',
        f'<div style="font-family:system-ui,sans-serif; font-size:12px; font-weight:600; '
        f'color:#57606a; margin-bottom:6px;">'
        f'{html.escape(stage_label)} &middot; Seq #{seq_idx + 1} &middot; '
        f'{n_bytes} bytes &rarr; {n_sections} sections ({compression:.2f} bytes/section)'
        f'</div>',
        f'<div style="font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; '
        f'font-size:13px; line-height:1.85; white-space:pre-wrap; word-break:break-word;">',
    ]

    for sec_idx, (s, e) in enumerate(spans):
        color = SECTION_COLORS[sec_idx % len(SECTION_COLORS)]
        raw_chunk = bytes(b for b in seq_bytes[s:e] if b < 254)  # strip BOS/EOS control bytes
        text = raw_chunk.decode("utf-8", errors="replace")
        escaped = html.escape(text)
        # Make trailing/leading whitespace visibly subtle inside colored pills
        mse_info = ""
        if token_mse is not None and s < len(token_mse):
            mse_info = f" | boundary MSE={token_mse[s]:.4f}"
        title = f"Section {sec_idx} | bytes [{s}:{e}] (len={e - s}){mse_info}"
        parts.append(
            f'<span title="{html.escape(title)}" '
            f'style="background-color:{color}; color:#111111; '
            f'padding:1px 2px; margin:0 1px 0 0; border-radius:3px; '
            f'border-right:1px solid rgba(0,0,0,0.12);">{escaped}</span>'
        )

    parts.append("</div></div>")
    return "".join(parts)


def render_tokenization_html(
    input_ids: torch.Tensor,
    stage1_boundary_mask: torch.Tensor,
    stage1_cu_seqlens: torch.Tensor,
    stage2_boundary_mask: torch.Tensor,
    stage2_cu_seqlens: torch.Tensor,
    stage1_token_mse: torch.Tensor | None = None,
    step: int = 0,
) -> Tuple[str, str, dict]:
    """
    Renders colored HTML tokenization pages for Stage 1 and Stage 2 across a batch
    of probe sequences (typically 10 sequences of training `seq_len`).

    Args:
        input_ids: (B, L) byte IDs.
        stage1_boundary_mask: (T1,) packed bool tensor.
        stage1_cu_seqlens: (B + 1,) cumulative lengths for Stage 1.
        stage2_boundary_mask: (T2,) packed bool tensor.
        stage2_cu_seqlens: (B + 1,) cumulative lengths for Stage 2.
        stage1_token_mse: optional (T1,) per-token MSE tensor.
        step: current training step for header display.

    Returns:
        (stage1_html, stage2_html, probe_stats_dict)
    """
    B, L = input_ids.shape
    ids_cpu = input_ids.detach().cpu().tolist()
    s1_mask_cpu = stage1_boundary_mask.detach().cpu().tolist()
    s1_cu = stage1_cu_seqlens.detach().cpu().tolist()
    s2_mask_cpu = stage2_boundary_mask.detach().cpu().tolist()
    s2_cu = stage2_cu_seqlens.detach().cpu().tolist()
    s1_mse_cpu = stage1_token_mse.detach().cpu().tolist() if stage1_token_mse is not None else None

    s1_blocks: List[str] = []
    s2_blocks: List[str] = []
    total_bytes = 0
    total_s1_sections = 0
    total_s2_sections = 0

    for b in range(B):
        b1_s, b1_e = s1_cu[b], s1_cu[b + 1]
        b2_s, b2_e = s2_cu[b], s2_cu[b + 1]

        seq_bytes = ids_cpu[b]
        seq_s1_mask = s1_mask_cpu[b1_s:b1_e]
        seq_s2_mask = s2_mask_cpu[b2_s:b2_e]
        seq_s1_mse = s1_mse_cpu[b1_s:b1_e] if s1_mse_cpu is not None else None

        s1_spans = _extract_spans_from_boundaries(seq_s1_mask)
        s2_byte_spans = _map_stage2_to_byte_spans(s1_spans, seq_s2_mask)

        total_bytes += len(seq_bytes)
        total_s1_sections += len(s1_spans)
        total_s2_sections += len(s2_byte_spans)

        s1_blocks.append(
            _render_sequence_html(
                seq_bytes=seq_bytes,
                spans=s1_spans,
                seq_idx=b,
                stage_label=f"Stage 1 (Step {step})",
                token_mse=seq_s1_mse,
            )
        )
        s2_blocks.append(
            _render_sequence_html(
                seq_bytes=seq_bytes,
                spans=s2_byte_spans,
                seq_idx=b,
                stage_label=f"Stage 2 (Step {step})",
                token_mse=None,
            )
        )

    s1_ratio = total_bytes / max(1, total_s1_sections)
    s2_ratio = total_bytes / max(1, total_s2_sections)
    s2_over_s1 = total_s1_sections / max(1, total_s2_sections)

    wrapper_open = (
        '<div style="background:#f6f8fa; padding:12px; border-radius:8px; '
        'font-family:system-ui,sans-serif;">'
    )
    s1_header = (
        f'<h3 style="margin:0 0 10px 0; color:#1f2328;">'
        f'Stage 1 Tokenization (Step {step}) &mdash; '
        f'Avg {s1_ratio:.2f} bytes/section ({B} sequences, {L} bytes each)</h3>'
    )
    s2_header = (
        f'<h3 style="margin:0 0 10px 0; color:#1f2328;">'
        f'Stage 2 Tokenization (Step {step}) &mdash; '
        f'Avg {s2_ratio:.2f} bytes/section ({s2_over_s1:.2f} Stage-1 chunks/section)</h3>'
    )

    stage1_html = wrapper_open + s1_header + "".join(s1_blocks) + "</div>"
    stage2_html = wrapper_open + s2_header + "".join(s2_blocks) + "</div>"

    stats = {
        "probe/stage1_bytes_per_section": s1_ratio,
        "probe/stage2_bytes_per_section": s2_ratio,
        "probe/stage2_chunks_per_section": s2_over_s1,
        "probe/stage1_total_sections": total_s1_sections,
        "probe/stage2_total_sections": total_s2_sections,
    }
    return stage1_html, stage2_html, stats


def _render_sequence_ansi(
    seq_bytes: List[int],
    spans: List[Tuple[int, int]],
    seq_idx: int,
    stage_label: str,
    max_bytes: int = 0,
) -> str:
    """
    Renders a single sequence's byte spans as ANSI 256-color background-highlighted text
    suitable for direct terminal / Kaggle notebook stdout display.
    """
    n_bytes = len(seq_bytes)
    n_sections = len(spans)
    compression = n_bytes / max(1, n_sections)

    header = (
        f"\033[1m[{stage_label} | Seq #{seq_idx + 1} | "
        f"{n_bytes} bytes -> {n_sections} sections ({compression:.2f} B/sec)]\033[0m\n"
    )

    chunks_out: List[str] = []
    for sec_idx, (s, e) in enumerate(spans):
        if max_bytes > 0 and s >= max_bytes:
            chunks_out.append("...")
            break
        e_clipped = min(e, max_bytes) if max_bytes > 0 else e
        bg = ANSI_BG_COLORS[sec_idx % len(ANSI_BG_COLORS)]
        style = f"\033[48;5;{bg}m{ANSI_FG_DARK}"
        raw_chunk = bytes(b for b in seq_bytes[s:e_clipped] if b < 254)
        text = raw_chunk.decode("utf-8", errors="replace")
        # Reset ANSI before any newline so the background color doesn't bleed across the terminal width
        text = text.replace("\r", "").replace("\n", f"↵{ANSI_RESET}\n{style}")
        chunks_out.append(f"{style}{text}{ANSI_RESET}")

    return header + "".join(chunks_out)


def render_tokenization_ansi(
    input_ids: torch.Tensor,
    stage1_boundary_mask: torch.Tensor,
    stage1_cu_seqlens: torch.Tensor,
    stage2_boundary_mask: torch.Tensor,
    stage2_cu_seqlens: torch.Tensor,
    step: int = 0,
    num_seqs: int = 2,
    max_bytes: int = 0,
) -> str:
    """
    Renders colored ANSI terminal output for both Stage 1 and Stage 2 tokenizations.
    """
    B = input_ids.shape[0]
    n_show = B if num_seqs <= 0 else min(B, num_seqs)

    ids_cpu = input_ids[:n_show].detach().cpu().tolist()
    s1_mask_cpu = stage1_boundary_mask.detach().cpu().tolist()
    s1_cu = stage1_cu_seqlens.detach().cpu().tolist()
    s2_mask_cpu = stage2_boundary_mask.detach().cpu().tolist()
    s2_cu = stage2_cu_seqlens.detach().cpu().tolist()

    lines: List[str] = [
        f"\n{'=' * 72}",
        f" Tokenization Visualization @ Step {step} (showing {n_show}/{B} probe seqs)",
        f"{'=' * 72}",
    ]

    for b in range(n_show):
        b1_s, b1_e = s1_cu[b], s1_cu[b + 1]
        b2_s, b2_e = s2_cu[b], s2_cu[b + 1]

        s1_spans = _extract_spans_from_boundaries(s1_mask_cpu[b1_s:b1_e])
        s2_byte_spans = _map_stage2_to_byte_spans(s1_spans, s2_mask_cpu[b2_s:b2_e])

        lines.append(
            _render_sequence_ansi(
                ids_cpu[b], s1_spans, seq_idx=b, stage_label=f"Stage 1 @ step {step}", max_bytes=max_bytes
            )
        )
        lines.append(
            _render_sequence_ansi(
                ids_cpu[b], s2_byte_spans, seq_idx=b, stage_label=f"Stage 2 @ step {step}", max_bytes=max_bytes
            )
        )
        lines.append("-" * 72)

    return "\n".join(lines) + "\n"
