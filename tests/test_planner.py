"""
Unit and integration tests for H-Net Planner (Delta-H Predictive Tokenizer with SIGReg).
"""

import os
import subprocess
import sys

import torch
import torch.nn as nn

from hnet.models.config_planner import HNetPlannerConfig, PlannerSSMConfig
from hnet.models.planner import DeltaHPoolLayer, HNetPlanner
from hnet.modules.mamba2_fallback import PureMamba2
from hnet.modules.sigreg import SIGReg
from hnet.modules.utils import get_seq_idx
from hnet.utils.data import collect_probe_sequences
from hnet.utils.viz import render_tokenization_ansi, render_tokenization_html


def test_pure_mamba2_seq_idx_isolation():
    """Packed PureMamba2 with seq_idx must match running each sequence independently."""
    torch.manual_seed(0)
    mamba = PureMamba2(d_model=64, d_state=16, d_conv=4, expand=2, headdim=32, chunk_size=8)
    mamba.eval()

    lens = [5, 11, 7, 13]
    seqs = [torch.randn(1, L, 64) for L in lens]

    # Run individually
    indep_outs = [mamba(s).squeeze(0) for s in seqs]
    expected = torch.cat(indep_outs, dim=0)

    # Run packed with seq_idx
    packed = torch.cat([s.squeeze(0) for s in seqs], dim=0).unsqueeze(0)
    cu_seqlens = torch.tensor([0, 5, 16, 23, 36], dtype=torch.long)
    seq_idx = get_seq_idx(cu_seqlens)
    actual = mamba(packed, seq_idx=seq_idx).squeeze(0)

    max_diff = (actual - expected).abs().max().item()
    assert max_diff < 1e-4, f"Packed seq_idx mismatch: max_diff={max_diff}"
    print(f"[PASS] test_pure_mamba2_seq_idx_isolation (max_diff={max_diff:.2e})")


def test_delta_h_pool_layer_exact_math():
    """
    DeltaHPoolLayer must compute h[e] - h[s - 1] (with h[-1] = 0 for the first section
    of each sequence) and preserve exact per-sequence cu_seqlens + gradients.
    """
    pool = DeltaHPoolLayer()
    # Two packed sequences: seq 0 has len 5, seq 1 has len 4
    h = torch.arange(9 * 3, dtype=torch.float32).reshape(9, 3).requires_grad_(True)
    cu_seqlens = torch.tensor([0, 5, 9], dtype=torch.long)
    # Seq 0 sections: [0,1,2] and [3,4] -> boundaries at 0, 3
    # Seq 1 sections: [5] and [6,7,8]   -> boundaries at 5, 6
    boundary_mask = torch.tensor([True, False, False, True, False, True, True, False, False])

    pooled, next_cu, next_max = pool(h, boundary_mask, cu_seqlens)

    assert next_cu.tolist() == [0, 2, 4], f"Unexpected next_cu_seqlens: {next_cu.tolist()}"
    assert next_max == 2, f"Unexpected next_max_seqlen: {next_max}"

    expected = torch.stack(
        [
            h[2],          # seq 0, section [0..2]: h[2] - 0
            h[4] - h[2],   # seq 0, section [3..4]: h[4] - h[2]
            h[5],          # seq 1, section [5..5]: h[5] - 0 (MUST NOT subtract h[4]!)
            h[8] - h[5],   # seq 1, section [6..8]: h[8] - h[5]
        ],
        dim=0,
    )
    assert torch.allclose(pooled, expected), "Pooled delta_h values did not match exact formula"

    # Verify gradient flow back to h
    pooled.sum().backward()
    assert h.grad is not None and h.grad.abs().sum() > 0
    print("[PASS] test_delta_h_pool_layer_exact_math")


def test_sigreg_anti_collapse():
    """
    SIGReg should be small for N(0, I), large for collapsed (zeros/constant) tensors,
    and push collapsed embeddings toward unit variance under gradient descent.
    """
    torch.manual_seed(42)
    sigreg = SIGReg(num_slices=128, num_points=17, t_max=3.0)

    gauss = torch.randn(2048, 64)
    collapsed = torch.zeros(2048, 64)
    low_rank = torch.randn(2048, 1).expand(2048, 64).clone()

    loss_gauss = sigreg(gauss).item()
    loss_collapsed = sigreg(collapsed).item()
    loss_low_rank = sigreg(low_rank).item()

    assert loss_collapsed > loss_gauss * 20, (
        f"SIGReg should strongly penalize collapse: gauss={loss_gauss:.4f}, collapsed={loss_collapsed:.4f}"
    )
    assert loss_low_rank > loss_gauss * 5, (
        f"SIGReg should penalize dimensional collapse: gauss={loss_gauss:.4f}, low_rank={loss_low_rank:.4f}"
    )

    # Verify optimization drives near-collapsed embeddings to unit std
    z = nn.Parameter(torch.randn(512, 32) * 0.1)
    opt = torch.optim.Adam([z], lr=0.1)
    for _ in range(40):
        opt.zero_grad()
        loss = sigreg(z)
        loss.backward()
        opt.step()
    final_std = z.detach().std().item()
    assert 0.7 < final_std < 1.3, f"Expected SIGReg to restore std ~1.0, got {final_std:.3f}"
    print(
        f"[PASS] test_sigreg_anti_collapse "
        f"(gauss={loss_gauss:.4f}, collapsed={loss_collapsed:.4f}, final_std={final_std:.2f})"
    )


def test_hnet_planner_end_to_end_and_viz():
    """End-to-end forward, backward (all params receive grad), and WandB HTML viz."""
    torch.manual_seed(123)
    cfg = HNetPlannerConfig(
        vocab_size=256,
        d_model=[64, 96],
        n_layers=[2, 2],
        ssm_cfg=PlannerSSMConfig(d_conv=4, expand=2, d_state=16, headdim=32, chunk_size=16, use_mamba_ssm=False),
        sigreg_slices=64,
    )
    model = HNetPlanner(cfg)

    probe_ids = collect_probe_sequences(num_seqs=4, seq_len=96, synthetic=True)
    out = model(probe_ids)

    assert torch.isfinite(out.total_loss), f"Non-finite loss: {out.total_loss}"
    assert out.stage1.cu_seqlens.tolist() == [0, 96, 192, 288, 384]
    # Stage 2 sequences should be shorter than Stage 1 and may have different lengths
    s2_lens = (out.stage2.cu_seqlens[1:] - out.stage2.cu_seqlens[:-1]).tolist()
    assert all(1 <= l <= 96 for l in s2_lens), f"Invalid Stage 2 lengths: {s2_lens}"

    out.total_loss.backward()
    missing_grads = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_grads, f"Parameters missing gradients: {missing_grads}"

    # Verify HTML rendering
    s1_html, s2_html, stats = render_tokenization_html(
        input_ids=probe_ids,
        stage1_boundary_mask=out.stage1.boundary_mask,
        stage1_cu_seqlens=out.stage1.cu_seqlens,
        stage2_boundary_mask=out.stage2.boundary_mask,
        stage2_cu_seqlens=out.stage2.cu_seqlens,
        stage1_token_mse=out.stage1.token_mse,
        step=500,
    )
    assert "Stage 1 Tokenization (Step 500)" in s1_html
    assert "Stage 2 Tokenization (Step 500)" in s2_html
    assert "<span " in s1_html and "<span " in s2_html
    assert stats["probe/stage1_bytes_per_section"] >= 1.0
    assert stats["probe/stage2_bytes_per_section"] >= stats["probe/stage1_bytes_per_section"]

    ansi_out = render_tokenization_ansi(
        input_ids=probe_ids,
        stage1_boundary_mask=out.stage1.boundary_mask,
        stage1_cu_seqlens=out.stage1.cu_seqlens,
        stage2_boundary_mask=out.stage2.boundary_mask,
        stage2_cu_seqlens=out.stage2.cu_seqlens,
        step=500,
        num_seqs=2,
    )
    assert "\033[48;5;" in ansi_out and "Stage 1 @ step 500" in ansi_out and "Stage 2 @ step 500" in ansi_out
    print(
        f"[PASS] test_hnet_planner_end_to_end_and_viz "
        f"(s2_lens={s2_lens}, s1_comp={stats['probe/stage1_bytes_per_section']:.2f}x, "
        f"s2_comp={stats['probe/stage2_bytes_per_section']:.2f}x)"
    )


def test_default_config_instantiation():
    """Verify configs/hnet_planner_2stage.json loads cleanly with d_model=[512, 768]."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = HNetPlannerConfig.from_json(os.path.join(repo_root, "configs", "hnet_planner_2stage.json"))
    assert cfg.d_model == [512, 768]
    assert cfg.n_layers == [4, 4]
    model = HNetPlanner(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PASS] test_default_config_instantiation (params={n_params / 1e6:.2f}M)")


def test_ddp_2rank_training_smoke():
    """Run a 2-rank torchrun DDP smoke test (CPU gloo) including viz logging at step 2."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        os.path.join(repo_root, "train_planner.py"),
        "--config",
        os.path.join(repo_root, "configs", "hnet_planner_2stage.json"),
        "--d-stage1",
        "64",
        "--d-stage2",
        "96",
        "--n-layers-stage1",
        "2",
        "--n-layers-stage2",
        "2",
        "--sigreg-slices",
        "32",
        "--seq-len",
        "64",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "2",
        "--max-steps",
        "2",
        "--log-interval",
        "1",
        "--viz-interval",
        "2",
        "--viz-num-seqs",
        "4",
        "--save-interval",
        "0",
        "--num-workers",
        "0",
        "--synthetic-data",
        "--no-wandb",
        "--mamba-backend",
        "pytorch",
        "--save-dir",
        "/tmp/hnet_planner_ddp_smoke",
    ]
    res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, f"DDP smoke test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "[Viz @ step 2]" in res.stdout, f"Viz step not executed:\n{res.stdout}"
    print("[PASS] test_ddp_2rank_training_smoke")


if __name__ == "__main__":
    test_pure_mamba2_seq_idx_isolation()
    test_delta_h_pool_layer_exact_math()
    test_sigreg_anti_collapse()
    test_hnet_planner_end_to_end_and_viz()
    test_default_config_instantiation()
    test_ddp_2rank_training_smoke()
    print("\nALL TESTS PASSED!")
