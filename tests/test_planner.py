"""
Unit and integration tests for H-Net Planner (2-stage Hierarchical JEPA Tokenizer with SIGReg).
"""

import os
import subprocess
import sys

import torch
import torch.nn as nn

from hnet.models.config_planner import HNetPlannerConfig, PlannerSSMConfig
from hnet.models.planner import HNetPlanner, PositionAwareBoundaryEncoder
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

    indep_outs = [mamba(s).squeeze(0) for s in seqs]
    expected = torch.cat(indep_outs, dim=0)

    packed = torch.cat([s.squeeze(0) for s in seqs], dim=0).unsqueeze(0)
    cu_seqlens = torch.tensor([0, 5, 16, 23, 36], dtype=torch.long)
    seq_idx = get_seq_idx(cu_seqlens)
    actual = mamba(packed, seq_idx=seq_idx).squeeze(0)

    max_diff = (actual - expected).abs().max().item()
    assert max_diff < 1e-4, f"Packed seq_idx mismatch: max_diff={max_diff}"
    print(f"[PASS] test_pure_mamba2_seq_idx_isolation (max_diff={max_diff:.2e})")


def test_position_aware_boundary_encoder():
    """
    PositionAwareBoundaryEncoder must:
      1. Strictly isolate boundaries (modifying section 0 has ZERO effect on section 1).
      2. Preserve token order ("cat" != "act").
      3. Preserve section length ("a" != "aa").
      4. Produce exact next_cu_seqlens and clean gradients.
    """
    torch.manual_seed(7)
    enc = PositionAwareBoundaryEncoder(d_in=32, d_out=48, encoder_mult=2)
    enc.eval()

    # 1. Strict intra-boundary isolation across 2 sequences / 4 sections
    z1 = torch.randn(9, 32, requires_grad=True)
    cu_seqlens = torch.tensor([0, 5, 9], dtype=torch.long)
    boundary_mask = torch.tensor([True, False, False, True, False, True, True, False, False])
    out1, next_cu, next_max = enc(z1, boundary_mask, cu_seqlens)
    assert next_cu.tolist() == [0, 2, 4]
    assert next_max == 2
    assert out1.shape == (4, 48)

    # Perturb ONLY tokens in section 0 ([0, 1, 2]) -> sections 1, 2, 3 must be identical!
    z1_mod = z1.detach().clone()
    z1_mod[:3] = torch.randn(3, 32) * 10.0
    out1_mod, _, _ = enc(z1_mod, boundary_mask, cu_seqlens)
    assert (out1[0] - out1_mod[0]).abs().max().item() > 1e-2, "Section 0 should change"
    assert torch.allclose(out1[1:], out1_mod[1:], atol=1e-6), "Other sections leaked across boundary!"

    # Verify gradients back to z1
    out1.sum().backward()
    assert z1.grad is not None and z1.grad.abs().sum() > 0

    # 2. Order sensitivity: [c, a, t] vs [a, c, t]
    c_vec, a_vec, t_vec = torch.randn(3, 32)
    cat_in = torch.stack([c_vec, a_vec, t_vec], dim=0)
    act_in = torch.stack([a_vec, c_vec, t_vec], dim=0)
    b_single = torch.tensor([True, False, False])
    cu_single = torch.tensor([0, 3], dtype=torch.long)
    z_cat, _, _ = enc(cat_in, b_single, cu_single)
    z_act, _, _ = enc(act_in, b_single, cu_single)
    order_diff = (z_cat - z_act).norm().item()
    assert order_diff > 0.1, f"Combiner failed to distinguish order: diff={order_diff}"

    # 3. Length sensitivity: [a] vs [a, a]
    z_a, _, _ = enc(a_vec.unsqueeze(0), torch.tensor([True]), torch.tensor([0, 1]))
    z_aa, _, _ = enc(torch.stack([a_vec, a_vec]), torch.tensor([True, False]), torch.tensor([0, 2]))
    len_diff = (z_a - z_aa).norm().item()
    assert len_diff > 0.1, f"Combiner failed to distinguish length: diff={len_diff}"

    print(
        f"[PASS] test_position_aware_boundary_encoder "
        f"(order_diff={order_diff:.3f}, len_diff={len_diff:.3f}, cross_boundary_leak=0.0)"
    )


def test_sigreg_anti_collapse():
    """
    SIGReg should be small for N(0, I), large for collapsed tensors,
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

    assert loss_collapsed > loss_gauss * 20
    assert loss_low_rank > loss_gauss * 5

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
    """End-to-end forward, backward (all params receive grad), HTML & ANSI viz."""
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
    s2_lens = (out.stage2.cu_seqlens[1:] - out.stage2.cu_seqlens[:-1]).tolist()
    assert all(1 <= l <= 96 for l in s2_lens), f"Invalid Stage 2 lengths: {s2_lens}"

    out.total_loss.backward()
    missing_grads = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_grads, f"Parameters missing gradients: {missing_grads}"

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
        "--viz-print-seqs",
        "1",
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
    test_position_aware_boundary_encoder()
    test_sigreg_anti_collapse()
    test_hnet_planner_end_to_end_and_viz()
    test_default_config_instantiation()
    test_ddp_2rank_training_smoke()
    print("\nALL TESTS PASSED!")
