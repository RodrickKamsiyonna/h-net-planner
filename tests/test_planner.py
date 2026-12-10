"""
Comprehensive unit & integration test suite for the H-Net Visual World Model Planner.

Covers:
  1. Multi-font discovery, sequence-level visual augmentations, and same-font codebook rendering.
  2. T4/CPU pure-PyTorch fallbacks for H-Net (Mamba-2 SSD, DeChunkLayer EMA, RoPE, CausalMHA SDPA).
  3. 1-stage and 2-stage HNetWorldModel forward/backward with SIGReg + KL + MSE + H-Net ratio loss.
  4. DDP safety: verifies 100% of parameters receive non-None finite gradients (no unused params).
  5. Strict causality check on next-state predictions.
  6. Autoregressive rollout + gradient-based latent action optimization reducing goal MSE
     and decoding intermediate/goal states via same-font nearest-neighbor codebook lookup.
  7. End-to-end training + eval smoke test using synthetic data.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

from hnet.models.config_planner import (
    HNetWorldModelConfig,
    WorldModelAttnConfig,
    WorldModelSSMConfig,
)
from hnet.models.planner import HNetWorldModel
from hnet.utils.char_render import (
    VOCAB_SIZE,
    CharImageRenderer,
    FontLibrary,
    ids_to_text,
    text_to_ids,
)
from hnet.utils.data import SyntheticCharImageDataset, collect_eval_planning_batch
from hnet.utils.viz import (
    compute_planning_metrics,
    make_char_sequence_strip_image,
    render_planning_html,
    render_planning_terminal,
)


def _tiny_config(two_stage: bool = False) -> HNetWorldModelConfig:
    if two_stage:
        return HNetWorldModelConfig(
            img_size=32,
            enc_channels=[16, 32, 64],
            d_enc=64,
            d_action=32,
            action_hidden_dim=64,
            arch_layout=["m1", ["m1", ["T2"], "m1"], "m1"],
            d_model=[96, 128, 128],
            d_intermediate=[0, 0, 256],
            ssm_cfg=WorldModelSSMConfig(d_conv=4, expand=2, d_state=16, headdim=32, chunk_size=16, use_mamba_ssm=False),
            attn_cfg=WorldModelAttnConfig(num_heads=[4, 4, 4], rotary_emb_dim=[16, 16, 16], window_size=[-1, -1, -1]),
            predictor_mult=1,
            sigreg_slices=32,
            sigreg_points=9,
            sigreg_weight=1.0,
            kl_weight=0.005,
            ratio_loss_weight=0.03,
            target_compression=[2.5, 2.5],
            prompt_len=6,
            inter_len=3,
            goal_len=3,
            plan_steps=15,
            plan_lr=0.1,
        )
    return HNetWorldModelConfig(
        img_size=32,
        enc_channels=[16, 32, 64],
        d_enc=64,
        d_action=32,
        action_hidden_dim=64,
        arch_layout=["m1", ["T2"], "m1"],
        d_model=[96, 128],
        d_intermediate=[0, 256],
        ssm_cfg=WorldModelSSMConfig(d_conv=4, expand=2, d_state=16, headdim=32, chunk_size=16, use_mamba_ssm=False),
        attn_cfg=WorldModelAttnConfig(num_heads=[4, 4], rotary_emb_dim=[16, 16], window_size=[-1, -1]),
        predictor_mult=1,
        sigreg_slices=32,
        sigreg_points=9,
        sigreg_weight=1.0,
        kl_weight=0.005,
        ratio_loss_weight=0.03,
        target_compression=[3.0],
        prompt_len=6,
        inter_len=3,
        goal_len=3,
        plan_steps=15,
        plan_lr=0.1,
    )


def test_font_library_and_rendering():
    lib = FontLibrary()
    assert len(lib) >= 1, "FontLibrary must find at least 1 font"
    renderer = CharImageRenderer(img_size=32, font_library=lib)
    rng = np.random.default_rng(7)
    style = renderer.sample_style(rng, for_eval=True)

    text = "Hello World! 123, 'a' vs 'b'?"
    imgs, ids = renderer.render_text(text, style=style, return_uint8=False)
    assert imgs.shape == (len(ids), 3, 32, 32)
    assert imgs.dtype == torch.float32
    assert imgs.min().item() >= -1.01 and imgs.max().item() <= 1.01
    assert ids_to_text(ids) == text

    cb = renderer.render_codebook(style)
    assert cb.shape == (VOCAB_SIZE, 3, 32, 32)
    # Rendered character tile must exactly match its clean codebook entry
    for t, cid in enumerate(ids):
        assert torch.allclose(imgs[t], cb[cid], atol=1e-5), f"Mismatch for char {text[t]!r}"

    # Verify visual distinction between ',' and '\'' (typographic baseline preservation)
    comma_tile = cb[text_to_ids(",")[0]]
    apos_tile = cb[text_to_ids("'")[0]]
    assert (comma_tile - apos_tile).abs().mean().item() > 0.01, "Comma and apostrophe should differ vertically"

    strip = make_char_sequence_strip_image(imgs.unsqueeze(0), max_rows=1, max_cols=16)
    assert strip.size[0] > 0 and strip.size[1] > 0
    print(f"[PASS] test_font_library_and_rendering ({len(lib)} fonts discovered)")


def test_forward_backward_and_ddp_grad_coverage():
    for two_stage in (False, True):
        torch.manual_seed(0)
        cfg = _tiny_config(two_stage=two_stage)
        model = HNetWorldModel(cfg)
        model.train()

        B, L = 2, 16
        images = torch.randint(0, 256, (B, L, 3, 32, 32), dtype=torch.uint8)
        out = model(images)

        assert out.pred_z_next.shape == (B, L - 1, cfg.d_enc)
        assert out.actions.shape == (B, L - 1, cfg.d_action)
        assert out.z_all.shape == (B, L, cfg.d_enc)
        for name, val in (
            ("total_loss", out.total_loss),
            ("mse_loss", out.mse_loss),
            ("sigreg_loss", out.sigreg_loss),
            ("kl_loss", out.kl_loss),
            ("ratio_loss", out.ratio_loss),
        ):
            assert torch.isfinite(val).all(), f"{name} is non-finite: {val}"

        out.total_loss.backward()
        unused = []
        non_finite = []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                unused.append(pname)
            elif not torch.isfinite(p.grad).all():
                non_finite.append(pname)
        assert not unused, f"DDP unsafe! Unused parameters (two_stage={two_stage}): {unused}"
        assert not non_finite, f"Non-finite gradients (two_stage={two_stage}): {non_finite}"
        print(
            f"[PASS] test_forward_backward_and_ddp_grad_coverage "
            f"(two_stage={two_stage}, total={out.total_loss.item():.4f}, "
            f"mse={out.mse_loss.item():.4f}, sig={out.sigreg_loss.item():.4f}, "
            f"kl={out.kl_nats_raw.item():.2f}n)"
        )


def test_strict_causality():
    torch.manual_seed(123)
    cfg = _tiny_config(two_stage=False)
    model = HNetWorldModel(cfg)
    model.eval()

    B, T = 2, 12
    z_seq = torch.randn(B, T, cfg.d_enc)
    actions = torch.randn(B, T, cfg.d_action)

    with torch.no_grad():
        pred1, _ = model.predict_sequence(z_seq, actions)
        z_pert = z_seq.clone()
        a_pert = actions.clone()
        # Perturb position 7 and later
        z_pert[:, 7:] += 5.0
        a_pert[:, 7:] -= 5.0
        pred2, _ = model.predict_sequence(z_pert, a_pert)

    # Predictions at positions 0..6 must be strictly unaffected by changes at >= 7
    max_diff_prefix = (pred1[:, :7] - pred2[:, :7]).abs().max().item()
    max_diff_suffix = (pred1[:, 7:] - pred2[:, 7:]).abs().max().item()
    assert max_diff_prefix < 1e-5, f"Causality violation! prefix max diff = {max_diff_prefix}"
    assert max_diff_suffix > 1e-3, f"Suffix unexpectedly unchanged: {max_diff_suffix}"
    print(f"[PASS] test_strict_causality (prefix_diff={max_diff_prefix:.2e}, suffix_diff={max_diff_suffix:.3f})")


def test_planning_optimization_and_decoding():
    torch.manual_seed(42)
    cfg = _tiny_config(two_stage=False)
    model = HNetWorldModel(cfg)

    eval_batch = collect_eval_planning_batch(
        num_seqs=2,
        prompt_len=cfg.prompt_len,
        inter_len=cfg.inter_len,
        goal_len=cfg.goal_len,
        img_size=cfg.img_size,
        synthetic=True,
        seed=99,
    )

    # Test 1-step diagnostics
    one_step = model.evaluate_one_step(
        eval_batch.full_images,
        eval_batch.full_char_ids,
        eval_batch.codebook_images,
    )
    assert 0.0 <= one_step["eval/encoder_codebook_acc"] <= 1.0

    # Test gradient-based planning
    was_training = model.training
    res = model.plan_to_goal(
        prompt_images=eval_batch.prompt_images,
        goal_images=eval_batch.goal_images,
        codebook_images=eval_batch.codebook_images,
        inter_len=cfg.inter_len,
        inter_images=eval_batch.inter_images,
        plan_steps=25,
        plan_lr=0.1,
    )
    assert model.training == was_training, "Model training mode was not restored"
    assert all(p.requires_grad for p in model.parameters()), "Param requires_grad was not restored"
    assert res.goal_mse_final < res.goal_mse_init, (
        f"Action optimization did not reduce goal MSE: {res.goal_mse_init:.4f} -> {res.goal_mse_final:.4f}"
    )
    assert len(res.decoded_inter_final) == 2
    assert len(res.decoded_inter_final[0]) == cfg.inter_len
    assert len(res.decoded_goal_final[0]) == cfg.goal_len

    metrics = compute_planning_metrics(eval_batch, res)
    html_str = render_planning_html(eval_batch, res, metrics, step=500)
    term_str = render_planning_terminal(eval_batch, res, metrics, step=500)
    assert "H-Net World Model Planning Eval" in html_str
    assert "Planning Eval @ Step 500" in term_str
    print(
        f"[PASS] test_planning_optimization_and_decoding "
        f"(goal_mse: {res.goal_mse_init:.4f} -> {res.goal_mse_final:.4f}, "
        f"reduction={metrics['eval/goal_mse_reduction_pct']:.1f}%)"
    )


def test_default_configs_instantiate():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cfg_name in ("configs/hnet_world_model.json", "configs/hnet_world_model_2stage.json"):
        cfg_path = os.path.join(repo_root, cfg_name)
        cfg = HNetWorldModelConfig.from_json(cfg_path)
        model = HNetWorldModel(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        n_main = sum(p.numel() for p in model.backbone.parameters()) + sum(
            p.numel() for p in model.predictor.parameters()
        )
        n_enc = sum(p.numel() for p in model.char_encoder.parameters()) + sum(
            p.numel() for p in model.action_encoder.parameters()
        )
        assert 17.5e6 <= n_main <= 18.5e6, f"{cfg_name}: main model params {n_main/1e6:.2f}M not ~18M"
        assert 19.5e6 <= n_params <= 20.5e6, f"{cfg_name}: total params {n_params/1e6:.2f}M not ~20M"
        print(
            f"[PASS] {cfg_name}: {n_params / 1e6:.2f}M total "
            f"(main={n_main / 1e6:.2f}M, encoders={n_enc / 1e6:.2f}M), backend={model.mamba_backend()}"
        )


def test_train_script_smoke():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = os.path.join(tmpdir, "tiny.json")
        import json

        with open(cfg_path, "w") as f:
            json.dump(_tiny_config(two_stage=False).to_dict(), f)

        cmd = [
            sys.executable,
            os.path.join(repo_root, "train_planner.py"),
            "--config",
            cfg_path,
            "--synthetic-data",
            "--no-wandb",
            "--seq-len",
            "16",
            "--batch-size",
            "2",
            "--grad-accum-steps",
            "1",
            "--max-steps",
            "2",
            "--log-interval",
            "1",
            "--eval-interval",
            "2",
            "--eval-num-seqs",
            "2",
            "--plan-steps",
            "5",
            "--save-interval",
            "2",
            "--save-dir",
            os.path.join(tmpdir, "ckpts"),
            "--num-workers",
            "0",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print("STDOUT:\n", proc.stdout)
            print("STDERR:\n", proc.stderr)
            raise AssertionError(f"train_planner.py smoke test failed with code {proc.returncode}")
        assert os.path.isfile(os.path.join(tmpdir, "ckpts", "hnet_world_model_step_0000002.pt"))
        assert os.path.isfile(os.path.join(tmpdir, "ckpts", "eval", "plan_step_0000002.html"))
        print("[PASS] test_train_script_smoke")


if __name__ == "__main__":
    test_font_library_and_rendering()
    test_forward_backward_and_ddp_grad_coverage()
    test_strict_causality()
    test_planning_optimization_and_decoding()
    test_default_configs_instantiate()
    test_train_script_smoke()
    print("\nALL TESTS PASSED!")
