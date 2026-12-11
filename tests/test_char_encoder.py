"""
Unit & integration test suite for Stage 1: LeJEPA ResNet-18 Character Encoder Pretraining
and its integration into HNetWorldModel.
"""

import os
import subprocess
import sys
import tempfile

import torch

from hnet.models.char_encoder import (
    LeJEPACharModel,
    ResNet18CharEncoder,
    train_linear_probe,
)
from hnet.models.config_planner import (
    HNetWorldModelConfig,
    WorldModelAttnConfig,
    WorldModelSSMConfig,
)
from hnet.models.planner import HNetWorldModel
from hnet.utils.char_render import VOCAB_SIZE, GlyphBank, validate_batch_mult


def test_batch_mult_power_of_two_validation():
    for valid in (1, 2, 4, 8, 16):
        validate_batch_mult(valid)
    for invalid in (-1, 0, 3, 5, 6, 7, 9, 12):
        try:
            validate_batch_mult(invalid)
            raise AssertionError(f"Expected ValueError for batch_mult={invalid}")
        except ValueError:
            pass
    print("[PASS] test_batch_mult_power_of_two_validation")


def test_glyph_bank_multiview_sampling():
    bank = GlyphBank(img_size=32)
    assert bank.num_variants >= 1

    for mult in (1, 2):
        views, ids = bank.sample_multiview_batch(batch_mult=mult, num_views=4)
        assert views.shape == (mult * VOCAB_SIZE, 4, 3, 32, 32)
        assert ids.shape == (mult * VOCAB_SIZE,)
        assert views.min().item() >= -1.01 and views.max().item() <= 1.01
        # Verify every single one of the 95 characters appears exactly `mult` times
        counts = torch.bincount(ids, minlength=VOCAB_SIZE)
        assert (counts == mult).all(), f"Expected every char {mult} times, got min={counts.min()}, max={counts.max()}"
        # Independent views of the same char should differ (different fonts/colors/transforms)
        diff = (views[:, 0] - views[:, 1]).abs().mean().item()
        assert diff > 0.1, f"Views appear identical: mean diff={diff}"
    print(f"[PASS] test_glyph_bank_multiview_sampling ({bank.num_variants} font-stroke variants)")


def test_resnet18_lejepa_forward_backward():
    torch.manual_seed(0)
    model = LeJEPACharModel(d_enc=256, proj_hidden_dim=512, sigreg_slices=64, sigreg_points=9)
    n_bb = sum(p.numel() for p in model.encoder.backbone.parameters())
    n_tot = sum(p.numel() for p in model.parameters())
    assert 11.0e6 <= n_bb <= 11.4e6, f"Expected standard ResNet-18 (~11.17M), got {n_bb / 1e6:.2f}M"

    views = torch.randn(16, 2, 3, 32, 32)
    out = model(views)
    assert out.z.shape == (16, 2, 256)
    assert out.h.shape == (16, 2, 512)
    assert torch.isfinite(out.total_loss) and torch.isfinite(out.inv_loss) and torch.isfinite(out.sigreg_loss)

    out.total_loss.backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    non_finite = [n for n, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert not unused, f"DDP unsafe! Unused params: {unused}"
    assert not non_finite, f"Non-finite grads: {non_finite}"
    print(
        f"[PASS] test_resnet18_lejepa_forward_backward "
        f"(backbone={n_bb/1e6:.2f}M, total={n_tot/1e6:.2f}M, "
        f"inv={out.inv_loss.item():.4f}, sig={out.sigreg_loss.item():.4f})"
    )


def test_linear_probe():
    torch.manual_seed(42)
    # Create clean clustered features for 95 classes -> linear probe should hit >95%
    centers = torch.randn(VOCAB_SIZE, 64) * 3.0
    y_tr = torch.arange(VOCAB_SIZE).repeat(8)
    x_tr = centers[y_tr] + torch.randn(y_tr.shape[0], 64) * 0.4
    y_va = torch.arange(VOCAB_SIZE).repeat(4)
    x_va = centers[y_va] + torch.randn(y_va.shape[0], 64) * 0.4

    res = train_linear_probe(x_tr, y_tr, x_va, y_va, num_classes=VOCAB_SIZE, epochs=60, lr=2e-2)
    assert res.top1_acc > 0.90, f"Linear probe accuracy too low on separable features: {res.top1_acc}"
    assert res.top5_acc >= res.top1_acc
    print(f"[PASS] test_linear_probe (top1={res.top1_acc*100:.1f}%, top5={res.top5_acc*100:.1f}%)")


def test_train_char_encoder_smoke_and_world_model_loading():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "enc_ckpts")
        cmd = [
            sys.executable,
            os.path.join(repo_root, "train_char_encoder.py"),
            "--epochs", "1",
            "--steps-per-epoch", "1",
            "--batch-mult", "1",
            "--num-views", "2",
            "--d-enc", "64",
            "--proj-hidden-dim", "128",
            "--sigreg-slices", "32",
            "--sigreg-points", "9",
            "--probe-interval", "1",
            "--probe-train-per-char", "1",
            "--probe-val-per-char", "1",
            "--probe-epochs", "10",
            "--probe-same-font-num", "1",
            "--save-interval", "1",
            "--save-dir", save_dir,
            "--no-wandb",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print("STDOUT:\n", proc.stdout)
            print("STDERR:\n", proc.stderr)
            raise AssertionError(f"train_char_encoder.py smoke test failed with code {proc.returncode}")

        best_ckpt = os.path.join(save_dir, "best_char_encoder.pt")
        assert os.path.isfile(best_ckpt), "best_char_encoder.pt was not saved"

        # Load the pretrained ResNet-18 encoder into HNetWorldModel and verify frozen behavior
        wm_cfg = HNetWorldModelConfig(
            img_size=32,
            encoder_type="resnet18",
            proj_hidden_dim=128,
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
            target_compression=[3.0],
        )
        wm = HNetWorldModel(wm_cfg)
        wm.load_pretrained_char_encoder(best_ckpt, freeze=True)
        wm.train()
        assert not wm.char_encoder.training, "Frozen ResNet-18 encoder must stay in eval() mode after wm.train()"
        assert all(not p.requires_grad for p in wm.char_encoder.parameters())

        imgs = torch.randint(0, 256, (2, 8, 3, 32, 32), dtype=torch.uint8)
        out = wm(imgs)
        out.total_loss.backward()
        assert torch.isfinite(out.total_loss)
        assert all(p.grad is None for p in wm.char_encoder.parameters())
        print("[PASS] test_train_char_encoder_smoke_and_world_model_loading")


if __name__ == "__main__":
    test_batch_mult_power_of_two_validation()
    test_glyph_bank_multiview_sampling()
    test_resnet18_lejepa_forward_backward()
    test_linear_probe()
    test_train_char_encoder_smoke_and_world_model_loading()
    print("\nALL CHAR ENCODER TESTS PASSED!")
