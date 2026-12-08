# H-Net Planner: Hierarchical Delta-H Predictive Tokenizer with SIGReg

Built on top of [H-Net](https://github.com/goombalab/hnet), this repository trains a lightweight 2-stage hierarchical byte tokenizer on **FineWeb-Edu** using **next-step $\Delta h$ prediction**, **SIGReg** ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) to prevent representation collapse, and **telescoping $\Delta h$ section pooling**.

Designed for **Kaggle 2× T4 GPUs (DDP + fp16)** with full **Weights & Biases** loss tracking and colored HTML tokenization visualizations every 500 steps.

---

## Architecture Overview

1. **Stage 1 Byte MLP Encoder (`d = 512`)**:
   Each raw UTF-8 byte (`vocab_size = 256`) is embedded and encoded via a residual SwiGLU MLP into a 512-dim vector.
2. **Stage 1 Mamba-2 Backbone (`4 layers, d = 512`)**:
   Processes packed sequences `(T, 512)` using H-Net's `cu_seqlens` / `seq_idx` convention so states reset cleanly at document boundaries.
3. **Delta-H Predictor + MSE + SIGReg**:
   - For every valid internal transition $t$ across all sequences in the batch, the true representation change is $\Delta h_t = h_t - h_{t-1}$.
   - A predictor MLP predicts $\widehat{\Delta h}_t = P_1(h_{t-1})$ and minimizes per-token MSE $e_t = \frac{1}{D}\|\widehat{\Delta h}_t - \Delta h_t\|_2^2$.
   - **SIGReg** (Epps-Pulley sketched isotropic Gaussian regularizer, synchronized across DDP ranks) is applied directly to $\Delta h$ to prevent collapse without stop-gradients or momentum encoders.
4. **MSE-Threshold Boundary Detection**:
   - Position $t$ starts a new section if $e_t \ge \bar{e}$ (the average token MSE being minimized), and continues the current section if $e_t < \bar{e}$ (sequence starts are always boundaries).
5. **Telescoping Delta-H Pooling (`DeltaHPoolLayer`)**:
   - Each detected section spanning bytes $[s, e]$ is pooled as the Mamba state difference:
     $$h_{\text{section}} = h_e - h_{s-1} \quad (\text{with } h_{-1} = 0 \text{ for the first section of a sequence})$$
   - Variable post-pooling sequence lengths across the batch are packed via `next_cu_seqlens` and `seq_idx`, exactly as in H-Net.
6. **Stage 2 (`512 -> 768`, `4 Mamba-2 layers`)**:
   - Pooled Stage-1 $\Delta h$ tokens are linearly projected from `512` to `768`, passed through Stage-2 Mamba-2, and trained end-to-end with the same $\Delta h$ MSE + SIGReg loss and Stage-2 boundary detection.

---

## Quickstart on Kaggle (2× T4 DDP + WandB)

```bash
# 1. Clone and install (T4-safe: does NOT require Ampere-only flash_attn!)
git clone https://github.com/RodrickKamsiyonna/h-net-planner.git
cd h-net-planner
pip install -e .

# Optional: if prebuilt wheels matching your Kaggle PyTorch/CUDA are available,
# mamba-ssm + causal-conv1d will be auto-detected for fused Triton/CUDA kernels.
# Otherwise, the exact Pure-PyTorch Chunked SSD Mamba-2 backend runs automatically on T4.

# 2. Authenticate WandB
export WANDB_API_KEY="your_wandb_api_key"

# 3. Launch 2x T4 DDP training on FineWeb-Edu
# (NCCL_P2P_DISABLE=1 is recommended on Kaggle T4 PCIe instances)
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 train_planner.py \
    --config configs/hnet_planner_2stage.json \
    --seq-len 1024 \
    --batch-size 4 \
    --grad-accum-steps 4 \
    --max-steps 20000 \
    --viz-interval 500 \
    --viz-num-seqs 10 \
    --wandb-project hnet-planner
```

### Logged to WandB
- **Losses**: `loss/total`, `loss/stage1_mse`, `loss/stage1_sigreg`, `loss/stage1_total`, `loss/stage2_mse`, `loss/stage2_sigreg`, `loss/stage2_total`
- **Tokenizer stats**: Stage 1 & Stage 2 boundary rates and compression ratios (`bytes/section`)
- **Collapse monitors**: `stats/stage1_delta_h_std`, `stats/stage1_delta_h_norm`, `stats/stage2_delta_h_std`, `stats/stage2_delta_h_norm`
- **Visualizations (every 500 steps)**: `viz/stage1_tokenization` and `viz/stage2_tokenization` — colored HTML highlights of 10 held-out FineWeb-Edu sequences of training `seq_len` where each distinct section has its own background color and hover tooltip.

---

## Running Tests

```bash
pip install -e .
python3 tests/test_planner.py
```

---

## Key Files

- [hnet/models/planner.py](hnet/models/planner.py) — `ByteMLPEncoder`, `DeltaHPredictor`, `DeltaHPoolLayer`, `HNetPlannerStage`, `HNetPlanner`
- [hnet/models/config_planner.py](hnet/models/config_planner.py) — `HNetPlannerConfig` & `PlannerSSMConfig`
- [hnet/modules/sigreg.py](hnet/modules/sigreg.py) — DDP-aware SIGReg (Epps-Pulley) regularizer
- [hnet/modules/mamba2_fallback.py](hnet/modules/mamba2_fallback.py) — Pure-PyTorch Chunked SSD Mamba-2 with exact `seq_idx` state reset
- [hnet/modules/rmsnorm.py](hnet/modules/rmsnorm.py) — T4/CPU-safe `RMSNorm` drop-in replacement
- [hnet/utils/data.py](hnet/utils/data.py) — Streaming FineWeb-Edu byte dataset & probe sequence collector
- [hnet/utils/viz.py](hnet/utils/viz.py) — Colored HTML tokenization renderer for WandB
- [train_planner.py](train_planner.py) — DDP + WandB training script
- [configs/hnet_planner_2stage.json](configs/hnet_planner_2stage.json) — Default 2-stage config (`d_model=[512, 768]`, `n_layers=[4, 4]`)
