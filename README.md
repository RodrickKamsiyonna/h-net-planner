# H-Net Planner: Hierarchical Delta-H Predictive Tokenizer with SIGReg

Built on top of [H-Net](https://github.com/goombalab/hnet), this repository trains a lightweight 2-stage hierarchical byte tokenizer on **FineWeb-Edu** using **next-step $\Delta h$ prediction**, **SIGReg** ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) to prevent representation collapse, and **telescoping $\Delta h$ section pooling**.

Designed for **Kaggle 2× T4 GPUs (DDP + fp16)** with full **Weights & Biases** loss tracking and colored HTML tokenization visualizations every 500 steps.

---

## Architecture Overview

1. **Stage 1 Byte Encoder (`d = 512`) + SIGReg**:
   Each raw UTF-8 byte (`vocab_size = 256`) is encoded independently via an embedding + residual SwiGLU MLP into $z^{(1)}_t \in \mathbb{R}^{512}$. **SIGReg** ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) is applied directly on the encoder representations $z^{(1)}$ to prevent collapse.
2. **Stage 1 Mamba-2 + Next-Byte Representation Predictor**:
   Mamba-2 (`4 layers, d = 512`) processes packed sequences `(T, 512)` using H-Net's `cu_seqlens` / `seq_idx` convention. A predictor MLP predicts the **next byte's encoder representation** $z^{(1)}_t$ from $h^{(1)}_{t-1}$ via per-token MSE $e_t = \frac{1}{D}\|\hat{z}^{(1)}_t - z^{(1)}_t\|_2^2$. Because $z^{(1)}_t$ is context-free, Mamba cannot cheat with a temporal rotation/oscillator shortcut.
3. **MSE-Threshold Boundary Detection**:
   Position $t$ starts a new section if $e_t \ge \bar{e}$ (the average token MSE being minimized), and continues the current section if $e_t < \bar{e}$ (sequence starts are always boundaries).
4. **Position-Aware Intra-Boundary Combiner + Stage 2 Encoder (`512 → 768`) + SIGReg**:
   Combines **only the Stage-1 encoder outputs $z^{(1)}$** strictly within each boundary $[s, e]$ (never Mamba states, so Stage 2 targets remain strictly context-free!). Uses **dual start/end RoPE** (forward position `rel_pos` on half the channels + reverse position `rev_pos` on the other half) → per-token SwiGLU → **learned segment attention pooling + length-scaled sum pooling** (`sum / sqrt(len)`) → Stage-2 Encoder MLP (`768`), preserving exact token order and section length. **SIGReg** is applied directly on $z^{(2)}$.
5. **Stage 2 Mamba-2 (`4 layers, d = 768`) + Next-Section Predictor**:
   Processes the variable-length packed $z^{(2)}$ sequences (`next_cu_seqlens` / `seq_idx`) and predicts the next section's encoder representation $z^{(2)}_k$ from $h^{(2)}_{k-1}$ via MSE to produce Stage-2 boundaries.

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
