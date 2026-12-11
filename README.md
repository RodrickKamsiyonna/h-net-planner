# H-Net Visual World Model Planner

Built on top of [H-Net](https://github.com/goombalab/hnet), this repository turns H-Net into a **visual latent-action world model that plans** on **FineWeb-Edu**, using **SIGReg** ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) to prevent representation collapse, **variational latent actions with KL regularization**, **MSE next-state prediction**, and **gradient-based action optimization for goal-directed planning**.

Designed to run out-of-the-box on **Kaggle 2× T4 GPUs (DDP + fp16)** with no Ampere-only `flash_attn` or compiled CUDA kernel requirements, and full **Weights & Biases** loss & planning evaluation logging every 500 steps.

---

## Architecture Overview

1. **Sequence-Level Visual Augmentations & Character-to-Image Rendering ([hnet/utils/char_render.py](hnet/utils/char_render.py))**:
   - Samples clean printable ASCII text sequences (95 characters: `' '` through `'~'`) from **FineWeb-Edu**.
   - Before rendering, samples a sequence-level `SequenceStyle` shared across the entire sequence:
     - **Multi-font pool (`FontLibrary`)**: automatically discovers & validates all Latin TrueType/OpenType fonts available on the machine (`/usr/share/fonts`, `matplotlib`, `cv2`, `panel`, `gradio`, `pygame`, plus optional `--fonts-dir`) — typically **50+ distinct fonts** out-of-the-box on Kaggle/Colab (DejaVu Sans/Serif/Mono/Condensed/ExtraLight, Liberation Sans/Serif/Mono, STIXGeneral, Computer Modern, Source Sans Pro, KaTeX, Humor-Sans, etc.) and **100+ fonts** if extra apt font packs are installed.
     - **Background & text colors**: light/pastel, dark/terminal, and colorful themes with guaranteed high RGB/luminance contrast.
     - **Additional sequence augmentations**: font size scaling, subtle directional background gradient tint, rotation (`±12°`), baseline shift (`±2px`), stroke width (`0` or `1px`), optional Gaussian blur, and subtle GPU pixel noise during training.
   - Each character is rendered into a `32×32` RGB tile while preserving consistent typographic vertical baseline metrics (so `,` vs `'` and `-` vs `_` stay distinct).

2. **Character Image Encoder (`CharImageEncoder`) + SIGReg**:
   - A 3-stage residual CNN preserving a `4×4` spatial grid (no global average pooling, preserving spatial orientation for `b/d/p/q`) encodes each character image independently into $z_t \in \mathbb{R}^{256}$.
   - **SIGReg** ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) is applied directly to all encoder representations $z$ to enforce $\mathcal{N}(0, I)$ and prevent collapse without stop-gradients or EMA encoders.

3. **Variational Latent Action Encoder (`LatentActionEncoder`) + KL Divergence**:
   - Takes consecutive encoded representations $(z_t, z_{t+1})$ and predicts $(\mu_t, \log \sigma_t^2) \in \mathbb{R}^{128}$.
   - Samples $a_t = \mu_t + \sigma_t \odot \epsilon_t \in \mathbb{R}^{128}$ via the reparameterization trick.
   - Minimizes analytical $D_{\text{KL}}(q(a_t \mid z_t, z_{t+1}) \,\|\, \mathcal{N}(0, I_{128}))$.

4. **Action Concatenation + H-Net Chunker / Compressor (`HNet`) + MSE Prediction**:
   - Concatenates $[z_t; a_t] \in \mathbb{R}^{384}$ (`256 + 128`) before feeding into H-Net's hierarchical `encoder → routing_module & chunk_layer → main_network → dechunk_layer → decoder`.
   - `NextStatePredictor` predicts the next character representation $\hat{z}_{t+1} \in \mathbb{R}^{256}$ trained with **MSE loss** (not cross-entropy), alongside H-Net's dynamic chunking load-balancing ratio loss.
   - Sized to **~18M parameters for the main H-Net world model** + **~2M for the character & action encoders** (**~20M total**).
   - Includes T4/CPU-safe Pure-PyTorch fallbacks for Mamba-2 SSD (`mamba2_fallback.py`), `DeChunkLayer` EMA scan (`dc.py`), `RotaryEmbedding` (`rotary.py`), and fused SDPA `CausalMHA` (`mha.py`).

5. **Gradient-Based Planning Evaluation (every 500 steps)**:
   - Given a held-out `(prompt, intermediate, goal)` snippet rendered in a single `SequenceStyle`:
     1. Encodes the prompt and goal sequences with `CharImageEncoder`.
     2. Initializes optimizable horizon action variables $a^{\text{plan}} \in \mathbb{R}^{(M + G) \times 128}$.
     3. Runs a differentiable autoregressive rollout through H-Net and optimizes $a^{\text{plan}}$ via Adam to minimize goal MSE (with mild Gaussian prior regularization).
     4. Renders all 95 printable ASCII characters in the **exact same font & style**, encodes them to form a same-font codebook, and decodes every predicted intermediate & goal state by Euclidean nearest-neighbor search.

---

## Quickstart on Kaggle (2× T4 DDP + WandB)

```bash
# 1. Clone and install (T4-safe: no Ampere-only flash_attn required!)
git clone https://github.com/RodrickKamsiyonna/h-net-planner.git
cd h-net-planner
pip install -e .

# 2. (Optional) Install even more system fonts for maximum visual diversity (100+ fonts)
apt-get update -qq && apt-get install -y -qq \
    fonts-dejavu fonts-liberation fonts-freefont-ttf fonts-ubuntu \
    fonts-inconsolata fonts-crosextra-carlito fonts-crosextra-caladea

# 3. Authenticate WandB
export WANDB_API_KEY="your_wandb_api_key"
```

### Stage 1: LeJEPA ResNet-18 Character Encoder Pretraining (200 epochs)

Pulls multiple independently augmented views (fonts, colors, gradients, rotation, scale, shear, shift, blur, noise) of each character together with LeJEPA invariance loss + per-view SIGReg. Every batch contains **all 95 characters** (`--batch-mult` must be a power of 2: `1 -> 95`, `2 -> 190`, `4 -> 380`), and a linear classification head is trained on frozen representations **every 10 epochs** to estimate accuracy:

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 train_char_encoder.py \
    --epochs 200 \
    --batch-mult 2 \
    --num-views 4 \
    --steps-per-epoch 50 \
    --d-enc 256 \
    --sigreg-weight 1.0 \
    --lr 1e-3 \
    --probe-interval 10 \
    --save-dir checkpoints_encoder \
    --wandb-project hnet-char-lejepa
```

### Stage 2: H-Net Visual World Model Planner on FineWeb-Edu

Train the world model using the pretrained ResNet-18 character encoder (add `--freeze-encoder` to keep the pretrained representations fixed, or omit to fine-tune end-to-end):

```bash
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 train_planner.py \
    --config configs/hnet_world_model.json \
    --encoder-type resnet18 \
    --pretrained-encoder checkpoints_encoder/best_char_encoder.pt \
    --freeze-encoder \
    --seq-len 128 \
    --batch-size 4 \
    --grad-accum-steps 4 \
    --max-steps 20000 \
    --eval-interval 500 \
    --wandb-log-interval 500 \
    --wandb-project hnet-planner
```

For end-to-end training from scratch with the lightweight CNN encoder (~18.1M main / ~20.1M total), simply omit `--encoder-type resnet18 --pretrained-encoder ...`. For a 2-stage hierarchical H-Net backbone, pass `--config configs/hnet_world_model_2stage.json`.

### Logged to WandB (every 500 steps)
- **Losses**: `loss/total`, `loss/mse`, `loss/sigreg`, `loss/sigreg_weighted`, `loss/kl`, `loss/kl_nats_raw`, `loss/kl_per_dim`, `loss/kl_weighted`, `loss/ratio`, `loss/ratio_weighted`
- **Health & H-Net stats**: `stats/z_std`, `stats/z_norm`, `stats/cos_sim_adj`, `stats/action_mu_norm`, `stats/action_std`, `hnet/stage*_boundary_rate`, `hnet/stage*_compression_ratio`
- **Planning Evaluation**: `eval/goal_mse_init`, `eval/goal_mse_final`, `eval/goal_mse_reduction_pct`, `eval/goal_char_acc_final`, `eval/inter_char_acc_final`, `eval/full_horizon_char_acc_final`, `eval/one_step_mse_*`, `eval/one_step_nn_acc_*`, `eval/encoder_codebook_acc`, plus `eval/planning_report` (HTML), `eval/planning_table` (W&B Table), and `eval/sample_char_images` (rendered character tiles preview).

---

## Running Tests

```bash
pip install -e .
python3 tests/test_char_encoder.py
python3 tests/test_planner.py
```

---

## Key Files

- [hnet/models/char_encoder.py](hnet/models/char_encoder.py) — `ResNet18Backbone`, `ResNet18CharEncoder`, `LeJEPACharModel`, `train_linear_probe`
- [train_char_encoder.py](train_char_encoder.py) — Stage 1 LeJEPA ResNet-18 character encoder pretraining (all 95 chars × power-of-2 batch mult, linear probe every 10 epochs)
- [hnet/utils/char_render.py](hnet/utils/char_render.py) — `FontLibrary`, `SequenceStyle`, `CharImageRenderer`, `GlyphBank` (fast multi-view GPU character augmentation)
- [hnet/models/planner.py](hnet/models/planner.py) — `CharImageEncoder`, `LatentActionEncoder`, `NextStatePredictor`, `HNetWorldModel` (training + differentiable rollout + gradient-based planning)
- [hnet/models/config_planner.py](hnet/models/config_planner.py) — `HNetWorldModelConfig`
- [hnet/modules/sigreg.py](hnet/modules/sigreg.py) — DDP-aware SIGReg (Epps-Pulley, arXiv:2511.08544)
- [hnet/modules/dc.py](hnet/modules/dc.py), [hnet/modules/mha.py](hnet/modules/mha.py), [hnet/modules/rotary.py](hnet/modules/rotary.py), [hnet/modules/mamba2_fallback.py](hnet/modules/mamba2_fallback.py) — T4/CPU-safe H-Net modules
- [hnet/utils/data.py](hnet/utils/data.py) — Streaming FineWeb-Edu character-image dataset & held-out planning eval collector
- [hnet/utils/viz.py](hnet/utils/viz.py) — Planning metrics, HTML/terminal visualizers, and character-tile strip renderer
- [train_planner.py](train_planner.py) — Kaggle 2× T4 DDP + WandB training & planning evaluation script
- [configs/hnet_world_model.json](configs/hnet_world_model.json) — Default 1-stage H-Net world model config (`["m2", ["T4"], "m2"]`, 18.1M main / 20.1M total)
- [configs/hnet_world_model_2stage.json](configs/hnet_world_model_2stage.json) — 2-stage H-Net world model config (`["m2", ["m1", ["T4"], "m1"], "m2"]`, 18.1M main / 20.1M total)
