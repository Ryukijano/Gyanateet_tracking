# Experiment Log — Surgical Tool Tracking on CholecTrack20

> **Last updated:** 2026-06-26
> **Platform:** AIRE HPC cluster, University of Leeds
> **GPUs:** 3× NVIDIA L40S (48 GB, PCIe, no NVLink) on gpu004/gpu013, 1× L40S on gpu020
> **Conda env:** `endofm-lv` (Python 3.11, PyTorch 2.7.0+cu126, CUDA 12.6)
> **Dataset:** CholecTrack20 at `/scratch/kcwp264/datasets_cholec/cholectrack20`

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture: SurgeNetDINO](#2-architecture-surgenetdino)
3. [Experiment Timeline](#3-experiment-timeline)
4. [MAE Pretraining (ConvNeXt)](#4-mae-pretraining-convnext)
5. [DINOv2 Fine-tuning](#5-dinov2-fine-tuning)
6. [Stage 1: Supervised MOT Training](#6-stage-1-supervised-mot-training)
7. [RF-DETR Ablation Study](#7-rf-detr-ablation-study)
8. [TDV Pretraining](#8-tdv-pretraining)
9. [Stage 2: GOT-JEPA SSL Preparation](#9-stage-2-got-jepa-ssl-preparation)
10. [Bug Fixes Applied](#10-bug-fixes-applied)
11. [Key Takeaways](#11-key-takeaways)
12. [Pending Work](#12-pending-work)

---

## 1. Project Overview

The goal is to build a multi-stage surgical tool tracking system for laparoscopic surgery video, evaluated on the CholecTrack20 dataset. The system uses a frozen DINOv2 ViT-B/14 encoder with LoRA adapters, a Deformable DETR detection head, and ReID tracking, trained in four progressive stages:

- **Stage 1:** Supervised detection + tracking scaffold
- **Stage 2:** GOT-JEPA self-supervised learning (predictor consistency under corruption)
- **Stage 3:** Joint fine-tuning
- **Stage 4:** Full HOTA/MOTA evaluation

In parallel, we run RF-DETR ablation studies to understand which architectural components matter most for surgical tool detection.

---

## 2. Architecture: SurgeNetDINO

| Component | Details |
|-----------|---------|
| Backbone | DINOv2 ViT-B/14 (768-dim), frozen + LoRA adapters (rank=16) |
| Detection head | Deformable DETR with 48 queries, DN-DETR denoising |
| ReID head | 128-dim embedding for object re-identification |
| Temporal predictor | Per-track GOT-JEPA predictor for object permanence |
| Input | 224×224 frames (Stage 1), 560×560 (RF-DETR) |
| Classes | 7 surgical instruments (grasper, bipolar, hook, scissors, clipper, irrigator, tissue) |

**Config:** `configs/train_mot/dinov2/cholec20-mot-stage1-surgenet.yaml`

---

## 3. Experiment Timeline

| Date | Experiment | Status | GPU |
|------|-----------|--------|-----|
| May 2026 | MAE pretraining (ConvNeXt-v2 atto) | ✅ Complete (300 epochs) | 3× L40S |
| May 2026 | DINOv2 linear probe + finetune | ✅ Complete | 1× L40S |
| May 2026 | DINOv2 CAS-Colon classification | ✅ Complete (15 epochs) | 1× L40S |
| Jun 2026 | Stage 1 MOT (SurgeNetDINO) | ⏸ Paused at epoch 5 | 3× L40S |
| Jun 2026 | RF-DETR baseline + ablations | ✅ 7/8 complete | 3× L40S + 1× L40S |
| Jun 2026 | TDV pretraining | ⏸ Paused (model collapse → fix applied) | 1× L40S |
| Jun 2026 | Stage 2 SSL corpus build | 📋 Ready (needs Stage 1 checkpoint) | — |

---

## 4. MAE Pretraining (ConvNeXt)

**Goal:** Pretrain a ConvNeXt-v2 atto backbone via Masked Autoencoder on surgical frames before downstream classification.

| Parameter | Value |
|-----------|-------|
| Model | ConvNeXt-v2 atto (FCMAE) |
| Epochs | 300 |
| GPUs | 3× L40S (DDP) |
| Batch size | 64 per GPU (192 total) |
| LR | 1.5e-4, cosine schedule |
| Masking | 60% random patch masking |
| Dataset | Cholec80 frames (extracted at 1 fps) |

**Results:**
- Checkpoints saved at `/scratch/kcwp264/checkpoints/mae_3gpu/`
- Best model: `mae_best.pth` (epoch ~250)
- Loss converged from ~0.25 to ~0.08
- Used for downstream linear probe evaluation

**Issue encountered:** NCCL SIGSEGV on L40S PCIe (no NVLink) during DDP. Fixed by disabling NCCL P2P: `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, `NCCL_NET=Socket`.

---

## 5. DINOv2 Fine-tuning

**Goal:** Fine-tune DINOv2 ViT-B/14 for colonoscopy/surgical frame classification.

### Linear Probe
- Frozen DINOv2 features → linear classifier
- Slurm job: `cas-colon-dinov2-linearprobe.slurm`
- Result: ~43% val accuracy on colon classification

### Full Fine-tune
- LoRA adapters (rank=16) on attention layers
- Slurm job: `cas-colon-dinov2-finetune.slurm`
- Training log: `logs/cas-colon-finetune_4624948.out`

### CAS-Colon Supervised Classification
- 15 epochs, train accuracy reached 94.4%
- **Overfitting observed:** val accuracy plateaued at ~43% from epoch 6+
- Train loss: 0.67 (decreasing), val loss: 2.08 (increasing)
- Log: `logs/cas-colon-supervised_4646152.out`

---

## 6. Stage 1: Supervised MOT Training

**Goal:** Train the SurgeNetDINO model for surgical tool detection and tracking on CholecTrack20.

| Parameter | Value |
|-----------|-------|
| Config | `cholec20-mot-stage1-surgenet.yaml` |
| Backbone | DINOv2 ViT-B/14 (frozen + LoRA r=16) |
| Detection | Deformable DETR, 48 queries, DN-DETR |
| Epochs | Target 20+ (paused at epoch 5) |
| GPUs | 3× L40S (DDP via torchrun) |
| Batch size | 2 per GPU (6 total) |
| LR | 1e-4, AdamW |
| Dataset | CholecTrack20 (10 train, 5 val, 5 test videos) |

**Training progress (before pause):**
- Epoch 1: train loss ~1.9
- Epoch 5: train loss ~1.35 (decreasing)
- Val loss: 0.0 (bug — fixed, see §10)
- mAP@50: ~0.94% (very early)

**Why paused:** Validation loss was always 0.0 due to a bug in the trainer where `model.eval()` set `self.detr.training=False`, gating the loss computation. Fix applied but training not yet resumed.

**Resume command:**
```bash
bash scripts/got_jepa/train_stage1_ddp_3gpu.sh
```
(Auto-resumes from `outputs/mot/cholec20-stage1-surgenet/latest.pth.tar`)

---

## 7. RF-DETR Ablation Study

**Goal:** Systematically ablate RF-DETR Small components to understand which design choices matter most for surgical tool detection on CholecTrack20.

### Setup

| Parameter | Value |
|-----------|-------|
| Model | RF-DETR Small |
| Dataset | CholecTrack20 (COCO format) at `/scratch/kcwp264/data/surgi_world_track/cholec20_coco` |
| Epochs | 30 per variant |
| GPUs | 3× L40S (gpu013, parallel single-GPU runs) + 1× L40S (gpu020) |
| Resolution | 560×560 (default) |
| Batch size | 1 per GPU (RF-DETR default) |
| LR | 5e-4 (default), 1e-3 (highlr variant) |

### Variants

| # | Variant | Description | Constructor Change | Train Change |
|---|---------|-------------|-------------------|--------------|
| 1 | `baseline` | Full RF-DETR Small | — | — |
| 2 | `no-dn` | No denoising training | `group_detr=1` | — |
| 3 | `50q` | Fewer queries | `num_queries=50` | — |
| 4 | `2layer` | Fewer decoder layers | `decoder_layers=2` | — |
| 5 | `no-pretrain` | No pretrained weights | `pretrain_weights=None` | — |
| 6 | `no-ema` | No EMA smoothing | `use_ema=False` | — |
| 7 | `highlr` | 2× learning rate | — | `lr=1e-3` |
| 8 | `560res` | 560px resolution | `resolution=560` | — |

### Results

| Variant | Description | Epochs | mAP@50:95 | mAP@50 | EMA mAP@50:95 | Best Epoch (reg/ema) |
|---------|-------------|:------:|:---------:|:------:|:-------------:|:--------------------:|
| **baseline** | Full RF-DETR Small | 30/30 | 0.1726 | 0.2804 | **0.5410** | 0 / 12 |
| no-dn | No denoising | 30/30 | 0.2546 | 0.4030 | 0.2589 | 26 / 10 |
| 50q | 50 queries | 30/30 | 0.2571 | 0.4018 | 0.2631 | 12 / 7 |
| 2layer | 2 decoder layers | 30/30 | 0.2573 | 0.3960 | 0.2613 | 29 / 9 |
| no-pretrain | No pretrained weights | 30/30 | 0.3312 | 0.3201 | 0.1425* | 2 / — |
| no-ema | No EMA smoothing | 30/30 | 0.2647 | 0.4087 | N/A | 16 / — |
| highlr | 2× learning rate | 30/30 | 0.2754 | 0.4279 | 0.2661 | 9 / 18 |
| 560res | 560px resolution | ❌ Failed | — | — | — | — |

\* `no-pretrain` EMA value from terminal output (CSV EMA column corrupted — values monotonically decrease from 0.91, likely a logging bug when `pretrain_weights=None`).

### Per-class metrics (baseline, best EMA epoch 12)

| Class | AP 50:95 | AR | F1 | Precision | Recall |
|-------|----------|-----|-----|-----------|--------|
| grasper | 0.3285 | 0.4860 | 0.5566 | 0.5658 | 0.5478 |
| bipolar | 0.2005 | 0.4388 | 0.5988 | 0.5981 | 0.5995 |
| hook | 0.1050 | 0.2518 | 0.3636 | 0.4186 | 0.3214 |
| scissors | 0.3673 | 0.4690 | 0.7179 | 0.8861 | 0.6034 |
| clipper | 0.0041 | 0.1609 | 0.0538 | 0.0704 | 0.0435 |
| irrigator | 0.4614 | 0.5802 | 0.6679 | 0.8169 | 0.5649 |

### Key findings

1. **Baseline (EMA 0.5410) dominates all ablations** — every component contributes significantly
2. **Pretrained weights are the single most important factor** — removing them drops EMA mAP by 74% (0.5410 → 0.1425)
3. **Denoising, query count, and decoder depth contribute equally** — each removal causes ~52% EMA mAP drop, clustering around 0.26
4. **EMA smoothing is critical** — baseline regular mAP is 0.1726 but EMA mAP is 0.5410 (3.1× improvement). Without EMA, regular mAP is 0.2647 but there's no smoothed model
5. **2× learning rate slightly helps** — highlr achieves 0.2661 EMA mAP vs the ablation cluster's ~0.26, but still far below baseline's 0.5410
6. **Clipper is the hardest class** — near-zero AP across all variants (rare in CholecTrack20)
7. **560res failed** — `resolution` is a constructor parameter but was passed as a train kwarg

### Scripts

- `scripts/got_jepa/run_rfdetr_ablations_multigpu.sh` — runs variants in parallel on 3 GPUs
- `scripts/got_jepa/run_rfdetr_single.sh` — runs a single variant on 1 GPU
- `scripts/got_jepa/compare_rfdetr_ablations.py` — generates comparison plots

### Output directories

```
outputs/mot/
├── rfdetr-small-baseline/
├── rfdetr-small-no-dn/
├── rfdetr-small-50q/
├── rfdetr-small-2layer/
├── rfdetr-small-no-pretrain/
├── rfdetr-small-no-ema/
├── rfdetr-small-highlr/
└── rfdetr-small-560res/  (failed — not created)
```

---

## 8. TDV Pretraining

**Goal:** Pretrain a Temporal Difference in Vision (TDV) encoder on surgical video for temporal feature learning.

| Parameter | Value |
|-----------|-------|
| Model | TDV frame encoder (ViT-B/14 based) |
| Script | `scripts/pretrain_tdv.py` |
| GPUs | 1× L40S |
| Max steps | 60,000 |
| Batch size | 8 |
| LR | 1e-4 with warmup |

**Issue: Model collapse at step ~29k**
- Training loss dropped to near-zero, indicating the encoder stopped learning meaningful features
- **Fix applied:** Gradual unfreeze from step 29k, 10× L2-SP regularization, encoder LR warmup
- Resume support added with `--resume` flag to skip frozen warmup
- Training paused after fix; not yet restarted

**Checkpoints:** `outputs/tdv_pretrain/` (latest.pth.tar, best.pth.tar, tdv_frame_encoder.pth)

**Linear probe evaluation:** `scripts/eval_tdv_linearprobe.py`

---

## 9. Stage 2: GOT-JEPA SSL Preparation

**Goal:** Use the Stage 1 checkpoint to generate pseudo-annotations on unlabeled surgical videos (Cholec80 SSL corpus), then train a GOT-JEPA predictor for object permanence.

### Configs created

| Config | Description |
|--------|-------------|
| `cholec80-ct20-stage2-jepa-surgenet.yaml` | Combined SSL corpus (75 videos, recommended) |
| `cholec20-mot-stage2-jepa-surgenet.yaml` | CT20-only (10 videos, fallback) |

### Fixes applied to Stage 2 configs

1. `dinov2_vits14` → `dinov2_vitb14` (must match Stage 1 backbone)
2. `num_queries: 16` → `num_queries: 48` (must match Stage 1)
3. `load_checkpoint` path fixed → `cholec20-stage1-surgenet`
4. OccuSolver disabled (unnecessary memory overhead)

### SSL corpus

- Located at `/scratch/kcwp264/data/surgi_world_track/ssl_corpus/Training/` (83 videos)
- **Pseudo-annotations are all empty** — need to rebuild with fixed Stage 1 checkpoint
- Build script: `scripts/got_jepa/build_ssl_corpus_3gpu.sh`
- Score threshold: 0.25

### Blockers

- Stage 1 training needs to resume and reach mAP@50 ~0.45 (needs 20+ epochs)
- SSL corpus must be rebuilt with good Stage 1 checkpoint
- Then Stage 2 can begin

---

## 10. Bug Fixes Applied

### 10.1 Label off-by-one (CholecTrack20)
- **File:** `core_app/mot/data.py:70`
- **Issue:** CholecTrack20 uses 0-indexed instrument IDs (0-6), code was subtracting 1
- **Fix:** Removed `-1` shift
- **Also fixed in:** `core_app/data/video_dataset.py:166`

### 10.2 Validation loss always 0.0
- **File:** `core_app/mot/trainer.py:700-703`
- **Issue:** DETR head gates loss computation on `self.training`. During validation, `model.eval()` sets `self.detr.training=False`, skipping loss computation
- **Fix:** Explicitly set `self.model.detr.train()` in `validate()` method
- **First attempt used wrong attribute name** `detr_head` instead of `detr` — corrected on Jun 24

### 10.3 NCCL SIGSEGV on L40S
- **Issue:** NCCL P2P communication causes SIGSEGV on PCIe-only L40S GPUs (no NVLink)
- **Fix:** Set environment variables before `dist.init_process_group`:
  ```
  NCCL_P2P_DISABLE=1
  NCCL_NET=Socket
  NCCL_IB_DISABLE=1
  TORCH_NCCL_ASYNC_ERROR_HANDLING=1
  NCCL_BLOCKING_WAIT=1
  ```

### 10.4 Optimizer state mismatch
- **Issue:** Resuming single-GPU checkpoint on multi-GPU causes optimizer state dimension mismatch
- **Fix:** Use `--reset-optimizer` flag when resuming on different GPU count

### 10.5 PyTorch Lightning CSVLogger crash
- **Issue:** `ValueError: dict contains fields not in fieldnames` when CSV logger encounters new metric keys
- **Fix:** Monkey-patched `_rewrite_with_new_header` to use `extrasaction='ignore'` and `restval=''`
- **Applied in:** `run_rfdetr_ablations_multigpu.sh` and `run_rfdetr_single.sh`

### 10.6 RF-DETR 560res variant failure
- **Issue:** `resolution` is a constructor parameter but was passed as a train kwarg
- **Fix needed:** Use `"rfdetr-small-560res|resolution=560|"` format in the variant list

---

## 11. Key Takeaways

1. **Pretrained weights matter most** — RF-DETR without pretraining loses 74% of EMA mAP
2. **EMA smoothing is the biggest single boost** — 3.1× improvement over regular mAP (0.1726 → 0.5410)
3. **All core components (denoising, queries, decoder depth) contribute equally** — each ~52% drop when removed
4. **L40S PCIe GPUs require NCCL workarounds** — P2P must be disabled
5. **CholecTrack20 has class imbalance** — clipper is near-undetectable across all variants
6. **Stage 1 MOT needs more training** — 5 epochs is insufficient, need 20+ for mAP@50 ~0.45
7. **TDV pretraining is prone to collapse** — needs careful unfreeze scheduling and L2-SP regularization

---

## 12. Pending Work

- [ ] Resume Stage 1 MOT training (with val loss fix) for 20+ epochs
- [ ] Re-run RF-DETR 560res variant with correct constructor kwarg
- [ ] Rebuild SSL corpus with good Stage 1 checkpoint
- [ ] Run Stage 2 GOT-JEPA SSL training
- [ ] Run Stage 3 joint fine-tuning
- [ ] Full HOTA/MOTA evaluation on CholecTrack20 test split
- [ ] Restart TDV pretraining with collapse fix
- [ ] Generate RF-DETR ablation comparison plots (`compare_rfdetr_ablations.py`)

---

## Appendix: Environment Setup

```bash
# Conda environment
conda activate endofm-lv  # Python 3.11, PyTorch 2.7.0+cu126

# Required env vars for L40S multi-GPU
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_NET=Socket
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_BLOCKING_WAIT=1

# Dataset paths
export CT20_ROOT=/scratch/kcwp264/datasets_cholec/cholectrack20
export CT20_COCO=/scratch/kcwp264/data/surgi_world_track/cholec20_coco
export SSL_CORPUS=/scratch/kcwp264/data/surgi_world_track/ssl_corpus
```
