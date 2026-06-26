# AGENTS.md — Gyanateet_tracking

> **REPO_MARKER** `REPO_ID=gyanateet_tracking` · `PIPELINE=got_jepa_mot` · `MACHINE=dgx_spark`  
> **Role:** primary Spark lab for GOT-JEPA MOT. **Not** V-JEPA2 RF-DETR (`code/`) — that lives in [Cholec_Vjepa-2](https://github.com/Ryukijano/Cholec_Vjepa-2).  
> **Repo map:** [docs/REPO_ROLES.md](docs/REPO_ROLES.md) · [docs/BRANCHES_AND_REPOS.md](docs/BRANCHES_AND_REPOS.md)

## Learned User Preferences

- Stage 1 trains a precision-leaning pseudo-label teacher (`detector_only: true`), not a final detector optimized for raw mAP.
- Stage 1 success gate: mAP@50 ≥ 0.35–0.45; defer HOTA eval until Stage 3+.
- Run training via `conda activate surgi_track`, then `bash scripts/train_stage1_ddp_3gpu.sh` from the repo root (single-GPU path uses `python -m core_app.mot.main --devices cuda:0`); set `XFORMERS_DISABLED=1` on GB10 for DINOv2.
- Prefer `surgi_track` conda env; fallback env is `surgi_world_track_cuda` if primary is missing.
- Stay GOT-JEPA surgical MOT course; VLA-JEPA and pixel desmoking are complementary only, not primary pivots.
- Stage 2 JEPA should use a frozen Stage-1 teacher checkpoint, not EMA teacher updates (matches GOT-JEPA paper).
- Use Cholec80 as unlabeled SSL corpus for Stage 2; exclude CT20 val/test overlap videos from SSL.
- Add labeled Cholec-80 to Stage 1 only on train split with leak checks; native C80 labels are tool presence, not MOT boxes.
- On NVIDIA GB10 (DGX Spark, single GPU): target `batch_size` 24–32 in stage-1 config; prefer Stage 4 lean over Stage 4 full/VGGT unless ablating geometry.
- After Stage 2 ~epoch 20, Stage 3 then Stage 4 lean is the main path; Stage 2 epochs 21–29 optional unless more SSL gains are needed.
- Use Spark for finishing baseline and memory-heavy Stage 4 full; Leeds Aire (`/scratch/kcwp264`, 28 nodes × 3 L40S) for HP sweeps, TDV Stage 0, and Stage 1 SurgeNet+LoRA retrains.
- Parallel Stage 0 on AIRE: TDV + ExPLoRA on Cholec80 video (3× L40S), independent of the four-stage MOT path on CholecTrack20.

## Learned Workspace Facts

- Project root: `/home/aimsgroupuol/AIMSgeneral/Gyanateet_tracking`; four-stage MOT pipeline (Stage 1 supervised teacher → Stage 2 GOT-JEPA SSL → Stage 3 joint finetune → Stage 4 OccuSolver/geometry).
- Related repo: `/home/aimsgroupuol/AIMSgeneral/Cholec_Vjepa-2` (GitHub `Ryukijano/Cholec_Vjepa-2`); branches `main`, `spark-lfs-setup` (GOT-JEPA `core_app/`, `dinov2/`, configs, `scripts/got_jepa/`, LFS checkpoint layout), `tdv-pretraining` (TDV Stage 0, deformable DETR spatial-shape fix, LoRA/DN config fixes, SurgeNet encoder init), `imgbot`.
- Spark training status (Jun 2026): S1–S3 + S4 lean complete under `outputs/mot/`; LoRA Stage 1 (`cholec20-mot-stage1-lora-detect`) val mAP ~0% despite falling train loss.
- Critical blocker: deformable DETR `(1, total_len)` spatial-shape bug on Spark → mAP≈0 on LoRA run; fix exists on `Cholec_Vjepa-2` branch `tdv-pretraining`, not merged to `Gyanateet_tracking`.
- CT20 baselines: YOLOv7 ~56% AP, Deformable-DETR ~38% AP, generic tracking <45% HOTA; SurgiTrack ~67% HOTA.
- AIRE active work: Stage 1 SurgeNetDINO + LoRA + Deformable DETR (`cholec20-mot-stage1-surgenet.yaml`, may be HPC-only); TDV Stage 0 resume step 29k→60k on `tdv-pretraining` (`pretrain_tdv.py`, `tdv-pretrain.yaml`); linear probe before MOT.
- Git LFS push blocked on Cholec_Vjepa-2 ("Git LFS disabled for this repository"); ~1.7GB checkpoints copied locally; enable LFS via `docs/ENABLE_GIT_LFS.md` + `scripts/upload_checkpoints_lfs.sh`, or use HF Hub.
- Recommended next: (1) merge `tdv-pretraining` DETR fix + LoRA config into Spark `Gyanateet_tracking`; (2) push checkpoints via LFS or HF; (3) retrain Stage 1 on AIRE gated on mAP@50; (4) finish TDV 29k→60k; (5) full HOTA eval Stage 3 vs Stage 4 with tuned tracker thresholds.
- Eval infra: `scripts/eval_checkpoint.py --mot-eval --stratify-smoke`, `scripts/eval_mot_hota.py`, smoke-stratified HOTA in `core_app/mot/eval.py`; CT20 test MP4 fallback when no `Frames/`; `pytest tests/test_mot_smoke.py` (39 passed Jun 2026).
- **Docs on GitHub:** `docs/REPO_ROLES.md` (repo/pipeline markers), `docs/EXPERIMENT_TIMELINE.md` (run history), `docs/BRANCHES_AND_REPOS.md` (branches/paths); mirrored in [Cholec_Vjepa-2](https://github.com/Ryukijano/Cholec_Vjepa-2).
- Stage 2 `_step_stage2_jepa` only calls `encode_frames` + `GOTJEPAWrapper`—never `model.forward()` or OccuSolver; trains student per-track predictor + ProjNet + Expander (teacher frozen).
- Local CholecTrack20: `data/cholectrack20`; canonical splits in `core_app/data/splits.py`; SSL excludes Cholec80 videos overlapping CT20 val/test: `video01,06,07,12,25,30,39`.
- Stage-1 configs: `configs/train_mot/dinov2/cholec20-mot-stage1-supervised.yaml` (baseline); LoRA variant `cholec20-mot-stage1-lora-detect`; AIRE SurgeNet variant `cholec20-mot-stage1-surgenet.yaml`.
