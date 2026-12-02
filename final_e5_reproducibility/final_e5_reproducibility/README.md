# Final E5 Reproducibility Package

This folder is a **copy-only** reproducibility package for the final E5 research study. It was created without modifying, moving, deleting, overwriting, or retraining any files in the original `D:\rice` workspace.

## 1. Research Objective

The package supports three selected experiments for rice leaf disease recognition under heterogeneous non-IID federated client conditions:

1. **Experiment 1 — FedAvg (Standard Cross-Entropy, EfficientNetV2-S)**: comparison baseline.
2. **Experiment 2 — FedAvg + Masked Local Loss (EfficientNetV2-S)**: Stage-1 federated backbone training with masked local loss; provides the frozen backbones required by E5.
3. **Experiment 3 — Final E5 (EfficientNetV2-S + DINOv2-base, v1 policy)**: frozen dual-backbone feature extraction, federated mean/variance normalization, and FedSGD + server-Adam linear head training/evaluation.

The package is intended for **verification and reproducibility documentation**. Raw image datasets and pretrained model weights are not redistributed; their sources and expected local handling are documented below.

## 2. Complete Folder Structure

```text
final_e5_reproducibility/
  README.md
  environment/
    environment.yml                         # copied if present in workspace; may be absent
    EVIDENCE_ENVIRONMENT.md                 # copied from E5 evidence package if present
    requirements_journal_snapshot.txt       # journal reproducibility requirements snapshot
  shared/
    data_processing/
      01_Data_Processing_and_Leakage_Audit.ipynb
      code/
        research_compile.py
        research_extract_fl_features.py
        research_federated_head.py
        research_make_manifest_v1.py
        research_stage1_audit.py
        research_stage5_review.py
      manifests/
        class_client_distribution.csv
        class_mapping.csv
        combined_manifest.csv
        dataset_access_notes.md
        excluded_images.csv
        label_conflict_review.csv
        split_meta.json
        test.csv
        train.csv
        train_manifest_v0_original.csv
        train_manifest_v1.csv
        train_manifest_v1_info.json
        train_v1_exclusions.csv
        val.csv
        audits/
          duplicate_audit_report.md
          embedding_near_duplicates_test_vs_train.csv
          embedding_near_duplicates_val_vs_train.csv
          error_anatomy_validation.json
          image_quality_train_val.csv
          initial_audit_report.md
          label_conflict_audit.csv
          separability_knn_validation.json
          stage1_log.txt
          stage1_summary.json
          stage5_summary.json
    utilities/
      dino_features/                        # DINO feature extraction helper files from E5 evidence
      e5_evidence_core/                     # core E5 evidence scripts copied for provenance
  experiment_1_fedavg_standard_ce/
    README.md
    code/
      build_fedavg_masked_notebook.py
      fedavg_masked_local_loss_notebook.tpl
      federated_efficientnetv2_s_notebook.tpl
    config/
      experiment_config_seed42.json
    checkpoints/
      seed42/
        best_global.pth
        final_global.pth
        last_round.pth
        train_complete.json
    results/
      run_20261014_104304/                  # run-level comparison artifacts
      seed42/                               # per-seed metrics/history/predictions
    logs/
      run_20261014_104304_experiment_log.txt
  experiment_2_fedavg_masked_local_loss/
    README.md
    code/
      build_fedavg_masked_notebook.py
      fedavg_masked_local_loss_notebook.tpl
      federated_efficientnetv2_s_notebook.tpl
      FedAvg_Masked_Local_Loss_EfficientNetV2S.ipynb
      FedAvg_Masked_Local_Loss_EfficientNetV2S.workspace.ipynb
    config/
      experiment_config_seed42.json
      experiment_config_seed43_44.json
    checkpoints/
      seed42/ {best_global.pth, final_global.pth, last_round.pth, train_complete.json}
      seed43/ {best_global.pth, final_global.pth, last_round.pth, train_complete.json}
      seed44/ {best_global.pth, final_global.pth, last_round.pth, train_complete.json}
    results/
      run_20261014_104304/
      run_20261021_132145/
      seed42/
      seed43/
      seed44/
    logs/
      run_20261014_104304_experiment_log.txt
      run_20261021_132145_experiment_log.txt
  experiment_3_final_e5/
    README.md
    code/
      E5_Journal_Verification.ipynb
      research_extract_fl_features.py
      research_federated_head.py
      research_stage5_review.py
    config/
      E5_bb_seed42_parity_config.json
      E5_bb_seed43_config.json
      E5_bb_seed44_config.json
      E5_concat_v1_lr1e-3_config.json
      e5_inference_config.json
    checkpoints/
      backbones/
        backbone_seed42_best_global.pth
        backbone_seed43_best_global.pth
        backbone_seed44_best_global.pth
      heads/
        best_validated_federated_linear_head_E5.pth
        seed42_validation_selected_federated_linear_head_E5.pth
        seed43_best_head.pth
        seed44_best_head.pth
      model_components/
        best_validated_model_components.json
        seed42_validation_selected_model_components.json
    feature_normalization/
      *.npy / *.json                         # feat_mean/feat_std exported from head checkpoints
    inference/
      inference_config.json
    results/
      seed42_validation/
        E5_concat_v1_lr1e-3_best_validation_metrics.json
        original_validation/
        parity_rerun/
        repro_check/
      seed43_robustness/
      seed44_robustness/
      final_test/
        artifact_manifest.json
        bootstrap_intervals.json
        confusion_matrices.json
        execution_log.txt
        fedavg_consistency_check.json
        final_comparison.csv
        final_protocol.md
        label_review_decision.md
        per_class_metrics.csv
        per_client_metrics.csv
        README.md
        test_metrics_by_seed.json
        test_predictions_e5_seed42.csv
        test_predictions_e5_seed43.csv
        test_predictions_e5_seed44.csv
        test_predictions_fedavg_seed42.csv
        test_predictions_fedavg_seed43.csv
        test_predictions_fedavg_seed44.csv
        backbone_robustness/
        backbone_robustness_features/        # copied feature caches + metadata (large)
        features/
        logs/
        parity/
        predictions/
        preflight/
        restricted_labels/
        scripts/
    logs/
      backbone_robustness/
      final_test/
  verification/
    checksums_sha256.csv
    checksums_sha256.json
    copy_report.json
    e5_head_inspection.json
    folder_tree.txt
    verification_report.json                 # created by verification script
```

## 3. Important Files and Artifacts

| Area | Key files | Purpose |
|---|---|---|
| Data/split/audit | `shared/data_processing/manifests/*`, `manifests/audits/*` | Frozen benchmark manifests, class mapping, split metadata, v1 train-manifest policy, leakage/label-conflict audits. |
| Data-processing code | `shared/data_processing/code/research_*.py` | Manifest v1 creation, stage-1 audit, FL feature extraction, federated head training, stage-5 review/compilation. |
| Exp1 baseline | `experiment_1_fedavg_standard_ce/checkpoints/seed42/*`, `results/seed42/*`, `config/experiment_config_seed42.json` | Standard CE FedAvg comparison artifacts (seed 42 available in copied run). |
| Exp2 masked-loss Stage 1 | `experiment_2_fedavg_masked_local_loss/checkpoints/seed{42,43,44}/*`, `results/seed*/*`, `config/*.json`, `code/FedAvg_Masked_Local_Loss_EfficientNetV2S*.ipynb` | Masked local-loss FedAvg backbones and complete run artifacts needed by E5. |
| E5 heads/backbones | `experiment_3_final_e5/checkpoints/backbones/*.pth`, `checkpoints/heads/*.pth`, `checkpoints/model_components/*.json` | Final E5 backbone and head checkpoints, including seed 42 validation-selected head and seed 43/44 robustness heads. |
| E5 normalization | `experiment_3_final_e5/feature_normalization/*`, `inference/inference_config.json` | Exported `feat_mean`/`feat_std` and inference mapping. Normalization stats are also stored inside head `.pth` files. |
| E5 evaluation | `experiment_3_final_e5/results/final_test/*`, `results/seed42_validation/*`, `results/seed43_robustness/*`, `results/seed44_robustness/*` | Final-test protocol, preflight, parity, predictions, metrics, confusion matrices, bootstrap intervals, verification logs/scripts. |
| Verification | `verification/*` | Copy report, checksums, head inspection, folder tree, and static verification report. |

## 4. Experiment Dependency Diagram

```text
shared/data_processing (manifests + audits + code)
        |
        +--> Experiment 1: FedAvg (Standard CE, EffNetV2-S)   [independent comparison]
        |
        +--> Experiment 2: FedAvg + Masked Local Loss (EffNetV2-S)
        |           |
        |           +--> frozen Stage-1 backbones: seed42, seed43, seed44
        |                                   |
        +-----------------------------------+--> Experiment 3: Final E5 (EN+DINO v1)
                                                - feature extraction (EffNet+ DINOv2)
                                                - federated mean/var normalization
                                                - FedSGD + server Adam linear head
                                                - final-test evaluation/protocol evidence
```

## 5. Required External Datasets and Pretrained Weights

Not redistributed in this package.

| Dependency | Source / expected handling | Notes |
|---|---|---|
| Rice image datasets (5 clients) | See `shared/data_processing/manifests/dataset_access_notes.md` | Raw images are not included. Obtain from original providers and verify licenses/terms before redistribution. |
| EfficientNetV2-S ImageNet weights | `torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1` | Used by Stage-1 FedAvg/Masked-Loss training and E5 EffNet feature extraction. |
| DINOv2-base weights | Hugging Face `facebook/dinov2-base` | Frozen public self-supervised backbone used by E5. |

Expected local layout is **not fixed** by this package because original scripts contain historical absolute paths (e.g., `D:\rice\...`). Before running, configure local paths to the downloaded datasets and cached/pretrained weights.

## 6. Environment Setup and Installation Instructions

> No training was run during package creation. Use a clean environment and verify paths before execution.

1. **Python**: use Python 3.12.x (the recorded runs used 3.12.5).
2. **Install dependencies**:
   - Baseline snapshot: `pip install -r environment/requirements_journal_snapshot.txt`
   - If `environment/environment.yml` is present, you may create a conda env from it.
   - E5 evidence environment notes: `environment/EVIDENCE_ENVIRONMENT.md` (if present).
3. **GPU** (recommended for feature extraction/training): CUDA-compatible PyTorch/torchvision build matching your system. Recorded Stage-1 runs used `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`, RTX 2050 4GB.
4. **DINOv2 access**: ensure Hugging Face model access/cache is available for `facebook/dinov2-base`.
5. **Data**: download raw datasets from original sources and map them to the manifest paths/IDs. Do not place redistributed raw images in public artifacts unless license permits.

## 7. Execution Order and Reproduction Commands

These are **reference commands**; they require local path configuration and external datasets/weights. Do **not** retrain unless intentionally reproducing.

1. **Data/split audit (optional verification)**
   - Open `shared/data_processing/01_Data_Processing_and_Leakage_Audit.ipynb`.
   - Or run `python shared/data_processing/code/research_stage1_audit.py ...` with local manifest/data paths.

2. **Experiment 1: FedAvg Standard CE (comparison)**
   - Use `experiment_1_fedavg_standard_ce/code/*` notebook/template assets and `config/experiment_config_seed42.json`.
   - Expected outputs: `checkpoints/seed42/*`, per-round histories, test predictions, run logs.

3. **Experiment 2: FedAvg + Masked Local Loss (Stage-1, required by E5)**
   - Use `experiment_2_fedavg_masked_local_loss/code/FedAvg_Masked_Local_Loss_EfficientNetV2S.ipynb` / workspace copy and configs.
   - Run for seeds 42,43,44 (or verify existing checkpoints).
   - Expected outputs: `checkpoints/seed{42,43,44}/{best_global,final_global,last_round,train_complete}.json`.

4. **Experiment 3: Final E5**
   - **Feature extraction**: `python experiment_3_final_e5/code/research_extract_fl_features.py ...` (requires Stage-1 masked-loss backbone + DINOv2-base + manifests/images).
   - **Head training**: `python experiment_3_final_e5/code/research_federated_head.py ...` using `config/E5_concat_v1_lr1e-3_config.json` as reference.
   - **Final-test/verification**: use `experiment_3_final_e5/results/final_test/scripts/*.py` and `code/E5_Journal_Verification.ipynb`. The final test protocol is recorded in `results/final_test/final_protocol.md` and `execution_log.txt`.

## 8. Checkpoint Mapping for Each Seed

### Experiment 1 — FedAvg Standard CE
| Seed | Checkpoint | Path | Notes |
|---:|---|---|---|
| 42 | best_global | `experiment_1_fedavg_standard_ce/checkpoints/seed42/best_global.pth` | Validation-selected best global model. |
| 42 | final_global | `experiment_1_fedavg_standard_ce/checkpoints/seed42/final_global.pth` | Final round global model. |
| 42 | last_round | `experiment_1_fedavg_standard_ce/checkpoints/seed42/last_round.pth` | Last round/resumable state. |

### Experiment 2 — FedAvg + Masked Local Loss (required by E5)
| Seed | Checkpoint | Path | Notes |
|---:|---|---|---|
| 42 | best_global | `experiment_2_fedavg_masked_local_loss/checkpoints/seed42/best_global.pth` | Stage-1 backbone for primary E5 seed 42. |
| 42 | final_global/last_round | `experiment_2_fedavg_masked_local_loss/checkpoints/seed42/` | Final/last-round states. |
| 43 | best_global | `experiment_2_fedavg_masked_local_loss/checkpoints/seed43/best_global.pth` | E5 robustness backbone seed 43. |
| 43 | final_global/last_round | `experiment_2_fedavg_masked_local_loss/checkpoints/seed43/` | Final/last-round states. |
| 44 | best_global | `experiment_2_fedavg_masked_local_loss/checkpoints/seed44/best_global.pth` | E5 robustness backbone seed 44. |
| 44 | final_global/last_round | `experiment_2_fedavg_masked_local_loss/checkpoints/seed44/` | Final/last-round states. |

### Experiment 3 — Final E5
| Seed | Artifact | Path | Notes |
|---:|---|---|---|
| 42 | Stage-1 backbone | `experiment_3_final_e5/checkpoints/backbones/backbone_seed42_best_global.pth` | Copy of required masked-loss Stage-1 backbone. |
| 42 | Validation-selected head | `experiment_3_final_e5/checkpoints/heads/seed42_validation_selected_federated_linear_head_E5.pth` | Primary E5 head. |
| 42 | Model components | `experiment_3_final_e5/checkpoints/model_components/seed42_validation_selected_model_components.json` | Feature pipeline, class names, backbone refs, normalization stored in head. |
| 43 | Stage-1 backbone | `experiment_3_final_e5/checkpoints/backbones/backbone_seed43_best_global.pth` | Robustness backbone. |
| 43 | Head | `experiment_3_final_e5/checkpoints/heads/seed43_best_head.pth` | Robustness head. |
| 44 | Stage-1 backbone | `experiment_3_final_e5/checkpoints/backbones/backbone_seed44_best_global.pth` | Robustness backbone. |
| 44 | Head | `experiment_3_final_e5/checkpoints/heads/seed44_best_head.pth` | Robustness head. |
| all | Best validated head | `experiment_3_final_e5/checkpoints/heads/best_validated_federated_linear_head_E5.pth` | Additional validated head artifact from research outputs. |

## 9. Evaluation and Inference Instructions

### Evaluation (existing artifacts)
- **Exp1/Exp2**: inspect `results/seed*/round_history.csv`, `client_training_history.csv`, `per_class_val_history.csv`, `test_predictions.csv`, `train_complete.json`, and run-level `experiment_results.json`/CSV summaries.
- **E5**: inspect `results/final_test/final_protocol.md`, `execution_log.txt`, `test_metrics_by_seed.json`, `final_comparison.csv`, per-class/per-client metrics, confusion matrices, bootstrap intervals, and preflight/parity/verifier logs.

### Inference (E5)
1. Load Stage-1 EffNet backbone (`backbone_seed*.pth`) and frozen DINOv2-base.
2. Extract features per `inference/inference_config.json` / `model_components.json`:
   - EffNet: avgpool 1280-d, Resize 256 on md5 384px cache, ImageNet norm, fp16 autocast.
   - DINOv2: `[CLS, mean patch]` 1536-d, EXIF transpose, RGB, bicubic 224, ImageNet norm, fp16 autocast.
3. Concatenate to 2816-d, normalize using `feat_mean`/`feat_std` stored in head `.pth` (also exported as `.npy`).
4. Apply linear head: `logits = z @ weight.T + bias`; prediction = argmax over 19 classes.

## 10. Known Limitations and Missing Artifacts

- **Raw images not included**. Dataset access/licensing must be handled by the user (`shared/data_processing/manifests/dataset_access_notes.md`).
- **Pretrained weights not redistributed**. EfficientNetV2-S ImageNet and DINOv2-base must be obtained from official sources.
- **Historical absolute paths**. Many copied scripts/configs/logs reference original `D:\rice\...` paths; local path remapping is required before rerunning.
- **Exp1/Exp2 source code form**. The workspace contains notebook/template-based Stage-1 training assets; this package copies those assets and complete run outputs, but does not claim a single cleaned CLI training script beyond the copied artifacts.
- **E5 restricted labels**. `experiment_3_final_e5/results/final_test/restricted_labels/test_labels.csv` is included because it exists in the evidence package; treat it as controlled material and do not publish/redistribute unless allowed by dataset and journal policy.
- **Large feature caches**. Backbone robustness feature `.pt` caches are included; they are derived from dataset images and should be handled under the same data-use restrictions.
- **No retraining/regeneration performed**. Missing outputs were not fabricated. Any artifact not present in source locations is documented in `verification/copy_report.json` and `verification/verification_report.json`.
- **Original project preserved**. All package contents were created by copying into `final_e5_reproducibility/`.
