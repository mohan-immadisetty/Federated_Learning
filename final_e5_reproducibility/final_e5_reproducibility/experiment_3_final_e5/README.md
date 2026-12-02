# Experiment 3: Final E5 (EfficientNetV2-S + DINOv2-base, v1 policy)

## Role

Final E5 decoupled federated classification:

1. Freeze Stage-1 EfficientNetV2-S backbones trained with FedAvg + masked local loss (seeds 42/43/44).
2. Extract frozen features: EfficientNetV2-S avgpool (1280-d) + DINOv2-base [CLS, mean patch] (1536-d).
3. Concatenate to 2816-d and normalize using federated mean/variance (`feat_mean`, `feat_std`).
4. Train a 19-class linear head with FedSGD + server Adam (full participation), v1 train manifest.
5. Evaluate with the frozen final-test protocol and seed-42 primary / seed-43,44 robustness evidence.

## Contents

- `code/` - E5 feature extraction, federated head training, stage-5 review, and E5 verification notebook.
- `config/` - E5 concat v1 config, seed 42 parity/43/44 configs, inference config.
- `checkpoints/backbones/` - required masked-loss Stage-1 backbones for seeds 42,43,44.
- `checkpoints/heads/` - seed42 validation-selected head, seed43/44 best heads, best validated head.
- `checkpoints/model_components/` - model component metadata JSON files.
- `feature_normalization/` - exported `feat_mean`/`feat_std` `.npy` + stats `.json` extracted from head checkpoints; normalization is also embedded in head `.pth` files.
- `inference/inference_config.json` - inference/config mapping.
- `results/seed42_validation/` - original validation, repro check, parity rerun, best validation metrics.
- `results/seed43_robustness/` and `results/seed44_robustness/` - backbone-seed robustness head runs.
- `results/final_test/` - final test protocol, execution log, artifact manifest, predictions, metrics, confusion matrices, bootstrap intervals, parity/preflight, verifier scripts/logs, restricted labels, and backbone robustness evidence/features.
- `logs/` - copied backbone robustness and final-test logs.

## Dependency

Depends on:
- `../shared/data_processing/` manifests/audits/code (especially v1 train manifest and split metadata).
- `../experiment_2_fedavg_masked_local_loss/` Stage-1 masked-loss backbones (copied here under `checkpoints/backbones/`).
- External pretrained weights: EfficientNetV2-S ImageNet1K_V1 and DINOv2-base.

Does **not** depend on Experiment 1 Standard FedAvg.

## Reproducibility / Cautions

- No retraining performed. This package copies existing artifacts.
- Raw images and pretrained weights are not included.
- `results/final_test/restricted_labels/test_labels.csv` is controlled material; do not redistribute unless permitted.
- Feature `.pt` caches are derived from images and should be treated under the same data-use restrictions.
- Historical scripts/configs may include original `D:\rice\...` paths; remap paths before execution.