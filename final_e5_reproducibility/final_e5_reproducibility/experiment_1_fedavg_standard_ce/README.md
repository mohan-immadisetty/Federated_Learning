# Experiment 1: FedAvg (Standard Cross-Entropy, EfficientNetV2-S)

## Role

This is the **comparison baseline**. It represents standard FedAvg with standard cross-entropy (no masked local loss) on EfficientNetV2-S. It is **not required** by Final E5, but is included for paper comparison.

## Contents

- `code/` - notebook/template assets copied from workspace tools for Stage-1 FedAvg/masked-loss training.
- `config/experiment_config_seed42.json` - recorded run configuration for the 20261014_104304 run (includes A_standard_ce and B_masked_ce arms).
- `checkpoints/seed42/` - copied `best_global.pth`, `final_global.pth`, `last_round.pth`, `train_complete.json`.
- `results/run_20261014_104304/` - run-level comparison artifacts (ablation summaries, confusion curves, config, results, logs).
- `results/seed42/` - per-seed/per-round histories and `test_predictions.csv`.
- `logs/run_20261014_104304_experiment_log.txt` - run log.

## Provenance

- Source run: `D:\rice\outputs\fedavg_masked_local_loss_efficientnetv2_s\experiments\20261014_104304`
- Arm: `A_standard_ce_seed42`
- Recorded config highlights: FedAvg, EfficientNetV2-S, 256px, batch 8, 20 rounds, 5 clients, 19 classes, `selection_metric=val_acc_f1_mean`, `leakage_policy=report`.

## Notes

- Raw datasets and pretrained EfficientNetV2-S ImageNet weights are external.
- Paths in copied logs/configs may contain original `D:\rice\...` locations.
- No retraining was performed while packaging.