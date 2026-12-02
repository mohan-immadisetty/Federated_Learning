does # Experiment 2: FedAvg + Masked Local Loss (EfficientNetV2-S)

## Role

Stage-1 federated backbone training with **masked local loss**. This experiment provides the frozen EfficientNetV2-S backbones required by **Final E5** (seeds 42, 43, 44).

## Contents

- `code/` - copied Stage-1 notebook/template assets:
  - `FedAvg_Masked_Local_Loss_EfficientNetV2S.ipynb` (evidence copy)
  - `FedAvg_Masked_Local_Loss_EfficientNetV2S.workspace.ipynb` (workspace notebook copy)
  - template/build helper files.
- `config/` - recorded configs for seed42 run and seed43/44 run.
- `checkpoints/seed42|43|44/` - `best_global.pth`, `final_global.pth`, `last_round.pth`, `train_complete.json`.
- `results/run_20261014_104304/` - seed42 run-level artifacts (includes A/B comparison context).
- `results/run_20261021_132145/` - seed43/44 run-level artifacts.
- `results/seed42|43|44/` - per-seed round histories, client histories, per-class validation history, train completion, and seed42 test predictions.
- `logs/` - experiment logs.

## Provenance

- Seed 42 source: `D:\rice\outputs\fedavg_masked_local_loss_efficientnetv2_s\experiments\20261014_104304` arm `B_masked_ce_seed42`.
- Seeds 43,44 source: `D:\rice\outputs\fedavg_masked_local_loss_efficientnetv2_s\experiments\20261021_132145` arms `B_masked_ce_seed43`, `B_masked_ce_seed44`.

## Dependency / Handoff to E5

Final E5 uses the **best_global** Stage-1 masked-loss backbones as frozen feature extractors (EffNet branch), with seeds 42/43/44. The same backbone checkpoints are also copied into `../experiment_3_final_e5/checkpoints/backbones/` for convenience.

## Notes

- Raw datasets and pretrained ImageNet weights are external.
- No retraining was performed while packaging.
- Original logs/configs may include absolute `D:\rice\...` paths.