# E5 across FedAvg backbone seeds 42 / 43 / 44 (Option D), 2026-10-21

**Validation only.** No test images, labels or predictions were used or created.

## What changed

Only the EfficientNetV2-S backbone and its feature cache changed. Everything else is the frozen E5 configuration from `../E5_concat_v1_lr1e-3/config.json`:
- concat features (1,280 + 1,536)
- manifest v1 (`5cceb15f…`)
- FedSGD + server Adam, lr 1e-3, weight decay 0
- max 3,000 rounds, evaluation every 10, patience 300
- family-weight power 0.5
- selection on validation macro-F1 over all 19 classes
- head `--seed 42`

The head seed has no effect, because the head starts at zero and uses full-batch gradients. **This study therefore measures variation across FedAvg backbone training seeds only.**

## Layout

| Path | Contents |
|---|---|
| `features/seed42_parity`, `features/seed43`, `features/seed44` | EffNet caches from `tools/research_extract_fl_features.py` (train v0 14,212 + val 2,854; fp16; no test images) |
| `experiments/E5_bb_seed42_parity` | Frozen E5 head on the re-extracted seed-42 cache (parity check) |
| `experiments/E5_bb_seed43`, `experiments/E5_bb_seed44` | E5 heads; each has `_verification/` with `verification.json` and `per_class_metrics.csv` |
| `experiments/_verification_seed42_original_E5` | Same verifier applied read-only to the original E5 |
| `seed_comparison.csv`, `summary.json`, `per_class_f1_official_by_seed.csv` | Stage 5 outputs |
| `logs/` | Every run log, with checkpoint verification, parity and cache-ID checks |
| `scripts/` | Helper scripts (below) |
| `data_manifests/train_manifest_v1.csv` | sha-verified copy of the manifest |

The helper scripts in `scripts/`:
- `run_e5_head.py`: runs `tools/research_federated_head.py` unchanged, with its output root `WS` redirected here so the original `experiment_registry.csv` is not appended to. That is also why the manifest copy is needed.
- `inspect_checkpoints.py`, `compare_feature_caches.py`, `check_cache_ids.py`, `verify_head_run.py`, `compile_summary.py`.

## Parity (stage 1)

- **Features:** re-extracted seed-42 features are bit-identical to `outputs/federated_head_only_fedavg/run_20261021_120729` (max |diff| 0, all rows exact). The tolerance was the project's existing one: max |diff| ≤ 1e-2 and min cosine ≥ 0.9999.
- **Head:** the head on those features gives byte-identical `validation_predictions.csv` (sha `414e291f…`). Weights, bias, normalisation statistics and round are identical. The `.pth` sha differs only through the stored `base_checkpoint` path string (relative vs absolute).

## Results (validation; official n = 2,854; strict n = 2,511, 343 excluded)

| Backbone seed | FedAvg acc / mF1 | E5 official acc / mF1 | E5 strict acc / mF1 | E5 best / run rounds |
|---|---|---|---|---|
| 42 | 85.14 / 68.06 | 92.61 / 88.98 | 92.00 / 89.54 | 80 / 380 |
| 43 | 86.58 / 70.07 | 93.66 / 90.12 | 93.07 / 90.79 | 250 / 550 |
| 44 | 84.65 / 68.47 | 94.15 / 89.35 | 93.59 / 89.36 | 640 / 940 |
| **Mean ± sample SD** | 85.46 ± 1.00 / 68.86 ± 1.06 | **93.47 ± 0.79 / 89.48 ± 0.58** | **92.88 ± 0.81 / 89.89 ± 0.78** | |

- SD is the sample SD (ddof = 1, n = 3); `summary.json` also gives the population SD.
- Three seeds are not enough for significance claims.
- FedAvg baselines have no strict-subset numbers, because those runs saved no per-image validation predictions.
