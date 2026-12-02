# E5 experimental evidence package

This folder is a curated copy of the E5 experiment code and saved evidence from
the rice federated-learning project. Source files in `D:\rice` were not edited,
removed, or overwritten. The copied scripts and outputs are preserved as they
were recorded; this package has not been used to rerun training or evaluation.

## What is included

- `code\core\` — E5 feature, head-training, audit, manifest, and reporting code.
- `code\backbone_training\` — source notebook used for the FedAvg masked-loss
  EfficientNetV2-S backbone.
- `code\dino_features\` — DINOv2 extraction code, extraction metadata, and the
  corresponding image-index manifest.
- `data_and_splits\` — frozen split/class manifests, E5 v1 training manifest,
  exclusions, integrity audits, and dataset access notes.
- `models\` — the three selected EfficientNetV2-S checkpoints, E5 linear heads,
  and the seed-42 model component record.
- `logs\` — selected-round histories and run records for the three backbones.
- `results\E5_final_test_20261021\` — frozen test protocol, preflight and parity
  checks, test predictions, test metrics, per-class/per-client results,
  confusion matrices, bootstrap intervals, verification scripts and logs.
- `results\E5_backbone_seed43_44_20261021\` — seed-43/44 validation runs,
  validation-only status records, logs, and summaries.
- `results\E5_validation_seed42\` and `results\E5_seed42_repro\` — seed-42
  validation evidence and reproduction check.

## Data availability and redistribution

The original image collections are **not copied into this package**. They
contain 21,731 image files (about 3.3 GB) from third-party datasets, and the
redistribution terms for some sources are not confirmed. `data_and_splits\`
contains metadata, source notes, image IDs/relative paths, checksums, labels,
and frozen split records to support identification and reacquisition from the
original providers. Obtain each image collection directly from its provider
and check its current licence before redistribution.

The final-test evidence includes `restricted_labels\test_labels.csv`, as
recorded in the original run. Treat this file as controlled supplementary
material until dataset terms and journal sharing requirements have been
checked. Do not publish it, source images, or derived feature caches unless
redistribution is permitted.
Some derived feature tensors are present in the copied run-evidence folders.
Review them under the same data-use and privacy rules before public release;
they are not raw images.

## Results represented by the saved evidence

The primary result is E5 backbone seed 42. The saved final-test report records
92.34% accuracy and 89.58% macro-F1 on 2,793 test images. Seeds 43 and 44 are
reported as robustness results, not as seed selection based on test outcomes.
The package also records strict-subset results and paired duplicate-family
bootstrap intervals. See `results\E5_final_test_20261021\README.md` and
`final_protocol.md` for the evaluation definition and limitations.

The reported test split was accessed earlier in the project for other
experiments; it is not a fresh independent test set. Session-level
near-duplicates and unreviewed labels are also documented in the audit files.
The saved reports disclose these limitations. No claim of plant-pathologist
label review or differential privacy is made.

## Reproduction notes

The original run used frozen manifests and checkpoints identified by SHA-256 in
`results\E5_final_test_20261021\artifact_manifest.json`. Verify those hashes
before interpreting or reusing the outputs. The saved predictions and metrics
are evidence of the recorded runs; the scripts are included for inspection and
future reproduction.

This is an evidence bundle, not a fully portable execution environment. Some
scripts/configurations contain paths from the original `D:\rice` workspace.
Raw images and the DINOv2 model weights are not bundled. Reproduction requires
the licensed source images, the public DINOv2 weights, compatible dependencies,
and path configuration. No training, inference, or test-label evaluation was
run while assembling this folder.
The historical backbone notebook is included as source evidence; do not use
“Run All” without first following the frozen test protocol, because historical
notebook cells can perform test evaluation.

See `ENVIRONMENT.md` for versions recorded in the source evidence. A complete
environment lockfile was not present in the inspected E5 artifacts.
