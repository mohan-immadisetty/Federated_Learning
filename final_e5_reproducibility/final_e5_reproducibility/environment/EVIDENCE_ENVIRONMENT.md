# Recorded environment

The final-test artifact manifest records:

- Python executable: `D:\rice\rice_handoff\.venv\Scripts\python.exe`
- PyTorch: `2.5.1+cu121`
- torchvision: `0.20.1`
- scikit-learn: `1.9.1`

The DINOv2-base extraction record (`data_and_splits\dinov2\run_info_dinov2-base.json`)
records Python 3.12.5, PyTorch 2.5.1+cu121, CUDA 12.1, Windows 11, and an
NVIDIA GeForce RTX 2050. This is the feature-extraction record; it should not
be treated as a full package inventory for every experiment stage.

No complete `pip freeze` or lockfile for the final E5 evaluation environment
was found in the inspected evidence. Record a fresh, stage-specific environment
lock before claiming that this package is fully reproducible from a clean
installation.
