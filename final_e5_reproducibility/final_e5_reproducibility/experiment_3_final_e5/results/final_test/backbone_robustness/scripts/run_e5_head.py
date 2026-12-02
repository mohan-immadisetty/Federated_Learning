"""Run tools/research_federated_head.py unchanged, but with its output root WS redirected to this experiment folder.

Why: the script hard-codes WS = outputs/model_improvement_research, writes there and APPENDS to the existing
experiment_registry.csv. Redirecting WS keeps every original artifact untouched. WS/data_manifests holds a
sha256-verified copy of train_manifest_v1.csv. All arguments are passed through unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, r"D:\rice\tools")
import research_federated_head as m  # noqa: E402

m.WS = Path(__file__).resolve().parents[1]
assert m.WS.name == "E5_backbone_seed43_44_20261021", m.WS
print(f"[wrapper] WS -> {m.WS}", flush=True)
m.main()
