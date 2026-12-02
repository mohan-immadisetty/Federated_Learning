"""Independent verification of one E5 head run against the frozen E5 reference (validation only; no test data).

Checks: config args equal the frozen E5 args except exp_id/note/fl_cache_dir/base_ckpt; manifest sha; head checkpoint points at
the intended backbone; 2,854 validation IDs identical to the reference E5 file; strict subset = the same 2,511 IDs (343 excluded);
metrics recomputed from the predictions CSV match best_validation_metrics.json; per-class P/R/F1 table written.
Usage: verify_head_run.py RUN_DIR EXPECTED_BACKBONE_SHA OUT_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

REF = Path(r"D:\rice\outputs\model_improvement_research\experiments\E5_concat_v1_lr1e-3")
run, exp_sha, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks = {}
ref_cfg, cfg = json.loads((REF / "config.json").read_text()), json.loads((run / "config.json").read_text())
skip = {"exp_id", "note", "fl_cache_dir", "base_ckpt"}
diff = {k: (ref_cfg["args"].get(k), cfg["args"].get(k)) for k in set(ref_cfg["args"]) | set(cfg["args"]) if k not in skip and ref_cfg["args"].get(k) != cfg["args"].get(k)}
checks["frozen_args_identical"] = not diff
checks["train_manifest_sha"] = cfg["train_manifest_sha"] == ref_cfg["train_manifest_sha"] == "5cceb15f0f60befc836bdd1c3463dba5e63e8504254e0db46843a28fa0f5d132"
checks["feature_dim_2816"] = cfg["feature_dim"] == 2816
checks["test_used_false"] = cfg["test_used"] is False
checks["n_train_identical"] = cfg["n_train"] == ref_cfg["n_train"]
hd = torch.load(run / "best_head.pth", weights_only=False)
checks["head_backbone_sha"] = hd["base_checkpoint_sha256"] == exp_sha
checks["head_round_eq_config"] = hd["round"] == cfg["best_round"]
checks["head_shape"] = tuple(hd["weight"].shape) == (19, 2816)
P, R = pd.read_csv(run / "validation_predictions.csv"), pd.read_csv(REF / "validation_predictions.csv")
checks["n_val_2854_unique"] = len(P) == P.image_path.nunique() == 2854
checks["val_ids_identical_to_E5"] = list(P.image_path) == list(R.image_path)
checks["labels_identical_to_E5"] = (P.y.values == R.y.values).all()
checks["strict_ids_identical_to_E5"] = (P.strict_subset.values == R.strict_subset.values).all() and int(P.strict_subset.sum()) == 2511 and int((~P.strict_subset).sum()) == 343
classes = json.loads((REF / "confusion_matrix.json").read_text())["class_names"]
M = json.loads((run / "best_validation_metrics.json").read_text())
rows, rec = [], {}
for name, sel in (("official", np.ones(len(P), bool)), ("strict", P.strict_subset.values)):
    y, p = P.y.values[sel], P.pred.values[sel]
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(19)), zero_division=0)
    acc, mf1 = accuracy_score(y, p), float(f1.mean())
    rec[name] = dict(n=int(sel.sum()), correct=int((y == p).sum()), accuracy=acc, macro_f1=mf1, n_classes_with_support=int((sup > 0).sum()))
    checks[f"{name}_metrics_match_json"] = abs(acc - M[name]["accuracy"]) < 1e-12 and abs(mf1 - M[name]["macro_f1"]) < 1e-12 and rec[name]["n"] == M[name]["n"]
    rows += [dict(subset=name, class_name=classes[k], precision=pr[k], recall=rc[k], f1=f1[k], support=int(sup[k])) for k in range(19)]
pc = {c: float(accuracy_score(P.y[P.client == c], P.pred[P.client == c])) for c in sorted(P.client.unique())}
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "per_class_metrics.csv", index=False)
files = {f.name: sha(f) for f in sorted(run.iterdir()) if f.is_file()}
res = dict(run=str(run), all_pass=all(checks.values()), checks=checks, frozen_arg_differences=diff, recomputed=rec, per_client_accuracy=pc,
           best_round=cfg["best_round"], rounds_run=cfg["rounds_run"], runtime_s=cfg["runtime_s"], fl_cache_dir=cfg["args"].get("fl_cache_dir", "(script default: run_20261021_120729)"),
           base_ckpt=cfg["args"].get("base_ckpt", "(script default: 20261014_104304 seed 42)"), file_sha256=files)
(out / "verification.json").write_text(json.dumps(res, indent=2, default=float))
for k, v in checks.items():
    print(f"  {'OK ' if v else 'FAIL'} {k}")
print(json.dumps(dict(rec=rec, per_client=pc, best_round=cfg["best_round"], rounds_run=cfg["rounds_run"]), default=float))
print("VERIFY PASS" if res["all_pass"] else "VERIFY FAIL")
sys.exit(0 if res["all_pass"] else 1)
