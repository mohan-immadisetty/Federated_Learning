"""Compile validation comparison tables, per-class/per-client metrics, confusion matrices, paired bootstraps (VALIDATION only)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(r"D:\rice")
WS = ROOT / "outputs" / "model_improvement_research"
CCVR = ROOT / "outputs" / "ccvr_feature_calibration" / "run_20261021_123814"
FEDH = ROOT / "outputs" / "federated_head_only_fedavg" / "run_20261021_120729"
CEN = ROOT / "outputs" / "head_only_rebalance_diagnostic" / "run_20261021_113303"
CLIENTS = ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]
meta = json.loads((ROOT / "splits" / "combined_rice_datasets" / "split_meta.json").read_text())
CLASSES = meta["class_names"]; C = len(CLASSES)
man = pd.read_csv(ROOT / "splits" / "combined_rice_datasets" / "combined_manifest.csv", keep_default_na=False).set_index("image_path")

base = pd.read_csv(WS / "experiments" / "E5_concat_v1_lr1e-3" / "validation_predictions.csv")
paths, y, cl, strict = base.image_path.to_numpy(), base.y.to_numpy(), base.client.to_numpy(), base.strict_subset.to_numpy()
fam = man.loc[paths, "dup_group"].to_numpy()
preds, kinds = {}, {}
cv = pd.read_csv(CCVR / "validation_predictions.csv").set_index("image_path").loc[paths]
assert (cv.y.to_numpy() == y).all()
preds["R0_original_fedavg_masked_checkpoint"] = cv["p_A_original_checkpoint"].to_numpy(); kinds["R0_original_fedavg_masked_checkpoint"] = "federated baseline"
preds["R1_fedavg_head_unmasked"] = cv["p_B_fedavg_head_unmasked_REF"].to_numpy(); kinds["R1_fedavg_head_unmasked"] = "federated (earlier run)"
preds["R2_ccvr_selected"] = cv["p_ccvr_relu_tukey_equal2000"].to_numpy(); kinds["R2_ccvr_selected"] = "federated-model calibration (earlier run)"
cen = pd.read_csv(CEN / "validation_predictions.csv").set_index("image_path").loc[paths]
preds["DIAG_centralized_head_NOT_FL"] = cen.pred_unweighted.to_numpy(); kinds["DIAG_centralized_head_NOT_FL"] = "centralized diagnostic (not federated)"
reg = pd.read_csv(WS / "experiment_registry.csv")
for e in reg.exp_id:
    p = pd.read_csv(WS / "experiments" / e / "validation_predictions.csv").set_index("image_path").loc[paths]
    assert (p.y.to_numpy() == y).all()
    preds[e] = p.pred.to_numpy(); kinds[e] = "federated (this study)"


def mets(p, sel=None):
    sel = np.ones(len(y), bool) if sel is None else sel
    pr, rc, f1, sup = precision_recall_fscore_support(y[sel], p[sel], labels=list(range(C)), zero_division=0)
    return pr, rc, f1, sup


rows, pcr, pcl = [], [], []
for n, p in preds.items():
    pr, rc, f1, sup = mets(p)
    _, rcs, f1s, _ = mets(p, strict)
    ca = {c: accuracy_score(y[cl == c], p[cl == c]) for c in CLIENTS}
    rows.append(dict(method=n, kind=kinds[n], val_accuracy=accuracy_score(y, p), val_macro_f1=f1.mean(),
                     val_weighted_f1=f1_score(y, p, average="weighted", labels=list(range(C)), zero_division=0),
                     val_macro_precision=pr.mean(), val_macro_recall=rc.mean(), n_zero_recall=int(((rc == 0) & (sup > 0)).sum()),
                     mean_client_acc=np.mean(list(ca.values())), min_client_acc=min(ca.values()),
                     strict_accuracy=accuracy_score(y[strict], p[strict]), strict_macro_f1=f1s.mean(),
                     **{f"acc_{c}": v for c, v in ca.items()}))
    for k in range(C):
        pcr.append(dict(method=n, class_name=CLASSES[k], precision=pr[k], recall=rc[k], f1=f1[k], support=int(sup[k])))
    for c in CLIENTS:
        s = cl == c
        pcl.append(dict(method=n, client=c, n=int(s.sum()), accuracy=ca[c],
                        macro_f1_client_classes=f1_score(y[s], p[s], average="macro", labels=sorted(set(y[s])), zero_division=0)))
vc = pd.DataFrame(rows)
vc.to_csv(WS / "validation_comparison.csv", index=False)
pd.DataFrame(pcr).to_csv(WS / "per_class_metrics.csv", index=False)
pd.DataFrame(pcl).to_csv(WS / "per_client_metrics.csv", index=False)

# paired duplicate-family bootstrap (validation), 2000 draws, seed 42 - same method as the project's test bootstrap
codes = pd.factorize(fam)[0]; G = codes.max() + 1


def wmf1(p, w):
    cm = np.bincount(y * C + p, weights=w, minlength=C * C).reshape(C, C)
    tp, pp, tt = np.diag(cm), cm.sum(0), cm.sum(1)
    a = np.divide(tp, pp, out=np.zeros(C), where=pp > 0); b = np.divide(tp, tt, out=np.zeros(C), where=tt > 0)
    return np.divide(2 * a * b, a + b, out=np.zeros(C), where=(a + b) > 0).mean()


boot = {}
for bn, an in (("E5_concat_v1_lr1e-3", "R0_original_fedavg_masked_checkpoint"), ("E5_concat_v1_lr1e-3", "R2_ccvr_selected"),
               ("E5_concat_v1_lr1e-3", "E1b_fl_v0_fedsgdadam_lr3e-3"), ("E5_concat_v1_lr1e-3", "E3_concat_v0_lr1e-3"),
               ("E2_fl_v1_lr3e-3", "E1b_fl_v0_fedsgdadam_lr3e-3"), ("E1b_fl_v0_fedsgdadam_lr3e-3", "R0_original_fedavg_masked_checkpoint")):
    pa, pb = preds[an], preds[bn]; rng = np.random.default_rng(42); d = np.empty((2000, 2))
    for i in range(2000):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[codes].astype(float)
        d[i] = [(w * (pb == y)).sum() / w.sum() - (w * (pa == y)).sum() / w.sum(), wmf1(pb, w) - wmf1(pa, w)]
    ci = np.percentile(d, [2.5, 97.5], axis=0)
    boot[f"{bn} - {an}"] = dict(acc_diff=float((pb == y).mean() - (pa == y).mean()), acc_ci95=ci[:, 0].round(4).tolist(),
                                macro_f1_diff=float(wmf1(pb, np.ones(len(y))) - wmf1(pa, np.ones(len(y)))), macro_f1_ci95=ci[:, 1].round(4).tolist())
(WS / "validation_paired_bootstrap.json").write_text(json.dumps(dict(
    method="paired duplicate-family bootstrap on VALIDATION, 2000 draws, numpy default_rng(42); test-sampling-type uncertainty only; "
           "the frozen backbone comes from a single FL training seed", comparisons=boot), indent=2))

# round robustness: mean macro-F1 over a window of rounds around the selection
rob = {}
for e in reg.exp_id:
    c = pd.read_csv(WS / "experiments" / e / "validation_curve.csv")
    b = int(reg.set_index("exp_id").loc[e, "best_round"])
    win = c[(c["round"] >= max(10, b - 50)) & (c["round"] <= b + 50)]
    rob[e] = dict(best_round=b, window=f"{max(10, b - 50)}-{b + 50}", mean_macro_f1=round(win.val_macro_f1.mean(), 4),
                  min_macro_f1=round(win.val_macro_f1.min(), 4), mean_acc=round(win.val_accuracy.mean(), 4))
(WS / "round_robustness.json").write_text(json.dumps(rob, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
show = ["R0_original_fedavg_masked_checkpoint", "R2_ccvr_selected", "E1b_fl_v0_fedsgdadam_lr3e-3", "E5_concat_v1_lr1e-3"]
fig, axes = plt.subplots(1, 4, figsize=(34, 8.5))
cms = {}
for ax, n in zip(axes, show):
    cm = confusion_matrix(y, preds[n], labels=list(range(C))); cms[n] = cm.tolist(); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(C):
        for j in range(C):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=5.5, color="white" if cmn[i, j] > 0.5 else "black")
    r = vc.set_index("method").loc[n]
    ax.set_title(f"VALIDATION - {n}\nacc {r.val_accuracy:.4f} | macro-F1 {r.val_macro_f1:.4f}", fontsize=9)
    ax.set_xticks(range(C)); ax.set_yticks(range(C)); ax.set_xticklabels(CLASSES, rotation=90, fontsize=6.5); ax.set_yticklabels(CLASSES, fontsize=6.5)
fig.tight_layout(); fig.savefig(WS / "confusion_matrices_validation.png", dpi=105); plt.close(fig)
(WS / "confusion_matrices_validation.json").write_text(json.dumps(dict(class_names=CLASSES, split="VALIDATION", **cms)))

pd.set_option("display.width", 250)
print(vc.set_index("method")[["val_accuracy", "val_macro_f1", "val_weighted_f1", "n_zero_recall", "min_client_acc", "strict_accuracy", "strict_macro_f1"]].round(4).to_string())
print(json.dumps(boot, indent=1)); print(json.dumps(rob, indent=1))
pcf = pd.DataFrame(pcr).pivot(index="class_name", columns="method", values="f1")[show + ["E2_fl_v1_lr3e-3", "E3_concat_v0_lr1e-3"]]
print(pcf.loc[["leaf_scald", "ragged_stunt_virus", "sheath_rot", "narrow_brown_spot", "sheath_blight", "bacterial_leaf_blight", "stem_rot", "bakanae"]].round(3).to_string())
