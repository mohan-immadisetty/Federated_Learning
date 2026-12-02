"""Stage E/F: the single evaluation of the frozen test predictions under final_protocol.md (sha 864e443e...).

No model is loaded and no prediction is computed. Order of operations:
  0. hash gate on the committed prediction/feature files and the protocol (exit on mismatch);
  1. read the test labels once -> restricted_labels/test_labels.csv;
  2. FedAvg seed-42 consistency with the notebook's earlier test output (>= 99.5% argmax agreement, else no matched comparison);
  3. predeclared metrics, family-weighted diagnostics, paired duplicate-family bootstrap (2,000, default_rng(42), percentile).
Refuses to overwrite any existing output.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

R = Path(r"D:\rice")
O = R / "outputs"
B = O / "model_improvement_research" / "experiments" / "E5_final_test_20261021"
SEEDS = [42, 43, 44]
ROLE = {42: "primary", 43: "robustness", 44: "robustness"}
COMMITTED = {
    "final_protocol.md": "864e443ef9ff8cd6c18ebc26aa0df6534d0a4042ffdcfc83e4c38f4babbd6650",
    "predictions/test_predictions_raw_seed42.csv": "c9a8b38655c06c4d024fd0acba98df0979b1e08f7ac148a11e21fc23bfdf9216",
    "predictions/test_predictions_raw_seed43.csv": "8f89e91cc0e76c17637e3f4f396446be862da72213d1f558041323fd53aa4454",
    "predictions/test_predictions_raw_seed44.csv": "8ffefaf1bdf062fcc3fdaf771ba809b65baf9a729550acdd0e33e1bcbb2dbc9f",
    "features/test_seed42_effnet.pt": "99204d71cbfdfecaae4ef161736b4e894b8b7102e4771004ecad131f3cc1cb4e",
    "features/test_seed43_effnet.pt": "b3ba013acb1a44737f254fa71b90eefd2d54d1671fbe2e4f1b7b43c56a43a04a",
    "features/test_seed44_effnet.pt": "137f1514cd34c0c43d12b8ced3d6c8e1728f1fd6999a091a4fba02fe33292d2d",
}
OUTPUTS = ["restricted_labels/test_labels.csv", "fedavg_consistency_check.json", "test_metrics_by_seed.json", "per_class_metrics.csv",
           "per_client_metrics.csv", "bootstrap_intervals.json", "confusion_matrices.json", "final_comparison.csv"] + \
          [f"test_predictions_{m}_seed{s}.csv" for m in ("e5", "fedavg") for s in SEEDS]
N_BOOT, BOOT_SEED, AGREE_MIN = 2000, 42, 0.995


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(msg):
    from datetime import datetime
    with open(B / "execution_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | STAGE E/F | {msg}\n")
    print(msg, flush=True)


# ---------------------------------------------------------------- 0. integrity gate (before any label is read)
for o in OUTPUTS:
    if (B / o).exists():
        sys.exit(f"refusing to overwrite existing output {o}")
bad = {k: sha(B / k) for k, v in COMMITTED.items() if sha(B / k) != v}
if bad:
    log(f"HASH GATE FAILED {bad} -> stopped, no labels read"); sys.exit(1)
log("hash gate OK: protocol + 3 raw prediction files + 3 test feature files match committed hashes (labels not yet read)")

meta = json.loads((R / "splits/combined_rice_datasets/split_meta.json").read_text())
CLASSES = list(meta["class_names"]); C = 19; IDX = {c: i for i, c in enumerate(CLASSES)}
ids = pd.read_csv(B / "preflight/official_test_ids.csv")            # fixed order, strict flag, dup_group, source (label-free)
assert len(ids) == 2793 and ids.image_path.is_unique and int(ids.strict_subset.sum()) == 2484
paths = ids.image_path.to_numpy(); cl = ids.source.to_numpy(); strict = ids.strict_subset.to_numpy(bool); fam = ids.dup_group.to_numpy()

# ---------------------------------------------------------------- 1. labels (first and only read)
man = pd.read_csv(R / "splits/combined_rice_datasets/combined_manifest.csv", keep_default_na=False, usecols=["image_path", "split", "canonical_class"]).set_index("image_path")
lab = man.loc[paths]
assert (lab.split == "test").all() and lab.canonical_class.isin(CLASSES).all()
y = lab.canonical_class.map(IDX).to_numpy()
(B / "restricted_labels").mkdir(exist_ok=True)
pd.DataFrame(dict(image_path=paths, canonical_class=lab.canonical_class.values, y=y)).to_csv(B / "restricted_labels/test_labels.csv", index=False)
(B / "restricted_labels/README.txt").write_text("RESTRICTED: test labels for the single E5 final evaluation (final_protocol.md). Do not use for training, tuning or selection.\n")
log(f"test labels read once from combined_manifest.csv -> restricted_labels/test_labels.csv (n={len(y)}, sha {sha(B / 'restricted_labels/test_labels.csv')[:12]})")

raw = {}
for s in SEEDS:
    p = pd.read_csv(B / f"predictions/test_predictions_raw_seed{s}.csv").set_index("image_path")
    assert p.index.is_unique and len(p) == 2793 and set(p.index) == set(paths)
    raw[s] = p.loc[paths]
    assert (raw[s].client.values == cl).all()

# ---------------------------------------------------------------- 2. FedAvg seed-42 consistency with the notebook's established protocol
nb = pd.read_csv(O / "fedavg_masked_local_loss_efficientnetv2_s/experiments/20261014_104304/B_masked_ce_seed42/test_predictions.csv").set_index("image_path").loc[paths]
hte = pd.read_csv(O / "head_only_test_evaluation/run_20261021_114731/test_predictions.csv").set_index("image_path").loc[paths]
agree = float((raw[42].fedavg_pred.values == nb.p.values).mean())
cons = dict(agreement_with_notebook_seed42=agree, n_disagree=int((raw[42].fedavg_pred.values != nb.p.values).sum()),
            agreement_with_head_only_test_evaluation_p_original=float((raw[42].fedavg_pred.values == hte.p_original.values).mean()),
            notebook_labels_identical=bool((nb.y.values == y).all()), head_only_labels_identical=bool((hte.y.values == y).all()),
            notebook_acc=float((nb.p.values == y).mean()), threshold=AGREE_MIN)
cons["matched_fedavg_comparison_reported"] = agree >= AGREE_MIN and cons["notebook_labels_identical"]
(B / "fedavg_consistency_check.json").write_text(json.dumps(cons, indent=2))
log(f"FedAvg seed-42 consistency: agreement {agree:.5f} ({cons['n_disagree']} differ) vs notebook; labels identical {cons['notebook_labels_identical']} -> matched comparison {'REPORTED' if cons['matched_fedavg_comparison_reported'] else 'NOT REPORTED'}")
if not cons["notebook_labels_identical"]:
    log("label interpretation differs from the notebook -> STOP"); sys.exit(1)

# ---------------------------------------------------------------- 3. metrics
fsize = pd.Series(fam).map(pd.Series(fam).value_counts()).to_numpy(float)
fw = 1.0 / fsize
codes = pd.factorize(fam)[0]; G = codes.max() + 1


def wmf1(yt, p, w):
    cm = np.bincount(yt * C + p, weights=w, minlength=C * C).reshape(C, C)
    tp, pp, tt = np.diag(cm), cm.sum(0), cm.sum(1)
    a = np.divide(tp, pp, out=np.zeros(C), where=pp > 0); b = np.divide(tp, tt, out=np.zeros(C), where=tt > 0)
    return float(np.divide(2 * a * b, a + b, out=np.zeros(C), where=(a + b) > 0).mean())


def metrics(p, sel):
    yt, pt = y[sel], p[sel]
    pr, rc, f1, sup = precision_recall_fscore_support(yt, pt, labels=list(range(C)), zero_division=0)
    present = sorted(set(yt))
    return dict(n=int(sel.sum()), correct=int((yt == pt).sum()), accuracy=float(accuracy_score(yt, pt)), macro_f1=float(f1.mean()),
                macro_f1_present_classes=float(f1_score(yt, pt, average="macro", labels=present, zero_division=0)), n_classes_with_support=len(present),
                weighted_f1=float(f1_score(yt, pt, average="weighted", labels=list(range(C)), zero_division=0)),
                macro_precision=float(pr.mean()), macro_recall=float(rc.mean()),
                zero_recall_classes=[CLASSES[k] for k in range(C) if sup[k] > 0 and rc[k] == 0]), (pr, rc, f1, sup)


ALL = np.ones(len(y), bool)
res, pc_rows, cl_rows, cms, boot = {}, [], [], {}, {}
for s in SEEDS:
    for m in ("e5", "fedavg"):
        p = raw[s][f"{m}_pred"].to_numpy()
        off, (pr, rc, f1, sup) = metrics(p, ALL)
        stc, (prs, rcs, f1s, sups) = metrics(p, strict)
        fwd = dict(family_weighted_accuracy=float(np.average(p == y, weights=fw)), family_weighted_macro_f1=wmf1(y, p, fw), n_families=int(G))
        per_client = {}
        for c in sorted(set(cl)):
            k = cl == c
            per_client[c] = dict(n=int(k.sum()), accuracy=float(accuracy_score(y[k], p[k])),
                                 macro_f1_client_classes=float(f1_score(y[k], p[k], average="macro", labels=sorted(set(y[k])), zero_division=0)))
            cl_rows.append(dict(method=m, seed=s, role=ROLE[s], client=c, **per_client[c]))
        res[f"{m}_seed{s}"] = dict(method=m, seed=s, role=ROLE[s], official=off, strict=stc, family_weighted=fwd, per_client=per_client,
                                   min_client_accuracy=min(v["accuracy"] for v in per_client.values()))
        for subset, (a_, b_, c_, d_) in (("official", (pr, rc, f1, sup)), ("strict", (prs, rcs, f1s, sups))):
            for k in range(C):
                pc_rows.append(dict(method=m, seed=s, role=ROLE[s], subset=subset, class_name=CLASSES[k], precision=a_[k], recall=b_[k], f1=c_[k], support=int(d_[k])))
        cms[f"{m}_seed{s}"] = confusion_matrix(y, p, labels=list(range(C))).tolist()
        out = pd.DataFrame(dict(image_path=paths, md5=raw[s].md5.values, client=cl, pred=p, pred_class=[CLASSES[i] for i in p], strict_subset=strict))
        out.to_csv(B / f"test_predictions_{m}_seed{s}.csv", index=False)       # label-free
    # paired duplicate-family bootstrap: same draws for E5 and FedAvg (fresh default_rng(42) per seed -> identical draws across seeds)
    pe, pf = raw[s].e5_pred.to_numpy(), raw[s].fedavg_pred.to_numpy()
    rng = np.random.default_rng(BOOT_SEED); d = np.empty((N_BOOT, 4))
    for i in range(N_BOOT):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[codes].astype(float)
        d[i] = [(w * (pe == y)).sum() / w.sum(), wmf1(y, pe, w), (w * (pf == y)).sum() / w.sum(), wmf1(y, pf, w)]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    boot[f"seed{s}"] = dict(role=ROLE[s], e5_accuracy_ci95=ci(d[:, 0]), e5_macro_f1_ci95=ci(d[:, 1]), fedavg_accuracy_ci95=ci(d[:, 2]), fedavg_macro_f1_ci95=ci(d[:, 3]),
                            diff_accuracy=res[f"e5_seed{s}"]["official"]["accuracy"] - res[f"fedavg_seed{s}"]["official"]["accuracy"],
                            diff_accuracy_ci95=ci(d[:, 0] - d[:, 2]),
                            diff_macro_f1=res[f"e5_seed{s}"]["official"]["macro_f1"] - res[f"fedavg_seed{s}"]["official"]["macro_f1"],
                            diff_macro_f1_ci95=ci(d[:, 1] - d[:, 3]), share_draws_e5_better_acc=float((d[:, 0] > d[:, 2]).mean()),
                            share_draws_e5_better_macro_f1=float((d[:, 1] > d[:, 3]).mean()))
    log(f"seed {s}: E5 acc {res[f'e5_seed{s}']['official']['accuracy']:.4f} mF1 {res[f'e5_seed{s}']['official']['macro_f1']:.4f} | FedAvg acc {res[f'fedavg_seed{s}']['official']['accuracy']:.4f} mF1 {res[f'fedavg_seed{s}']['official']['macro_f1']:.4f}")

boot_meta = dict(method="paired duplicate-family bootstrap (tools/research_compile.py method)", sampling_unit="dup_group (duplicate family) among the 2,793 official test images",
                 n_families=int(G), n_resamples=N_BOOT, rng="numpy.random.default_rng(42), re-created per seed (identical draws for every seed and method)",
                 interval="percentile 95% (2.5th and 97.5th)", macro_f1_in_resamples="19-class mean from the frequency-weighted confusion matrix; a class absent from a resample scores 0",
                 caveat="Sampling uncertainty over test families only. It does not correct for earlier test-set reuse, session-level near-duplicates with training, label noise, or backbone-seed variation.")
(B / "bootstrap_intervals.json").write_text(json.dumps(dict(meta=boot_meta, matched_fedavg_reported=cons["matched_fedavg_comparison_reported"], per_seed=boot), indent=2))
pd.DataFrame(pc_rows).to_csv(B / "per_class_metrics.csv", index=False)
pd.DataFrame(cl_rows).to_csv(B / "per_client_metrics.csv", index=False)
(B / "confusion_matrices.json").write_text(json.dumps(dict(class_names=CLASSES, rows="true", cols="predicted", split="TEST (official 2,793)", **cms)))

agg = {}
for m in ("e5", "fedavg"):
    for k, get in (("official_accuracy", lambda r: r["official"]["accuracy"]), ("official_macro_f1", lambda r: r["official"]["macro_f1"]),
                   ("strict_accuracy", lambda r: r["strict"]["accuracy"]), ("strict_macro_f1", lambda r: r["strict"]["macro_f1"]),
                   ("family_weighted_accuracy", lambda r: r["family_weighted"]["family_weighted_accuracy"])):
        v = [get(res[f"{m}_seed{s}"]) for s in SEEDS]
        agg[f"{m}_{k}"] = dict(values=v, mean=float(np.mean(v)), sample_sd=float(np.std(v, ddof=1)))
for k in ("diff_accuracy", "diff_macro_f1"):
    v = [boot[f"seed{s}"][k] for s in SEEDS]
    agg[f"e5_minus_fedavg_{k}"] = dict(values=v, mean=float(np.mean(v)), sample_sd=float(np.std(v, ddof=1)))
(B / "test_metrics_by_seed.json").write_text(json.dumps(dict(split="TEST", protocol_sha256=COMMITTED["final_protocol.md"], primary_seed=42,
    counts=dict(official=2793, strict=2484, strict_excluded=309, families=int(G)), fedavg_consistency=cons, results=res,
    across_seeds_supplementary=dict(note="mean and SAMPLE SD (ddof=1, n=3); backbone-seed variation; no significance claim", **agg)), indent=2))

pcdf = pd.DataFrame(pc_rows)
rows = []
for s in SEEDS:
    for m in ("e5", "fedavg"):
        r = res[f"{m}_seed{s}"]; b = boot[f"seed{s}"]
        po = pcdf[(pcdf.method == m) & (pcdf.seed == s) & (pcdf.subset == "official")].sort_values("f1")
        row = dict(method={"e5": "E5 (EffNetV2-S FedAvg + DINOv2, FedSGD+Adam linear head)", "fedavg": "FedAvg + masked local loss (matching backbone, own classifier)"}[m],
                   seed=s, role=ROLE[s], n_official=r["official"]["n"], accuracy=r["official"]["accuracy"], macro_f1=r["official"]["macro_f1"],
                   accuracy_ci95=b[f"{m}_accuracy_ci95"], macro_f1_ci95=b[f"{m}_macro_f1_ci95"],
                   n_strict=r["strict"]["n"], strict_accuracy=r["strict"]["accuracy"], strict_macro_f1=r["strict"]["macro_f1"],
                   family_weighted_accuracy=r["family_weighted"]["family_weighted_accuracy"], family_weighted_macro_f1=r["family_weighted"]["family_weighted_macro_f1"],
                   weighted_f1=r["official"]["weighted_f1"], n_zero_recall=len(r["official"]["zero_recall_classes"]), min_client_accuracy=r["min_client_accuracy"],
                   classes_f1_below_0_7="; ".join(f"{a} {f:.2f}" for a, f in zip(po.class_name, po.f1) if f < 0.7) or "none",
                   exclusion_policy="re-audit list of 20261014_104304 (254 test removed: dHash<=4/64 & MAE<=3); strict: DINOv2 cos>=0.985 to any v0 train image (309)",
                   limitations="test previously accessed (FedAvg 2026-10-14; head diagnostics 2026-10-21); session near-duplicates; unreviewed label conflicts; rare classes have few test images (see per_class_metrics.csv support)")
        if m == "e5":
            row.update(fedavg_accuracy=res[f"fedavg_seed{s}"]["official"]["accuracy"], fedavg_macro_f1=res[f"fedavg_seed{s}"]["official"]["macro_f1"],
                       diff_accuracy_vs_fedavg=b["diff_accuracy"], diff_accuracy_ci95=b["diff_accuracy_ci95"],
                       diff_macro_f1_vs_fedavg=b["diff_macro_f1"], diff_macro_f1_ci95=b["diff_macro_f1_ci95"]) if cons["matched_fedavg_comparison_reported"] else row.update(fedavg_note="matched comparison not reported (consistency check failed)")
        rows.append(row)
pd.DataFrame(rows).to_csv(B / "final_comparison.csv", index=False)
log("outputs written: " + ", ".join(OUTPUTS))
