"""Stage 5: E5 across FedAvg backbone seeds 42/43/44 (validation only). FedAvg baselines are read from round_history.csv."""
import json, statistics as st
from pathlib import Path
import pandas as pd
B = Path(r"D:\rice\outputs\model_improvement_research\experiments\E5_backbone_seed43_44_20261021")
FA = Path(r"D:\rice\outputs\fedavg_masked_local_loss_efficientnetv2_s\experiments")
runs = {42: (B / "experiments/_verification_seed42_original_E5/verification.json", FA / "20261014_104304/B_masked_ce_seed42", 86, "original cache run_20261021_120729 (86 s, from its training_log); parity re-extraction 113 s"),
        43: (B / "experiments/E5_bb_seed43/_verification/verification.json", FA / "20261021_132145/B_masked_ce_seed43", 85, ""),
        44: (B / "experiments/E5_bb_seed44/_verification/verification.json", FA / "20261021_132145/B_masked_ce_seed44", 87, "")}
rows = []
for s, (vj, fa, ext_s, note) in runs.items():
    v = json.loads(vj.read_text()); tc = json.loads((fa / "train_complete.json").read_text())
    rh = pd.read_csv(fa / "round_history.csv").set_index("round").loc[tc["best_round"]]
    o, t = v["recomputed"]["official"], v["recomputed"]["strict"]
    rows.append(dict(backbone_seed=s, fedavg_best_round=tc["best_round"], fedavg_val_acc=rh.val_acc, fedavg_val_macro_f1=rh.val_macro_f1,
                     e5_official_acc=o["accuracy"], e5_official_macro_f1=o["macro_f1"], e5_strict_acc=t["accuracy"], e5_strict_macro_f1=t["macro_f1"],
                     delta_acc_vs_fedavg=o["accuracy"] - rh.val_acc, delta_macro_f1_vs_fedavg=o["macro_f1"] - rh.val_macro_f1,
                     e5_best_round=v["best_round"], e5_rounds_run=v["rounds_run"], e5_min_client_acc=min(v["per_client_accuracy"].values()),
                     effnet_extraction_s=ext_s, head_runtime_s=v["runtime_s"], fedavg_backbone_train_min=tc["train_minutes"],
                     all_checks_pass=v["all_pass"], note=note))
df = pd.DataFrame(rows)
df.to_csv(B / "seed_comparison.csv", index=False)
agg = {}
for k in ["fedavg_val_acc", "fedavg_val_macro_f1", "e5_official_acc", "e5_official_macro_f1", "e5_strict_acc", "e5_strict_macro_f1", "delta_acc_vs_fedavg", "delta_macro_f1_vs_fedavg"]:
    x = df[k].tolist()
    agg[k] = dict(mean=st.mean(x), sample_sd_ddof1=st.stdev(x), population_sd_ddof0=st.pstdev(x), min=min(x), max=max(x))
pc = pd.concat([pd.read_csv(p.parent / "per_class_metrics.csv").assign(seed=s) for s, (p, *_ ) in runs.items()])
pcw = pc[pc.subset == "official"].pivot(index="class_name", columns="seed", values="f1")
pcw.to_csv(B / "per_class_f1_official_by_seed.csv")
(B / "summary.json").write_text(json.dumps(dict(n_official=2854, n_strict=2511, n_strict_excluded=343, sd_note="sample SD uses ddof=1 (n=3); population SD ddof=0 also given",
                                                 per_seed=rows, aggregate=agg, test_used=False), indent=2, default=float))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.drop(columns=["note"]).round(4).to_string(index=False))
for k, a in agg.items():
    print(f"{k:26s} mean {100*a['mean']:6.2f}  sampleSD {100*a['sample_sd_ddof1']:.2f}  popSD {100*a['population_sd_ddof0']:.2f}  range {100*a['min']:.2f}-{100*a['max']:.2f}")
print(pcw.round(3).to_string())
