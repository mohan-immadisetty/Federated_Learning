"""Stage D gate: the new extraction + application code on seed-42 VALIDATION must reproduce the existing artifacts."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
O = Path(r"D:\rice\outputs"); B = O / "model_improvement_research/experiments/E5_final_test_20261021"
fe = torch.load(B / "parity/val_seed42_effnet.pt", weights_only=False)
pos = {p: i for i, p in enumerate(fe["paths"])}
new = fe["features_fp16"].float()
mx, cmin = 0.0, 1.0
for c in ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]:
    old = torch.load(O / f"federated_head_only_fedavg/run_20261021_120729/features_{c}.pt", weights_only=False)
    n = new[[pos[p] for p in old["val_paths"]]]; o = old["val"].float()
    mx = max(mx, float((n - o).abs().max())); cmin = min(cmin, float(F.cosine_similarity(n, o).min()))
pred = pd.read_csv(B / "parity/val_seed42_predictions.csv").set_index("image_path")
ref = pd.read_csv(O / "model_improvement_research/experiments/E5_concat_v1_lr1e-3/validation_predictions.csv").set_index("image_path")
e5_equal = set(pred.index) == set(ref.index) and bool((pred.loc[ref.index, "e5_pred"].values == ref.pred.values).all())
y = ref.y.values; pf = pred.loc[ref.index, "fedavg_pred"].values
fa_acc, fa_f1 = accuracy_score(y, pf), f1_score(y, pf, average="macro", labels=sorted(set(y)), zero_division=0)
rh = pd.read_csv(O / "fedavg_masked_local_loss_efficientnetv2_s/experiments/20261014_104304/B_masked_ce_seed42/round_history.csv").set_index("round").loc[20]
g = dict(features_max_abs=mx, features_min_cos=cmin, features_pass=mx <= 1e-2 and cmin >= 0.9999,
         e5_val_predictions_identical=e5_equal, fedavg_val_acc=fa_acc, fedavg_val_macro_f1=fa_f1, notebook_round20_acc=float(rh.val_acc), notebook_round20_macro_f1=float(rh.val_macro_f1),
         fedavg_pass=abs(fa_acc - rh.val_acc) <= 0.002 and abs(fa_f1 - rh.val_macro_f1) <= 0.002)
g["all_pass"] = g["features_pass"] and g["e5_val_predictions_identical"] and g["fedavg_pass"]
(B / "parity/parity_val_seed42.json").write_text(json.dumps(g, indent=2, default=float)); print(json.dumps(g, default=float))
sys.exit(0 if g["all_pass"] else 1)
