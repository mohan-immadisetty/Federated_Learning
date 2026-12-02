"""Read-only metadata check of the FedAvg backbone checkpoints used for E5 (no forward pass)."""
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(r"D:\rice")
FA = ROOT / "outputs" / "fedavg_masked_local_loss_efficientnetv2_s" / "experiments"
META = json.loads((ROOT / "splits" / "combined_rice_datasets" / "split_meta.json").read_text())
CKPTS = {42: FA / "20261014_104304" / "B_masked_ce_seed42" / "best_global.pth",
         43: FA / "20261021_132145" / "B_masked_ce_seed43" / "best_global.pth",
         44: FA / "20261021_132145" / "B_masked_ce_seed44" / "best_global.pth"}
EXPECT_ROUND = {42: 20, 43: 19, 44: 19}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


out, ok = {}, True
for seed, p in CKPTS.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    tc = json.loads((p.parent / "train_complete.json").read_text())
    r = dict(path=str(p), sha256=sha(p), arm=ck.get("arm"), seed=ck.get("seed"), round=ck.get("round"),
             arch=ck.get("arch"), num_classes=ck.get("num_classes"),
             mapping_ok=ck.get("mapping_sha256") == META["mapping_sha256"], split_ok=ck.get("split_sha256") == META["manifest_sha256"],
             classes_ok=list(ck.get("class_names", [])) == list(META["class_names"]),
             train_complete_best_round=tc.get("best_round"), selection_metric=ck.get("selection_metric"),
             mean=list(ck.get("mean", [])), std=list(ck.get("std", [])), img_size=ck.get("img_size"))
    checks = [r["arm"] == "B_masked_ce", r["seed"] == seed, r["round"] == EXPECT_ROUND[seed] == r["train_complete_best_round"],
              r["arch"] == "torchvision.models.efficientnet_v2_s", r["num_classes"] == 19, r["mapping_ok"], r["split_ok"], r["classes_ok"]]
    r["all_checks_pass"] = all(checks)
    ok &= r["all_checks_pass"]
    out[seed] = r
    print(json.dumps(r))
Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
print("ALL OK" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
