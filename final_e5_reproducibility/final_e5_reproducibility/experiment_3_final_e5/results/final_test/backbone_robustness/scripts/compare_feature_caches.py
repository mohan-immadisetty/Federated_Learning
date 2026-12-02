"""Compare two EfficientNet feature-cache folders (features_<client>.pt) by image identity.

Tolerance is the project's existing one (tools/federated_head_only_fedavg.py:225-227): max |diff| <= 1e-2 and
min cosine >= 0.9999 (fp16 autocast + batch-dependent cuDNN kernels). Usage: compare_feature_caches.py REF NEW OUT_JSON
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CLIENTS = ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]
TOL_MAX, TOL_COS = 1e-2, 0.9999
ref_dir, new_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
res, ok = {}, True
for c in CLIENTS:
    a = torch.load(ref_dir / f"features_{c}.pt", weights_only=False)
    b = torch.load(new_dir / f"features_{c}.pt", weights_only=False)
    for s in ("train", "val"):
        pa, pb = a[f"{s}_paths"], b[f"{s}_paths"]
        same_order = pa == pb
        same_set = set(pa) == set(pb) and len(pa) == len(set(pa))
        pos = {p: i for i, p in enumerate(pb)}
        xa = a[s].float()
        xb = b[s].float()[[pos[p] for p in pa]]
        ya_ok = a[f"{s}_y"] == [b[f"{s}_y"][pos[p]] for p in pa]
        d = (xa - xb).abs()
        cos = F.cosine_similarity(xa, xb, dim=1)
        r = dict(n=len(pa), same_order=same_order, same_id_set=same_set, labels_equal=ya_ok, dtype_ref=str(a[s].dtype), dtype_new=str(b[s].dtype),
                 dim=int(xa.shape[1]), max_abs=float(d.max()), mean_abs=float(d.mean()), mean_signed=float((xb - xa).mean()),
                 min_cos=float(cos.min()), mean_cos=float(cos.mean()), frac_exact=float((d == 0).all(1).float().mean()),
                 ref_mean_abs_value=float(xa.abs().mean()))
        r["pass"] = same_set and ya_ok and r["max_abs"] <= TOL_MAX and r["min_cos"] >= TOL_COS
        ok &= r["pass"]
        res[f"{c}/{s}"] = r
        print(f"{c:13s} {s:5s} n={r['n']:5d} order={same_order} ids={same_set} y={ya_ok} max|d|={r['max_abs']:.2e} "
              f"mean|d|={r['mean_abs']:.2e} bias={r['mean_signed']:+.1e} min_cos={r['min_cos']:.7f} exact={r['frac_exact']:.3f} -> {'PASS' if r['pass'] else 'FAIL'}")
    print(f"  base_checkpoint_sha256 equal: {a['base_checkpoint_sha256'] == b['base_checkpoint_sha256']}")
    ok &= a["base_checkpoint_sha256"] == b["base_checkpoint_sha256"]
out_json.write_text(json.dumps(dict(tolerance=dict(max_abs=TOL_MAX, min_cos=TOL_COS), all_pass=ok, results=res), indent=2))
print("PARITY PASS" if ok else "PARITY FAIL")
sys.exit(0 if ok else 1)
