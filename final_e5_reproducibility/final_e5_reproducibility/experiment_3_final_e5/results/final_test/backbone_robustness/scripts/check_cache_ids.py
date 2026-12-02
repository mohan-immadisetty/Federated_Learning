"""Check a new seed cache has exactly the same image IDs/labels/order as the seed-42 cache, its own backbone sha, and non-identical features."""
import hashlib, json, sys
from pathlib import Path
import torch, torch.nn.functional as F
CLIENTS = ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]
ref, new, ck = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
h = hashlib.sha256(); h.update(ck.read_bytes()); cks = h.hexdigest()
ok, rep = True, {}
for c in CLIENTS:
    a = torch.load(ref / f"features_{c}.pt", weights_only=False); b = torch.load(new / f"features_{c}.pt", weights_only=False)
    for s in ("train", "val"):
        r = dict(n=len(b[f"{s}_paths"]), ids_same_order=a[f"{s}_paths"] == b[f"{s}_paths"], labels_same=a[f"{s}_y"] == b[f"{s}_y"],
                 shape=list(b[s].shape), dtype=str(b[s].dtype), finite=bool(torch.isfinite(b[s].float()).all()),
                 mean_cos_vs_seed42=float(F.cosine_similarity(a[s].float(), b[s].float()).mean()))
        r["pass"] = r["ids_same_order"] and r["labels_same"] and r["shape"][1] == 1280 and r["dtype"] == "torch.float16" and r["finite"] and r["mean_cos_vs_seed42"] < 0.9999
        ok &= r["pass"]; rep[f"{c}/{s}"] = r
        print(c, s, r)
    ok &= b["base_checkpoint_sha256"] == cks
print("cache backbone sha == checkpoint sha:", all(torch.load(new / f"features_{c}.pt", weights_only=False)["base_checkpoint_sha256"] == cks for c in CLIENTS))
files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(new.glob("*"))}
Path(sys.argv[4]).write_text(json.dumps(dict(all_pass=ok, checkpoint_sha256=cks, results=rep, file_sha256=files), indent=2))
print("IDS CHECK PASS" if ok else "IDS CHECK FAIL"); sys.exit(0 if ok else 1)
