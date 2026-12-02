"""Stage 5 data-quality review (read-only; no label changes; no exclusions; test untouched).

1. ragged_stunt_virus confusion: E5's sethy BLB -> ragged_stunt validation errors, grouped by duplicate family, with their
   nearest TRAINING images (DINOv2-base, label-independent) among ragged_stunt and among sethy BLB.
2. Triage of the medium-confidence label-audit flags (near-identical images from other families with a different label).
3. Contact sheets for manual review.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(r"D:\rice")
WS = ROOT / "outputs" / "model_improvement_research"
OUT = WS / "stage5_data_review"
CACHE = ROOT / "cache" / "combined_rice_datasets" / "max384_q95"
OUT.mkdir(exist_ok=True)
CLASSES = json.loads((ROOT / "splits" / "combined_rice_datasets" / "split_meta.json").read_text())["class_names"]
man = pd.read_csv(ROOT / "splits" / "combined_rice_datasets" / "combined_manifest.csv", keep_default_na=False)
mi = man.set_index("image_path")
tr = man[man.split == "train"].reset_index(drop=True)
pm = pd.read_csv(ROOT / "rice_v3_pack" / "manifest.csv")
X = np.load(ROOT / "rice_v3_pack" / "features_dinov2-base.npy", mmap_mode="r")
pos = dict(zip(pm.md5, pm.idx))
emb = lambda md5s: F.normalize(torch.tensor(np.asarray(X[[pos[m] for m in md5s]], dtype=np.float32)), dim=1)
Etr = emb(tr.md5)


def sheet(rows, path, W=170, title_fn=None):
    n_cols = max(len(r) for r in rows)
    can = Image.new("RGB", (n_cols * (W + 6), len(rows) * (W + 22)), "white")
    d = ImageDraw.Draw(can)
    for i, r in enumerate(rows):
        for j, (p, cap) in enumerate(r):
            im = Image.open(CACHE / f"{mi.loc[p, 'md5']}.jpg").convert("RGB"); im.thumbnail((W, W))
            can.paste(im, (j * (W + 6), i * (W + 22) + 18)); d.text((j * (W + 6) + 2, i * (W + 22) + 2), cap[:28], fill="black")
    can.save(path)


# ---------------- 1. ragged_stunt confusion
v = pd.read_csv(WS / "experiments" / "E5_concat_v1_lr1e-3" / "validation_predictions.csv")
R, BLB = CLASSES.index("ragged_stunt_virus"), CLASSES.index("bacterial_leaf_blight")
err = v[(v.client == "sethy") & (v.y == BLB) & (v.pred == R)].copy()
err["dup_group"] = mi.loc[err.image_path, "dup_group"].to_numpy()
err["original_class"] = mi.loc[err.image_path, "original_class"].to_numpy()
rag = np.flatnonzero((tr.canonical_class == "ragged_stunt_virus").to_numpy())
sb = np.flatnonzero(((tr.source == "sethy") & (tr.canonical_class == "bacterial_leaf_blight")).to_numpy())
E = emb(mi.loc[err.image_path, "md5"])
s_r, s_b = (E @ Etr[rag].T), (E @ Etr[sb].T)
err["nearest_ragged_train"] = tr.image_path.to_numpy()[rag[s_r.argmax(1).numpy()]]
err["cos_nearest_ragged_train"] = s_r.max(1).values.numpy()
err["nearest_sethy_blb_train"] = tr.image_path.to_numpy()[sb[s_b.argmax(1).numpy()]]
err["cos_nearest_sethy_blb_train"] = s_b.max(1).values.numpy()
err[["image_path", "dup_group", "original_class", "nearest_ragged_train", "cos_nearest_ragged_train", "nearest_sethy_blb_train",
     "cos_nearest_sethy_blb_train"]].to_csv(OUT / "ragged_stunt_confusion_val_errors.csv", index=False)
fam_tbl = err.groupby("dup_group").agg(n_val_images=("image_path", "size"), mean_cos_ragged=("cos_nearest_ragged_train", "mean"),
                                       mean_cos_sethy_blb=("cos_nearest_sethy_blb_train", "mean"))
# whole-validation context: how many sethy BLB val families exist, and how many are wrong
sv = v[(v.client == "sethy") & (v.y == BLB)].copy(); sv["fam"] = mi.loc[sv.image_path, "dup_group"].to_numpy()
fam_acc = sv.groupby("fam").apply(lambda d: (d.pred == d.y).mean(), include_groups=False)
# ragged_stunt training images: source labels + how they relate to each other
rag_tbl = tr.iloc[rag][["image_path", "source", "original_class", "dup_group"]].copy()
Sr = (Etr[rag] @ Etr[rag].T).numpy(); np.fill_diagonal(Sr, -1)
rag_tbl["max_cos_other_ragged"] = Sr.max(1)
rag_tbl["max_cos_any_sethy"] = (Etr[rag] @ Etr[np.flatnonzero((tr.source == "sethy").to_numpy())].T).max(1).values.numpy()
rag_tbl.to_csv(OUT / "ragged_stunt_training_images.csv", index=False)
rows = []
for fam, d in err.groupby("dup_group"):
    r = d.iloc[0]
    rows.append([(r.image_path, f"VAL sethy BLB fam {fam} (n={len(d)})"), (r.nearest_ragged_train, f"TRAIN ragged cos {r.cos_nearest_ragged_train:.2f}"),
                 (r.nearest_sethy_blb_train, f"TRAIN sethy BLB cos {r.cos_nearest_sethy_blb_train:.2f}")])
rows.append([(p, "TRAIN ragged " + Path(p).name[-14:]) for p in tr.image_path.to_numpy()[rag[:6]]])
sheet(rows, OUT / "ragged_stunt_review_sheet.png")

# ---------------- 2. medium-confidence label flags triage
fl = pd.read_csv(WS / "label_conflict_audit.csv")
med = fl[fl.confidence == "medium"].copy()
med["neighbour_label"] = med.reason.str.extract(r"has label (\S+)$")[0]
med["cos"] = med.reason.str.extract(r"cos ([0-9.]+)")[0].astype(float)
pairs = med.groupby(["source", "canonical_label", "neighbour_label"]).agg(n=("image_id", "size"), max_cos=("cos", "max")).reset_index().sort_values("n", ascending=False)
pairs.to_csv(OUT / "medium_flag_pairs.csv", index=False)
low = fl[fl.confidence == "low"]
low_pairs = low.assign(nb=low.reason.str.extract(r"are (\S+)$")[0]).groupby(["source", "canonical_label", "nb"]).size().rename("n").reset_index().sort_values("n", ascending=False)
low_pairs.to_csv(OUT / "low_flag_pairs.csv", index=False)
# contact sheet: highest-similarity medium flag for each of the top pairs, with its conflicting neighbour
top_rows = []
for r in pairs.head(8).itertuples():
    sub = med[(med.source == r.source) & (med.canonical_label == r.canonical_label) & (med.neighbour_label == r.neighbour_label)].sort_values("cos", ascending=False)
    p = sub.image_id.iloc[0]
    i = tr.index[tr.image_path == p][0]
    s = (Etr[i] @ Etr.T).clone(); s[torch.tensor((tr.dup_group == tr.dup_group[i]).to_numpy())] = -1
    j = int(s.argmax())
    top_rows.append([(p, f"{r.source}: {r.canonical_label}"), (tr.image_path[j], f"{tr.source[j]}: {tr.canonical_class[j]} {float(s[j]):.3f}")])
sheet(top_rows, OUT / "medium_flag_review_sheet.png", W=200)
summary = dict(ragged=dict(val_errors=len(err), val_error_families=int(err.dup_group.nunique()), families=fam_tbl.round(3).reset_index().to_dict("records"),
                           sethy_blb_val_families=int(sv.fam.nunique()), sethy_blb_val_families_fully_correct=int((fam_acc == 1).sum()),
                           ragged_train_n=len(rag_tbl), ragged_train_sources=rag_tbl.source.value_counts().to_dict(),
                           ragged_train_max_cos_any_sethy_max=float(rag_tbl.max_cos_any_sethy.max())),
               medium_flags=int(len(med)), medium_top_pairs=pairs.head(12).to_dict("records"), low_flags=int(len(low)),
               low_top_pairs=low_pairs.head(12).to_dict("records"))
(OUT / "stage5_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=1, default=float)[:4000])
