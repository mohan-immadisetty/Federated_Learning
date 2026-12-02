"""Stage C preflight (label-free). Reads no test label column, makes no prediction, and writes only to preflight/.

Every check is a hard gate; the script exits non-zero if any fails.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

R = Path(r"D:\rice")
O = R / "outputs"
B = O / "model_improvement_research" / "experiments" / "E5_final_test_20261021"
SPLIT = R / "splits" / "combined_rice_datasets"
FA = O / "fedavg_masked_local_loss_efficientnetv2_s" / "experiments"
SEEDS = {
    42: dict(backbone=FA / "20261014_104304/B_masked_ce_seed42/best_global.pth", backbone_sha="3cba13a51f45e69bfc4d5934d526a9c7d91765cee01329fa13ed1eccf4d970d9", round=20,
             head=O / "model_improvement_research/experiments/E5_concat_v1_lr1e-3/best_head.pth", head_sha="557380ece80465dac994676ba7fc2d790c1a2397abbb0e4ea16285e5335f845a",
             head_cfg=O / "model_improvement_research/experiments/E5_concat_v1_lr1e-3/config.json",
             trainval_cache=O / "federated_head_only_fedavg/run_20261021_120729"),
    43: dict(backbone=FA / "20261021_132145/B_masked_ce_seed43/best_global.pth", backbone_sha="f5660938a2d51fbe37a5fe7da6d823388cee4f44aa6ea08ea29f5b52f0302b69", round=19,
             head=O / "model_improvement_research/experiments/E5_backbone_seed43_44_20261021/experiments/E5_bb_seed43/best_head.pth", head_sha=None,
             head_cfg=O / "model_improvement_research/experiments/E5_backbone_seed43_44_20261021/experiments/E5_bb_seed43/config.json",
             trainval_cache=O / "model_improvement_research/experiments/E5_backbone_seed43_44_20261021/features/seed43"),
    44: dict(backbone=FA / "20261021_132145/B_masked_ce_seed44/best_global.pth", backbone_sha="4e6ee5d1134f36b3fdfe0eee007bc8358e2fdc0501833c9552e567253c749049", round=19,
             head=O / "model_improvement_research/experiments/E5_backbone_seed43_44_20261021/experiments/E5_bb_seed44/best_head.pth", head_sha=None,
             head_cfg=O / "model_improvement_research/experiments/E5_backbone_seed43_44_20261021/experiments/E5_bb_seed44/config.json",
             trainval_cache=O / "model_improvement_research/experiments/E5_backbone_seed43_44_20261021/features/seed44"),
}
CLIENTS = ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]
EXPECT = dict(manifest="65bf37f2a7907459d37404507b8be16759f26dda3294cc458f766022ef94c1f9", dino="618231fcfbd6990cd48a47e7f5a210063a025ed16a140bb82c743daa575bf298",
              manifest_v1="5cceb15f0f60befc836bdd1c3463dba5e63e8504254e0db46843a28fa0f5d132", class_mapping_csv="4b8790d30a8604b3e586fe277e232d964fef6d5b6508e47b06100820d5585ed4")
LABEL_COLS = {"canonical_class", "label", "original_class", "y"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


checks, info = {}, {}


def gate(name, ok, detail=None):
    checks[name] = dict(ok=bool(ok), detail=detail)
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail is not None else ""), flush=True)


meta = json.loads((SPLIT / "split_meta.json").read_text())
CLASSES = list(meta["class_names"])
gate("combined_manifest sha", sha(SPLIT / "combined_manifest.csv") == EXPECT["manifest"] == meta["manifest_sha256"])
gate("class_mapping.csv sha", sha(SPLIT / "class_mapping.csv") == EXPECT["class_mapping_csv"])
gate("19 classes in split_meta", len(CLASSES) == 19, meta["mapping_sha256"][:12])
gate("manifest v1 sha", sha(O / "model_improvement_research/data_manifests/train_manifest_v1.csv") == EXPECT["manifest_v1"])
gate("DINOv2 features sha", sha(R / "rice_v3_pack/features_dinov2-base.npy") == EXPECT["dino"])
info["dino_run_info"] = json.loads((R / "rice_v3_pack/run_info_dinov2-base.json").read_text())
gate("DINOv2 run_info: dinov2-base, 224px, 21731 rows, md5_verified", info["dino_run_info"]["model"] == "facebook/dinov2-base" and info["dino_run_info"]["size"] == 224
     and info["dino_run_info"]["shape"] == [21731, 1536] and info["dino_run_info"]["md5_verified"] and info["dino_run_info"]["sha256"] == EXPECT["dino"])

# ---- per-seed models
for s, d in SEEDS.items():
    bs = sha(d["backbone"])
    gate(f"seed{s} backbone sha", bs == d["backbone_sha"], bs[:12])
    ck = torch.load(d["backbone"], map_location="cpu", weights_only=False)
    gate(f"seed{s} backbone identity (arm/seed/round/arch/mapping/split/classes)",
         ck["arm"] == "B_masked_ce" and ck["seed"] == s and ck["round"] == d["round"] and ck["arch"] == "torchvision.models.efficientnet_v2_s"
         and ck["mapping_sha256"] == meta["mapping_sha256"] and ck["split_sha256"] == meta["manifest_sha256"] and list(ck["class_names"]) == CLASSES
         and ck["img_size"] == 256 and list(ck["mean"]) == [0.485, 0.456, 0.406] and list(ck["std"]) == [0.229, 0.224, 0.225])
    hs = sha(d["head"])
    gate(f"seed{s} head sha", d["head_sha"] is None or hs == d["head_sha"], hs[:12])
    hd = torch.load(d["head"], map_location="cpu", weights_only=False)
    cfg = json.loads(d["head_cfg"].read_text())
    gate(f"seed{s} head content (concat, v1, 19x2816, mean/std 2816, classes, round==config best_round)",
         hd["feature_set"] == "concat" and hd["train_manifest"] == "v1" and tuple(hd["weight"].shape) == (19, 2816) and tuple(hd["bias"].shape) == (19,)
         and tuple(hd["feat_mean"].shape) == (2816,) and tuple(hd["feat_std"].shape) == (2816,) and bool((hd["feat_std"] > 0).all())
         and list(hd["class_names"]) == CLASSES and hd["round"] == cfg["best_round"])
    gate(f"seed{s} head -> backbone association", hd["base_checkpoint_sha256"] == d["backbone_sha"])
    a = cfg["args"]
    gate(f"seed{s} head frozen E5 config", a["features"] == "concat" and a["train_manifest"] == "v1" and a["lr"] == 0.001 and a["max_rounds"] == 3000
         and a["eval_every"] == 10 and a["patience_rounds"] == 300 and a["weight_decay"] == 0.0 and a["family_weight_power"] == 0.5
         and cfg["train_manifest_sha"] == EXPECT["manifest_v1"] and cfg["test_used"] is False)
    tv = [torch.load(d["trainval_cache"] / f"features_{c}.pt", weights_only=False)["base_checkpoint_sha256"] for c in CLIENTS]
    gate(f"seed{s} train/val cache -> backbone association", all(t == d["backbone_sha"] for t in tv))
    info[f"seed{s}"] = dict(backbone=str(d["backbone"]), backbone_sha256=bs, head=str(d["head"]), head_sha256=hs, head_round=hd["round"],
                            head_config=str(d["head_cfg"]), head_config_sha256=sha(d["head_cfg"]), trainval_cache=str(d["trainval_cache"]))

# ---- test split and exclusions (ID/path/md5/source/dup_group only; label columns dropped on load)
man = pd.read_csv(SPLIT / "combined_manifest.csv", keep_default_na=False, usecols=lambda c: c not in LABEL_COLS)
leak42 = json.loads((FA / "20261014_104304/experiment_config.json").read_text())["split_fingerprint"]["eval_images_excluded_by_reaudit"]
leak43 = json.loads((FA / "20261021_132145/experiment_config.json").read_text())["split_fingerprint"]["eval_images_excluded_by_reaudit"]
gate("re-audit exclusion list identical in both FedAvg experiments", sorted(leak42) == sorted(leak43), len(leak42))
kept = man[man.split != "excluded"]
test_all = kept[kept.split == "test"]
leak = set(leak42)
test = test_all[~test_all.image_path.isin(leak)].reset_index(drop=True)
val = kept[(kept.split == "val") & ~kept.image_path.isin(leak)]
gate("test before exclusion = 3047", len(test_all) == 3047, len(test_all))
gate("test exclusions from list = 254 (all in test split)", len(test_all) - len(test) == 254 and len(leak & set(test_all.image_path)) == 254)
gate("val after exclusion = 2854", len(val) == 2854)
gate("official test n = 2793", len(test) == 2793, len(test))
gate("test image_path and md5 unique", test.image_path.is_unique and test.md5.is_unique)
gate("excluded leak images belong only to val/test", set(man[man.image_path.isin(leak)].split) <= {"val", "test"})
for a_, b_ in (("train", "val"), ("train", "test"), ("val", "test")):
    A, Bk = kept[kept.split == a_], kept[kept.split == b_]
    gate(f"no md5 shared {a_}/{b_}", not set(A.md5) & set(Bk.md5))
    gate(f"no dup_group shared {a_}/{b_}", not set(A.dup_group) & set(Bk.dup_group))
gate("no image_path in two splits", kept.image_path.is_unique)
pm = pd.read_csv(R / "rice_v3_pack/manifest.csv")
# DEVIATION (user-approved 2026-10-21 after the first run failed on "md5 unique"): the pack lists byte-identical raw duplicates,
# so md5 repeats. Corrected gate: idx unique/contiguous AND every set of rows sharing an md5 has identical DINOv2 features.
gate("rice_v3_pack/manifest.csv idx unique and 0..21730", pm.idx.is_unique and sorted(pm.idx) == list(range(21731)))
DX_ = np.load(R / "rice_v3_pack/features_dinov2-base.npy", mmap_mode="r")
dup_ok = all(bool((np.asarray(DX_[g.idx.to_numpy()]) == np.asarray(DX_[g.idx.to_numpy()[:1]])).all()) for _, g in pm[pm.md5.duplicated(keep=False)].groupby("md5"))
gate("rows sharing an md5 have bit-identical DINOv2 features (md5 lookup unambiguous)", dup_ok, int(pm.md5.duplicated(keep=False).sum()))
dpos = dict(zip(pm.md5, pm.idx))
gate("DINOv2 covers every official test md5", all(m in dpos for m in test.md5))
gate("DINOv2 covers every v0 train md5", all(m in dpos for m in kept[kept.split == "train"].md5))
cache = R / "cache/combined_rice_datasets/max384_q95"
gate("384-px md5 image cache present for every test image", all((cache / f"{m}.jpg").exists() for m in test.md5))

# ---- agreement of the official test ID set with earlier project evaluations (ID column only)
nb = pd.read_csv(FA / "20261014_104304/B_masked_ce_seed42/test_predictions.csv", usecols=["image_path"])
hte = pd.read_csv(O / "head_only_test_evaluation/run_20261021_114731/test_predictions.csv", usecols=["image_path"])
gate("official test IDs == FedAvg notebook seed-42 test IDs", set(nb.image_path) == set(test.image_path) and len(nb) == 2793)
gate("official test IDs == head_only_test_evaluation IDs", set(hte.image_path) == set(test.image_path) and len(hte) == 2793)

# ---- strict test subset (label-free DINOv2 rule)
DX = np.load(R / "rice_v3_pack/features_dinov2-base.npy", mmap_mode="r")
tr0 = kept[kept.split == "train"]
Etr = F.normalize(torch.tensor(np.asarray(DX[[dpos[m] for m in tr0.md5]], dtype=np.float32)), dim=1)
Ete = F.normalize(torch.tensor(np.asarray(DX[[dpos[m] for m in test.md5]], dtype=np.float32)), dim=1)
maxcos = (Ete @ Etr.T).max(1).values.numpy()
strict = maxcos < 0.985
st1 = pd.read_csv(O / "model_improvement_research/stage1_audit/embedding_near_duplicates_test_vs_train.csv", usecols=["image_path", "max_cos_train", "already_excluded"])
st1_new = set(st1[(st1.max_cos_train >= 0.985) & ~st1.already_excluded.astype(bool)].image_path)
gate("strict rule excludes 309 official test images", int((~strict).sum()) == 309, int((~strict).sum()))
gate("strict exclusions == Stage-1 audit list (cos>=0.985, not already excluded)", set(test.image_path[~strict]) == st1_new, len(st1_new))
info["test_counts"] = dict(test_split_before_exclusion=len(test_all), excluded_by_reaudit=254, official=len(test), strict=int(strict.sum()), strict_excluded=int((~strict).sum()),
                           families_official=int(test.dup_group.nunique()), per_client={c: int((test.source == c).sum()) for c in CLIENTS})

# ---- existing EfficientNet test features?
hits = [str(p) for p in O.rglob("*.pt") if "test" in p.name.lower()] + [str(p) for p in O.rglob("*.npz") if "test" in p.name.lower()]
info["existing_effnet_test_feature_files"] = hits
gate("no pre-existing EfficientNet test features (fresh extraction required)", not hits, len(hits))

(B / "preflight").mkdir(exist_ok=True)
test[["image_path", "md5", "source", "dup_group"]].assign(strict_subset=strict, dino_max_cos_train=maxcos.round(6)).to_csv(B / "preflight/official_test_ids.csv", index=False)
res = dict(all_pass=all(c["ok"] for c in checks.values()), n_checks=len(checks), checks=checks, info=info, label_columns_read=False)
(B / "preflight/preflight_report.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps(info["test_counts"]))
print("PREFLIGHT PASS" if res["all_pass"] else "PREFLIGHT FAIL")
sys.exit(0 if res["all_pass"] else 1)
