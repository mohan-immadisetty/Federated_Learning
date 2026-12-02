"""Stage 1 data-quality audit + model diagnosis (model_improvement_research).

Read-only on all inputs. Labels are never changed. Test LABELS are not used anywhere; test images enter only the
label-free near-duplicate leakage check (embedding similarity to training images), as in the project's earlier audits.

Embeddings: DINOv2-base (rice_v3_pack/features_dinov2-base.npy, self-supervised, never trained on these labels; matched by
md5) is used for label-independent near-duplicate and label-consistency screening. FL-backbone features (avgpool of the
round-20 FedAvg-masked model, run_20261021_120729 caches) are used for the model diagnosis.
"""
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(r"D:\rice")
SPLIT_DIR = ROOT / "splits" / "combined_rice_datasets"
CACHE = ROOT / "cache" / "combined_rice_datasets" / "max384_q95"
EXP = ROOT / "outputs" / "fedavg_masked_local_loss_efficientnetv2_s" / "experiments" / "20261014_104304"
FEAT_RUN = ROOT / "outputs" / "federated_head_only_fedavg" / "run_20261021_120729"
CCVR_RUN = ROOT / "outputs" / "ccvr_feature_calibration" / "run_20261021_123814"
PACK = ROOT / "rice_v3_pack"
OUT = ROOT / "outputs" / "model_improvement_research"
CLIENTS = ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]
NEAR_COS = 0.97          # DINOv2 cosine for "near-identical" (pack used 0.985 for its own dedupe; 0.97 is more sensitive)
KNN_K, KNN_AGREE = 10, 8


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d1 = OUT / "stage1_audit"
    d1.mkdir(exist_ok=True)
    log_lines = []

    def log(s):
        print(s, flush=True); log_lines.append(s)

    meta = json.loads((SPLIT_DIR / "split_meta.json").read_text())
    exp_cfg = json.loads((EXP / "experiment_config.json").read_text())
    CLASSES = list(meta["class_names"]); IDX = {c: i for i, c in enumerate(CLASSES)}
    leak = set(exp_cfg["split_fingerprint"]["eval_images_excluded_by_reaudit"])
    man = pd.read_csv(SPLIT_DIR / "combined_manifest.csv", keep_default_na=False)
    hashes = {f: sha(SPLIT_DIR / f) for f in ("combined_manifest.csv", "class_mapping.csv", "split_meta.json", "train.csv", "val.csv", "test.csv")}
    assert hashes["combined_manifest.csv"] == meta["manifest_sha256"]
    kept = man[man.split != "excluded"].reset_index(drop=True)
    tr, va, te = (kept[kept.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    va_f = va[~va.image_path.isin(leak)].reset_index(drop=True)

    # ------------------------------------------------ A3 distribution tables (train/val labels; test totals only)
    rows = []
    for c in CLIENTS:
        for k in CLASSES:
            t_ = tr[(tr.source == c) & (tr.canonical_class == k)]
            rows.append(dict(client=c, class_name=k, train=len(t_), train_independent_families=t_.dup_group.nunique(),
                             val=int(((va.source == c) & (va.canonical_class == k)).sum()),
                             val_filtered=int(((va_f.source == c) & (va_f.canonical_class == k)).sum())))
    dist = pd.DataFrame(rows)
    dist.to_csv(OUT / "class_client_distribution.csv", index=False)
    cls_tot = dist.groupby("class_name")[["train", "train_independent_families", "val", "val_filtered"]].sum().reindex(CLASSES)
    cls_tot["n_clients"] = dist[dist.train > 0].groupby("class_name").client.nunique().reindex(CLASSES)
    cls_tot["families_per_image"] = (cls_tot.train_independent_families / cls_tot.train).round(3)
    test_tot = te.groupby("source").size().reindex(CLIENTS)

    # ------------------------------------------------ DINOv2 embeddings by md5
    pm = pd.read_csv(PACK / "manifest.csv")
    X = np.load(PACK / "features_dinov2-base.npy", mmap_mode="r")
    assert X.shape[0] == len(pm)
    pos = dict(zip(pm.md5, pm.idx))
    missing = [m for m in kept.md5 if m not in pos]
    assert not missing, f"{len(missing)} kept images have no DINOv2 feature"

    def emb(frame):
        Z = torch.tensor(np.asarray(X[[pos[m] for m in frame.md5]], dtype=np.float32))
        return F.normalize(Z, dim=1)

    Etr, Eva, Ete = emb(tr), emb(va), emb(te)
    log(f"DINOv2 embeddings: dim {Etr.shape[1]}; train {len(Etr)}, val {len(Eva)}, test {len(Ete)}")

    # ------------------------------------------------ A2 near-duplicate / leakage (label-free for test)
    def max_sim(Q, R, bs=1024):
        best, arg = [], []
        for i in range(0, len(Q), bs):
            s = Q[i:i + bs] @ R.T
            v, a = s.max(1); best.append(v); arg.append(a)
        return torch.cat(best).numpy(), torch.cat(arg).numpy()

    dup_rows = []
    for name, Q, frame in (("val", Eva, va), ("test", Ete, te)):
        v, a = max_sim(Q, Etr)
        frame = frame.assign(max_cos_train=v, nn_train=tr.image_path.to_numpy()[a], nn_train_source=tr.source.to_numpy()[a],
                             already_excluded=frame.image_path.isin(leak))
        for thr in (0.95, 0.97, 0.985):
            hit = frame[frame.max_cos_train >= thr]
            dup_rows.append(dict(split=name, threshold=thr, images_with_train_neighbor=len(hit),
                                 of_which_already_excluded=int(hit.already_excluded.sum()),
                                 new_not_excluded=int((~hit.already_excluded).sum()),
                                 new_cross_client=int(((~hit.already_excluded) & (hit.source != hit.nn_train_source)).sum())))
        cols = ["image_path", "source", "max_cos_train", "nn_train", "nn_train_source", "already_excluded"]
        if name == "val":
            cols.insert(2, "canonical_class")
        frame[frame.max_cos_train >= 0.97][cols].to_csv(d1 / f"embedding_near_duplicates_{name}_vs_train.csv", index=False)
    dup_tbl = pd.DataFrame(dup_rows)
    log(dup_tbl.to_string(index=False))

    # ------------------------------------------------ A1 label consistency (TRAINING data only)
    ytr = tr.canonical_class.map(IDX).to_numpy()
    fam = tr.dup_group.to_numpy()
    flags = []
    # (a) build-time conflicts already excluded from all splits
    lc = pd.read_csv(SPLIT_DIR / "label_conflict_review.csv", keep_default_na=False)
    for r in lc.itertuples():
        flags.append(dict(image_id=f"{r.source}/{r.rel_path}", source=r.source, original_label=r.original_class,
                          canonical_label=r.canonical_class, reason=f"build-time {r.exclusion_reason} (family {r.dup_group}, sources {r.dup_group_sources})",
                          evidence="identical md5 or dihedral-dHash near-duplicate carries a different label", confidence="high",
                          recommended_action="already excluded from all splits by the original split builder (retain exclusion)"))
    # (b) near-identical training pairs (DINOv2 cos >= NEAR_COS) with different canonical labels
    knn_lab, knn_sim, near_conf = [], [], []
    for i in range(0, len(Etr), 1024):
        s = Etr[i:i + 1024] @ Etr.T
        idx = torch.arange(i, min(i + 1024, len(Etr)))
        s[torch.arange(len(idx)), idx] = -1
        same_fam = torch.tensor(fam[i:i + 1024, None] == fam[None, :])
        s[same_fam] = -1                                       # neighbours from other duplicate families only
        v, a = s.topk(KNN_K, dim=1)
        knn_lab.append(ytr[a.numpy()]); knn_sim.append(v.numpy())
    knn_lab, knn_sim = np.concatenate(knn_lab), np.concatenate(knn_sim)
    for i in np.flatnonzero((knn_sim[:, 0] >= NEAR_COS) & (knn_lab[:, 0] != ytr)):
        flags.append(dict(image_id=tr.image_path[i], source=tr.source[i], original_label=tr.original_class[i],
                          canonical_label=tr.canonical_class[i],
                          reason=f"near-identical (DINOv2 cos {knn_sim[i, 0]:.3f}) training image from another family has label {CLASSES[knn_lab[i, 0]]}",
                          evidence="label-independent embedding; one of the two labels may be wrong or the images are crops of one photo",
                          confidence="medium", recommended_action="manual review"))
    # (c) neighbourhood disagreement: >= KNN_AGREE of 10 nearest other-family neighbours share one different label
    for i in range(len(tr)):
        vals, cnt = np.unique(knn_lab[i], return_counts=True)
        j = cnt.argmax()
        if vals[j] != ytr[i] and cnt[j] >= KNN_AGREE:
            flags.append(dict(image_id=tr.image_path[i], source=tr.source[i], original_label=tr.original_class[i],
                              canonical_label=tr.canonical_class[i],
                              reason=f"{cnt[j]}/{KNN_K} nearest DINOv2 neighbours (other families) are {CLASSES[vals[j]]}",
                              evidence="label-independent embedding neighbourhood; may be a genuinely atypical example",
                              confidence="low", recommended_action="manual review (do not relabel automatically)"))
    flags_df = pd.DataFrame(flags)
    flags_df.to_csv(OUT / "label_conflict_audit.csv", index=False)
    log(f"label audit flags: {flags_df.groupby(['confidence', 'recommended_action']).size().to_dict()}")

    # (d) sheath_rot <-> sethy bacterial_leaf_blight investigation (training images)
    sr = np.flatnonzero((tr.canonical_class == "sheath_rot").to_numpy())
    sb = np.flatnonzero(((tr.source == "sethy") & (tr.canonical_class == "bacterial_leaf_blight")).to_numpy())
    others = {k: np.flatnonzero((tr.canonical_class == k).to_numpy()) for k in CLASSES if k != "sheath_rot"}
    S = Etr[sr] @ Etr.T
    sr_rows = []
    for n, i in enumerate(sr):
        s = S[n].clone(); s[fam == fam[i]] = -1
        best_cls = max(others, key=lambda k: float(s[others[k]].max()))
        sr_rows.append(dict(image_path=tr.image_path[i], file=Path(tr.image_path[i]).name,
                            max_cos_sethy_blb=float(s[sb].max()),
                            max_cos_other_sheath_rot=float(s[sr[sr != i]].max()),
                            nearest_other_class=best_cls, nearest_other_class_cos=float(s[others[best_cls]].max()),
                            nearest_sethy_blb=tr.image_path[sb[int(s[sb].argmax())]]))
    srdf = pd.DataFrame(sr_rows).sort_values("max_cos_sethy_blb", ascending=False)
    srdf.to_csv(d1 / "sheath_rot_vs_sethy_blb_train.csv", index=False)
    # reference: how close are OTHER philippines r__ classes to their nearest sethy image?
    ref_rows = []
    sethy_idx = np.flatnonzero((tr.source == "sethy").to_numpy())
    for k in ("bakanae", "stem_rot", "false_smut", "grassy_stunt_virus", "ragged_stunt_virus", "sheath_blight", "sheath_rot"):
        ii = np.flatnonzero(((tr.source == "philippines") & (tr.canonical_class == k)).to_numpy())
        m_ = (Etr[ii] @ Etr[sethy_idx].T).max(1).values.numpy()
        ref_rows.append(dict(philippines_class=k, n=len(ii), median_max_cos_to_any_sethy=float(np.median(m_)),
                             frac_ge_0_90=float((m_ >= 0.90).mean()), frac_ge_0_95=float((m_ >= 0.95).mean())))
    ref = pd.DataFrame(ref_rows)
    log("philippines r__ classes vs sethy (train):\n" + ref.round(3).to_string(index=False))

    # ------------------------------------------------ A3 image quality (train + val only)
    q = []
    for frame, s_ in ((tr, "train"), (va, "val")):
        for r in frame.itertuples():
            with Image.open(CACHE / f"{r.md5}.jpg") as im:
                g = np.asarray(im.convert("L"), dtype=np.float32)
            lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
            q.append(dict(image_path=r.image_path, split=s_, source=r.source, canonical_class=r.canonical_class,
                          width=int(r.width), height=int(r.height), aspect=max(r.width, r.height) / min(r.width, r.height),
                          bytes=int(r.bytes), blur_laplacian_var=float(lap.var()), brightness=float(g.mean())))
    qd = pd.DataFrame(q)
    qd.to_csv(d1 / "image_quality_train_val.csv", index=False)
    qsum = qd.groupby("source").agg(n=("image_path", "size"), median_w=("width", "median"), median_h=("height", "median"),
                                    aspect_max=("aspect", "max"), blur_median=("blur_laplacian_var", "median"),
                                    blur_p01=("blur_laplacian_var", lambda s: s.quantile(0.01)), brightness_median=("brightness", "median"))
    log("image quality by source:\n" + qsum.round(1).to_string())

    # ------------------------------------------------ B diagnosis: feature separability (validation)
    def knn_eval(Ftr, ytr_, Fva, yva_, k=KNN_K):
        Ftr, Fva = F.normalize(Ftr, dim=1), F.normalize(Fva, dim=1)
        pred = []
        for i in range(0, len(Fva), 1024):
            v, a = (Fva[i:i + 1024] @ Ftr.T).topk(k, dim=1)
            votes = torch.zeros(len(a), len(CLASSES)).scatter_add_(1, torch.tensor(ytr_)[a], v)
            pred.append(votes.argmax(1).numpy())
        return np.concatenate(pred)

    from sklearn.metrics import f1_score, accuracy_score, recall_score
    yva = va_f.canonical_class.map(IDX).to_numpy()
    Fl = {c: torch.load(FEAT_RUN / f"features_{c}.pt", weights_only=False) for c in CLIENTS}
    fl_tr = torch.cat([Fl[c]["train"].float() for c in CLIENTS]); fl_y = np.concatenate([Fl[c]["train_y"] for c in CLIENTS])
    fl_va_paths = [p for c in CLIENTS for p in Fl[c]["val_paths"]]
    fl_va = torch.cat([Fl[c]["val"].float() for c in CLIENTS])
    order = {p: i for i, p in enumerate(fl_va_paths)}
    fl_va = fl_va[[order[p] for p in va_f.image_path]]
    sep = {}
    for name, (A, ya, B) in {"FL_backbone_avgpool": (fl_tr, fl_y, fl_va), "DINOv2_base_frozen": (Etr, ytr, emb(va_f))}.items():
        p = knn_eval(A, ya, B, yva)
        sep[name] = dict(acc=accuracy_score(yva, p), macro_f1=f1_score(yva, p, average="macro", labels=list(range(19)), zero_division=0),
                         per_class_recall=dict(zip(CLASSES, recall_score(yva, p, labels=list(range(19)), average=None, zero_division=0).round(3))))
        log(f"kNN(k={KNN_K}) separability on validation, {name}: acc {sep[name]['acc']:.4f} macroF1 {sep[name]['macro_f1']:.4f}")
    (d1 / "separability_knn_validation.json").write_text(json.dumps(sep, indent=2, default=float))

    # CCVR error anatomy (validation)
    vp = pd.read_csv(CCVR_RUN / "validation_predictions.csv")
    diag = {}
    for m in ("A_original_checkpoint", "ccvr_relu_tukey_equal2000"):
        e = vp[vp[f"p_{m}"] != vp.y]
        masks = pd.read_csv(EXP / "client_class_masks.csv", index_col=0)
        oos = np.array([masks.loc[CLASSES[p], c] == 0 for p, c in zip(e[f"p_{m}"], e.client)])
        diag[m] = dict(errors=len(e), out_of_client_space=int(oos.sum()),
                       top_confusions=e.assign(pair=[f"{c}: {CLASSES[y]}->{CLASSES[p]}" for c, y, p in zip(e.client, e.y, e[f"p_{m}"])])
                       .pair.value_counts().head(15).to_dict())
    (d1 / "error_anatomy_validation.json").write_text(json.dumps(diag, indent=2))

    summary = dict(created=datetime.now().isoformat(timespec="seconds"), hashes=hashes,
                   split_sizes=dict(train=len(tr), val=len(va), val_filtered=len(va_f), test=len(te), excluded=int((man.split == "excluded").sum())),
                   test_per_client=test_tot.to_dict(), class_totals=cls_tot.reset_index().to_dict("records"),
                   near_dup=dup_rows, philippines_vs_sethy=ref.to_dict("records"),
                   sheath_rot_train_n=len(srdf), sheath_rot_max_cos_sethy_blb_quantiles=srdf.max_cos_sethy_blb.quantile([0.1, 0.5, 0.9]).round(3).to_dict(),
                   sheath_rot_nearest_other_class_counts=srdf.nearest_other_class.value_counts().to_dict(),
                   label_flags=flags_df.groupby(["confidence"]).size().to_dict(),
                   label_flags_by_class=flags_df[flags_df.confidence != "high"].groupby("canonical_label").size().to_dict(),
                   quality=qsum.reset_index().to_dict("records"), separability=sep, error_anatomy=diag, seconds=round(time.time() - t0, 1))
    (d1 / "stage1_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (d1 / "stage1_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
