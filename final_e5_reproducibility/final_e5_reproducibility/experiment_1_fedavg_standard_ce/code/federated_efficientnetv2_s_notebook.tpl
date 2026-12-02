# %% [markdown]
# Federated EfficientNetV2-S on five rice-disease datasets (FedAvg, five real clients)

Each of the five public datasets is one **federated client**: `bd_rice8`, `paddy_doctor`, `philippines`, `riceleafbd` and `sethy`. Images never leave their client. Each round, the server sends one global ImageNet-pretrained `torchvision` EfficientNetV2-S to the clients. Every client fine-tunes it on its own training images only and returns its parameters together with its number of training images. The server combines them with **sample-weighted Federated Averaging (FedAvg)**. Clients run sequentially on one GPU; this is a simulation of the protocol, not a networked deployment.

## 1. Project and environment inspection

What this notebook reuses from the project, checked on 2026-10-13:

| Item | Source | Why reused |
|---|---|---|
| Datasets | `D:\rice\data\<client>\<class>\<image>`. Flat class folders, no annotation files and no original splits, except that `bd_rice8` file names carry the authors' `training__/validation__/testing__` prefixes, which leak near-duplicates and are therefore not used. | the real data |
| Class taxonomy | `splits/combined_rice_datasets/class_mapping.csv`: 40 folders → 19 canonical classes, each mapping checked against names, project docs and image contact sheets. | already verified; nothing is ambiguous |
| Per-client 70/15/15 split | `splits/combined_rice_datasets/combined_manifest.csv` (sha256 `65bf37f2…`). The `split` column gives each client its own train/val/test. It was stratified by *class × client* and grouped by duplicate family (md5 plus flip/rotation-aware perceptual hash, computed **across all five datasets**). | leakage-free, fingerprinted, and identical to the centralized baseline's split, so the comparison uses the same test images |
| Resized image cache | `cache/combined_rice_datasets/max384_q95/` (derived, md5-named, rebuilt if missing) | v1 centralized epochs were dominated by decoding 1600–4000 px JPEGs |
| Centralized baseline | `outputs/combined_rice_datasets/efficientnetv2_s_v2/runs/*/results.json` (same split) | comparison in section 14 |
| Python environment | `rice_handoff/.venv`: torch 2.5.1+cu121, torchvision 0.20.1. Nothing is installed by this notebook. | |

The earlier FL code in `rice_handoff/src/rice_fl/fl.py` trains a small MLP on frozen DINOv2 features, so it cannot fine-tune a CNN. This notebook follows its conventions: sample-weighted FedAvg, an optional FedBN-style local-statistics policy, class masking for unseen-client evaluation, and selection on validation only.

**Run modes** (environment variables): `FED_SMOKE=1` (tiny per-client subsets, 2 rounds; outputs under `_smoke/`; numbers meaningless) · `FED_LOSO=1` (optional leave-one-dataset-out experiment) · `FED_RESUME=<path to last_round.pth>` (continue an interrupted run).

# %% [markdown]
## 2. Imports and configuration

All important settings are in `CONFIG`. Design choices, fixed before any federated result existed:
- **Image size 256** and **batch size 8**, as requested. The batch size is halved automatically on CUDA out-of-memory. The centralized baseline used 288 px; set `img_size=288` for a strictly matched comparison.
- **Stage A (round 1):** backbone frozen and only the classifier trains, for 1 local epoch (lr 1e-3).
- **Stage B (rounds 2 onward):** the whole network trains for 2 local epochs per round, with AdamW (backbone 1e-4, head 5e-4, weight decay 0.01). The learning rate follows a round-level cosine schedule down to 1%. Client optimizers start fresh every round; standard stateless FedAvg clients.
- **Loss:** cross-entropy with label smoothing 0.1. Square-root inverse-frequency class weights are computed from each client's *own* counts. Duplicate-family weights (`family_size ** -0.5`) keep the augmented `sethy` families from dominating.
- **BatchNorm policy `bn_policy="fedavg"` (default):** all floating-point tensors are averaged with sample weights: parameters *and* BatchNorm running mean/var. Integer buffers (`num_batches_tracked`) take the maximum over clients; they do not influence evaluation because PyTorch's BN uses a fixed momentum. The result is one global model that is evaluated identically on every client. The alternative, `"local_stats"`, keeps each client's running statistics local (FedBN-style statistics only) and evaluates each client with its own statistics.
- **Checkpoint selection:** predefined as `val_family_acc`: pooled validation accuracy over all five clients, with each duplicate family counted once. This is the same rule as the centralized v2 baseline. Early stopping triggers after 6 rounds without improvement. The test sets are used once, at the end.

# %%
# ===================== 2a. Configuration =====================
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("RICE_ROOT", r"D:\rice"))
DATA_ROOT = PROJECT_ROOT / "data"                                            # originals, read-only
CLIENTS = ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]  # one federated client per dataset
SPLIT_DIR = PROJECT_ROOT / "splits" / "combined_rice_datasets"               # frozen manifest/split, read-only
EXP_ROOT = PROJECT_ROOT / "outputs" / "federated_efficientnetv2_s"
CENTRAL_V2_RUNS = PROJECT_ROOT / "outputs" / "combined_rice_datasets" / "efficientnetv2_s_v2" / "runs"
CACHE_DIR = PROJECT_ROOT / "cache" / "combined_rice_datasets" / "max384_q95"

SMOKE_TEST = os.environ.get("FED_SMOKE", "0") == "1"
RUN_LOSO = os.environ.get("FED_LOSO", "0") == "1"
RESUME_FROM = os.environ.get("FED_RESUME", "").strip()

CONFIG = dict(
    algorithm="FedAvg", aggregation_weighting="number of local training images", seed=42,
    img_size=256, batch_size=8, min_batch_size=2, max_oom_retries=2,
    rounds=20, max_rounds=30,                 # planned communication rounds (<= max_rounds)
    warmup_rounds=1, warmup_local_epochs=1,   # Stage A: head only
    local_epochs=2,                           # Stage B: local epochs per client per round
    head_lr=1e-3, backbone_lr=1e-4, finetune_head_lr=5e-4, weight_decay=0.01, min_lr_ratio=0.01,
    label_smoothing=0.1, class_weighting="auto", class_weight_ratio=2.0, class_weight_power=0.5,
    family_weight_power=0.5, grad_clip_norm=1.0, use_amp=True,
    bn_policy="fedavg",                       # "fedavg" (average running stats) or "local_stats" (keep them per client)
    selection_metric="val_family_acc",        # val_family_acc | val_acc | val_macro_f1 | mean_client_val_macro_f1 | val_loss
    patience=6, min_delta=1e-4,
    aug=dict(rrc_scale=(0.6, 1.0), rotation=15, brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02,
             blur_p=0.1, erasing_p=0.15),     # moderate; hue kept small so tungro yellowing stays intact
    num_workers=0 if os.name == "nt" else 4, loader_threads=6, prefetch_batches=4,
    cache_max_side=384, cache_jpeg_quality=95,
    full_decode_check=True,                   # decode every original + verify md5 against the manifest (~1-2 min)
    gpu_min_expected_img_s=25, bootstrap_iters=2000, min_test_images_per_client=30, target_test_acc=0.90,
    loso_rounds=10, loso_min_eval_images=30,
)
if SMOKE_TEST:
    CONFIG.update(rounds=2, local_epochs=1, loso_rounds=2, bootstrap_iters=200, decode_check_sample=300,
                  smoke_samples=dict(train=24, val=12, test=12))
assert CONFIG["rounds"] <= CONFIG["max_rounds"], "rounds exceeds the configured maximum"
assert CONFIG["bn_policy"] in ("fedavg", "local_stats")
print(f"Clients: {CLIENTS}\nMode: {'SMOKE TEST' if SMOKE_TEST else 'full'} | LOSO: {RUN_LOSO} | resume: {RESUME_FROM or 'no'}")

# %%
# ===================== 2b. Imports, seeds, hardware, GPU self-test =====================
import copy, hashlib, io, json, logging, math, platform, queue, random, shutil, subprocess, sys, threading, time, warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import PIL
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s

try:
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj.to_string() if hasattr(obj, "to_string") else obj)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 80)
warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)` before `optimizer.step\(\)`")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(CONFIG["seed"])
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = bool(CONFIG["use_amp"] and DEVICE.type == "cuda")
WEIGHTS = EfficientNet_V2_S_Weights.IMAGENET1K_V1
MEAN, STD = list(WEIGHTS.transforms().mean), list(WEIGHTS.transforms().std)   # the weights' own normalisation


def autocast():
    return torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP)


def gpu_status():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return out or "n/a"
    except (OSError, subprocess.SubprocessError):
        return "n/a"


def gpu_self_test(bs, size, steps=40):
    m = efficientnet_v2_s(weights=WEIGHTS).to(DEVICE).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-6)
    sc = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    x, y = torch.randn(bs, 3, size, size, device=DEVICE), torch.randint(0, 1000, (bs,), device=DEVICE)
    for i in range(steps):
        if i == 10:
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with autocast():
            loss = F.cross_entropy(m(x), y)
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    rate = (steps - 10) * bs / (time.perf_counter() - t0)
    del m, opt, x, y
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return rate


ENV = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
           torchvision=torchvision.__version__, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
           pillow=PIL.__version__, cuda=torch.version.cuda, device=str(DEVICE), amp=USE_AMP,
           gpu=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None)
if DEVICE.type == "cuda":
    free_b, total_b = torch.cuda.mem_get_info()
    ENV.update(gpu_mem_total_gib=round(total_b / 2**30, 2), gpu_mem_free_gib_at_start=round(free_b / 2**30, 2))
    try:
        ENV["selftest_train_img_s"] = round(gpu_self_test(CONFIG["batch_size"], CONFIG["img_size"]), 1)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        ENV["selftest_train_img_s"] = None
    ENV["gpu_status_at_start"] = gpu_status()
display(pd.DataFrame(ENV.items(), columns=["item", "value"]).set_index("item"))
if DEVICE.type == "cpu":
    print("WARNING: no CUDA GPU. Training falls back to the CPU and will be very slow.")
elif ENV.get("selftest_train_img_s") and ENV["selftest_train_img_s"] < CONFIG["gpu_min_expected_img_s"]:
    print(f"WARNING: GPU self-test {ENV['selftest_train_img_s']} img/s is low. Plug in the laptop, choose Windows power mode "
          "'Best performance' and close other GPU programs before a long run.")

if RESUME_FROM:
    if not Path(RESUME_FROM).is_file():
        raise FileNotFoundError(f"FED_RESUME points to a missing file: {RESUME_FROM}")
    RUN_DIR = Path(RESUME_FROM).resolve().parent
    RUN_ID = RUN_DIR.name
else:
    RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
    RUN_DIR = EXP_ROOT / ("_smoke" if SMOKE_TEST else "") / "runs" / RUN_ID   # new folder per run: nothing is overwritten
RUN_DIR.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("fed_effnetv2s")
log.setLevel(logging.INFO)
log.propagate = False
for h in list(log.handlers):
    log.removeHandler(h)
    h.close()
_fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
for h in (logging.FileHandler(RUN_DIR / "experiment_log.txt", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
    h.setFormatter(_fmt)
    log.addHandler(h)
log.info(f"Run {RUN_ID} -> {RUN_DIR}{' (SMOKE TEST)' if SMOKE_TEST else ''}{' (resumed)' if RESUME_FROM else ''}")
log.info(f"Environment: {json.dumps(ENV)}")

# %% [markdown]
## 3. Dataset discovery and verification

Each client folder is scanned again. Every file on disk must appear in the frozen manifest, and the reverse. A changed dataset stops the notebook instead of being silently re-split. With `full_decode_check`, every original image is read, its md5 is compared with the manifest, and it is fully decoded, so corrupt or altered files are detected. Nothing is written to the data folders.

# %%
# ===================== 3. Discovery + verification =====================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def scan_client(client):
    root = DATA_ROOT / client
    if not root.is_dir():
        raise FileNotFoundError(f"Client dataset folder not found: {root}. Expected {DATA_ROOT}\\<client>\\<class>\\<image>.")
    class_dirs = sorted(e for e in root.iterdir() if e.is_dir() and not e.name.startswith((".", "__MACOSX")))
    loose = [e.name for e in root.iterdir() if e.is_file() and e.name.lower() not in ("thumbs.db", "desktop.ini", ".ds_store")]
    if loose or not class_dirs:
        raise RuntimeError(f"{root}: unexpected layout (loose files {loose[:5]}, {len(class_dirs)} class folders)")
    rows = []
    for cdir in class_dirs:
        for p in sorted(cdir.iterdir()):
            if p.is_dir():
                raise RuntimeError(f"Nested folder inside a class folder: {p}")
            if p.suffix.lower() in IMG_EXTS and not p.name.startswith("._"):
                rows.append(dict(client=client, rel_path=p.relative_to(root).as_posix(), original_class=cdir.name))
    return [c.name for c in class_dirs], rows


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


client_folders, disk_rows = {}, []
for c in CLIENTS:
    client_folders[c], rows = scan_client(c)
    disk_rows += rows
disk = pd.DataFrame(disk_rows)
display(pd.DataFrame([dict(client=c, path=str(DATA_ROOT / c), class_folders=len(client_folders[c]),
                           image_files=int((disk.client == c).sum())) for c in CLIENTS]).set_index("client"))

meta = json.loads((SPLIT_DIR / "split_meta.json").read_text())
MANIFEST_PATH = SPLIT_DIR / "combined_manifest.csv"
SPLIT_SHA256 = file_sha256(MANIFEST_PATH)
if SPLIT_SHA256 != meta["manifest_sha256"]:
    raise RuntimeError("combined_manifest.csv does not match split_meta.json (edited?). Refusing to continue.")
manifest = pd.read_csv(MANIFEST_PATH, keep_default_na=False).rename(columns={"source": "client"})
on_disk, recorded = set(zip(disk.client, disk.rel_path)), set(zip(manifest.client, manifest.rel_path))
if on_disk != recorded:
    raise RuntimeError(f"Dataset files changed since the split was made: {len(on_disk - recorded)} new, "
                       f"{len(recorded - on_disk)} missing. Investigate before re-splitting.")


def check_one(args):
    path, md5 = args
    raw = Path(path).read_bytes()
    if hashlib.md5(raw).hexdigest() != md5:
        return "md5 mismatch"
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
        return "ok"
    except Exception as e:  # reported below, never ignored
        return f"decode error: {e!r}"[:200]


if CONFIG["full_decode_check"]:
    sample = manifest if "decode_check_sample" not in CONFIG else manifest.sample(CONFIG["decode_check_sample"], random_state=0)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = pd.Series(list(ex.map(check_one, zip(sample.image_path, sample.md5))), index=sample.index)
    bad = res[res != "ok"]
    print(f"Decode + md5 check of {len(sample)} original files: {len(bad)} problems ({time.time() - t0:.0f}s)")
    if len(bad):
        display(manifest.loc[bad.index, ["client", "rel_path"]].assign(problem=bad.values).head(20))
        raise RuntimeError("Corrupt or modified images found; they must be audited before training.")
counts_orig = disk.groupby(["client", "original_class"]).size().rename("images").reset_index()
display(counts_orig.pivot_table(index="original_class", columns="client", values="images", fill_value=0).astype(int))

# %% [markdown]
## 4. Class harmonization

The verified mapping from the combined-dataset notebook is used unchanged; its checksum is stored with the split. Every client folder must appear exactly once, and every row must have status `verified_merge` (same disease in several datasets) or `verified_single_source` (a distinct disease present in one dataset only). An unmapped folder or a row needing review stops the notebook. The global output space has **19 classes** for every client. Classes absent from a client simply have no local training images, which is the real **label-shift (non-IID)** setting.

# %%
# ===================== 4. Mapping + label space =====================
mapping = pd.read_csv(SPLIT_DIR / "class_mapping.csv", keep_default_na=False)
MAPPING_SHA256 = hashlib.sha256(mapping[["original_dataset", "original_class", "canonical_class"]]
                                .to_csv(index=False).encode()).hexdigest()
if MAPPING_SHA256 != meta["mapping_sha256"]:
    raise RuntimeError("class_mapping.csv differs from the mapping the split was built with.")
mapped = set(zip(mapping.original_dataset, mapping.original_class))
found = {(c, f) for c in CLIENTS for f in client_folders[c]}
if found != mapped:
    raise RuntimeError(f"Unmapped folders: {sorted(found - mapped)}; mapped but missing: {sorted(mapped - found)}")
review = mapping[~mapping.mapping_status.isin(["verified_merge", "verified_single_source"])]
if len(review):
    display(review)
    raise RuntimeError("Some labels cannot be mapped reliably; resolve the rows above before training.")
CLASS_NAMES = list(meta["class_names"])
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
display(mapping[["original_dataset", "original_class", "canonical_class", "mapping_status"]])

kept = manifest[manifest.split != "excluded"].reset_index(drop=True)
presence = pd.crosstab(kept.canonical_class, kept.client).reindex(index=CLASS_NAMES, columns=CLIENTS, fill_value=0)
display(presence.assign(n_clients=(presence > 0).sum(axis=1)))
label_space = pd.DataFrame([dict(client=c, classes_present=int((presence[c] > 0).sum()),
                                 classes_absent=int((presence[c] == 0).sum()),
                                 present=", ".join(presence.index[presence[c] > 0])) for c in CLIENTS]).set_index("client")
display(label_space)
mapping.to_csv(RUN_DIR / "class_mapping.csv", index=False)
log.info(f"Label space: {NUM_CLASSES} canonical classes; mapping sha256 {MAPPING_SHA256[:12]}")

# %% [markdown]
## 5. Duplicate detection and data splitting

Duplicates were detected across **all five datasets at once** when the frozen split was made. Exact copies were found by md5. Near-duplicates (re-encoded, resized, flipped or 90°-rotated copies) were found with a 256-bit flip/rotation-aware dHash (≤ 8 bits) and confirmed by 16×16 colour thumbnails (MAE ≤ 3/255). Linked images form duplicate families.

| Case | Handling |
|---|---|
| Redundant byte-identical copy, same label | excluded (one copy kept) |
| Copies with **different** labels (true label unknown) | whole family excluded pending review (`label_conflict_review.csv`) |
| Family inside one dataset | all members kept in **one** split |
| Family spanning two datasets (philippines re-uses sethy / paddy_doctor images) | each copy stays with its own client, and the whole family is in the **same** split in both clients. A test image therefore never has a training copy at any client. |

The split is per client (≈ 70/15/15, stratified by class within each client, grouped by family). The checks below re-verify it, and the per-client manifest and its fingerprint are saved in the run folder.

# %%
# ===================== 5. Duplicates + splits =====================
excl = pd.crosstab(manifest.client, manifest.exclusion_reason.replace("", "kept")).reindex(CLIENTS)
excl.loc["TOTAL"] = excl.sum()
display(excl)
assert kept.md5.is_unique and kept.image_path.is_unique, "an exact duplicate survived cleaning"
assert (kept.groupby("dup_group").split.nunique() == 1).all(), "a duplicate family crosses train/val/test (leakage)"
xs = kept[kept.cross_source_group.astype(str) == "True"]
print(f"Kept images in cross-dataset duplicate families: {len(xs)} in {xs.dup_group.nunique()} families; "
      f"families whose copies share one split across clients: {int((xs.groupby('dup_group').split.nunique() == 1).sum())}/"
      f"{xs.dup_group.nunique()}")
display(xs.groupby(["dup_group_sources", "split"]).size().unstack(fill_value=0))

split_tbl = pd.crosstab(kept.client, kept.split).reindex(index=CLIENTS, columns=["train", "val", "test"])
split_tbl["total"] = split_tbl.sum(axis=1)
for s in ("train", "val", "test"):
    split_tbl[f"{s}_%"] = (100 * split_tbl[s] / split_tbl.total).round(1)
display(split_tbl)
strat = []
for c in CLIENTS:
    d = kept[kept.client == c]
    prop = pd.crosstab(d.canonical_class, d.split, normalize="columns")
    strat.append(dict(client=c, max_class_share_diff_train_vs_test=round(float((prop["train"] - prop["test"]).abs().max()), 4),
                      classes_missing_in_val=int(((pd.crosstab(d.canonical_class, d.split)["val"]) == 0).sum()),
                      classes_missing_in_test=int(((pd.crosstab(d.canonical_class, d.split)["test"]) == 0).sum())))
display(pd.DataFrame(strat).set_index("client"))

client_manifest = kept[["image_path", "client", "rel_path", "original_class", "canonical_class", "split", "dup_group",
                        "dup_group_sources", "md5"]].assign(label=kept.canonical_class.map(CLASS_TO_IDX))
client_manifest.to_csv(RUN_DIR / "client_split_manifest.csv", index=False)
SPLIT_FINGERPRINT = dict(client_manifest_sha256=file_sha256(RUN_DIR / "client_split_manifest.csv"),
                         frozen_manifest_sha256=SPLIT_SHA256, mapping_sha256=MAPPING_SHA256, split_seed=meta["seed"],
                         split_method=meta["method"], clients=CLIENTS, class_names=CLASS_NAMES)
(RUN_DIR / "split_fingerprint.json").write_text(json.dumps(SPLIT_FINGERPRINT, indent=2))
print(f"Per-client split manifest + fingerprint saved (sha256 {SPLIT_FINGERPRINT['client_manifest_sha256'][:12]}...)")

# %% [markdown]
## 6. Dataset statistics and visualizations

# %%
# ===================== 6. Statistics =====================
train_cc = pd.crosstab(kept[kept.split == "train"].canonical_class, kept[kept.split == "train"].client).reindex(
    index=CLASS_NAMES, columns=CLIENTS, fill_value=0)
fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw=dict(width_ratios=[1.2, 1]))
im_ = ax[0].imshow(np.log10(train_cc.values + 1), cmap="Greens", aspect="auto")
ax[0].set_xticks(range(len(CLIENTS)), CLIENTS, rotation=25, ha="right")
ax[0].set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=8)
for i in range(NUM_CLASSES):
    for j in range(len(CLIENTS)):
        if train_cc.values[i, j]:
            ax[0].text(j, i, train_cc.values[i, j], ha="center", va="center", fontsize=7)
ax[0].set_title("Local TRAINING images per client and class (colour = log10): non-IID label shift")
fig.colorbar(im_, ax=ax[0], fraction=0.04)
left = np.zeros(len(CLIENTS))
for s, col in zip(["train", "val", "test"], ["tab:blue", "tab:orange", "tab:green"]):
    ax[1].bar(CLIENTS, split_tbl[s], bottom=left, color=col, label=s)
    left += split_tbl[s].values
ax[1].set_ylabel("images")
ax[1].set_title("Images per client and split")
ax[1].tick_params(axis="x", rotation=25)
ax[1].legend()
fig.tight_layout()
fig.savefig(RUN_DIR / "client_class_distribution.png", dpi=130)
plt.show()
n_train = split_tbl["train"]
print("FedAvg aggregation weights (share of training images):", (n_train / n_train.sum()).round(4).to_dict())

# %% [markdown]
## 7. PyTorch datasets and dataloaders

Images are read from the resized cache: longer side ≤ 384 px, md5-named, built from the originals and verified against the manifest while building. Each client has its own train, validation and test loaders, and a client's training loader only ever yields that client's training images. Augmentation is applied to training images only: RandomResizedCrop (0.6–1), flips, ±15° rotation, mild colour jitter, light blur and erasing. Evaluation only resizes to 256 × 256 and applies the ImageNet normalisation of the weights.

# %%
# ===================== 7. Data pipeline =====================
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def cache_one(args):
    path, md5 = args
    out = CACHE_DIR / f"{md5}.jpg"
    if out.exists() and out.stat().st_size > 0:
        return "cached"
    raw = Path(path).read_bytes()
    if hashlib.md5(raw).hexdigest() != md5:
        raise RuntimeError(f"md5 mismatch for {path}")
    with Image.open(io.BytesIO(raw)) as im:
        im.draft("RGB", (2 * CONFIG["cache_max_side"], 2 * CONFIG["cache_max_side"]))
        im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((CONFIG["cache_max_side"], CONFIG["cache_max_side"]), Image.LANCZOS)
    tmp = out.with_suffix(".tmp")
    im.save(tmp, "JPEG", quality=CONFIG["cache_jpeg_quality"])
    os.replace(tmp, out)
    return "built"


with ThreadPoolExecutor(max_workers=8) as ex:
    cache_status = pd.Series(list(ex.map(cache_one, zip(kept.image_path, kept.md5))))
kept["cache_path"] = [str(CACHE_DIR / f"{m}.jpg") for m in kept.md5]
print(f"Image cache {CACHE_DIR}: {cache_status.value_counts().to_dict()}")


def make_transforms(size, aug):
    train_tf = T.Compose([
        T.RandomResizedCrop(size, scale=tuple(aug["rrc_scale"]), ratio=(3 / 4, 4 / 3), antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(aug["rotation"]),
        T.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"], saturation=aug["saturation"], hue=aug["hue"]),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.2))], p=aug["blur_p"]),
        T.ToTensor(), T.Normalize(MEAN, STD),
        T.RandomErasing(p=aug["erasing_p"], scale=(0.02, 0.1), value=0),
    ])
    eval_tf = T.Compose([T.Resize((size, size), antialias=True), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train_tf, eval_tf


class ClientImageDataset(Dataset):
    """One client's images (cache files listed in the manifest) -> (image, global label index, row index)."""

    def __init__(self, frame, transform):
        self.paths = frame.cache_path.tolist()
        lab = frame.canonical_class.map(CLASS_TO_IDX)
        if lab.isna().any():
            raise ValueError(f"Labels outside the global label space: {sorted(set(frame.canonical_class[lab.isna()]))}")
        self.labels = lab.astype(int).to_numpy()
        self.transform, self.pool = transform, None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        return self.transform(im), int(self.labels[i]), i

    def __getitems__(self, idxs):  # threaded decoding of a batch (Windows-safe alternative to worker processes)
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=CONFIG["loader_threads"])
        return list(self.pool.map(self.__getitem__, idxs))


class PrefetchLoader:
    """Iterates a DataLoader in a background thread so loading overlaps with GPU work."""

    def __init__(self, loader, depth):
        self.loader, self.depth, self.dataset = loader, depth, loader.dataset

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        q, done = queue.Queue(maxsize=self.depth), object()

        def work():
            try:
                for b in self.loader:
                    q.put(b)
            except BaseException as e:
                q.put(e)
            q.put(done)

        threading.Thread(target=work, daemon=True).start()
        while True:
            b = q.get()
            if b is done:
                return
            if isinstance(b, BaseException):
                raise b
            yield b


def make_client_loaders(frames, cfg):
    train_tf, eval_tf = make_transforms(cfg["img_size"], cfg["aug"])
    out = {}
    for c, fr in frames.items():
        out[c] = {}
        for s, f in fr.items():
            gen = torch.Generator().manual_seed(cfg["seed"] + CLIENTS.index(c))
            dl = DataLoader(ClientImageDataset(f, train_tf if s == "train" else eval_tf), batch_size=cfg["batch_size"],
                            shuffle=(s == "train"), drop_last=(s == "train" and len(f) > cfg["batch_size"]),
                            generator=gen if s == "train" else None, num_workers=cfg["num_workers"],
                            pin_memory=DEVICE.type == "cuda")
            out[c][s] = PrefetchLoader(dl, cfg["prefetch_batches"]) if cfg["num_workers"] == 0 else dl
    return out


def client_weights(frame, cfg):
    """Class weights from the client's OWN label counts + duplicate-family weights (both local information only)."""
    counts = np.bincount(frame.canonical_class.map(CLASS_TO_IDX), minlength=NUM_CLASSES).astype(float)
    present = counts > 0
    ratio = counts[present].max() / counts[present].min()
    use = bool(ratio >= cfg["class_weight_ratio"]) if cfg["class_weighting"] == "auto" else bool(cfg["class_weighting"])
    cw = np.where(present, (counts.sum() / (present.sum() * np.maximum(counts, 1))) ** cfg["class_weight_power"], 0.0) \
        if use else present.astype(float)
    fam = frame.groupby("dup_group").image_path.transform("size").to_numpy(float) ** (-cfg["family_weight_power"])
    return cw, fam / fam.mean(), use, ratio


frames = {c: {s: kept[(kept.client == c) & (kept.split == s)].reset_index(drop=True) for s in ("train", "val", "test")}
          for c in CLIENTS}
if SMOKE_TEST:
    frames = {c: {s: f.sample(n=min(len(f), CONFIG["smoke_samples"][s]), random_state=CONFIG["seed"]).reset_index(drop=True)
                  for s, f in fr.items()} for c, fr in frames.items()}
loaders = make_client_loaders(frames, CONFIG)
CW = {}
rows = []
for c in CLIENTS:
    cw, fw, use, ratio = client_weights(frames[c]["train"], CONFIG)
    CW[c] = (cw, fw)
    rows.append(dict(client=c, train=len(frames[c]["train"]), val=len(frames[c]["val"]), test=len(frames[c]["test"]),
                     train_batches=len(loaders[c]["train"]), local_class_ratio=round(ratio, 2), class_weighting=use,
                     family_weight_min=round(fw.min(), 3)))
display(pd.DataFrame(rows).set_index("client"))

# %% [markdown]
## 8. EfficientNetV2-S initialization

One global `torchvision.models.efficientnet_v2_s` with the genuine `IMAGENET1K_V1` weights. If they cannot be loaded, the notebook stops; it never falls back to random initialisation. The 1000-way ImageNet layer is replaced by a 19-way classifier. A single GPU model is reused for every client in turn: it loads the global weights, trains, and its weights are copied to the CPU. Peak GPU memory is therefore that of one model. The probe runs one full fine-tuning step at the configured batch size and halves it on out-of-memory, at most twice.

# %%
# ===================== 8. Model =====================
def build_model(seed):
    set_seed(seed)
    try:
        m = efficientnet_v2_s(weights=WEIGHTS)
    except Exception as e:
        raise RuntimeError("Could not load the ImageNet weights for EfficientNetV2-S; not falling back to random init.") from e
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    return m.to(DEVICE)


def probe_batch_size(model, cfg):
    if DEVICE.type != "cuda":
        return cfg["batch_size"], []
    state = copy.deepcopy(model.state_dict())
    bs, attempts = cfg["batch_size"], []
    while True:
        try:
            model.train()
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs, 3, cfg["img_size"], cfg["img_size"], device=DEVICE)
            with autocast():
                loss = F.cross_entropy(model(x), torch.randint(0, NUM_CLASSES, (bs,), device=DEVICE))
            loss.backward()
            opt.step()
            attempts.append(dict(batch_size=bs, result="ok", peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
            del opt, x, loss
            break
        except torch.cuda.OutOfMemoryError:
            attempts.append(dict(batch_size=bs, result="CUDA out of memory", peak_gib=None))
            model.zero_grad(set_to_none=True)
            opt = x = loss = None
            torch.cuda.empty_cache()
            n_oom = sum(a["result"] != "ok" for a in attempts)
            if n_oom > cfg["max_oom_retries"] or bs // 2 < cfg["min_batch_size"]:
                raise RuntimeError(f"CUDA out of memory after {n_oom - 1} batch-size reductions: {attempts}")
            bs //= 2
    model.zero_grad(set_to_none=True)
    model.load_state_dict(state)
    torch.cuda.empty_cache()
    return bs, attempts


net = build_model(CONFIG["seed"])
BN_STAT_KEYS = [k for k, m in net.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
BN_STAT_KEYS = {f"{k}.{b}" for k in BN_STAT_KEYS for b in ("running_mean", "running_var", "num_batches_tracked")}
print(f"EfficientNetV2-S ({WEIGHTS}) -> {NUM_CLASSES} classes | {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters | "
      f"{len(BN_STAT_KEYS) // 3} BatchNorm layers")
BATCH_ATTEMPTS = []
if not RESUME_FROM:
    bs_ok, BATCH_ATTEMPTS = probe_batch_size(net, CONFIG)
    display(pd.DataFrame(BATCH_ATTEMPTS))
    if bs_ok != CONFIG["batch_size"]:
        log.info(f"CUDA OOM: batch size reduced {CONFIG['batch_size']} -> {bs_ok} (recorded in config.json)")
        CONFIG["batch_size_requested"], CONFIG["batch_size"] = CONFIG["batch_size"], bs_ok
        loaders = make_client_loaders(frames, CONFIG)

# %% [markdown]
## 9. Client-local training

`local_update` is the only function that touches a client's training data. It:
1. loads the global weights (plus the client's own BN statistics under `local_stats`);
2. sets the stage. In Stage A the backbone is frozen and its BN layers are in eval mode. In Stage B all parameters train;
3. builds a fresh AdamW, with the backbone learning rate lower than the head's, both scaled by the round's cosine factor;
4. trains for the stage's local epochs with AMP, gradient clipping and the client's class and family weights;
5. returns a CPU copy of all weights and buffers, the **number of local training images**, and training metrics, including the L2 norm of the client's update. The norm proves the client actually contributed.

# %%
# ===================== 9. Local training =====================
def set_bn_eval(model):
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


def cpu_state(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def round_lr_factor(rnd, cfg):
    """1.0 in Stage A; cosine from 1.0 to min_lr_ratio over the planned Stage-B rounds."""
    if rnd <= cfg["warmup_rounds"]:
        return 1.0
    n_ft = max(1, cfg["rounds"] - cfg["warmup_rounds"])
    prog = min(1.0, (rnd - cfg["warmup_rounds"] - 1) / max(1, n_ft - 1))
    return cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * prog))


def local_update(model, global_state, client, stage, lr_factor, cfg, client_loaders, client_frames, client_bn=None):
    model.load_state_dict(global_state)
    if cfg["bn_policy"] == "local_stats" and client_bn is not None and client in client_bn:
        model.load_state_dict(client_bn[client], strict=False)
    if stage == "head":
        for p in model.features.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW(model.classifier.parameters(), lr=cfg["head_lr"] * lr_factor, weight_decay=cfg["weight_decay"])
        epochs = cfg["warmup_local_epochs"]
    else:
        for p in model.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW([dict(params=model.features.parameters(), lr=cfg["backbone_lr"] * lr_factor),
                                 dict(params=model.classifier.parameters(), lr=cfg["finetune_head_lr"] * lr_factor)],
                                weight_decay=cfg["weight_decay"])
        epochs = cfg["local_epochs"]
    cw, fw = client_weights(client_frames[client]["train"], cfg)[:2]
    cw_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE)
    fw_t = torch.tensor(fw, dtype=torch.float32, device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=cw_t, label_smoothing=cfg["label_smoothing"], reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    loss_sum, correct, seen, steps, t0 = 0.0, 0, 0, 0, time.time()
    for _ in range(epochs):
        model.train()
        if stage == "head":
            set_bn_eval(model)
        for x, y, idx in client_loaders[client]["train"]:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            w = fw_t[idx.to(DEVICE)]
            opt.zero_grad(set_to_none=True)
            with autocast():
                logits = model(x)
            loss = (crit(logits.float(), y) * w).sum() / (cw_t[y] * w).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss on client {client}; stopping instead of continuing silently.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip_norm"])
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
            steps += 1
    state = cpu_state(model)
    upd = math.sqrt(sum(float(((state[k].float() - global_state[k].float()) ** 2).sum())
                        for k in state if state[k].is_floating_point() and k not in BN_STAT_KEYS))
    n_local = len(client_frames[client]["train"])
    return state, n_local, dict(client=client, stage=stage, n_train=n_local, epochs=epochs, steps=steps,
                                train_loss=loss_sum / max(seen, 1), train_acc=correct / max(seen, 1),
                                lr_backbone=0.0 if stage == "head" else cfg["backbone_lr"] * lr_factor,
                                lr_head=(cfg["head_lr"] if stage == "head" else cfg["finetune_head_lr"]) * lr_factor,
                                seconds=time.time() - t0, img_per_s=seen / (time.time() - t0), update_l2=upd)


print("local_update ready: per round each client trains", CONFIG["warmup_local_epochs"], "epoch (Stage A) or",
      CONFIG["local_epochs"], "epochs (Stage B) on its own training split only.")

# %% [markdown]
## 10. FedAvg server aggregation

w_k = n_k / Σ n_j, where n_k is the client's number of local training images. For every **floating-point** tensor (parameters and BN running mean/var), the new global value is Σ_k w_k · θ_k, accumulated in float64. **Integer** buffers (`num_batches_tracked`) take the maximum over clients. Under `local_stats`, each client also keeps its own BN running statistics for its next round and for its own evaluation. The global copy still holds their weighted average, which is used for data from unseen clients.

The cell then tests the function on a tiny network with BatchNorm, using random tensors marked TEST ONLY and never saved as results. The test checks the weighted average, the integer-buffer rule, that the weights sum to 1, and that unequal sample counts are respected.

# %%
# ===================== 10. Aggregation =====================
def fedavg_aggregate(client_states, n_samples):
    w = np.asarray(n_samples, dtype=np.float64)
    if (w <= 0).any():
        raise ValueError(f"every client must report a positive sample count, got {n_samples}")
    w = w / w.sum()
    new = {}
    for key, ref in client_states[0].items():
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for wk, cs in zip(w, client_states):
                acc += wk * cs[key].double()
            new[key] = acc.to(ref.dtype)
        else:
            new[key] = torch.stack([cs[key] for cs in client_states]).max()
    return new, w


# --- TEST ONLY: synthetic check of the aggregation rule (random tensors, nothing saved) ---
_tiny = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Flatten(), nn.LazyLinear(2))
_tiny(torch.randn(2, 3, 8, 8))
_gen = torch.Generator().manual_seed(0)
_states = []
for k in range(3):
    st = {n: (torch.randn(v.shape, generator=_gen) if v.is_floating_point() else torch.tensor(10 * (k + 1)))
          for n, v in _tiny.state_dict().items()}
    _states.append(st)
_n = [10, 30, 60]
_agg, _w = fedavg_aggregate(_states, _n)
for name in _agg:
    if _agg[name].is_floating_point():
        manual = sum(nk / sum(_n) * s[name] for nk, s in zip(_n, _states))
        assert torch.allclose(_agg[name], manual, atol=1e-6), name
assert int(_agg["1.num_batches_tracked"]) == 30 and abs(_w.sum() - 1) < 1e-12 and np.allclose(_w, [0.1, 0.3, 0.6])
print("Aggregation self-test passed: weighted average of float tensors (incl. BN running stats), max of integer buffers, "
      f"weights {_w.round(3).tolist()} for n={_n}.")
del _tiny, _states, _agg

# %% [markdown]
## 11. Federated training loop

`run_federation()` implements the protocol. The optional leave-one-dataset-out experiment reuses it with four clients.

For each round *r*:
1. The server broadcasts the global weights.
2. Each participating client runs `local_update`.
3. The server aggregates with `fedavg_aggregate`. It verifies that every client returned a non-zero update, and it re-computes one tensor (the classifier weight) independently to confirm the aggregation.
4. The global model is evaluated on every client's **validation** split; pooled and per-client metrics and per-class precision/recall/F1 are recorded.
5. The best global model is saved by the predefined selection metric. `last_round.pth` (resumable) is saved every round. Early stopping triggers after `patience` rounds without improvement in Stage B.

Logged per round: validation loss, accuracy, family-weighted accuracy, macro- and weighted-F1, per-class metrics, per-client validation accuracy, each client's training loss and accuracy, learning rate, duration, throughput and peak GPU memory.

# %%
# ===================== 11. Federated loop =====================
@torch.no_grad()
def predict(model, loader, frame, class_mask=None):
    model.eval()
    ys, ps, conf, idx, loss_sum = [], [], [], [], 0.0
    for x, y, i in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with autocast():
            logits = model(x).float()
        if class_mask is not None:                       # unseen-client evaluation: classes never trained are masked
            logits = logits.masked_fill(~class_mask.to(DEVICE), -1e4)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        prob = logits.softmax(1)
        ys.append(y.cpu().numpy())
        ps.append(prob.argmax(1).cpu().numpy())
        conf.append(prob.max(1).values.cpu().numpy())
        idx.append(i.numpy())
    idx = np.concatenate(idx)
    return dict(y=np.concatenate(ys), p=np.concatenate(ps), conf=np.concatenate(conf), idx=idx, loss_sum=loss_sum,
                family_size=frame.groupby("dup_group").image_path.transform("size").to_numpy(float)[idx])


def evaluate_global(model, state, clients, split, client_loaders, client_frames, client_bn=None, class_mask=None):
    """Global model on each client's split; returns pooled + per-client metrics and the raw predictions."""
    per, parts = {}, []
    for c in clients:
        model.load_state_dict(state)
        if CONFIG["bn_policy"] == "local_stats" and client_bn is not None and c in client_bn:
            model.load_state_dict(client_bn[c], strict=False)
        r = predict(model, client_loaders[c][split], client_frames[c][split], class_mask)
        present = sorted(set(r["y"].tolist()))
        per[c] = dict(n=len(r["y"]), acc=accuracy_score(r["y"], r["p"]),
                      macro_f1=f1_score(r["y"], r["p"], average="macro", labels=present, zero_division=0),
                      family_acc=float(np.average(r["y"] == r["p"], weights=1 / r["family_size"])),
                      loss=r["loss_sum"] / len(r["y"]))
        parts.append(pd.DataFrame(dict(client=c, y=r["y"], p=r["p"], conf=r["conf"], row=r["idx"],
                                       family_size=r["family_size"])))
    pr = pd.concat(parts, ignore_index=True)
    labels = list(range(NUM_CLASSES))
    pooled = dict(loss=sum(per[c]["loss"] * per[c]["n"] for c in clients) / len(pr), acc=accuracy_score(pr.y, pr.p),
                  family_acc=float(np.average(pr.y == pr.p, weights=1 / pr.family_size)),
                  macro_f1=f1_score(pr.y, pr.p, average="macro", labels=sorted(set(pr.y)), zero_division=0),
                  weighted_f1=f1_score(pr.y, pr.p, average="weighted", labels=labels, zero_division=0),
                  mean_client_acc=float(np.mean([per[c]["acc"] for c in clients])),
                  mean_client_macro_f1=float(np.mean([per[c]["macro_f1"] for c in clients])))
    return pooled, per, pr


SELECT = dict(val_family_acc=("family_acc", 1), val_acc=("acc", 1), val_macro_f1=("macro_f1", 1),
              mean_client_val_macro_f1=("mean_client_macro_f1", 1), val_loss=("loss", -1))


def _rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def run_federation(model, clients, cfg, client_loaders, client_frames, run_dir, tag, resume=None, record_per_class=True):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    key, sign = SELECT[cfg["selection_metric"]]
    if resume is None:
        set_seed(cfg["seed"])
        model.load_state_dict(build_model(cfg["seed"]).state_dict())   # fresh ImageNet init for every federation
        global_state = cpu_state(model)
        client_bn = {c: {k: v.clone() for k, v in global_state.items() if k in BN_STAT_KEYS} for c in clients} \
            if cfg["bn_policy"] == "local_stats" else None
        st = dict(rounds=[], clients=[], per_class=[], best=dict(score=-float("inf"), round=None), bad=0, start=1,
                  train_seconds=0.0, stopped_early=False)
    else:
        global_state, client_bn = resume["global_state"], resume["client_bn"]
        st = dict(rounds=resume["rounds"], clients=resume["clients"], per_class=resume["per_class"], best=resume["best"],
                  bad=resume["bad"], start=resume["round"] + 1, train_seconds=resume["train_seconds"],
                  stopped_early=resume["stopped_early"])
        r_ = resume["rng_state"]
        random.setstate(r_["python"]); np.random.set_state(r_["numpy"]); torch.set_rng_state(r_["torch"])
        if r_["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r_["cuda"])
        log.info(f"[{tag}] resuming at round {st['start']} (best round {st['best']['round']}, early-stop counter {st['bad']})")
    t_start = time.time() - st["train_seconds"]
    for rnd in range(st["start"], cfg["rounds"] + 1):
        if st["stopped_early"]:
            break
        t0 = time.time()
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stage = "head" if rnd <= cfg["warmup_rounds"] else "finetune"
        if stage == "finetune" and rnd == cfg["warmup_rounds"] + 1:
            st["bad"] = 0                                    # patience restarts when fine-tuning begins
        lr_f = round_lr_factor(rnd, cfg)
        states, ns = [], []
        for c in clients:                                    # 1-2. broadcast + local training on the client's own data
            s_c, n_c, m_c = local_update(model, global_state, c, stage, lr_f, cfg, client_loaders, client_frames, client_bn)
            if n_c <= 0 or m_c["steps"] == 0 or m_c["update_l2"] == 0.0:
                raise RuntimeError(f"[{tag}] client {c} did not contribute an update in round {rnd}: {m_c}")
            if client_bn is not None:
                client_bn[c] = {k: v for k, v in s_c.items() if k in BN_STAT_KEYS}
            states.append(s_c)
            ns.append(n_c)
            st["clients"].append(dict(round=rnd, **m_c))
            log.info(f"[{tag}] round {rnd:2d} client {c:12s} n={n_c:5d} steps={m_c['steps']:4d} loss {m_c['train_loss']:.4f} "
                     f"acc {m_c['train_acc']:.4f} |dw| {m_c['update_l2']:.3f} {m_c['img_per_s']:.0f} img/s")
        global_state, w = fedavg_aggregate(states, ns)        # 3. server aggregation
        kchk = "classifier.1.weight"
        manual = sum(wk * s[kchk].double() for wk, s in zip(w, states)).float()
        agg_err = float((manual - global_state[kchk]).abs().max())
        if agg_err > 1e-5:
            raise RuntimeError(f"[{tag}] aggregation check failed (max abs error {agg_err})")
        del states
        pooled, per, pr = evaluate_global(model, global_state, clients, "val", client_loaders, client_frames, client_bn)  # 4.
        score = sign * pooled[key]
        # the first round always initialises "best"; afterwards only Stage-B rounds compete (unless there is no Stage B)
        eligible = stage == "finetune" or cfg["warmup_rounds"] >= cfg["rounds"]
        improved = st["best"]["round"] is None or (eligible and score > st["best"]["score"] + cfg["min_delta"])
        if improved:                                        # 5. checkpoint selection on validation only
            st["best"] = dict(score=score, round=rnd, stage=stage, **{f"val_{k}": v for k, v in pooled.items()},
                              per_client_val={c: per[c] for c in clients})
            torch.save(dict(global_state=global_state, client_bn=client_bn, round=rnd, stage=stage, tag=tag,
                            arch="torchvision.models.efficientnet_v2_s", weights=str(WEIGHTS), class_names=CLASS_NAMES,
                            num_classes=NUM_CLASSES, img_size=cfg["img_size"], mean=MEAN, std=STD, clients=list(clients),
                            bn_policy=cfg["bn_policy"], selection_metric=cfg["selection_metric"], val=pooled,
                            split_sha256=SPLIT_SHA256, mapping_sha256=MAPPING_SHA256, seed=cfg["seed"], run_id=RUN_ID,
                            config=json.loads(json.dumps(cfg, default=str))), run_dir / "best_global.pth")
            st["bad"] = 0
        elif stage == "finetune":
            st["bad"] += 1
        tr = pd.DataFrame([m for m in st["clients"] if m["round"] == rnd])
        rec = dict(round=rnd, stage=stage, lr_factor=lr_f, lr_backbone=float(tr.lr_backbone.iat[0]), lr_head=float(tr.lr_head.iat[0]),
                   train_loss=float(np.average(tr.train_loss, weights=tr.n_train)),
                   train_acc=float(np.average(tr.train_acc, weights=tr.n_train)),
                   **{f"val_{k}": v for k, v in pooled.items()}, **{f"val_acc_{c}": per[c]["acc"] for c in clients},
                   **{f"val_macro_f1_{c}": per[c]["macro_f1"] for c in clients},
                   agg_weights=json.dumps({c: round(float(wk), 5) for c, wk in zip(clients, w)}), agg_check_max_abs_err=agg_err,
                   round_seconds=time.time() - t0,
                   peak_gpu_mem_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3) if DEVICE.type == "cuda" else None,
                   gpu=gpu_status() if DEVICE.type == "cuda" else "cpu", best_so_far=improved)
        st["rounds"].append(rec)
        if record_per_class:
            p_, r_, f_, s_ = precision_recall_fscore_support(pr.y, pr.p, labels=list(range(NUM_CLASSES)), zero_division=0)
            st["per_class"] += [dict(round=rnd, class_name=CLASS_NAMES[i], precision=p_[i], recall=r_[i], f1=f_[i], support=int(s_[i]))
                                for i in range(NUM_CLASSES)]
        log.info(f"[{tag}] round {rnd:2d} [{stage:8s}] lr x{lr_f:.3f} | train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} | "
                 f"VAL loss {pooled['loss']:.4f} acc {pooled['acc']:.4f} famAcc {pooled['family_acc']:.4f} mF1 {pooled['macro_f1']:.4f} "
                 f"wF1 {pooled['weighted_f1']:.4f} | per-client acc " + " ".join(f"{c[:6]}={per[c]['acc']:.3f}" for c in clients)
                 + f" | {rec['round_seconds']:.0f}s, peak {rec['peak_gpu_mem_gib']} GiB "
                 + ("*best*" if improved else f"(no improvement {st['bad']}/{cfg['patience']})"))
        if stage == "finetune" and st["bad"] >= cfg["patience"]:
            st["stopped_early"] = True
            log.info(f"[{tag}] early stopping: {cfg['selection_metric']} did not improve for {cfg['patience']} rounds")
        st["train_seconds"] = time.time() - t_start
        torch.save(dict(global_state=global_state, client_bn=client_bn, round=rnd, rounds=st["rounds"], clients=st["clients"],
                        per_class=st["per_class"], best=st["best"], bad=st["bad"], stopped_early=st["stopped_early"],
                        train_seconds=st["train_seconds"], config=json.loads(json.dumps(cfg, default=str)), seed=cfg["seed"],
                        split_sha256=SPLIT_SHA256, mapping_sha256=MAPPING_SHA256, tag=tag, clients_list=list(clients),
                        rng_state=_rng_state()), run_dir / "last_round.pth")
    torch.save(dict(global_state=global_state, client_bn=client_bn, round=st["rounds"][-1]["round"], tag=tag,
                    class_names=CLASS_NAMES, config=json.loads(json.dumps(cfg, default=str))), run_dir / "final_global.pth")
    st["train_seconds"] = time.time() - t_start
    log.info(f"[{tag}] finished: {len(st['rounds'])} rounds in {st['train_seconds'] / 60:.1f} min; best round {st['best']['round']} "
             f"({cfg['selection_metric']} = {sign * st['best']['score']:.4f})")
    return st


run_config = dict(CONFIG, run_id=RUN_ID, run_dir=str(RUN_DIR), smoke_test=SMOKE_TEST, clients=CLIENTS, class_names=CLASS_NAMES,
                  num_classes=NUM_CLASSES, split_fingerprint=SPLIT_FINGERPRINT, weights=str(WEIGHTS),
                  normalization=dict(mean=MEAN, std=STD), environment=ENV, batch_size_probe=BATCH_ATTEMPTS,
                  client_counts={c: {s: len(f) for s, f in fr.items()} for c, fr in frames.items()}, resumed_from=RESUME_FROM or None)
if not RESUME_FROM:
    (RUN_DIR / "config.json").write_text(json.dumps(run_config, indent=2, default=str))
log.info(f"Config: {json.dumps(CONFIG, default=str)}")
resume_state = None
if RESUME_FROM:
    resume_state = torch.load(RESUME_FROM, map_location="cpu", weights_only=False)   # own file: contains RNG states
    if resume_state["split_sha256"] != SPLIT_SHA256 or resume_state["mapping_sha256"] != MAPPING_SHA256:
        raise RuntimeError("The checkpoint was made with a different split or mapping; refusing to resume.")
    CONFIG.update({k: v for k, v in resume_state["config"].items() if k in CONFIG})
    loaders = make_client_loaders(frames, CONFIG)
try:
    FED = run_federation(net, CLIENTS, CONFIG, loaders, frames, RUN_DIR, tag="fedavg", resume=resume_state)
except torch.cuda.OutOfMemoryError as e:
    raise RuntimeError(f"CUDA out of memory during federated training. {RUN_DIR / 'last_round.pth'} holds the last finished round; "
                       "lower CONFIG['batch_size'] and resume with FED_RESUME.") from e
rounds_df = pd.DataFrame(FED["rounds"])
clients_df = pd.DataFrame(FED["clients"])
per_class_val = pd.DataFrame(FED["per_class"])
rounds_df.to_csv(RUN_DIR / "round_history.csv", index=False)
clients_df.to_csv(RUN_DIR / "client_training_history.csv", index=False)
per_class_val.to_csv(RUN_DIR / "per_class_val_history.csv", index=False)

# %% [markdown]
## 12. Validation-based checkpoint selection

The best round was chosen during training by the predefined `selection_metric` on the **pooled validation splits**, never on test. Here the checkpoint is reloaded, its metadata is checked, and its validation metrics are re-measured to confirm that the right weights are in memory.

# %%
# ===================== 12. Selected checkpoint =====================
ckpt = torch.load(RUN_DIR / "best_global.pth", map_location="cpu", weights_only=False)
BEST_STATE, BEST_BN = ckpt["global_state"], ckpt["client_bn"]
val_pooled, val_per, val_pred = evaluate_global(net, BEST_STATE, CLIENTS, "val", loaders, frames, BEST_BN)
checks = pd.DataFrame([
    ("architecture", ckpt["arch"], "torchvision.models.efficientnet_v2_s"), ("classes", ckpt["class_names"] == CLASS_NAMES, True),
    ("clients", ckpt["clients"] == CLIENTS, True), ("split sha256", ckpt["split_sha256"][:12], SPLIT_SHA256[:12]),
    ("mapping sha256", ckpt["mapping_sha256"][:12], MAPPING_SHA256[:12]), ("bn_policy", ckpt["bn_policy"], CONFIG["bn_policy"]),
    ("selected round", ckpt["round"], FED["best"]["round"]),
    ("val family acc stored / re-measured", round(ckpt["val"]["family_acc"], 4), round(val_pooled["family_acc"], 4)),
], columns=["field", "checkpoint", "expected / re-measured"])
display(checks)
for f_, a_, b_ in checks.values[:7]:
    assert a_ == b_, f"checkpoint mismatch: {f_}"
assert abs(ckpt["val"]["family_acc"] - val_pooled["family_acc"]) < 0.01, "re-measured validation differs: wrong weights?"
display(pd.DataFrame(val_per).T.round(4))
log.info(f"Selected global checkpoint: round {ckpt['round']} | val acc {val_pooled['acc']:.4f} famAcc {val_pooled['family_acc']:.4f} "
         f"mF1 {val_pooled['macro_f1']:.4f}")

# %% [markdown]
## 13. Final test evaluation (run once)

The selected global model is evaluated **once** on the five untouched client test splits. Three numbers are reported and should not be confused:
- **Pooled accuracy:** all eligible test images together. Dominated by `paddy_doctor`, which holds 51% of the test images.
- **Mean of client accuracies:** each client counts equally.
- **Per-client accuracy:** so that a strong client cannot hide a weak one.

# %%
# ===================== 13. Test =====================
t0 = time.time()
test_pooled, test_per, test_pred = evaluate_global(net, BEST_STATE, CLIENTS, "test", loaders, frames, BEST_BN)
test_seconds = time.time() - t0
test_rows = []
for c in CLIENTS:
    fr = frames[c]["test"]
    sub = test_pred[test_pred.client == c]
    test_rows.append(fr.iloc[sub.row.to_numpy()][["image_path", "client", "canonical_class", "dup_group"]]
                     .assign(predicted_class=[CLASS_NAMES[i] for i in sub.p], confidence=sub.conf.round(4).to_numpy(),
                             family_size=sub.family_size.to_numpy()))
test_df = pd.concat(test_rows, ignore_index=True)
test_df["correct"] = test_df.canonical_class == test_df.predicted_class
test_df.to_csv(RUN_DIR / "test_predictions.csv", index=False)
labels = list(range(NUM_CLASSES))
prec, rec, f1s, sup = precision_recall_fscore_support(test_pred.y, test_pred.p, labels=labels, zero_division=0)
test_metrics = dict(pooled_accuracy=test_pooled["acc"], pooled_family_weighted_accuracy=test_pooled["family_acc"],
                    macro_f1=test_pooled["macro_f1"], weighted_f1=test_pooled["weighted_f1"],
                    mean_client_accuracy=test_pooled["mean_client_acc"], mean_client_macro_f1=test_pooled["mean_client_macro_f1"],
                    n_test=int(len(test_pred)))
display(pd.DataFrame([test_metrics]).T.rename(columns={0: "test (selected global model)"}).round(4))
client_results = pd.DataFrame([dict(client=c, n_test=test_per[c]["n"], accuracy=test_per[c]["acc"], macro_f1=test_per[c]["macro_f1"],
                                    family_weighted_accuracy=test_per[c]["family_acc"], val_accuracy=val_per[c]["acc"],
                                    status="ok" if test_per[c]["n"] >= CONFIG["min_test_images_per_client"] else "insufficient")
                               for c in CLIENTS])
client_results.to_csv(RUN_DIR / "client_test_results.csv", index=False)
display(client_results.round(4))
log.info(f"TEST: pooled acc {test_metrics['pooled_accuracy']:.4f} | family-weighted {test_metrics['pooled_family_weighted_accuracy']:.4f} | "
         f"macroF1 {test_metrics['macro_f1']:.4f} | weightedF1 {test_metrics['weighted_f1']:.4f} | mean client acc "
         f"{test_metrics['mean_client_accuracy']:.4f}")

# %% [markdown]
## 14. Per-client and per-class analysis

# %%
# ===================== 14a. Per-class report, confusion matrix, test counts =====================
per_class = pd.DataFrame(dict(class_name=CLASS_NAMES, precision=prec, recall=rec, f1_score=f1s, support=sup,
                              clients_with_class=[int((presence.loc[c] > 0).sum()) for c in CLASS_NAMES]))
per_class.to_csv(RUN_DIR / "classification_report.csv", index=False, float_format="%.6f")
display(per_class.round(4))
display(pd.crosstab(test_df.canonical_class, test_df.client).reindex(index=CLASS_NAMES, columns=CLIENTS, fill_value=0)
        .rename_axis("TEST images: class \\ client"))
cm = confusion_matrix(test_pred.y, test_pred.p, labels=labels)
cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
fig, ax = plt.subplots(1, 2, figsize=(25, 11))
for a, m, title, fmt_ in ((ax[0], cm, "counts", "d"), (ax[1], cmn, "row-normalised (recall)", ".2f")):
    im_ = a.imshow(m, cmap="Blues", vmin=0)
    fig.colorbar(im_, ax=a, fraction=0.046)
    a.set_xticks(labels, CLASS_NAMES, rotation=50, ha="right", fontsize=8)
    a.set_yticks(labels, CLASS_NAMES, fontsize=8)
    a.set_xlabel("predicted")
    a.set_ylabel("true")
    a.set_title(f"Federated global model, pooled test — {title}")
    thr = m.max() / 2 if m.max() > 0 else 0.5
    for i in labels:
        for j in labels:
            if m[i, j]:
                a.text(j, i, format(m[i, j], fmt_), ha="center", va="center", fontsize=6.5, color="white" if m[i, j] > thr else "black")
fig.tight_layout()
fig.savefig(RUN_DIR / "confusion_matrix.png", dpi=130)
plt.show()
off = sorted([(CLASS_NAMES[i], CLASS_NAMES[j], int(cm[i, j])) for i in labels for j in labels if i != j and cm[i, j]], key=lambda t: -t[2])
display(pd.DataFrame(off[:10], columns=["true", "predicted", "test images"]))


def group_bootstrap(correct, groups, iters, seed=0):
    g = pd.DataFrame(dict(c=correct, g=groups)).groupby("g").c.agg(["sum", "size"]).to_numpy(float)
    draws = np.random.default_rng(seed).integers(0, len(g), size=(iters, len(g)))
    s = g[draws].sum(axis=1)
    return tuple(np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5]).round(4).tolist())


TEST_CI = group_bootstrap(test_df.correct.to_numpy(), test_df.dup_group.to_numpy(), CONFIG["bootstrap_iters"])
print(f"Pooled test accuracy {test_metrics['pooled_accuracy']:.4f}, 95% CI {TEST_CI} (bootstrap over duplicate families)")

# %%
# ===================== 14b. Comparison with the centralized EfficientNetV2-S baseline =====================
central = None
if CENTRAL_V2_RUNS.exists():
    for d in sorted(CENTRAL_V2_RUNS.iterdir(), reverse=True):
        f_ = d / "results.json"
        if f_.exists():
            r_ = json.loads(f_.read_text())
            if not r_.get("smoke_test") and r_.get("split_sha256") == SPLIT_SHA256:
                central = r_
                break
if central is None:
    print("No verified centralized run on the same split was found; comparison skipped.")
    comparison = pd.DataFrame()
else:
    cs = {r["source"]: r for r in central["source_wise"]}
    rows = [("protocol", "centralized, pooled images (v2)", f"FedAvg, 5 clients, bn_policy={CONFIG['bn_policy']}"),
            ("same test images (split sha256)", "yes", "yes"),
            ("image size", json.loads((Path(central["run_dir"]) / "config.json").read_text())["img_size"], CONFIG["img_size"]),
            ("pooled test accuracy", round(central["test"]["accuracy"], 4), round(test_metrics["pooled_accuracy"], 4)),
            ("pooled family-weighted accuracy", round(central["test"]["family_weighted_accuracy"], 4),
             round(test_metrics["pooled_family_weighted_accuracy"], 4)),
            ("macro-F1", round(central["test"]["macro_f1"], 4), round(test_metrics["macro_f1"], 4)),
            ("weighted-F1", round(central["test"]["weighted_f1"], 4), round(test_metrics["weighted_f1"], 4)),
            ("mean of client accuracies", round(float(np.mean([cs[c]["accuracy"] for c in CLIENTS])), 4),
             round(test_metrics["mean_client_accuracy"], 4))]
    rows += [(f"test accuracy — {c}", round(cs[c]["accuracy"], 4), round(test_per[c]["acc"], 4)) for c in CLIENTS]
    comparison = pd.DataFrame(rows, columns=["item", f"centralized ({central['run_id']})", f"federated ({RUN_ID})"])
    comparison.to_csv(RUN_DIR / "comparison_with_centralized.csv", index=False)
    display(comparison.set_index("item"))
    print("Note: differences in image size and training budget between the two runs are listed above; "
          "the test images are identical.")

# %% [markdown]
### 14c. Optional leave-one-dataset-out (LOSO) evaluation (`FED_LOSO=1`)

For each dataset *H*: FedAvg runs with the **other four** clients only. Selection uses only *their* validation splits, and nothing is tuned on *H*. The selected global model (averaged BN statistics) is evaluated on all kept images of *H*, under two restrictions:
- images whose class exists at no training client are excluded (coverage is reported), and logits of untrained classes are masked;
- images with a duplicate copy at a training client are excluded.

This measures generalisation to an unseen data source. It runs 5 extra federations (`loso_rounds` each).

# %%
# ===================== 14c. LOSO =====================
LOSO = None
if RUN_LOSO:
    rows = []
    for held in CLIENTS:
        tr_clients = [c for c in CLIENTS if c != held]
        cfg_l = dict(CONFIG, rounds=CONFIG["loso_rounds"], bn_policy="fedavg")
        seen = sorted(set(kept[(kept.split == "train") & kept.client.isin(tr_clients)].canonical_class))
        ev = kept[kept.client == held]
        ev = ev[~ev.dup_group.isin(set(kept[kept.client.isin(tr_clients)].dup_group))]
        ev_cov = ev[ev.canonical_class.isin(seen)].reset_index(drop=True)
        base = dict(held_out=held, held_out_images=int((kept.client == held).sum()), n_eval=len(ev_cov),
                    coverage=round(len(ev_cov) / max(1, (kept.client == held).sum()), 3),
                    uncovered_classes=", ".join(sorted(set(kept[kept.client == held].canonical_class) - set(seen))) or "-")
        if len(ev_cov) < CONFIG["loso_min_eval_images"]:
            rows.append(dict(base, status="insufficient evaluable images"))
            continue
        if SMOKE_TEST:
            ev_cov = ev_cov.sample(min(len(ev_cov), 24), random_state=0).reset_index(drop=True)
        fr_l = {c: frames[c] for c in tr_clients}
        fr_l[held] = dict(test=ev_cov)
        ld_l = make_client_loaders(fr_l, cfg_l)
        st_l = run_federation(net, tr_clients, cfg_l, ld_l, fr_l, RUN_DIR / "loso" / held, tag=f"loso:{held}", record_per_class=False)
        ck = torch.load(RUN_DIR / "loso" / held / "best_global.pth", map_location="cpu", weights_only=False)
        mask = torch.tensor([c in seen for c in CLASS_NAMES])
        pooled_h, per_h, _ = evaluate_global(net, ck["global_state"], [held], "test", ld_l, fr_l, None, class_mask=mask)
        rows.append(dict(base, status="ok", best_round=ck["round"], val_acc_training_clients=ck["val"]["acc"],
                         held_out_accuracy=per_h[held]["acc"], held_out_macro_f1=per_h[held]["macro_f1"],
                         held_out_family_weighted_accuracy=per_h[held]["family_acc"], minutes=round(st_l["train_seconds"] / 60, 1)))
        log.info(f"[loso:{held}] held-out acc {per_h[held]['acc']:.4f} macroF1 {per_h[held]['macro_f1']:.4f} on {len(ev_cov)} images")
    LOSO = pd.DataFrame(rows)
    LOSO.to_csv(RUN_DIR / "loso_results.csv", index=False)
    display(LOSO.round(4))
else:
    print("LOSO skipped (set FED_LOSO=1 to run it; 5 additional federations).")

# %% [markdown]
## 15. Plots and experiment summary

The plots cover: local training loss per client, global validation loss, training vs. validation accuracy, validation accuracy and macro-F1, per-client validation accuracy, and per-class precision/recall/F1 (test, plus the validation F1 trajectory). The diagnostics cell computes the over- and under-fitting indicators from the logged numbers. It does **not** conclude "no overfitting" from a small accuracy gap alone.

# %%
# ===================== 15a. Training plots =====================
R = rounds_df
fig, ax = plt.subplots(2, 3, figsize=(21, 10))
for c in CLIENTS:
    d = clients_df[clients_df.client == c]
    ax[0, 0].plot(d["round"], d.train_loss, "o-", label=c)
ax[0, 0].set_title("1. Local training loss per client")
ax[0, 1].plot(R["round"], R.val_loss, "o-", color="tab:red")
ax[0, 1].set_title("2. Global validation loss (pooled, plain CE)")
ax[0, 2].plot(R["round"], R.train_acc, "o-", label="local training acc (augmented, sample-weighted mean)")
ax[0, 2].plot(R["round"], R.val_acc, "o-", label="global validation acc (pooled)")
ax[0, 2].set_title("3. Training vs validation accuracy")
ax[1, 0].plot(R["round"], R.val_acc, "o-", label="val accuracy")
ax[1, 0].plot(R["round"], R.val_family_acc, "s--", label="val family-weighted accuracy (selection)")
ax[1, 0].plot(R["round"], R.val_macro_f1, "o-", label="val macro-F1")
ax[1, 0].set_title("4. Validation accuracy and macro-F1")
for c in CLIENTS:
    ax[1, 1].plot(R["round"], R[f"val_acc_{c}"], "o-", label=c)
ax[1, 1].set_title("5. Per-client validation accuracy (global model)")
pv = per_class_val.pivot(index="class_name", columns="round", values="f1").reindex(CLASS_NAMES)
im_ = ax[1, 2].imshow(pv.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
ax[1, 2].set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=7)
ax[1, 2].set_xticks(range(pv.shape[1]), pv.columns, fontsize=7)
ax[1, 2].set_title("6a. Per-class validation F1 per round")
fig.colorbar(im_, ax=ax[1, 2], fraction=0.04)
best_r = FED["best"]["round"]
for a in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1]):
    a.axvline(best_r, color="grey", ls="--", lw=1, label=f"selected round {best_r}")
    a.set_xlabel("communication round")
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
fig.suptitle(f"Federated EfficientNetV2-S (FedAvg, 5 clients){' — SMOKE TEST' if SMOKE_TEST else ''}")
fig.tight_layout()
fig.savefig(RUN_DIR / "training_curves.png", dpi=140)
plt.show()

pc = per_class.sort_values("f1_score")
fig, ax = plt.subplots(figsize=(10, 0.42 * NUM_CLASSES + 1.5))
yy = np.arange(len(pc))
for k_, (col, color) in enumerate([("precision", "tab:blue"), ("recall", "tab:orange"), ("f1_score", "tab:green")]):
    ax.barh(yy + (k_ - 1) * 0.27, pc[col], height=0.27, color=color, label=col)
ax.set_yticks(yy, [f"{c} (n={s}, {k} clients)" for c, s, k in zip(pc.class_name, pc.support, pc.clients_with_class)], fontsize=8)
ax.axvline(0.9, color="grey", ls="--", lw=1)
ax.set_xlim(0, 1)
ax.set_title("6b. Per-class precision / recall / F1 on the pooled test set")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(RUN_DIR / "per_class_performance.png", dpi=140)
plt.show()

fig, ax = plt.subplots(figsize=(9, 4))
xx = np.arange(len(CLIENTS))
ax.bar(xx - 0.2, client_results.val_accuracy, 0.4, label="validation")
ax.bar(xx + 0.2, client_results.accuracy, 0.4, label="test")
for i_, (a_, n_) in enumerate(zip(client_results.accuracy, client_results.n_test)):
    ax.text(i_ + 0.2, a_ + 0.01, f"{a_:.3f}\nn={n_}", ha="center", fontsize=7)
ax.axhline(test_metrics["pooled_accuracy"], color="grey", ls="--", lw=1, label="pooled test accuracy")
ax.set_xticks(xx, CLIENTS)
ax.set_ylim(0, 1.12)
ax.set_title("Selected global model: accuracy per client")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(RUN_DIR / "client_performance.png", dpi=140)
plt.show()

# %%
# ===================== 15b. Fit diagnostics (computed from the logs) =====================
ft = R[R.stage == "finetune"]
diag = []
if len(ft) >= 2:
    b = int(R.loc[R.val_family_acc.idxmax(), "round"])
    after = ft[ft["round"] > b]
    diag.append(("final local training acc vs selected-round val acc", f"{ft.train_acc.iat[-1]:.4f} vs {val_pooled['acc']:.4f}"))
    diag.append(("val loss: min / at selected round / last", f"{R.val_loss.min():.4f} / {R.loc[R['round'] == best_r, 'val_loss'].iat[0]:.4f} / {R.val_loss.iat[-1]:.4f}"))
    diag.append(("val loss rose after its minimum while train loss fell (overfitting signal)",
                 bool(R.val_loss.iat[-1] > R.val_loss.min() + 0.05 and R.train_loss.iat[-1] < R.loc[R.val_loss.idxmin(), "train_loss"])))
    diag.append(("rounds after the best round", len(after)))
    diag.append(("selected round is the last round (more rounds might still help)", best_r == int(R["round"].iat[-1])))
    diag.append(("low train AND low val accuracy (< 0.8): underfitting signal", bool(ft.train_acc.iat[-1] < 0.8 and ft.val_acc.iat[-1] < 0.8)))
diag.append(("test vs validation accuracy (selected model)", f"{test_metrics['pooled_accuracy']:.4f} vs {val_pooled['acc']:.4f}"))
diag.append(("weakest test classes (F1)", ", ".join(f"{r.class_name} {r.f1_score:.2f}" for r in per_class.nsmallest(3, "f1_score").itertuples())))
diag.append(("weakest client (test acc)", f"{client_results.loc[client_results.accuracy.idxmin(), 'client']} "
             f"{client_results.accuracy.min():.4f}"))
display(pd.DataFrame(diag, columns=["diagnostic", "value"]).set_index("diagnostic"))

# %%
# ===================== 15c. Summary + saved results =====================
target = CONFIG["target_test_acc"]
met = bool(test_metrics["pooled_accuracy"] >= target)
summary = [("Clients", ", ".join(CLIENTS)), ("Canonical classes (global label space)", NUM_CLASSES),
           ("Train / val / test images (all clients)", " / ".join(str(sum(len(frames[c][s]) for c in CLIENTS)) for s in ("train", "val", "test"))),
           ("Rounds run / selected round", f"{len(R)} / {best_r}"), ("Early stopped", FED["stopped_early"]),
           ("Selection metric (validation)", CONFIG["selection_metric"]),
           ("Validation accuracy (selected)", round(val_pooled["acc"], 4)),
           ("TEST pooled accuracy (95% CI)", f"{test_metrics['pooled_accuracy']:.4f} {TEST_CI}"),
           ("TEST family-weighted accuracy", round(test_metrics["pooled_family_weighted_accuracy"], 4)),
           ("TEST macro-F1 / weighted-F1", f"{test_metrics['macro_f1']:.4f} / {test_metrics['weighted_f1']:.4f}"),
           ("TEST mean of client accuracies", round(test_metrics["mean_client_accuracy"], 4))]
summary += [(f"TEST accuracy / macro-F1 — {r.client} (n={r.n_test})", f"{r.accuracy:.4f} / {r.macro_f1:.4f}") for r in client_results.itertuples()]
summary += [("Training time (min)", round(FED["train_seconds"] / 60, 1)), ("Batch size / image size", f"{CONFIG['batch_size']} / {CONFIG['img_size']}"),
            (f"Pooled test accuracy >= {target:.0%}?", "YES" if met else "NO")]
summary_df = pd.DataFrame(summary, columns=["item", "value"])
if SMOKE_TEST:
    summary_df.loc[len(summary_df)] = ("WARNING", "SMOKE TEST: tiny subsets, 2 rounds; NOT results")
display(summary_df.set_index("item"))

results = dict(experiment="federated_efficientnetv2_s_five_clients", algorithm="FedAvg", run_id=RUN_ID, run_dir=str(RUN_DIR),
               smoke_test=SMOKE_TEST, created_at=datetime.now().isoformat(timespec="seconds"), clients=CLIENTS,
               class_names=CLASS_NAMES, split_fingerprint=SPLIT_FINGERPRINT, config=json.loads(json.dumps(CONFIG, default=str)),
               selected_round=best_r, rounds_run=len(R), stopped_early=FED["stopped_early"],
               validation=dict(pooled=val_pooled, per_client=val_per), test=dict(test_metrics, ci95=TEST_CI, per_client=test_per),
               per_class={r.class_name: dict(precision=r.precision, recall=r.recall, f1=r.f1_score, support=int(r.support))
                          for r in per_class.itertuples()},
               confusion_matrix=cm.tolist(), comparison_with_centralized=comparison.to_dict("records"),
               loso=None if LOSO is None else LOSO.to_dict("records"), train_minutes=round(FED["train_seconds"] / 60, 2),
               test_seconds=round(test_seconds, 1), target=dict(test_accuracy=target, met=met),
               note="Checkpoint chosen on pooled validation (" + CONFIG["selection_metric"] + "); test evaluated once."
                    + (" SMOKE TEST — not a valid result." if SMOKE_TEST else ""))
(RUN_DIR / "results.json").write_text(json.dumps(results, indent=2, default=float))
idx_path = EXP_ROOT / ("_smoke" if SMOKE_TEST else "") / "runs_index.csv"
row = dict(run_id=RUN_ID, smoke=SMOKE_TEST, bn_policy=CONFIG["bn_policy"], img_size=CONFIG["img_size"], batch_size=CONFIG["batch_size"],
           rounds_run=len(R), selected_round=best_r, val_acc=val_pooled["acc"], test_pooled_acc=test_metrics["pooled_accuracy"],
           test_macro_f1=test_metrics["macro_f1"], test_mean_client_acc=test_metrics["mean_client_accuracy"],
           train_minutes=round(FED["train_seconds"] / 60, 1), target_90_met=met, split_sha256=SPLIT_SHA256)
idx_df = pd.concat([pd.read_csv(idx_path), pd.DataFrame([row])]) if idx_path.exists() else pd.DataFrame([row])
idx_df.to_csv(idx_path, index=False)
expected = ["best_global.pth", "final_global.pth", "last_round.pth", "config.json", "class_mapping.csv", "client_split_manifest.csv",
            "split_fingerprint.json", "round_history.csv", "client_training_history.csv", "per_class_val_history.csv",
            "test_predictions.csv", "client_test_results.csv", "classification_report.csv", "results.json", "confusion_matrix.png",
            "training_curves.png", "per_class_performance.png", "client_performance.png", "experiment_log.txt"]
missing = [f for f in expected if not (RUN_DIR / f).exists()]
print(f"Run folder {RUN_DIR}: {len(expected) - len(missing)}/{len(expected)} artifacts" + (f"; missing {missing}" if missing else ""))
log.info(f"90% target {'MET' if met else 'NOT met'} (pooled test accuracy {100 * test_metrics['pooled_accuracy']:.2f}%)")
for h_ in list(log.handlers):
    h_.close()
    log.removeHandler(h_)

# %% [markdown]
## 16. Reproducibility and limitations

**Reproducibility.** Seed 42 (Python, NumPy, PyTorch; per-client data-order generators). Frozen split fingerprinted (`split_fingerprint.json`), configuration and environment in `config.json`, every round in `round_history.csv` / `client_training_history.csv`, resumable `last_round.pth`. GPU kernels are not bitwise deterministic, so reruns can differ slightly.

**Limitations.**
- *Simulation:* clients run sequentially on one machine. There is no network, no client dropout and no secure aggregation, and privacy is not formally analysed. Clients compute class and family weights from their own data only.
- *Shared split with the centralized study:* the per-client split comes from the combined-dataset work, whose test results (centralized v1/v2) have been seen. No federated hyperparameter was tuned on test, but the test images are not unseen at the project level.
- *Label shift:* 10 of 19 classes exist at only one client. FedAvg must learn them from that client's updates alone, and other clients only push their logits down.
- *Cross-dataset copies:* `philippines` contains copies of `sethy` and `paddy_doctor` images. They stay at both clients but always in the same split. LOSO removes them from the held-out evaluation.
- *Single run, single seed;* no confidence over seeds. The bootstrap interval covers test sampling only.
- *BatchNorm:* the default policy averages running statistics across very different domains. `local_stats` is available as a pre-specified alternative and must be reported as a separate run, not chosen on test.
