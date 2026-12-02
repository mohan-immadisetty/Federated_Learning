# %% [markdown]
# FedAvg with Masked Local Loss: EfficientNetV2-S on five rice-disease clients

A **new, separate experiment**. It reads the frozen data split and the previous FedAvg run, but never modifies them. Every output goes to `D:\rice\outputs\fedavg_masked_local_loss_efficientnetv2_s\`.

| | |
|---|---|
| Clients | `bd_rice8`, `paddy_doctor`, `philippines`, `riceleafbd`, `sethy`. One dataset is one client, and data is never merged or pooled for training. |
| Model | torchvision EfficientNetV2-S, ImageNet-1k weights, one shared 19-way classifier |
| Server | sample-count-weighted FedAvg (unchanged from the previous run) |
| Intervention | **masked local cross-entropy**: each client's softmax and loss are restricted to the classes present in its own training split |
| Ablation | Arm A = standard local CE · Arm B = masked local CE. Same split, initialization, data order, optimizer, schedule and evaluation. |

**Run modes** (environment variables, all optional):
- `FMLL_SMOKE=1`: tiny subsets, 2 rounds, both arms. Checks execution only; the numbers are meaningless and go to `_smoke/`.
- `FMLL_EXPERIMENT=<id>`: continue an existing experiment. Finished arms are loaded, unfinished ones resume from `last_round.pth`.
- `FMLL_SEEDS=42,43,44`: several seeds, reported as mean ± sd.
- `FMLL_ARMS=A_standard_ce`: train only some arms in this session.
- `FMLL_PROFILE=fast`: a smaller budget (12 rounds, 1 local epoch), identical for both arms.

# %% [markdown]
## 1. Research objective and motivation

**Objective.** Test whether *masked local loss* improves a five-client FedAvg EfficientNetV2-S. The target is a global test accuracy of at least 90%, together with better minority-class recall, macro-F1, generalization and training stability. Success is not assumed, and the 90% target is a research goal, not a promise.

**Why this intervention.** The label spaces of the clients overlap only partly: 10 of the 19 classes exist at a single client. Under ordinary softmax cross-entropy, every training image at a client pushes **down** the logits of all classes that client never sees. For a class held only by `bd_rice8` (sample weight ≈ 9%), the other clients (≈ 91% of the FedAvg weight) therefore send a consistent *suppressive* signal on that class's output. Masking removes the absent classes from each client's softmax. A client then no longer argues against classes it cannot observe.

**Prior work: this is not a new algorithm.** Restricting or down-weighting the logits of locally absent classes is an established family of techniques for label-skewed FL:
- FedAwS (Yu et al., ICML 2020): the extreme one-class-per-client case.
- FedRS (Li & Zhan, KDD 2021): restricted softmax that scales absent-class logits; masking corresponds to the scaling factor α = 0.
- FedLC (Zhang et al., ICML 2022): logit calibration.
- FedVLS (Guo et al., AAAI 2025): vacant classes.

This project's own DINOv2 study already used class-masked CE inside FedSLA-Lite, and its FedLC baseline (mask + calibration) did **not** beat FedAvg on seen clients (`rice_handoff/results/summary/seen_*.csv`). This notebook contributes a careful, controlled **evaluation** of plain masking on a fine-tuned CNN in a real multi-dataset federation. It claims no new method.

**Pre-registered primary comparison** (fixed before any result of this notebook exists): Arm B vs Arm A on the pooled test set. Endpoints are accuracy and macro-F1, with a paired duplicate-family bootstrap 95% CI for the difference. Secondary endpoints: per-class recall, the number of classes never predicted, per-client accuracy, and convergence.

# %% [markdown]
## Setup

The next cell only checks paths and reads the environment variables. Change `PROJECT_ROOT` (or set `RICE_ROOT`) on another machine. Nothing else in the notebook is machine-specific.

# %%
# ===================== Setup: paths and run mode =====================
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("RICE_ROOT", r"D:\rice"))
DATA_ROOT = PROJECT_ROOT / "data"                                             # originals, READ-ONLY
CLIENTS = ["bd_rice8", "paddy_doctor", "philippines", "riceleafbd", "sethy"]   # one federated client per dataset
SPLIT_DIR = PROJECT_ROOT / "splits" / "combined_rice_datasets"                # frozen manifest/split, READ-ONLY
CACHE_DIR = PROJECT_ROOT / "cache" / "combined_rice_datasets" / "max384_q95"  # derived resized images (shared, md5-named)
PREV_FED_ROOT = PROJECT_ROOT / "outputs" / "federated_efficientnetv2_s"       # previous FedAvg experiment, READ-ONLY
CENTRAL_V2_RUNS = PROJECT_ROOT / "outputs" / "combined_rice_datasets" / "efficientnetv2_s_v2" / "runs"   # READ-ONLY
EXP_ROOT = PROJECT_ROOT / "outputs" / "fedavg_masked_local_loss_efficientnetv2_s"                      # NEW, this notebook only

SMOKE_TEST = os.environ.get("FMLL_SMOKE", "0") == "1"
EXPERIMENT_ID = os.environ.get("FMLL_EXPERIMENT", "").strip()
PROFILE = os.environ.get("FMLL_PROFILE", "standard").strip()
SEEDS = [int(s) for s in os.environ.get("FMLL_SEEDS", "42").split(",") if s.strip()]
ARMS = {"A_standard_ce": "standard", "B_masked_ce": "masked"}                 # arm name -> local loss
RUN_ARMS = [a.strip() for a in os.environ.get("FMLL_ARMS", ",".join(ARMS)).split(",") if a.strip()]

problems = [f"missing: {p}" for p in (DATA_ROOT, SPLIT_DIR / "combined_manifest.csv", SPLIT_DIR / "split_meta.json",
                                      SPLIT_DIR / "class_mapping.csv") if not p.exists()]
problems += [f"missing client folder: {DATA_ROOT / c}" for c in CLIENTS if not (DATA_ROOT / c).is_dir()]
problems += [f"unknown arm in FMLL_ARMS: {a} (valid: {list(ARMS)})" for a in RUN_ARMS if a not in ARMS]
if PROFILE not in ("standard", "fast"):
    problems.append(f"FMLL_PROFILE must be 'standard' or 'fast', got {PROFILE!r}")
if not SEEDS:
    problems.append("FMLL_SEEDS is empty")
if problems:
    raise FileNotFoundError("Setup check failed:\n  " + "\n  ".join(problems))
print(f"Project {PROJECT_ROOT} | clients {CLIENTS}\nmode {'SMOKE TEST' if SMOKE_TEST else 'full'} | profile {PROFILE} | "
      f"seeds {SEEDS} | arms this session {RUN_ARMS} | experiment {EXPERIMENT_ID or '(new)'}")

# %% [markdown]
## Configuration

All settings are fixed **before** any result of this notebook exists. Both arms share every value; the only difference is `loss_mode`.

The training recipe is the one from the previous FedAvg run (`outputs/federated_efficientnetv2_s/runs/20261013_185405/config.json`), so Arm A also re-checks that run under the new code. Three deliberate deviations, each applied to **both** arms:

| Change | Reason |
|---|---|
| `head_weight_decay = 0` (classifier excluded from weight decay; backbone keeps 0.01) | AdamW's decoupled decay would shrink the rows of absent classes at every step, even though the mask gives them zero gradient. That would silently re-introduce suppression. With 0, the notebook can *verify* that masked clients leave absent rows bit-for-bit unchanged. |
| Selection metric `val_acc_f1_mean` = ½·(pooled val accuracy + pooled val macro-F1) | The brief requires macro-F1 to count alongside accuracy. The previous run selected on family-weighted accuracy, which ignored rare classes. |
| Loss written explicitly (`local_loss`) instead of `nn.CrossEntropyLoss(weight=…)` | Arms A and B then differ **only** in the mask. Class weights multiply each sample by α_y; label smoothing is uniform over the allowed classes. |

Other choices, all unchanged from the previous run:
- Image size 256 and batch size 8, which suit the 4 GB RTX 2050 (peak ≈ 1 GiB measured).
- Stage A: round 1 trains the head only.
- Stage B: all layers, 2 local epochs per round, AdamW, round-level cosine schedule down to 1%.
- AMP fp16, gradient clipping at 1.0.
- Square-root inverse-frequency class weights from each client's own counts, applied when the client's max/min class ratio is ≥ 2.
- Duplicate-family sample weights; label smoothing 0.1.
- Early stopping after 6 rounds without improvement.

**Class weighting vs. masking (no double correction).** The two address *different* imbalances:
- Class weighting rebalances classes **inside** one client's label space.
- Masking stops clients from suppressing classes **outside** their label space.

Neither re-weights the same quantity. They are kept as in the previous run so that the only change is the mask. A weighting-off ablation is listed as follow-up work, not mixed into this comparison.

**Validation-driven LR reduction** (`lr_plateau`) is implemented but **off** by default. When enabled, it halves the LR after 3 Stage-B rounds without improvement, on top of the cosine schedule. It would make each arm's LR depend on its own validation trajectory, adding a second difference between the arms.

# %%
# ===================== Configuration =====================
CONFIG = dict(
    algorithm="FedAvg", aggregation_weighting="number of local training images", participation_fraction=1.0,
    img_size=256, batch_size=8, min_batch_size=2, max_oom_retries=2,
    rounds=20, max_rounds=30,
    warmup_rounds=1, warmup_local_epochs=1,      # Stage A: head only
    local_epochs=2,                              # Stage B: local epochs per client per round
    head_lr=1e-3, backbone_lr=1e-4, finetune_head_lr=5e-4, weight_decay=0.01, head_weight_decay=0.0, min_lr_ratio=0.01,
    lr_plateau=dict(enabled=False, patience=3, factor=0.5),
    label_smoothing=0.1, class_weighting="auto", class_weight_ratio=2.0, class_weight_power=0.5,
    family_weight_power=0.5, grad_clip_norm=1.0, use_amp=True,
    min_classes_for_masked_loss=2,               # a client with fewer local classes would get no learning signal
    bn_policy="fedavg",                          # BN running mean/var averaged like parameters
    selection_metric="val_acc_f1_mean",          # PREDEFINED: 0.5 * (pooled val acc + pooled val macro-F1)
    patience=6, min_delta=1e-4,
    train_probe_per_client=200,                  # fixed training subset, evaluated without augmentation, for the true gap
    aug=dict(rrc_scale=(0.6, 1.0), rotation=15, brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02,
             blur_p=0.1, erasing_p=0.15),
    num_workers=0 if os.name == "nt" else 4, loader_threads=6, prefetch_batches=4,
    cache_max_side=384, cache_jpeg_quality=95,
    full_decode_check=True,                      # decode every original + verify md5 against the manifest
    near_dup_reaudit=True, near_dup_hamming=4, near_dup_thumb_mae=3.0,
    leakage_policy="report",                     # "report" (exclude flagged val/test images from evaluation) | "stop"
    gpu_min_expected_img_s=25, bootstrap_iters=2000, min_test_images_per_client=30, target_test_acc=0.90,
)
if PROFILE == "fast":
    CONFIG.update(rounds=12, local_epochs=1, patience=4)
if SMOKE_TEST:
    CONFIG.update(rounds=2, local_epochs=1, bootstrap_iters=200, decode_check_sample=300, train_probe_per_client=12,
                  smoke_samples=dict(train=24, val=12, test=12))
# settings that may differ between sessions of the same experiment without changing results
SESSION_ONLY_KEYS = {"num_workers", "loader_threads", "prefetch_batches", "full_decode_check", "near_dup_reaudit"}
assert CONFIG["rounds"] <= CONFIG["max_rounds"], "rounds exceeds the configured maximum"
assert 0 < CONFIG["participation_fraction"] <= 1
assert CONFIG["leakage_policy"] in ("stop", "report")
print({k: CONFIG[k] for k in ("rounds", "local_epochs", "img_size", "batch_size", "selection_metric", "head_weight_decay")})

# %%
# ===================== Imports, seeds, hardware, experiment folder =====================
import copy, hashlib, io, json, logging, math, platform, queue, random, subprocess, sys, threading, time, warnings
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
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
pd.set_option("display.max_rows", 120)
warnings.filterwarnings("ignore", message=r"Detected call of `lr_scheduler.step\(\)` before `optimizer.step\(\)`")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEEDS[0])
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = bool(CONFIG["use_amp"] and DEVICE.type == "cuda")
WEIGHTS = EfficientNet_V2_S_Weights.IMAGENET1K_V1
MEAN, STD = list(WEIGHTS.transforms().mean), list(WEIGHTS.transforms().std)
NEG_LOGIT = -1e9            # finite "minus infinity" for masked logits (always applied in float32, never fp16)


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
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with autocast():
            loss = F.cross_entropy(m(x), y)
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
    torch.cuda.synchronize()
    rate = (steps - 10) * bs / (time.perf_counter() - t0)
    del m, opt, x, y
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
    print("WARNING: no CUDA GPU. Training falls back to the CPU and will be extremely slow.")
elif ENV.get("selftest_train_img_s") and ENV["selftest_train_img_s"] < CONFIG["gpu_min_expected_img_s"]:
    print(f"WARNING: GPU self-test {ENV['selftest_train_img_s']} img/s is low. Plug in the laptop, choose Windows power mode "
          "'Best performance' and close other GPU programs before a long run.")

# --- experiment folder: new per experiment, or an existing one when continuing ---
EXP_BASE = EXP_ROOT / ("_smoke" if SMOKE_TEST else "") / "experiments"
if EXPERIMENT_ID:
    EXP_DIR = EXP_BASE / EXPERIMENT_ID
    if not (EXP_DIR / "experiment_config.json").exists():
        raise FileNotFoundError(f"FMLL_EXPERIMENT={EXPERIMENT_ID}: no experiment_config.json in {EXP_DIR}")
else:
    EXPERIMENT_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
    EXP_DIR = EXP_BASE / EXPERIMENT_ID
EXP_DIR.mkdir(parents=True, exist_ok=True)
assert PREV_FED_ROOT.resolve() not in EXP_DIR.resolve().parents, "experiment folder must not be inside the previous run"

log = logging.getLogger("fedavg_masked")
log.setLevel(logging.INFO)
log.propagate = False
for h in list(log.handlers):
    log.removeHandler(h)
    h.close()
_fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
for h in (logging.FileHandler(EXP_DIR / "experiment_log.txt", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
    h.setFormatter(_fmt)
    log.addHandler(h)
log.info(f"Experiment {EXPERIMENT_ID} -> {EXP_DIR}{' (SMOKE TEST)' if SMOKE_TEST else ''} | session arms {RUN_ARMS} | seeds {SEEDS}")
log.info(f"Environment: {json.dumps(ENV)}")

# %% [markdown]
## 2. Limitations of the previous FedAvg experiment

The next cell **re-measures** each reported shortcoming from the previous run's saved files (read-only). It picks the latest full run of `outputs/federated_efficientnetv2_s/` on the same split. No number below is typed in by hand. If the files are missing, the cell says so and the section is skipped.

# %%
# ===================== 2. Previous-run analysis (read-only) =====================
def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


meta = json.loads((SPLIT_DIR / "split_meta.json").read_text())
MANIFEST_PATH = SPLIT_DIR / "combined_manifest.csv"
SPLIT_SHA256 = file_sha256(MANIFEST_PATH)
CLASS_NAMES = list(meta["class_names"])
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

PREV_RUN_DIR, PREV = None, None
idx_prev = PREV_FED_ROOT / "runs_index.csv"
if idx_prev.exists():
    ri = pd.read_csv(idx_prev)
    ri = ri[(ri.smoke.astype(str) == "False") & (ri.split_sha256 == SPLIT_SHA256)]
    for rid in ri.run_id.astype(str).tolist()[::-1]:
        d = PREV_FED_ROOT / "runs" / rid
        need = ["round_history.csv", "client_training_history.csv", "test_predictions.csv", "client_split_manifest.csv",
                "classification_report.csv", "results.json"]
        if all((d / f).exists() for f in need):
            PREV_RUN_DIR = d
            break
if PREV_RUN_DIR is None:
    print("No complete previous FedAvg run on this split was found; section 2 is skipped.")
else:
    pr_rounds = pd.read_csv(PREV_RUN_DIR / "round_history.csv")
    pr_clients = pd.read_csv(PREV_RUN_DIR / "client_training_history.csv")
    pr_test = pd.read_csv(PREV_RUN_DIR / "test_predictions.csv")
    pr_man = pd.read_csv(PREV_RUN_DIR / "client_split_manifest.csv")
    pr_res = json.loads((PREV_RUN_DIR / "results.json").read_text())
    tr_space = pr_man[pr_man.split == "train"].groupby("client").canonical_class.apply(set).to_dict()
    never = sorted(set(pr_test.canonical_class) - set(pr_test.predicted_class))
    err = pr_test[~pr_test.correct.astype(bool)]
    oos = ~np.array([p in tr_space[c] for p, c in zip(err.predicted_class, err.client)])
    drop = np.where(np.diff(pr_rounds.val_acc.to_numpy()) < 0)[0]
    r_peak = int(pr_rounds["round"].iat[drop[0]]) if len(drop) else None
    w_prev = pr_rounds.agg_weights.iat[0]
    w_prev = json.loads(w_prev) if isinstance(w_prev, str) else {}
    last5 = pr_clients[pr_clients["round"] > pr_clients["round"].max() - 5]
    trend = last5.groupby("client").train_loss.agg(lambda s: s.iat[-1] - s.iat[0])
    sel = int(pr_res["selected_round"])
    rows = [
        ("O1", "V", "classes never predicted on test", f"{len(never)} of {NUM_CLASSES}: {', '.join(never)}"),
        ("O2", "V", "test macro-F1 / pooled accuracy (selected round %d)" % sel,
         f"{pr_res['test']['macro_f1']:.4f} / {pr_res['test']['pooled_accuracy']:.4f}"),
        ("O3", "V", "val macro-F1 range over rounds", f"{pr_rounds.val_macro_f1.min():.4f} - {pr_rounds.val_macro_f1.max():.4f}"),
        ("O4", "V", "first val-accuracy drop", "none" if r_peak is None else
         f"round {r_peak}: {pr_rounds.val_acc.iat[drop[0]]:.4f} -> round {r_peak + 1}: {pr_rounds.val_acc.iat[drop[0] + 1]:.4f}"),
        ("O5", "V", "local training acc (augmented, pre-aggregation) at that round / max",
         f"{pr_rounds.train_acc.iat[drop[0] + 1] if len(drop) else float('nan'):.4f} / {pr_rounds.train_acc.max():.4f}"),
        ("O6", "V", "FedAvg weight of paddy_doctor + sethy", f"{w_prev.get('paddy_doctor', 0) + w_prev.get('sethy', 0):.3f}"),
        ("O7", "V", "per-client test accuracy", ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in pr_res["test"]["per_client"].items())
         if "accuracy" in next(iter(pr_res["test"]["per_client"].values())) else
         ", ".join(f"{k} {v['acc']:.3f}" for k, v in pr_res["test"]["per_client"].items())),
        ("O8", "V", "test errors predicting a class ABSENT from the image's own client",
         f"{int(oos.sum())} / {len(err)} errors ({oos.mean():.1%})"),
        ("O9", "V", "change of local training loss over the last 5 rounds (+ = worse)",
         ", ".join(f"{k} {v:+.3f}" for k, v in trend.items())),
    ]
    PREV = pd.DataFrame(rows, columns=["id", "type", "observation", "value (re-measured from files)"]).set_index("id")
    print(f"Previous run: {PREV_RUN_DIR}")
    display(PREV)
    PREV.to_csv(EXP_DIR / "previous_run_observations.csv")

# %% [markdown]
**Interpretation.** In the table above, *V* marks a fact measured from the files. The table below separates those facts from *hypotheses*, which this notebook tests.

| # | Shortcoming (verified: rows O1–O9) | Likely cause (**hypothesis**) | Effect | How this design responds |
|---|---|---|---|---|
| 1 | 8 classes never predicted (O1). All of them exist at ≤ 2 clients, and 6 at `philippines` only. | Every client with no image of class *c* pushes logit *c* down at every step. For single-client classes, these suppressive updates carry most of the FedAvg weight. | Rare-class recall is 0, and macro-F1 is ≈ 0.48 although accuracy is 86% (O2). | **Masked loss**: an absent class receives exactly zero gradient at that client. The notebook checks this bit-for-bit. Head-bias trajectories (section 7) show directly whether suppression disappears. |
| 2 | Macro-F1 stays low in every round (O3). | Same as 1. Selection on family-weighted accuracy also ignored macro-F1. | The checkpoint is chosen for majority classes. | Predefined selection on ½(acc + macro-F1); zero-prediction classes are tracked per round. |
| 3 | Val accuracy dips at round 7 and then creeps up slowly (O4). | Client drift: 2 local epochs on very different label sets, so averaged updates partly cancel. **Not** classic overfitting (val loss keeps falling). | The val curve is noisy, and selection is sensitive to the round. | Unchanged in this experiment, to isolate the mask. A *train-probe* (fixed training subset, no augmentation) now measures the real generalization gap. |
| 4 | Local train acc 93% vs val 81% (O5). | The two numbers are not comparable: local accuracy is measured with augmentation on a locally adapted model before aggregation. Part of the gap is client drift. | The overfitting diagnosis is unreliable. | The train-probe accuracy of the **global** model is compared with its val accuracy. |
| 5 | paddy_doctor + sethy carry ≈ 74% of the aggregation weight (O6). | Sample-count weighting. | The global model fits their label space; the small clients reach only 47–77% (O7). | Kept, as requested: it is the primary rule. Masking reduces their *suppressive* influence on other clients' classes without changing the weights. Client re-weighting is a separate future ablation. |
| 6 | 31% of errors predict a class the image's client does not have (O8). | Cross-client label-space confusion under non-IID label shift. | It mostly hurts riceleafbd, bd_rice8 and philippines. | Reported for both arms. A *client-aware inference* diagnostic (restricting predictions to the client's label space) measures how much error this explains. It is a diagnostic, not the headline metric. |
| 7 | Small clients' local loss *rises* in the last rounds (O9). | As the learning rate decays, clients can no longer locally "repair" a global model that fits them poorly, which exposes the aggregation conflict. | Late rounds bring nothing to bd_rice8 or philippines. | Tracked per client in both arms. If masking reduces the conflict, this rise should shrink. |

**A limitation masking introduces.** With masking, nothing at client *k* teaches the model that "this image is **not** class *c*" for an absent class *c*. For example, nothing stops a paddy_doctor-style image from scoring high on `leaf_scald`. Rows of single-client classes are trained by one client and then diluted by FedAvg, since the other clients return them unchanged. Masking can therefore *raise* false positives for rare classes (precision falls while recall rises), or simply leave those outputs weakly trained. The ablation reports precision and recall separately so that this can be seen.

# %% [markdown]
## 3. Dataset audit and client distributions

### 3a. Discovery and verification against the frozen split
Each client folder is re-scanned. Every file on disk must appear in the frozen manifest, and every manifest entry must exist on disk; the manifest checksum must match `split_meta.json`. With `full_decode_check`, every original image is read, its md5 is compared with the manifest, and it is fully decoded. Nothing is written to the data folders.

# %%
# ===================== 3a. Discovery + verification =====================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def scan_client(client):
    root = DATA_ROOT / client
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


client_folders, disk_rows = {}, []
for c in CLIENTS:
    client_folders[c], rows = scan_client(c)
    disk_rows += rows
disk = pd.DataFrame(disk_rows)
display(pd.DataFrame([dict(client=c, path=str(DATA_ROOT / c), class_folders=len(client_folders[c]),
                           image_files=int((disk.client == c).sum())) for c in CLIENTS]).set_index("client"))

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

# %% [markdown]
### 3b. Global class mapping (19 classes)
The verified mapping (`class_mapping.csv`) is used unchanged, and its checksum must equal the one stored with the split. Every client folder must map exactly once, with status `verified_merge` or `verified_single_source`. Labels are mapped **once, globally**: no client ever remaps its labels on its own. Every client and every arm uses the same `CLASS_TO_IDX`.

# %%
# ===================== 3b. Mapping + label space =====================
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
if sorted(set(mapping.canonical_class)) != sorted(CLASS_NAMES) or NUM_CLASSES != 19:
    raise RuntimeError(f"Canonical classes in the mapping differ from split_meta.json ({NUM_CLASSES} classes)")
# the manifest's integer labels must agree with the global index (no per-client remapping anywhere)
lab_chk = manifest[manifest.split != "excluded"]
bad_lab = lab_chk[lab_chk.label.astype(int) != lab_chk.canonical_class.map(CLASS_TO_IDX)]
if len(bad_lab):
    raise RuntimeError(f"{len(bad_lab)} manifest rows have a label index that disagrees with the global mapping")
mapping.to_csv(EXP_DIR / "class_mapping.csv", index=False)
display(mapping.groupby("canonical_class").agg(folders=("original_class", lambda s: ", ".join(sorted(set(s)))),
                                                clients=("original_dataset", lambda s: ", ".join(sorted(set(s)))))
        .reindex(CLASS_NAMES))
log.info(f"Label space: {NUM_CLASSES} classes; mapping sha256 {MAPPING_SHA256[:12]}; manifest sha256 {SPLIT_SHA256[:12]}")

# %% [markdown]
### 3c. Partitions and leakage checks
The established per-client 70/15/15 split is reused unchanged. It was stratified by class × client and grouped by duplicate family; the families were computed **across all five datasets** with md5 plus a flip/rotation-aware dHash. The checks below must hold, otherwise the notebook stops:
1. Every kept image path and every md5 is unique: no exact copy remains.
2. No duplicate family crosses train/val/test.
3. Families that span two clients (philippines re-uses some sethy and paddy_doctor images) lie in the *same* split at both clients. A test image therefore never has a training copy at any client.

Then an **independent near-duplicate re-audit** (3d) checks the split with a different hash. Validation and test sets are never rebalanced.

# %%
# ===================== 3c. Splits + exact-level leakage =====================
kept = manifest[manifest.split != "excluded"].reset_index(drop=True)
excl = pd.crosstab(manifest.client, manifest.exclusion_reason.replace("", "kept")).reindex(CLIENTS)
excl.loc["TOTAL"] = excl.sum()
display(excl)
assert set(kept.split) == {"train", "val", "test"}, f"unexpected split values {set(kept.split)}"
assert kept.md5.is_unique and kept.image_path.is_unique, "an exact duplicate survived cleaning"
assert (kept.groupby("dup_group").split.nunique() == 1).all(), "a duplicate family crosses train/val/test (leakage)"
xs = kept[kept.cross_source_group.astype(str) == "True"]
assert (xs.groupby("dup_group").split.nunique() == 1).all(), "a cross-client family is split differently at two clients"
print(f"OK: {len(kept)} unique images; {kept.dup_group.nunique()} families, none crossing splits; "
      f"{xs.dup_group.nunique()} cross-client families ({len(xs)} images), each within one split.")

split_tbl = pd.crosstab(kept.client, kept.split).reindex(index=CLIENTS, columns=["train", "val", "test"])
split_tbl["total"] = split_tbl.sum(axis=1)
for s in ("train", "val", "test"):
    split_tbl[f"{s}_%"] = (100 * split_tbl[s] / split_tbl.total).round(1)
display(split_tbl)

# %% [markdown]
### 3d. Independent near-duplicate re-audit (train vs. val/test, val vs. test)
This check deliberately uses a *different* detector from the one that built the split. For each cached image it computes a 64-bit dHash under all 8 flips and rotations, plus a 16×16 RGB thumbnail:
- **Candidate pair:** Hamming distance ≤ `near_dup_hamming`, between a val/test image (any of its 8 orientations) and a training image.
- **Confirmed pair:** the aligned thumbnails also differ by MAE ≤ `near_dup_thumb_mae` (on a 0–255 scale).

**Finding (smoke-test audit, 2026-10-14, before any training result):** the re-audit confirmed **1,723 cross-partition pairs involving 444 val/test images** (sethy 243, paddy_doctor 143, bd_rice8 32, philippines 25, riceleafbd 1). 99.8% of the pairs share a class. Visual inspection of a sample showed true near-copies that the original 256-bit dHash missed: the same field scene shifted by a few pixels, the same leaf rotated (philippines vs. sethy), and some crops of one photo. A few Hamming-4 pairs may be look-alikes rather than copies, so the exclusion is conservative.

**Decision (made from the audit, not from any model result):** `leakage_policy="report"`.
- Training splits are unchanged, so the established protocol and the comparability of training are preserved.
- The flagged val/test images are **excluded from all evaluation in both arms**.
- The test metrics on the *original, unfiltered* test splits are also reported, marked as possibly optimistic, for comparability with the previous run.

The previous run's numbers include these leaked images.

A confirmed pair across partitions would be leakage that the original audit missed. Under `leakage_policy="stop"` such pairs stop the notebook. Under `"report"`, the affected val/test images are listed and **excluded from evaluation in both arms**, and the exclusion is logged. The training data never changes. The fingerprints are cached per manifest checksum.

# %%
# ===================== 3d. Image cache + near-duplicate re-audit =====================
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

DIHEDRAL = [lambda a: a, lambda a: np.rot90(a, 1), lambda a: np.rot90(a, 2), lambda a: np.rot90(a, 3),
            lambda a: np.fliplr(a), lambda a: np.rot90(np.fliplr(a), 1), lambda a: np.rot90(np.fliplr(a), 2),
            lambda a: np.rot90(np.fliplr(a), 3)]


def fingerprint(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        g = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR))
        th = np.asarray(im.resize((16, 16), Image.BILINEAR), dtype=np.uint8)
    hs = []
    for op in DIHEDRAL:
        a = np.asarray(Image.fromarray(np.ascontiguousarray(op(g))).resize((9, 8), Image.BILINEAR), dtype=np.int16)
        hs.append(np.packbits((a[:, 1:] > a[:, :-1]).ravel()).view(">u8")[0])
    return np.array(hs, dtype=np.uint64), th


def load_fingerprints(frame):
    fp_file = EXP_ROOT / "_audit_cache" / f"fingerprints_{SPLIT_SHA256[:16]}.npz"
    if fp_file.exists():
        z = np.load(fp_file, allow_pickle=False)
        if list(z["md5"]) == frame.md5.tolist():
            return z["hashes"], z["thumbs"]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(fingerprint, frame.cache_path))
    hashes, thumbs = np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
    fp_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fp_file, md5=np.array(frame.md5.tolist()), hashes=hashes, thumbs=thumbs)
    print(f"fingerprints of {len(frame)} cached images computed in {time.time() - t0:.0f}s -> {fp_file}")
    return hashes, thumbs


def cross_split_pairs(hashes, thumbs, q_idx, r_idx, ham, mae_thr, block=256):
    """Confirmed near-duplicate pairs (query image in q_idx, reference image in r_idx), any of 8 query orientations."""
    ref_h = hashes[r_idx, 0]
    ref_t = thumbs[r_idx].astype(np.float32)
    found = []
    for s in range(0, len(q_idx), block):
        qb = q_idx[s:s + block]
        for k, op in enumerate(DIHEDRAL):
            d = np.bitwise_count(hashes[qb, k][:, None] ^ ref_h[None, :])
            qi, ri = np.nonzero(d <= ham)
            for a, b in zip(qi, ri):
                qt = np.ascontiguousarray(op(thumbs[qb[a]])).astype(np.float32)
                mae = float(np.abs(qt - ref_t[b]).mean())
                if mae <= mae_thr:
                    found.append((int(qb[a]), int(r_idx[b]), k, int(d[a, b]), round(mae, 2)))
    return found


LEAK_EXCLUDE = set()
if CONFIG["near_dup_reaudit"]:
    H, TH = load_fingerprints(kept)
    pos = {s: np.flatnonzero(kept.split.to_numpy() == s) for s in ("train", "val", "test")}
    pairs = []
    for q, r in (("val", "train"), ("test", "train"), ("test", "val")):
        for qi, ri, k, d, mae in cross_split_pairs(H, TH, pos[q], pos[r], CONFIG["near_dup_hamming"], CONFIG["near_dup_thumb_mae"]):
            pairs.append(dict(query_split=q, ref_split=r, query=kept.image_path.iat[qi], ref=kept.image_path.iat[ri],
                              query_client=kept.client.iat[qi], ref_client=kept.client.iat[ri],
                              query_class=kept.canonical_class.iat[qi], ref_class=kept.canonical_class.iat[ri],
                              orientation=k, hamming=d, thumb_mae=mae))
    leak = pd.DataFrame(pairs)
    leak.to_csv(EXP_DIR / "near_duplicate_reaudit.csv", index=False)
    print(f"Near-duplicate re-audit: {len(leak)} confirmed cross-partition pairs "
          f"(hamming <= {CONFIG['near_dup_hamming']}/64, thumbnail MAE <= {CONFIG['near_dup_thumb_mae']})")
    if len(leak):
        display(leak.groupby(["query_split", "ref_split", "query_client", "ref_client"]).size().rename("pairs").to_frame())
        if CONFIG["leakage_policy"] == "stop":
            raise RuntimeError(f"{len(leak)} cross-partition near-duplicates found (see near_duplicate_reaudit.csv). "
                               "Inspect them; set leakage_policy='report' to exclude the val/test members from "
                               "evaluation in both arms, or rebuild the split.")
        LEAK_EXCLUDE = set(leak["query"])
        log.info(f"leakage_policy=report: {len(LEAK_EXCLUDE)} val/test images excluded from evaluation (both arms)")
else:
    print("Near-duplicate re-audit disabled for this session (it was run when the experiment started).")

# %% [markdown]
### 3e. Samples per class, client and partition; how the label distributions differ

# %%
# ===================== 3e. Class distributions =====================
cnt = pd.crosstab(kept.canonical_class, [kept.client, kept.split]).reindex(index=CLASS_NAMES, fill_value=0)
cnt = cnt.reindex(columns=pd.MultiIndex.from_product([CLIENTS, ["train", "val", "test"]]), fill_value=0)
cnt.to_csv(EXP_DIR / "class_counts_client_partition.csv")
display(cnt)
train_cc = cnt.xs("train", axis=1, level=1)
coverage = (train_cc > 0).sum(axis=1)
# classes present in val/test of a client but absent from its training split cannot be learned locally
gaps = [(c, cl, s, int(cnt.loc[cl, (c, s)])) for c in CLIENTS for cl in CLASS_NAMES for s in ("val", "test")
        if cnt.loc[cl, (c, s)] > 0 and train_cc.loc[cl, c] == 0]
print("Eval classes missing from the same client's training split:", gaps or "none")


def js_div(p, q):
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


pooled_p = train_cc.sum(axis=1).to_numpy(float)
dist = pd.DataFrame([dict(client=c, n_train=int(train_cc[c].sum()), classes_present=int((train_cc[c] > 0).sum()),
                          classes_absent=int((train_cc[c] == 0).sum()),
                          largest_class_share=round(float(train_cc[c].max() / train_cc[c].sum()), 3),
                          max_min_ratio=round(float(train_cc[c][train_cc[c] > 0].max() / train_cc[c][train_cc[c] > 0].min()), 2),
                          js_to_pooled_bits=round(js_div(train_cc[c].to_numpy(float), pooled_p), 3),
                          fedavg_weight=round(float(train_cc[c].sum() / train_cc.values.sum()), 4)) for c in CLIENTS]).set_index("client")
display(dist)
display(pd.DataFrame([[round(js_div(train_cc[a].to_numpy(float), train_cc[b].to_numpy(float)), 3) for b in CLIENTS] for a in CLIENTS],
                     index=CLIENTS, columns=CLIENTS).rename_axis("pairwise JS divergence (bits, train label dists)"))
display(pd.DataFrame(dict(n_clients_with_class=coverage, train_images=train_cc.sum(axis=1),
                          clients=[", ".join(c for c in CLIENTS if train_cc.loc[k, c] > 0) for k in CLASS_NAMES])))

fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw=dict(width_ratios=[1.2, 1]))
im_ = ax[0].imshow(np.log10(train_cc.values + 1), cmap="Greens", aspect="auto")
ax[0].set_xticks(range(len(CLIENTS)), CLIENTS, rotation=25, ha="right")
ax[0].set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=8)
for i in range(NUM_CLASSES):
    for j in range(len(CLIENTS)):
        if train_cc.values[i, j]:
            ax[0].text(j, i, train_cc.values[i, j], ha="center", va="center", fontsize=7)
ax[0].set_title("TRAINING images per client and class (colour = log10). Blank = class masked at that client")
fig.colorbar(im_, ax=ax[0], fraction=0.04)
left = np.zeros(len(CLIENTS))
for s, col in zip(["train", "val", "test"], ["tab:blue", "tab:orange", "tab:green"]):
    ax[1].bar(CLIENTS, split_tbl[s], bottom=left, color=col, label=s)
    left += split_tbl[s].values
ax[1].set_title("Images per client and split")
ax[1].tick_params(axis="x", rotation=25)
ax[1].legend()
fig.tight_layout()
fig.savefig(EXP_DIR / "client_class_distribution.png", dpi=130)
plt.show()

# %% [markdown]
**How the clients differ.** The tables are computed live. In summary:
- `philippines` has the widest label space (14 classes, about 100 images each, several plant-level diseases found nowhere else).
- `riceleafbd` and `sethy` have only 4 classes each. `sethy` consists of close-up lesion patches from a different camera.
- `paddy_doctor` holds about half of all training images in 10 field classes.
- `bd_rice8` contributes 8 classes, including `leaf_scald`, which no other client has.

The JS-divergence table quantifies how far each client's label distribution lies from the others'. This label shift is the condition masking is meant for.

# %% [markdown]
## 4. Masked local loss: mathematics and implementation

Notation: client $k$, global classes $\mathcal{C}=\{0,\dots,18\}$, logits $z\in\mathbb{R}^{19}$ from the **shared** 19-way head.

**Local class set (training labels only).** $S_k=\{c\in\mathcal{C} : n_{k,c}^{\text{train}}>0\}$, where $n_{k,c}^{\text{train}}$ counts client $k$'s *training* images of class $c$. Validation and test labels are never used. The set is computed from the actual training frame (in smoke mode, from the subsample actually trained on).

**Masked logits.** $\tilde z_j = z_j$ if $j\in S_k$, otherwise $\tilde z_j = -10^{9}$, a finite stand-in for $-\infty$. It is applied in float32 after the fp16 forward pass, so $e^{\tilde z_j}$ underflows to exactly 0.

**Masked softmax.** $\tilde p_j = \dfrac{e^{z_j}}{\sum_{l\in S_k} e^{z_l}}$ for $j\in S_k$, and $\tilde p_j = 0$ otherwise. This is exactly a softmax over the client's own classes.

**Per-sample loss with label smoothing** $\varepsilon$, spread uniformly over the *allowed* classes $A$:
$$\ell_i=-\sum_{j\in A} q_{ij}\log \tilde p_{ij},\qquad q_{ij}=(1-\varepsilon)\,\mathbb{1}[j=y_i]+\frac{\varepsilon}{|A|}.$$
Arm A (standard CE) uses $A=\mathcal{C}$ with the unmasked softmax; Arm B (masked CE) uses $A=S_k$. Under masking, smoothing must be restricted to $S_k$, because $\log\tilde p_j$ is undefined ($-\infty$) for $j\notin S_k$.

**Batch loss**, with the client's class weight $\alpha_{y}$ and the duplicate-family weight $\omega_i$:
$$L=\frac{\sum_i \omega_i\,\alpha_{y_i}\,\ell_i}{\sum_i \omega_i\,\alpha_{y_i}}.$$

**Gradient property.** For $j\notin S_k$, $\partial L/\partial z_j = 0$ exactly. The softmax term is $e^{\tilde z_j}/Z = 0$, and `masked_fill` passes no gradient to masked positions. With a fresh AdamW per round (moments start at 0) and zero weight decay on the head, row $j$ of the classifier weight and bias is therefore **bit-for-bit unchanged** after local training. The backbone still receives the full gradient from the client's own classes. Section 9 checks this invariant for every client in every round.

**What the mask does not change.** The architecture keeps one 19-way head, class indices are identical at every client, and inference always uses all 19 classes. The mask exists only inside the local training loss.

**Safety rules** (enforced by `local_loss` and `build_class_mask`):
- a label outside `[0, 19)` → error;
- a target class not in the mask → error (impossible by construction, so it would indicate a bug);
- an empty batch → skipped and counted (a client with no successful step raises an error);
- a client with fewer than `min_classes_for_masked_loss` = 2 local classes → error, because a one-class masked softmax gives zero loss and no learning signal;
- a non-finite loss → error.

No sample is dropped, and no label is remapped.

# %%
# ===================== 4. Masked local loss =====================
def build_class_mask(train_frame, cfg=None, client=""):
    """Boolean mask over the 19 global classes: True where the client's TRAINING split has at least one image."""
    lab = train_frame.canonical_class.map(CLASS_TO_IDX)
    if lab.isna().any():
        raise ValueError(f"{client}: labels outside the global label space: {sorted(set(train_frame.canonical_class[lab.isna()]))}")
    counts = np.bincount(lab.astype(int).to_numpy(), minlength=NUM_CLASSES)
    mask = torch.from_numpy(counts > 0)
    k_min = (cfg or CONFIG)["min_classes_for_masked_loss"]
    if int(mask.sum()) < k_min:
        raise ValueError(f"{client}: only {int(mask.sum())} local classes (< {k_min}); masked loss would carry no signal")
    return mask, counts


def local_loss(logits, y, class_w, sample_w, allowed=None, label_smoothing=0.0):
    """Weighted, label-smoothed cross-entropy over the allowed classes.

    logits (B, C) any float dtype (computed in float32) · y (B,) global indices · class_w (C,) alpha · sample_w (B,) omega
    allowed: None -> ordinary CE over all C classes (Arm A); bool (C,) -> masked CE over the client's classes (Arm B).
    Returns None for an empty batch.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be (B, C), got {tuple(logits.shape)}")
    B, C = logits.shape
    if B == 0:
        return None
    if y.shape != (B,) or y.dtype != torch.long:
        raise ValueError(f"labels must be int64 of shape ({B},), got {y.dtype} {tuple(y.shape)}")
    if int(y.min()) < 0 or int(y.max()) >= C:
        raise ValueError(f"label outside [0, {C}): min {int(y.min())}, max {int(y.max())}")
    z = logits.float()
    if allowed is None:
        allowed = torch.ones(C, dtype=torch.bool, device=z.device)
    else:
        allowed = allowed.to(device=z.device, dtype=torch.bool)
        if allowed.shape != (C,):
            raise ValueError(f"mask must have shape ({C},)")
        if not bool(allowed[y].all()):
            raise ValueError(f"target class outside the client mask: {sorted(set(y[~allowed[y]].tolist()))}")
        z = z.masked_fill(~allowed, NEG_LOGIT)
    logp = F.log_softmax(z, dim=1)
    q = allowed.float().unsqueeze(0).expand(B, C) * (label_smoothing / allowed.sum())
    q = q.scatter_add(1, y[:, None], torch.full((B, 1), 1.0 - label_smoothing, device=z.device))
    per_sample = -(q * logp).sum(dim=1)          # q = 0 on masked classes, so they contribute exactly 0
    w = class_w[y] * sample_w
    denom = w.sum()
    if not bool(denom > 0):
        raise ValueError("sum of sample weights is not positive")
    return (per_sample * w).sum() / denom


# --- TEST ONLY: unit checks on random tensors (nothing saved) ---
_g = torch.Generator().manual_seed(0)
_z = torch.randn(16, NUM_CLASSES, generator=_g) * 3
_S = torch.zeros(NUM_CLASSES, dtype=torch.bool)
_S[[0, 4, 5, 10, 18]] = True
_y = torch.tensor([0, 4, 5, 10, 18] * 3 + [4])
_ones_c, _ones_b = torch.ones(NUM_CLASSES), torch.ones(16)
for eps in (0.0, 0.1):
    a = local_loss(_z, _y, _ones_c, _ones_b, None, eps)          # 1. Arm A == torch cross-entropy
    assert torch.allclose(a, F.cross_entropy(_z, _y, label_smoothing=eps), atol=1e-6)
    remap = {int(c): i for i, c in enumerate(torch.nonzero(_S).flatten())}   # 2. Arm B == CE on the sub-logits
    b = local_loss(_z, _y, _ones_c, _ones_b, _S, eps)
    ref = F.cross_entropy(_z[:, _S], torch.tensor([remap[int(t)] for t in _y]), label_smoothing=eps)
    assert torch.allclose(b, ref, atol=1e-6), (b, ref)
_zz = _z.clone().requires_grad_(True)                          # 3. zero gradient on absent logits, finite elsewhere
local_loss(_zz, _y, torch.rand(NUM_CLASSES, generator=_g) + 0.5, torch.rand(16, generator=_g) + 0.5, _S, 0.1).backward()
assert bool((_zz.grad[:, ~_S] == 0).all()) and bool(torch.isfinite(_zz.grad).all()) and bool(_zz.grad[:, _S].abs().sum() > 0)
_z2 = _z.clone()                                               # 4. loss invariant to absent logits
_z2[:, ~_S] = torch.randn(16, int((~_S).sum()), generator=_g) * 100
assert torch.allclose(local_loss(_z, _y, _ones_c, _ones_b, _S, 0.1), local_loss(_z2, _y, _ones_c, _ones_b, _S, 0.1))
assert torch.isfinite(local_loss(_z.half(), _y, _ones_c, _ones_b, _S, 0.1))   # 5. fp16 logits are safe
for bad_y in (torch.tensor([1] * 16), torch.tensor([19] * 16), torch.tensor([-1] * 16)):   # 6. invalid labels raise
    try:
        local_loss(_z, bad_y, _ones_c, _ones_b, _S, 0.1)
        raise AssertionError("invalid label was accepted")
    except ValueError:
        pass
assert local_loss(_z[:0], _y[:0], _ones_c, _ones_b[:0], _S, 0.1) is None   # 7. empty batch
_lin = nn.Linear(8, NUM_CLASSES)                               # 8. absent head rows unchanged after AdamW (wd=0) steps
_w0, _b0 = _lin.weight.detach().clone(), _lin.bias.detach().clone()
_opt = torch.optim.AdamW(_lin.parameters(), lr=1e-2, weight_decay=0.0)
for _ in range(5):
    _opt.zero_grad()
    local_loss(_lin(torch.randn(16, 8, generator=_g)), _y, _ones_c, _ones_b, _S, 0.1).backward()
    _opt.step()
assert torch.equal(_lin.weight[~_S], _w0[~_S]) and torch.equal(_lin.bias[~_S], _b0[~_S])
assert not torch.equal(_lin.weight[_S], _w0[_S])
print("Masked-loss unit checks passed: equals torch CE (Arm A) and CE on the client's sub-logits (Arm B), zero gradient "
      "and unchanged head rows for absent classes, invariance to absent logits, fp16-safe, invalid/empty batches handled.")
del _z, _zz, _z2, _lin, _opt

# %% [markdown]
## 5. Algorithm workflow and FedAvg aggregation

```
for each seed, for each arm in {A: standard CE, B: masked CE}:
  θ⁰ ← ImageNet EfficientNetV2-S + new 19-way head (head init from the seed → identical for A and B; checked by hash)
  for round r = 1..R:
    P_r ← participating clients (default: all 5 every round, fixed order; a fraction < 1 is sampled with rng(seed, r) → same for both arms)
    for client k in P_r:                                   (sequential simulation, one GPU, no raw data leaves the client)
        θ_k ← θ^{r-1};  data order seeded by (seed, client, round, epoch) → same for both arms
        train E local epochs on client k's TRAINING split with local_loss(mask = S_k if arm B else None)
        return (θ_k, n_k = #training images of k)
    θ^r ← Σ_k w_k θ_k,  w_k = n_k / Σ_j n_j    (float tensors incl. BN running mean/var, float64 accumulation; integer BN counters: max)
    evaluate θ^r on every client's VALIDATION split (+ a fixed training probe); select / early-stop on val_acc_f1_mean
  after all arms and seeds are trained: evaluate each selected θ* ONCE on the test splits
```

Server-side checks, every round:
- every client reports `n_k > 0`, at least one optimizer step, and a non-zero update;
- the weights sum to 1;
- the classifier weight is aggregated a second time independently, and the two results must agree;
- the new global model is a new object and differs from every individual client model, so no local model can silently replace it.

The synthetic self-test below uses TEST ONLY tensors.

# %%
# ===================== 5. Aggregation + participation =====================
def fedavg_aggregate(client_states, n_samples):
    w = np.asarray(n_samples, dtype=np.float64)
    if (w <= 0).any():
        raise ValueError(f"every client must report a positive sample count, got {n_samples}")
    w = w / w.sum()
    if abs(w.sum() - 1.0) > 1e-12:
        raise ValueError("client weights do not sum to 1")
    keys = list(client_states[0])
    for cs in client_states[1:]:
        if list(cs) != keys or any(cs[k].shape != client_states[0][k].shape for k in keys):
            raise ValueError("client models have different architectures / tensor shapes")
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


def select_participants(seed, rnd, cfg):
    if cfg["participation_fraction"] >= 1.0:
        return list(CLIENTS)
    k = max(1, math.ceil(cfg["participation_fraction"] * len(CLIENTS)))
    pick = np.random.default_rng([seed, rnd]).choice(len(CLIENTS), size=k, replace=False)
    return [CLIENTS[i] for i in sorted(pick)]


# --- TEST ONLY: synthetic check of the aggregation rule ---
_tiny = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Flatten(), nn.LazyLinear(2))
_tiny(torch.randn(2, 3, 8, 8))
_gen = torch.Generator().manual_seed(0)
_states = [{n: (torch.randn(v.shape, generator=_gen) if v.is_floating_point() else torch.tensor(10 * (k + 1)))
            for n, v in _tiny.state_dict().items()} for k in range(3)]
_n = [10, 30, 60]
_agg, _w = fedavg_aggregate(_states, _n)
for name in _agg:
    if _agg[name].is_floating_point():
        assert torch.allclose(_agg[name], sum(nk / sum(_n) * s[name] for nk, s in zip(_n, _states)), atol=1e-6), name
        assert all(_agg[name] is not s[name] for s in _states)
assert int(_agg["1.num_batches_tracked"]) == 30 and abs(_w.sum() - 1) < 1e-12 and np.allclose(_w, [0.1, 0.3, 0.6])
try:
    fedavg_aggregate([_states[0], {k: v[..., :1] if v.ndim else v for k, v in _states[1].items()}], [1, 1])
    raise AssertionError("shape mismatch not detected")
except ValueError:
    pass
assert select_participants(1, 3, dict(participation_fraction=0.6)) == select_participants(1, 3, dict(participation_fraction=0.6))
print(f"Aggregation self-test passed: weights {_w.round(3).tolist()} for n={_n}; BN stats averaged, integer buffers max; "
      "shape mismatch detected; participation reproducible.")
del _tiny, _states, _agg

# %% [markdown]
## 6. Model and training configuration

### 6a. Client data pipeline
Each client has its own loaders over its own images. A client's training loader yields only that client's training images, with augmentation applied to training images only. Evaluation resizes to 256 × 256 and applies the ImageNet normalisation of the weights.

The sampler is **re-seeded** before every local epoch with (seed, client, round, epoch). Both arms therefore see the training images in exactly the same order, and a resumed run continues with the same order. Augmentation randomness runs in loader threads and is not bitwise reproducible; this is recorded as a limitation.

The **train probe** is a fixed subset of up to 200 training images per client. It is drawn with the split seed, so it is the same for every arm and seed. It is evaluated without augmentation to measure the global model's true train-vs-validation gap.

# %%
# ===================== 6a. Data pipeline =====================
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
    """One client's cached images -> (image, GLOBAL label index, row index)."""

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
            is_train = s == "train"
            dl = DataLoader(ClientImageDataset(f, train_tf if is_train else eval_tf), batch_size=cfg["batch_size"],
                            shuffle=is_train, drop_last=(is_train and len(f) > cfg["batch_size"]),
                            generator=torch.Generator().manual_seed(0) if is_train else None,
                            num_workers=cfg["num_workers"], pin_memory=DEVICE.type == "cuda")
            out[c][s] = PrefetchLoader(dl, cfg["prefetch_batches"]) if cfg["num_workers"] == 0 else dl
    return out


def reseed_train_order(client, seed, rnd, epoch):
    L = loaders[client]["train"]
    base = L.loader if isinstance(L, PrefetchLoader) else L
    base.generator.manual_seed(int(seed) * 1_000_003 + CLIENTS.index(client) * 10_007 + int(rnd) * 101 + int(epoch))


def client_weights(frame, cfg):
    """Class weights from the client's OWN training counts + duplicate-family weights (local information only)."""
    counts = np.bincount(frame.canonical_class.map(CLASS_TO_IDX), minlength=NUM_CLASSES).astype(float)
    present = counts > 0
    ratio = counts[present].max() / counts[present].min()
    use = bool(ratio >= cfg["class_weight_ratio"]) if cfg["class_weighting"] == "auto" else bool(cfg["class_weighting"])
    cw = np.where(present, (counts.sum() / (present.sum() * np.maximum(counts, 1))) ** cfg["class_weight_power"], 0.0) \
        if use else present.astype(float)
    fam = frame.groupby("dup_group").image_path.transform("size").to_numpy(float) ** (-cfg["family_weight_power"])
    return cw, fam / fam.mean(), use, ratio


eval_kept = kept[~kept.image_path.isin(LEAK_EXCLUDE)]
frames = {c: {s: (kept if s == "train" else eval_kept).pipe(lambda d: d[(d.client == c) & (d.split == s)]).reset_index(drop=True)
              for s in ("train", "val", "test")} for c in CLIENTS}
if SMOKE_TEST:
    frames = {c: {s: f.sample(n=min(len(f), CONFIG["smoke_samples"][s]), random_state=meta["seed"]).reset_index(drop=True)
                  for s, f in fr.items()} for c, fr in frames.items()}
for c in CLIENTS:
    tr = frames[c]["train"]
    frames[c]["test_full"] = kept[(kept.client == c) & (kept.split == "test")].reset_index(drop=True) if not SMOKE_TEST else frames[c]["test"]
    frames[c]["train_probe"] = tr.sample(n=min(len(tr), CONFIG["train_probe_per_client"]), random_state=meta["seed"]).reset_index(drop=True)
loaders = make_client_loaders(frames, CONFIG)

CW, CLIENT_MASKS, rows = {}, {}, []
for c in CLIENTS:
    cw, fw, use, ratio = client_weights(frames[c]["train"], CONFIG)
    CW[c] = (cw, fw)
    CLIENT_MASKS[c], counts_c = build_class_mask(frames[c]["train"], CONFIG, c)   # TRAINING labels only
    rows.append(dict(client=c, train=len(frames[c]["train"]), val=len(frames[c]["val"]), test=len(frames[c]["test"]),
                     train_batches=len(loaders[c]["train"]), mask_classes=int(CLIENT_MASKS[c].sum()),
                     masked_out=int((~CLIENT_MASKS[c]).sum()), local_class_ratio=round(ratio, 2), class_weighting=use,
                     family_weight_min=round(fw.min(), 3)))
client_tbl = pd.DataFrame(rows).set_index("client")
display(client_tbl)
mask_tbl = pd.DataFrame({c: CLIENT_MASKS[c].numpy().astype(int) for c in CLIENTS}, index=CLASS_NAMES)
mask_tbl.to_csv(EXP_DIR / "client_class_masks.csv")
display(mask_tbl.T.rename_axis("1 = class in the client's masked loss"))
for c in CLIENTS:   # every training label must lie inside its client's mask
    assert bool(CLIENT_MASKS[c][torch.as_tensor(loaders[c]["train"].dataset.labels)].all())
N_TRAIN = {c: len(frames[c]["train"]) for c in CLIENTS}
print("FedAvg weights:", {c: round(n / sum(N_TRAIN.values()), 4) for c, n in N_TRAIN.items()})

# %% [markdown]
### 6b. EfficientNetV2-S
The genuine `IMAGENET1K_V1` weights are loaded. If they cannot be loaded, the notebook stops; it never falls back to random initialisation. The 1000-way layer is replaced by `nn.Linear(1280, 19)`, initialised from the run seed. One GPU model is reused for every client and every arm, so peak memory is that of a single model. The probe runs one full fine-tuning step at the configured batch size and halves it on out-of-memory, at most twice.

# %%
# ===================== 6b. Model =====================
def build_model(seed):
    set_seed(seed)
    try:
        m = efficientnet_v2_s(weights=WEIGHTS)
    except Exception as e:
        raise RuntimeError("Could not load the ImageNet weights for EfficientNetV2-S; not falling back to random init.") from e
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    return m.to(DEVICE)


def state_hash(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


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


net = build_model(SEEDS[0])
HEAD_W, HEAD_B = "classifier.1.weight", "classifier.1.bias"
BN_STAT_KEYS = {f"{k}.{b}" for k, m in net.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
                for b in ("running_mean", "running_var", "num_batches_tracked")}
print(f"EfficientNetV2-S ({WEIGHTS}) -> {NUM_CLASSES} classes | {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters | "
      f"{len(BN_STAT_KEYS) // 3} BatchNorm layers")
bs_ok, BATCH_ATTEMPTS = probe_batch_size(net, CONFIG)
display(pd.DataFrame(BATCH_ATTEMPTS))
if bs_ok != CONFIG["batch_size"]:
    log.info(f"CUDA OOM: batch size reduced {CONFIG['batch_size']} -> {bs_ok}")
    CONFIG["batch_size_requested"], CONFIG["batch_size"] = CONFIG["batch_size"], bs_ok
    loaders = make_client_loaders(frames, CONFIG)
if ENV.get("selftest_train_img_s"):
    imgs = sum(N_TRAIN.values())
    est = (imgs * CONFIG["warmup_local_epochs"] / (1.4 * ENV["selftest_train_img_s"])
           + (CONFIG["rounds"] - CONFIG["warmup_rounds"]) * imgs * CONFIG["local_epochs"] / (0.6 * ENV["selftest_train_img_s"]))
    print(f"Rough training-time estimate: {est / 3600:.1f} h per arm and seed ({len(ARMS) * len(SEEDS)} runs configured); "
          "the previous run took 4.1 h for 20 rounds at ~38 img/s.")

# %% [markdown]
### 6c. Experiment record and consistency
`experiment_config.json` is written the first time and compared whenever the experiment is continued. A result-relevant difference stops the notebook, so one experiment never mixes two configurations.

# %%
# ===================== 6c. Experiment config =====================
SPLIT_FINGERPRINT = dict(frozen_manifest_sha256=SPLIT_SHA256, mapping_sha256=MAPPING_SHA256, split_seed=meta["seed"],
                         split_method=meta["method"], clients=CLIENTS, class_names=CLASS_NAMES,
                         eval_images_excluded_by_reaudit=sorted(LEAK_EXCLUDE))
exp_config = dict(experiment_id=EXPERIMENT_ID, smoke_test=SMOKE_TEST, profile=PROFILE, arms=ARMS, seeds=SEEDS,
                  config=json.loads(json.dumps(CONFIG, default=str)), split_fingerprint=SPLIT_FINGERPRINT,
                  weights=str(WEIGHTS), normalization=dict(mean=MEAN, std=STD),
                  client_counts={c: {s: len(f) for s, f in fr.items()} for c, fr in frames.items()},
                  client_masks={c: [CLASS_NAMES[i] for i in torch.nonzero(CLIENT_MASKS[c]).flatten().tolist()] for c in CLIENTS},
                  previous_run=str(PREV_RUN_DIR) if PREV_RUN_DIR else None)
cfg_file = EXP_DIR / "experiment_config.json"
if cfg_file.exists():
    old = json.loads(cfg_file.read_text())
    diffs = {k: (old["config"].get(k), v) for k, v in exp_config["config"].items()
             if k not in SESSION_ONLY_KEYS and old["config"].get(k) != v}
    for k in ("arms", "seeds", "split_fingerprint", "client_counts", "client_masks", "smoke_test", "profile"):
        if json.loads(json.dumps(old.get(k), default=str)) != json.loads(json.dumps(exp_config[k], default=str)):
            diffs[k] = "differs"
    if diffs:
        raise RuntimeError(f"Continuing experiment {EXPERIMENT_ID} with a different configuration: {diffs}")
    log.info(f"Continuing experiment {EXPERIMENT_ID}; configuration matches.")
else:
    cfg_file.write_text(json.dumps(dict(exp_config, environment=ENV, batch_size_probe=BATCH_ATTEMPTS,
                                        created_at=datetime.now().isoformat(timespec="seconds")), indent=2, default=str))
    log.info(f"Config: {json.dumps(CONFIG, default=str)}")

# %% [markdown]
### 6d. Client-local training
`local_update` is the only function that touches a client's training data. For one client in one round it:
1. loads the global weights;
2. sets the stage. Stage A: backbone frozen, BN in eval mode, head only. Stage B: all layers train;
3. creates a fresh AdamW. The backbone uses `weight_decay`, the head uses `head_weight_decay`, and the round's LR factor scales both learning rates;
4. trains with `local_loss`, with the mask in Arm B and `None` in Arm A, plus AMP and gradient clipping;
5. returns a CPU copy of the state, `n_k`, and diagnostics: update norm, skipped batches, and the maximum change of the **absent-class head rows**. For Arm B with `head_weight_decay = 0` that change must be exactly 0.

Training accuracy is the plain 19-way argmax for both arms, measured on augmented batches during local training.

# %%
# ===================== 6d. Local training =====================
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


def local_update(model, global_state, client, stage, lr_factor, cfg, loss_mode, seed, rnd):
    model.load_state_dict(global_state)
    head_params = list(model.classifier.parameters())
    if stage == "head":
        for p in model.features.parameters():
            p.requires_grad = False
        for p in head_params:
            p.requires_grad = True
        opt = torch.optim.AdamW(head_params, lr=cfg["head_lr"] * lr_factor, weight_decay=cfg["head_weight_decay"])
        epochs, lr_bb, lr_hd = cfg["warmup_local_epochs"], 0.0, cfg["head_lr"] * lr_factor
    else:
        for p in model.parameters():
            p.requires_grad = True
        lr_bb, lr_hd = cfg["backbone_lr"] * lr_factor, cfg["finetune_head_lr"] * lr_factor
        opt = torch.optim.AdamW([dict(params=list(model.features.parameters()), lr=lr_bb, weight_decay=cfg["weight_decay"]),
                                 dict(params=head_params, lr=lr_hd, weight_decay=cfg["head_weight_decay"])])
        epochs = cfg["local_epochs"]
    cw, fw = CW[client]
    cw_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE)
    fw_t = torch.tensor(fw, dtype=torch.float32, device=DEVICE)
    allowed = CLIENT_MASKS[client].to(DEVICE) if loss_mode == "masked" else None
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    loss_sum, correct, seen, steps, skipped, t0 = 0.0, 0, 0, 0, 0, time.time()
    for ep in range(epochs):
        reseed_train_order(client, seed, rnd, ep)
        model.train()
        if stage == "head":
            set_bn_eval(model)
        for x, y, idx in loaders[client]["train"]:
            if len(y) == 0:
                skipped += 1
                continue
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast():
                logits = model(x)
            loss = local_loss(logits, y, cw_t, fw_t[idx.to(DEVICE)], allowed, cfg["label_smoothing"])
            if loss is None:
                skipped += 1
                continue
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss on client {client} (round {rnd}); stopping instead of continuing silently.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip_norm"])
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
            steps += 1
    if steps == 0:
        raise RuntimeError(f"client {client}: no optimizer step in round {rnd} ({skipped} batches skipped)")
    state = cpu_state(model)
    upd = math.sqrt(sum(float(((state[k].float() - global_state[k].float()) ** 2).sum())
                        for k in state if state[k].is_floating_point() and k not in BN_STAT_KEYS))
    absent = ~CLIENT_MASKS[client]
    absent_change = 0.0
    if bool(absent.any()):
        absent_change = max(float((state[HEAD_W][absent] - global_state[HEAD_W][absent]).abs().max()),
                            float((state[HEAD_B][absent] - global_state[HEAD_B][absent]).abs().max()))
    if loss_mode == "masked" and cfg["head_weight_decay"] == 0 and absent_change != 0.0:
        raise RuntimeError(f"client {client}: absent-class head rows changed by {absent_change} under the mask (bug)")
    n_local = N_TRAIN[client]
    return state, n_local, dict(client=client, stage=stage, n_train=n_local, epochs=epochs, steps=steps, skipped_batches=skipped,
                                train_loss=loss_sum / max(seen, 1), train_acc=correct / max(seen, 1), lr_backbone=lr_bb,
                                lr_head=lr_hd, seconds=time.time() - t0, img_per_s=seen / (time.time() - t0),
                                update_l2=upd, absent_rows_max_change=absent_change)


print("local_update ready.")

# %% [markdown]
## 7. Training execution and round-wise results

### 7a. Evaluation protocol (validation, every round)
The global model is evaluated **unmasked** over all 19 classes on every client's validation split. The same protocol is used for both arms and matches the previous run.

| Metric | Definition |
|---|---|
| pooled val accuracy, macro-F1, weighted-F1, loss | Validation images of all clients together. Macro-F1 covers the classes present in validation; the loss is plain 19-way CE. |
| `val_acc_f1_mean` | ½·(acc + macro-F1), the **predefined selection metric** |
| per-client accuracy and macro-F1 | One value per client |
| classes with zero predictions | Classes with validation support that the model never predicts |
| out-of-space rate | Share of predictions naming a class absent from that client's training split |
| client-aware accuracy | Diagnostic only: argmax restricted to the client's own training classes. Not the headline metric. |
| train-probe accuracy | Global model on the fixed, non-augmented training probe |

Selection and early stopping use validation only. Stage-A rounds cannot become "best" while Stage-B rounds exist.

# %%
# ===================== 7a. Evaluation + federation loop =====================
@torch.no_grad()
def predict(model, loader, frame, client_mask=None):
    model.eval()
    ys, ps, pcm, conf, idx, loss_sum = [], [], [], [], [], 0.0
    for x, y, i in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with autocast():
            logits = model(x).float()
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        prob = logits.softmax(1)
        ys.append(y.cpu().numpy())
        ps.append(prob.argmax(1).cpu().numpy())
        conf.append(prob.max(1).values.cpu().numpy())
        pcm.append((logits.masked_fill(~client_mask.to(DEVICE), NEG_LOGIT) if client_mask is not None else logits).argmax(1).cpu().numpy())
        idx.append(i.numpy())
    idx = np.concatenate(idx)
    return dict(y=np.concatenate(ys), p=np.concatenate(ps), p_cm=np.concatenate(pcm), conf=np.concatenate(conf), idx=idx,
                loss_sum=loss_sum, family_size=frame.groupby("dup_group").image_path.transform("size").to_numpy(float)[idx])


def evaluate_global(model, state, clients, split):
    """Unmasked global model on each client's split -> pooled metrics, per-client metrics, raw predictions."""
    model.load_state_dict(state)
    per, parts = {}, []
    for c in clients:
        r = predict(model, loaders[c][split], frames[c][split], CLIENT_MASKS[c])
        present = sorted(set(r["y"].tolist()))
        space = CLIENT_MASKS[c].numpy()
        per[c] = dict(n=len(r["y"]), acc=accuracy_score(r["y"], r["p"]),
                      macro_f1=f1_score(r["y"], r["p"], average="macro", labels=present, zero_division=0),
                      family_acc=float(np.average(r["y"] == r["p"], weights=1 / r["family_size"])),
                      loss=r["loss_sum"] / len(r["y"]), acc_client_aware=accuracy_score(r["y"], r["p_cm"]),
                      out_of_space_rate=float((~space[r["p"]]).mean()))
        parts.append(pd.DataFrame(dict(client=c, y=r["y"], p=r["p"], p_cm=r["p_cm"], conf=r["conf"], row=r["idx"],
                                       family_size=r["family_size"])))
    pr = pd.concat(parts, ignore_index=True)
    present = sorted(set(pr.y))
    pooled = dict(loss=sum(per[c]["loss"] * per[c]["n"] for c in clients) / len(pr), acc=accuracy_score(pr.y, pr.p),
                  family_acc=float(np.average(pr.y == pr.p, weights=1 / pr.family_size)),
                  macro_f1=f1_score(pr.y, pr.p, average="macro", labels=present, zero_division=0),
                  weighted_f1=f1_score(pr.y, pr.p, average="weighted", labels=list(range(NUM_CLASSES)), zero_division=0),
                  mean_client_acc=float(np.mean([per[c]["acc"] for c in clients])),
                  mean_client_macro_f1=float(np.mean([per[c]["macro_f1"] for c in clients])),
                  zero_pred_classes=int(sum(1 for k in present if not (pr.p == k).any())),
                  out_of_space_rate=sum(per[c]["out_of_space_rate"] * per[c]["n"] for c in clients) / len(pr),
                  acc_client_aware=accuracy_score(pr.y, pr.p_cm),
                  macro_f1_client_aware=f1_score(pr.y, pr.p_cm, average="macro", labels=present, zero_division=0))
    pooled["acc_f1_mean"] = 0.5 * (pooled["acc"] + pooled["macro_f1"])
    return pooled, per, pr


SELECT = dict(val_acc_f1_mean=("acc_f1_mean", 1), val_family_acc=("family_acc", 1), val_acc=("acc", 1),
              val_macro_f1=("macro_f1", 1), val_loss=("loss", -1))


def _rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def ckpt_meta(arm, seed, cfg):
    return dict(arm=arm, loss_mode=ARMS[arm], seed=seed, arch="torchvision.models.efficientnet_v2_s", weights=str(WEIGHTS),
                class_names=CLASS_NAMES, num_classes=NUM_CLASSES, img_size=cfg["img_size"], mean=MEAN, std=STD,
                client_list=list(CLIENTS), split_sha256=SPLIT_SHA256, mapping_sha256=MAPPING_SHA256, experiment_id=EXPERIMENT_ID,
                selection_metric=cfg["selection_metric"], config=json.loads(json.dumps(cfg, default=str)))


def run_federation(model, arm, seed, cfg, run_dir, resume=None):
    loss_mode, tag = ARMS[arm], f"{arm}/s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    key, sign = SELECT[cfg["selection_metric"]]
    if resume is None:
        set_seed(seed)
        model.load_state_dict(build_model(seed).state_dict())          # fresh ImageNet init; head init from the seed
        global_state = cpu_state(model)
        st = dict(rounds=[], clients=[], per_class=[], head=[], best=dict(score=-float("inf"), round=None), bad=0, bad_lr=0,
                  plateau_mult=1.0, start=1, train_seconds=0.0, stopped_early=False, complete=False,
                  init_hash=state_hash(global_state))
        log.info(f"[{tag}] start: loss_mode={loss_mode}, init hash {st['init_hash'][:12]}")
    else:
        global_state = resume["global_state"]
        st = {k: resume[k] for k in ("rounds", "clients", "per_class", "head", "best", "bad", "bad_lr", "plateau_mult",
                                     "train_seconds", "stopped_early", "complete", "init_hash")}
        st["start"] = resume["round"] + 1
        r_ = resume["rng_state"]
        random.setstate(r_["python"]); np.random.set_state(r_["numpy"]); torch.set_rng_state(r_["torch"])
        if r_["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r_["cuda"])
        if not st["complete"]:
            log.info(f"[{tag}] resuming at round {st['start']} (best round {st['best']['round']})")
    t_start = time.time() - st["train_seconds"]
    for rnd in range(st["start"], cfg["rounds"] + 1):
        if st["stopped_early"]:
            break
        t0 = time.time()
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stage = "head" if rnd <= cfg["warmup_rounds"] else "finetune"
        if stage == "finetune" and rnd == cfg["warmup_rounds"] + 1:
            st["bad"] = 0
        lr_f = round_lr_factor(rnd, cfg) * st["plateau_mult"]
        parts = select_participants(seed, rnd, cfg)
        states, ns = [], []
        for c in parts:                                     # broadcast + local training on the client's own data
            s_c, n_c, m_c = local_update(model, global_state, c, stage, lr_f, cfg, loss_mode, seed, rnd)
            if n_c <= 0 or m_c["steps"] == 0 or m_c["update_l2"] == 0.0:
                raise RuntimeError(f"[{tag}] client {c} did not contribute an update in round {rnd}: {m_c}")
            states.append(s_c)
            ns.append(n_c)
            st["clients"].append(dict(round=rnd, **m_c))
            log.info(f"[{tag}] round {rnd:2d} client {c:12s} n={n_c:5d} steps={m_c['steps']:4d} loss {m_c['train_loss']:.4f} "
                     f"acc {m_c['train_acc']:.4f} |dw| {m_c['update_l2']:.3f} absentΔ {m_c['absent_rows_max_change']:.2e} "
                     f"{m_c['img_per_s']:.0f} img/s")
        new_state, w = fedavg_aggregate(states, ns)          # server aggregation
        manual = sum(wk * s[HEAD_W].double() for wk, s in zip(w, states)).float()
        agg_err = float((manual - new_state[HEAD_W]).abs().max())
        if agg_err > 1e-5:
            raise RuntimeError(f"[{tag}] aggregation check failed (max abs error {agg_err})")
        if len(states) > 1 and any(torch.equal(new_state[HEAD_W], s[HEAD_W]) for s in states):
            raise RuntimeError(f"[{tag}] the global head equals one client's head: a local model replaced the global model")
        global_state = new_state
        del states, new_state
        pooled, per, pr = evaluate_global(model, global_state, CLIENTS, "val")
        probe, _, _ = evaluate_global(model, global_state, CLIENTS, "train_probe")
        score = sign * pooled[key]
        eligible = stage == "finetune" or cfg["warmup_rounds"] >= cfg["rounds"]
        improved = st["best"]["round"] is None or (eligible and score > st["best"]["score"] + cfg["min_delta"])
        if improved:                                        # checkpoint selection on validation only
            st["best"] = dict(score=score, round=rnd, stage=stage, **{f"val_{k}": v for k, v in pooled.items()},
                              per_client_val={c: per[c] for c in CLIENTS})
            torch.save(dict(global_state=global_state, round=rnd, stage=stage, val=pooled, **ckpt_meta(arm, seed, cfg)),
                       run_dir / "best_global.pth")
            st["bad"], st["bad_lr"] = 0, 0
        elif stage == "finetune":
            st["bad"] += 1
            st["bad_lr"] += 1
            pl = cfg["lr_plateau"]
            if pl["enabled"] and st["bad_lr"] >= pl["patience"]:
                st["plateau_mult"] *= pl["factor"]
                st["bad_lr"] = 0
                log.info(f"[{tag}] validation plateau: LR multiplier -> {st['plateau_mult']}")
        tr = pd.DataFrame([m for m in st["clients"] if m["round"] == rnd])
        rec = dict(round=rnd, stage=stage, lr_factor=lr_f, lr_backbone=float(tr.lr_backbone.iat[0]), lr_head=float(tr.lr_head.iat[0]),
                   participants=",".join(parts), train_loss=float(np.average(tr.train_loss, weights=tr.n_train)),
                   train_acc=float(np.average(tr.train_acc, weights=tr.n_train)),
                   **{f"val_{k}": v for k, v in pooled.items()},
                   probe_acc=probe["acc"], probe_macro_f1=probe["macro_f1"], probe_loss=probe["loss"],
                   **{f"val_acc_{c}": per[c]["acc"] for c in CLIENTS}, **{f"val_macro_f1_{c}": per[c]["macro_f1"] for c in CLIENTS},
                   **{f"val_oos_{c}": per[c]["out_of_space_rate"] for c in CLIENTS},
                   agg_weights=json.dumps({c: round(float(wk), 5) for c, wk in zip(parts, w)}), agg_weight_sum=float(w.sum()),
                   agg_check_max_abs_err=agg_err, round_seconds=time.time() - t0,
                   peak_gpu_mem_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3) if DEVICE.type == "cuda" else None,
                   gpu=gpu_status() if DEVICE.type == "cuda" else "cpu", best_so_far=improved)
        st["rounds"].append(rec)
        p_, r_, f_, s_ = precision_recall_fscore_support(pr.y, pr.p, labels=list(range(NUM_CLASSES)), zero_division=0)
        npred = np.bincount(pr.p, minlength=NUM_CLASSES)
        st["per_class"] += [dict(round=rnd, class_name=CLASS_NAMES[i], precision=p_[i], recall=r_[i], f1=f_[i], support=int(s_[i]),
                                 n_predicted=int(npred[i])) for i in range(NUM_CLASSES)]
        W, b = global_state[HEAD_W].float(), global_state[HEAD_B].float()
        st["head"] += [dict(round=rnd, class_name=CLASS_NAMES[i], bias=float(b[i]), row_norm=float(W[i].norm()))
                       for i in range(NUM_CLASSES)]
        log.info(f"[{tag}] round {rnd:2d} [{stage:8s}] lr x{lr_f:.3f} | train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} | "
                 f"probe acc {probe['acc']:.4f} | VAL loss {pooled['loss']:.4f} acc {pooled['acc']:.4f} mF1 {pooled['macro_f1']:.4f} "
                 f"score {pooled['acc_f1_mean']:.4f} zero-pred {pooled['zero_pred_classes']} oos {pooled['out_of_space_rate']:.3f} | "
                 + " ".join(f"{c[:6]}={per[c]['acc']:.3f}" for c in CLIENTS)
                 + f" | {rec['round_seconds']:.0f}s " + ("*best*" if improved else f"(no improvement {st['bad']}/{cfg['patience']})"))
        if stage == "finetune" and st["bad"] >= cfg["patience"]:
            st["stopped_early"] = True
            log.info(f"[{tag}] early stopping: {cfg['selection_metric']} did not improve for {cfg['patience']} rounds")
        st["complete"] = st["stopped_early"] or rnd == cfg["rounds"]
        st["train_seconds"] = time.time() - t_start
        torch.save(dict(global_state=global_state, round=rnd, rng_state=_rng_state(),
                        **{k: v for k, v in st.items() if k != "start"}, **ckpt_meta(arm, seed, cfg)), run_dir / "last_round.pth")
    trained_now = bool(st["rounds"]) and st["rounds"][-1]["round"] >= st["start"]
    if trained_now or not (run_dir / "final_global.pth").exists():
        torch.save(dict(global_state=global_state, round=st["rounds"][-1]["round"], **ckpt_meta(arm, seed, cfg)),
                   run_dir / "final_global.pth")
    st["complete"] = True
    log.info(f"[{tag}] finished: {len(st['rounds'])} rounds, {st['train_seconds'] / 60:.1f} min; best round {st['best']['round']} "
             f"({cfg['selection_metric']} = {sign * st['best']['score']:.4f})")
    return st


print("Evaluation and federation loop ready.")

# %% [markdown]
### 7b. Run the experiment
For each seed, Arm A runs and then Arm B, each in its own folder `EXP_DIR/<arm>_seed<seed>/`:
- If an arm has a `last_round.pth`, it resumes from it. A finished arm only loads its history, and the checkpoint's configuration must match.
- Arms not listed in `FMLL_ARMS` are loaded if they exist and are not trained in this session.

**This cell is the expensive one.** The previous run needed about 4.1 h for 20 rounds, so the default configuration needs about 8 h for two arms with one seed.

# %%
# ===================== 7b. Training execution =====================
RUNS = {}
for seed in SEEDS:
    for arm in ARMS:
        run_dir = EXP_DIR / f"{arm}_seed{seed}"
        last = run_dir / "last_round.pth"
        resume = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
        if resume is not None:
            if resume["split_sha256"] != SPLIT_SHA256 or resume["mapping_sha256"] != MAPPING_SHA256 or resume["arm"] != arm:
                raise RuntimeError(f"{last} was made with a different split, mapping or arm; refusing to use it.")
            diff = {k for k, v in resume["config"].items() if k not in SESSION_ONLY_KEYS
                    and v != json.loads(json.dumps(CONFIG, default=str)).get(k)}
            if diff:
                raise RuntimeError(f"{last}: configuration differs in {sorted(diff)}; refusing to resume.")
        if arm not in RUN_ARMS and not (resume is not None and resume["complete"]):
            print(f"{arm} seed {seed}: not trained in this session (FMLL_ARMS) and not complete yet.")
            continue
        try:
            st = run_federation(net, arm, seed, CONFIG, run_dir, resume=resume)
        except torch.cuda.OutOfMemoryError as e:
            raise RuntimeError(f"CUDA out of memory. {last} holds the last finished round; lower CONFIG['batch_size'] in a NEW "
                               "experiment (a running experiment cannot change it).") from e
        RUNS[(arm, seed)] = st
        pd.DataFrame(st["rounds"]).to_csv(run_dir / "round_history.csv", index=False)
        pd.DataFrame(st["clients"]).to_csv(run_dir / "client_training_history.csv", index=False)
        pd.DataFrame(st["per_class"]).to_csv(run_dir / "per_class_val_history.csv", index=False)
        pd.DataFrame(st["head"]).to_csv(run_dir / "head_history.csv", index=False)
        (run_dir / "train_complete.json").write_text(json.dumps(dict(
            arm=arm, seed=seed, rounds_run=len(st["rounds"]), best_round=st["best"]["round"], stopped_early=st["stopped_early"],
            train_minutes=round(st["train_seconds"] / 60, 2), init_hash=st["init_hash"]), indent=2))
for seed in SEEDS:   # controlled comparison: identical initial weights for every arm of a seed
    hashes = {arm: RUNS[(arm, seed)]["init_hash"] for arm in ARMS if (arm, seed) in RUNS}
    if len(set(hashes.values())) > 1:
        raise RuntimeError(f"seed {seed}: arms started from different initial weights {hashes}")
    print(f"seed {seed}: initial-weight hash identical across {list(hashes)}: {next(iter(hashes.values()))[:16] if hashes else '-'}")
MISSING_RUNS = [(a, s) for s in SEEDS for a in ARMS if (a, s) not in RUNS]
print("Runs available:", sorted(RUNS), "| missing:", MISSING_RUNS or "none")

# %% [markdown]
### 7c. Round-wise validation results
Curves per seed, with both arms overlaid. Solid lines are Arm A and dashed lines Arm B; the dotted vertical lines mark each arm's selected round. The head-bias panel shows the mechanism directly. Under standard CE, the biases of classes held by one client tend to be driven down by the other clients. Under masking, those classes are updated only by their own client.

# %%
# ===================== 7c. Validation curves =====================
SINGLE = [k for k in CLASS_NAMES if coverage[k] == 1]
STYLE = {"A_standard_ce": "-", "B_masked_ce": "--"}
for seed in SEEDS:
    avail = [a for a in ARMS if (a, seed) in RUNS]
    if not avail:
        continue
    fig, ax = plt.subplots(3, 3, figsize=(21, 15))
    for arm in avail:
        R = pd.DataFrame(RUNS[(arm, seed)]["rounds"])
        Cl = pd.DataFrame(RUNS[(arm, seed)]["clients"])
        Hh = pd.DataFrame(RUNS[(arm, seed)]["head"])
        ls, lab = STYLE[arm], arm
        ax[0, 0].plot(R["round"], R.val_acc, ls, marker="o", label=f"{lab} val acc")
        ax[0, 0].plot(R["round"], R.val_macro_f1, ls, marker="s", label=f"{lab} val macro-F1")
        ax[0, 1].plot(R["round"], R.val_loss, ls, marker="o", label=f"{lab} val loss")
        ax[0, 1].plot(R["round"], R.probe_loss, ls, marker="x", alpha=0.6, label=f"{lab} train-probe loss")
        ax[0, 2].plot(R["round"], R.val_zero_pred_classes, ls, marker="o", label=lab)
        ax[1, 0].plot(R["round"], R.probe_acc, ls, marker="x", label=f"{lab} train-probe acc (global model)")
        ax[1, 0].plot(R["round"], R.val_acc, ls, marker="o", label=f"{lab} val acc")
        ax[1, 0].plot(R["round"], R.train_acc, ls, alpha=0.4, label=f"{lab} local train acc (augmented)")
        for j, c in enumerate(CLIENTS):
            ax[1, 1].plot(R["round"], R[f"val_acc_{c}"], ls, color=f"C{j}", label=f"{c} ({lab[:1]})")
            d = Cl[Cl.client == c]
            ax[1, 2].plot(d["round"], d.train_loss, ls, color=f"C{j}", label=f"{c} ({lab[:1]})")
        ax[2, 0].plot(R["round"], R.val_out_of_space_rate, ls, marker="o", label=lab)
        for k_, cls in enumerate(SINGLE):
            d = Hh[Hh.class_name == cls]
            ax[2, 1].plot(d["round"], d.bias, ls, color=f"C{k_ % 10}", label=f"{cls} ({lab[:1]})")
        mean_multi = Hh[~Hh.class_name.isin(SINGLE)].groupby("round").bias.mean()
        ax[2, 1].plot(mean_multi.index, mean_multi.values, ls, color="black", lw=2.5, label=f"mean, multi-client classes ({lab[:1]})")
        ax[2, 2].plot(R["round"], R.val_acc_f1_mean, ls, marker="o", label=f"{lab} (selection metric)")
        b = RUNS[(arm, seed)]["best"]["round"]
        for a in ax.flat:
            a.axvline(b, color="grey", ls=":", lw=1)
    titles = ["val accuracy and macro-F1 (pooled)", "val loss vs train-probe loss", "classes with zero val predictions",
              "train-probe vs val accuracy (gap = generalization)", "per-client val accuracy",
              "local training loss per client", "out-of-client-space prediction rate (val)",
              "head bias of single-client classes", "val_acc_f1_mean (selection)"]
    for a, t in zip(ax.flat, titles):
        a.set_title(t)
        a.set_xlabel("communication round")
        a.grid(alpha=0.3)
        a.legend(fontsize=6, ncol=2)
    fig.suptitle(f"Seed {seed}: Arm A (solid) vs Arm B (dashed){' — SMOKE TEST' if SMOKE_TEST else ''}")
    fig.tight_layout()
    fig.savefig(EXP_DIR / f"validation_curves_seed{seed}.png", dpi=120)
    plt.show()

# %% [markdown]
## 8. Validation-level ablation (model selection is complete after this cell)
The table compares the selected checkpoints on **validation**; no test image has been touched yet. Since validation drove the selection, these numbers are optimistic. The test evaluation in section 9 is the unbiased comparison.

# %%
# ===================== 8. Validation ablation =====================
val_rows = []
for (arm, seed), st in sorted(RUNS.items()):
    b = st["best"]
    R = pd.DataFrame(st["rounds"])
    val_rows.append(dict(arm=arm, seed=seed, selected_round=b["round"], rounds_run=len(R), stopped_early=st["stopped_early"],
                         val_acc=b["val_acc"], val_macro_f1=b["val_macro_f1"], val_weighted_f1=b["val_weighted_f1"],
                         val_score=b["val_acc_f1_mean"], val_zero_pred=b["val_zero_pred_classes"],
                         val_mean_client_acc=b["val_mean_client_acc"], val_oos_rate=b["val_out_of_space_rate"],
                         first_round_val_acc_ge_0_8=int(R.loc[R.val_acc >= 0.8, "round"].min()) if (R.val_acc >= 0.8).any() else None,
                         train_minutes=round(st["train_seconds"] / 60, 1)))
VAL_ABL = pd.DataFrame(val_rows)
VAL_ABL.to_csv(EXP_DIR / "ablation_validation.csv", index=False)
display(VAL_ABL.round(4).set_index(["arm", "seed"]))

# %% [markdown]
## 9. Final test evaluation (once, after all selection decisions)

The test evaluation runs only when **every** configured arm × seed has finished training. Otherwise this cell stops with a message; train the missing runs with the same `FMLL_EXPERIMENT` first. Each evaluation is appended to `test_access_log.json`, so repeated test access stays visible.

For each selected checkpoint, the notebook:
1. checks its metadata against the current run and re-measures its validation score;
2. evaluates it on all five test splits, unmasked over 19 classes.

**Primary test set:** each client's test split *minus* the val/test images flagged by the re-audit in 3d. `test_unfiltered_*` gives the original split for comparability with the previous run; it may be optimistic because of near-copies in training.

**Pooled test** concatenates all clients' test images. This is valid because the test sets are disjoint and family-consistent. Cross-client copies count once per client, so the family-weighted accuracy is reported as well. The pooled number is dominated by paddy_doctor, which holds about 51% of the test images, so the mean and individual per-client accuracies are reported next to it.

# %%
# ===================== 9a. Test evaluation =====================
if MISSING_RUNS:
    raise RuntimeError(f"Test phase locked: runs not finished {MISSING_RUNS}. Re-run with FMLL_EXPERIMENT={EXPERIMENT_ID} "
                       "(and FMLL_ARMS for the missing arms) before evaluating the test sets.")
acc_log = EXP_DIR / "test_access_log.json"
access = json.loads(acc_log.read_text()) if acc_log.exists() else []
access.append(dict(at=datetime.now().isoformat(timespec="seconds"), runs=[f"{a}_seed{s}" for a, s in sorted(RUNS)]))
acc_log.write_text(json.dumps(access, indent=2))
if len(access) > 1:
    print(f"NOTE: the test sets of this experiment have now been evaluated {len(access)} times (same checkpoints, same numbers).")

TEST = {}
for (arm, seed) in sorted(RUNS):
    run_dir = EXP_DIR / f"{arm}_seed{seed}"
    ck = torch.load(run_dir / "best_global.pth", map_location="cpu", weights_only=False)
    for f_, a_, b_ in (("arm", ck["arm"], arm), ("seed", ck["seed"], seed), ("classes", ck["class_names"], CLASS_NAMES),
                       ("clients", ck["client_list"], CLIENTS), ("split", ck["split_sha256"], SPLIT_SHA256),
                       ("mapping", ck["mapping_sha256"], MAPPING_SHA256), ("round", ck["round"], RUNS[(arm, seed)]["best"]["round"])):
        if a_ != b_:
            raise RuntimeError(f"{run_dir / 'best_global.pth'}: {f_} mismatch ({a_} vs {b_})")
    vp, vper, _ = evaluate_global(net, ck["global_state"], CLIENTS, "val")
    if abs(vp["acc_f1_mean"] - ck["val"]["acc_f1_mean"]) > 0.01:
        raise RuntimeError(f"{arm}/s{seed}: re-measured validation score differs from the stored one (wrong weights?)")
    tp, tper, tpred = evaluate_global(net, ck["global_state"], CLIENTS, "test")
    tp_full = evaluate_global(net, ck["global_state"], CLIENTS, "test_full")[0] if LEAK_EXCLUDE else tp
    tdf = pd.concat([frames[c]["test"].iloc[tpred[tpred.client == c].row.to_numpy()][["image_path", "client", "canonical_class", "dup_group"]]
                     for c in CLIENTS], ignore_index=True)
    tdf = tdf.assign(y=tpred.y.to_numpy(), p=tpred.p.to_numpy(), p_client_aware=tpred.p_cm.to_numpy(),
                     predicted_class=[CLASS_NAMES[i] for i in tpred.p], confidence=tpred.conf.round(4).to_numpy(),
                     family_size=tpred.family_size.to_numpy())
    tdf["correct"] = tdf.y == tdf.p
    tdf.to_csv(run_dir / "test_predictions.csv", index=False)
    TEST[(arm, seed)] = dict(pooled=tp, pooled_full=tp_full, per=tper, pred=tdf, val=vp, val_per=vper, round=ck["round"],
                             ckpt=str(run_dir / "best_global.pth"))
    log.info(f"[{arm}/s{seed}] TEST (round {ck['round']}): pooled acc {tp['acc']:.4f} | macroF1 {tp['macro_f1']:.4f} | "
             f"weightedF1 {tp['weighted_f1']:.4f} | mean client acc {tp['mean_client_acc']:.4f} | zero-pred classes "
             f"{tp['zero_pred_classes']}")

rows = []
for (arm, seed), t in sorted(TEST.items()):
    p = t["pooled"]
    rows.append(dict(arm=arm, seed=seed, round=t["round"], test_acc=p["acc"], test_family_acc=p["family_acc"],
                     test_macro_f1=p["macro_f1"], test_weighted_f1=p["weighted_f1"], test_mean_client_acc=p["mean_client_acc"],
                     test_mean_client_macro_f1=p["mean_client_macro_f1"], test_zero_pred_classes=p["zero_pred_classes"],
                     test_oos_rate=p["out_of_space_rate"], test_unfiltered_acc=t["pooled_full"]["acc"],
                     test_unfiltered_macro_f1=t["pooled_full"]["macro_f1"], val_acc=t["val"]["acc"], val_macro_f1=t["val"]["macro_f1"],
                     checkpoint=t["ckpt"]))
TEST_TBL = pd.DataFrame(rows)
TEST_TBL.to_csv(EXP_DIR / "ablation_test.csv", index=False)
display(TEST_TBL.drop(columns="checkpoint").round(4).set_index(["arm", "seed"]))

# %% [markdown]
### 9b. Paired comparison B − A with uncertainty
**Paired duplicate-family bootstrap.** Both arms are scored on the *same* test images. One draw resamples whole duplicate families, so near-copies always move together. The difference B − A in accuracy and macro-F1 is then recomputed on that draw. The 95% interval covers test-set sampling only; with a single seed it does not cover training randomness. With several seeds, the mean ± sd over seeds is reported as well. Under the pre-registered rule, a difference is called *supported* only if its 95% CI excludes 0.

# %%
# ===================== 9b. Paired bootstrap + multi-seed summary =====================
def weighted_macro_f1(y, p, w, labels):
    cm = np.bincount(y * NUM_CLASSES + p, weights=w, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp, pred, true = np.diag(cm), cm.sum(0), cm.sum(1)
    prec = np.divide(tp, pred, out=np.zeros(NUM_CLASSES), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros(NUM_CLASSES), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(NUM_CLASSES), where=(prec + rec) > 0)
    return float(f1[labels].mean())


def paired_family_bootstrap(da, db, iters, seed=0):
    m = da[["image_path", "y", "p", "dup_group"]].merge(db[["image_path", "p"]], on="image_path", suffixes=("_a", "_b"))
    assert len(m) == len(da) == len(db), "the two arms were not evaluated on the same test images"
    y, pa, pb = m.y.to_numpy(), m.p_a.to_numpy(), m.p_b.to_numpy()
    labels = np.unique(y)
    one = np.ones(len(y))
    assert abs(weighted_macro_f1(y, pa, one, labels) - f1_score(y, pa, average="macro", labels=labels, zero_division=0)) < 1e-9
    codes = pd.factorize(m.dup_group)[0]
    G = codes.max() + 1
    rng = np.random.default_rng(seed)
    d = np.empty((iters, 2))
    for i in range(iters):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[codes].astype(float)
        d[i, 0] = (w * (pb == y)).sum() / w.sum() - (w * (pa == y)).sum() / w.sum()
        d[i, 1] = weighted_macro_f1(y, pb, w, labels) - weighted_macro_f1(y, pa, w, labels)
    point = ((pb == y).mean() - (pa == y).mean(), weighted_macro_f1(y, pb, one, labels) - weighted_macro_f1(y, pa, one, labels))
    ci = np.percentile(d, [2.5, 97.5], axis=0)
    return dict(acc_diff=point[0], acc_diff_ci=tuple(ci[:, 0].round(4)), macro_f1_diff=point[1], macro_f1_diff_ci=tuple(ci[:, 1].round(4)),
                b_wins_both_bootstrap_share=float(((d[:, 0] > 0) & (d[:, 1] > 0)).mean()),
                acc_supported=bool(ci[0, 0] > 0 or ci[1, 0] < 0), f1_supported=bool(ci[0, 1] > 0 or ci[1, 1] < 0))


A_, B_ = "A_standard_ce", "B_masked_ce"
PAIRED = []
for seed in SEEDS:
    r = paired_family_bootstrap(TEST[(A_, seed)]["pred"], TEST[(B_, seed)]["pred"], CONFIG["bootstrap_iters"], seed=seed)
    PAIRED.append(dict(seed=seed, **r))
PAIRED = pd.DataFrame(PAIRED)
PAIRED.to_csv(EXP_DIR / "paired_bootstrap_B_minus_A.csv", index=False)
display(PAIRED.round(4).set_index("seed"))
metrics_ms = ["test_acc", "test_macro_f1", "test_weighted_f1", "test_mean_client_acc", "test_zero_pred_classes"]
MS = TEST_TBL.groupby("arm")[metrics_ms].agg(["mean", "std", "count"])
display(MS.round(4))
if len(SEEDS) == 1:
    print("SINGLE-SEED EXPERIMENT: the comparison does not cover training randomness (only test sampling, via the bootstrap).")

# %% [markdown]
### 9c. Per-class, per-client and confusion analysis (all seeds; plots for the first seed)

# %%
# ===================== 9c. Per-class / per-client =====================
labels_all = list(range(NUM_CLASSES))
pc_rows, cl_rows = [], []
for (arm, seed), t in sorted(TEST.items()):
    d = t["pred"]
    p_, r_, f_, s_ = precision_recall_fscore_support(d.y, d.p, labels=labels_all, zero_division=0)
    npred = np.bincount(d.p, minlength=NUM_CLASSES)
    pc_rows += [dict(arm=arm, seed=seed, class_name=CLASS_NAMES[i], clients_with_class=int(coverage[CLASS_NAMES[i]]),
                     support=int(s_[i]), n_predicted=int(npred[i]), precision=p_[i], recall=r_[i], f1=f_[i]) for i in labels_all]
    for c in CLIENTS:
        q = t["per"][c]
        cl_rows.append(dict(arm=arm, seed=seed, client=c, n_test=q["n"], accuracy=q["acc"], macro_f1=q["macro_f1"],
                            family_acc=q["family_acc"], out_of_space_rate=q["out_of_space_rate"],
                            client_aware_accuracy=q["acc_client_aware"], val_accuracy=t["val_per"][c]["acc"],
                            status="ok" if q["n"] >= CONFIG["min_test_images_per_client"] else "insufficient"))
PER_CLASS = pd.DataFrame(pc_rows)
PER_CLIENT = pd.DataFrame(cl_rows)
PER_CLASS.to_csv(EXP_DIR / "per_class_test.csv", index=False)
PER_CLIENT.to_csv(EXP_DIR / "per_client_test.csv", index=False)
s0 = SEEDS[0]
cmp_cls = (PER_CLASS[PER_CLASS.seed == s0].pivot(index="class_name", columns="arm", values=["recall", "precision", "n_predicted"])
           .reindex(CLASS_NAMES))
cmp_cls[("recall", "B-A")] = cmp_cls[("recall", B_)] - cmp_cls[("recall", A_)]
cmp_cls.insert(0, ("support", ""), PER_CLASS[(PER_CLASS.seed == s0) & (PER_CLASS.arm == A_)].set_index("class_name").support)
cmp_cls.insert(1, ("clients", ""), coverage)
display(cmp_cls.round(3))
display(PER_CLIENT[PER_CLIENT.seed == s0].pivot(index="client", columns="arm",
                                                values=["accuracy", "macro_f1", "out_of_space_rate", "client_aware_accuracy"]).round(4))
grp = PER_CLASS.assign(coverage_group=np.where(PER_CLASS.clients_with_class == 1, "single-client classes", "multi-client classes"))
display(grp.groupby(["arm", "coverage_group"])[["recall", "precision", "f1"]].mean().round(4)
        .rename_axis(["arm", "class group (mean over classes and seeds)"]))

fig, ax = plt.subplots(1, 2, figsize=(26, 11))
for a, arm in zip(ax, (A_, B_)):
    d = TEST[(arm, s0)]["pred"]
    cm = confusion_matrix(d.y, d.p, labels=labels_all)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im_ = a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im_, ax=a, fraction=0.046)
    a.set_xticks(labels_all, CLASS_NAMES, rotation=50, ha="right", fontsize=8)
    a.set_yticks(labels_all, CLASS_NAMES, fontsize=8)
    a.set_xlabel("predicted")
    a.set_ylabel("true")
    a.set_title(f"{arm} seed {s0}: pooled test, row-normalised (counts in cells)")
    for i in labels_all:
        for j in labels_all:
            if cm[i, j]:
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5, color="white" if cmn[i, j] > 0.5 else "black")
fig.tight_layout()
fig.savefig(EXP_DIR / f"confusion_matrices_seed{s0}.png", dpi=120)
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(20, 0.42 * NUM_CLASSES + 2))
yy = np.arange(NUM_CLASSES)
for a, met in zip(ax, ("recall", "precision")):
    for k_, arm in enumerate((A_, B_)):
        v = PER_CLASS[(PER_CLASS.seed == s0) & (PER_CLASS.arm == arm)].set_index("class_name").reindex(CLASS_NAMES)[met]
        a.barh(yy + (k_ - 0.5) * 0.4, v, height=0.4, label=arm)
    a.set_yticks(yy, [f"{c} (n={int(cmp_cls.loc[c, ('support', '')])}, {int(coverage[c])} cl.)" for c in CLASS_NAMES], fontsize=8)
    a.set_xlim(0, 1)
    a.set_title(f"Per-class test {met}, seed {s0}")
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(EXP_DIR / f"per_class_recall_precision_seed{s0}.png", dpi=120)
plt.show()

# %% [markdown]
### 9d. Context: previous FedAvg run and the centralized baseline (same test images)
This is context only. The previous run used a different selection metric and weight decay on the head, and the centralized model is a non-federated upper reference.

# %%
# ===================== 9d. Context comparison =====================
ctx = [dict(model=f"{arm} seed {seed} (this experiment)", test_acc=t["pooled"]["acc"], macro_f1=t["pooled"]["macro_f1"],
            weighted_f1=t["pooled"]["weighted_f1"], mean_client_acc=t["pooled"]["mean_client_acc"]) for (arm, seed), t in sorted(TEST.items())]
if PREV_RUN_DIR is not None:
    pt = pr_res["test"]
    ctx.append(dict(model=f"previous FedAvg {PREV_RUN_DIR.name} (read from file)", test_acc=pt["pooled_accuracy"],
                    macro_f1=pt["macro_f1"], weighted_f1=pt["weighted_f1"], mean_client_acc=pt["mean_client_accuracy"]))
central = None
if CENTRAL_V2_RUNS.exists():
    for d in sorted(CENTRAL_V2_RUNS.iterdir(), reverse=True):
        f_ = d / "results.json"
        if f_.exists():
            r_ = json.loads(f_.read_text())
            if not r_.get("smoke_test") and r_.get("split_sha256") == SPLIT_SHA256:
                central = r_
                break
if central is not None:
    ctx.append(dict(model=f"centralized EfficientNetV2-S v2 {central['run_id']} (non-federated reference)",
                    test_acc=central["test"]["accuracy"], macro_f1=central["test"]["macro_f1"],
                    weighted_f1=central["test"]["weighted_f1"],
                    mean_client_acc=float(np.mean([r["accuracy"] for r in central["source_wise"]]))))
CTX = pd.DataFrame(ctx)
CTX.to_csv(EXP_DIR / "context_comparison.csv", index=False)
display(CTX.round(4).set_index("model"))
if LEAK_EXCLUDE:
    print(f"Caution: {len(LEAK_EXCLUDE)} val/test images were excluded by the re-audit, so the test set differs slightly "
          "from the previous run's.")

# %% [markdown]
## 10. Overfitting and underfitting analysis
Indicators computed from the logs. A small gap alone is not taken as proof that there is no overfitting.
- **Generalization gap:** train-probe accuracy (global model, training images, no augmentation) minus validation accuracy, at the selected round.
- **Overfitting signal:** validation loss rises after its minimum while train-probe loss keeps falling.
- **Underfitting signal:** both train-probe and validation accuracy stay below 0.85, or the best round is the last round (more rounds might still help).
- **Client drift:** the gap between local training accuracy (after local steps) and the global train-probe accuracy.

# %%
# ===================== 10. Fit diagnostics =====================
diag = []
for (arm, seed), st in sorted(RUNS.items()):
    R = pd.DataFrame(st["rounds"])
    b = st["best"]["round"]
    rb = R[R["round"] == b].iloc[0]
    imin = R.val_loss.idxmin()
    diag.append(dict(arm=arm, seed=seed, selected_round=b, last_round=int(R["round"].iat[-1]),
                     probe_acc=rb.probe_acc, val_acc=rb.val_acc, gap_probe_minus_val=rb.probe_acc - rb.val_acc,
                     local_train_acc=rb.train_acc, drift_local_minus_probe=rb.train_acc - rb.probe_acc,
                     overfit_signal=bool(R.val_loss.iat[-1] > R.val_loss.min() + 0.05 and R.probe_loss.iat[-1] < R.probe_loss.iat[imin]),
                     underfit_signal=bool(rb.probe_acc < 0.85 and rb.val_acc < 0.85), best_is_last=b == int(R["round"].iat[-1]),
                     test_minus_val_acc=TEST[(arm, seed)]["pooled"]["acc"] - TEST[(arm, seed)]["val"]["acc"]))
DIAG = pd.DataFrame(diag)
DIAG.to_csv(EXP_DIR / "fit_diagnostics.csv", index=False)
display(DIAG.round(4).set_index(["arm", "seed"]))
probe_rows = []
for (a, s) in sorted(RUNS):
    best_state = torch.load(EXP_DIR / f"{a}_seed{s}" / "best_global.pth", map_location="cpu", weights_only=False)["global_state"]
    for c, q in evaluate_global(net, best_state, CLIENTS, "train_probe")[1].items():
        probe_rows.append(dict(arm=a, seed=s, client=c, probe_acc=q["acc"]))
probe_c = pd.DataFrame(probe_rows)
display(probe_c.pivot_table(index="client", columns=["arm", "seed"], values="probe_acc").round(4)
        .rename_axis("train-probe accuracy of the SELECTED global model"))

# %% [markdown]
## 11. The 90% target: verdict and evidence-based diagnosis

The cell below states whether the target was met and **why or why not**, using only measured quantities:

| Candidate cause | Evidence used |
|---|---|
| Class coverage | Recall of single-client vs. multi-client classes; number of zero-prediction classes |
| Non-IID label shift | Out-of-client-space prediction rate; gain from client-aware inference (an upper bound on what fixing cross-client confusion could give) |
| Aggregation dominance | Per-client test accuracy: large clients vs. small clients |
| Optimization / under-training | Best round = last round; low train-probe accuracy |
| Overfitting / data quality | Train-probe vs. validation gap; validation vs. test difference; the hardest look-alike confusions |

Accuracy alone does not count as success. If the target is reached, macro-F1 and minority-class recall are checked too.

# %%
# ===================== 11. Target verdict + diagnosis =====================
target = CONFIG["target_test_acc"]
VERDICT = []
for (arm, seed), t in sorted(TEST.items()):
    p = t["pooled"]
    pcs = PER_CLASS[(PER_CLASS.arm == arm) & (PER_CLASS.seed == seed)]
    pcl = PER_CLIENT[(PER_CLIENT.arm == arm) & (PER_CLIENT.seed == seed)].set_index("client")
    d = t["pred"]
    off = d[d.y != d.p].groupby(["canonical_class", "predicted_class"]).size().sort_values(ascending=False).head(3)
    VERDICT.append(dict(
        arm=arm, seed=seed, test_acc=p["acc"], target_met=bool(p["acc"] >= target), macro_f1=p["macro_f1"],
        min_class_recall=pcs.recall[pcs.support > 0].min(),
        single_client_recall=pcs[pcs.clients_with_class == 1].recall.mean(), multi_client_recall=pcs[pcs.clients_with_class > 1].recall.mean(),
        zero_pred_classes=p["zero_pred_classes"], oos_rate=p["out_of_space_rate"],
        client_aware_acc_gain=p["acc_client_aware"] - p["acc"],
        large_clients_acc=pcl.loc[["paddy_doctor", "sethy"], "accuracy"].mean(),
        small_clients_acc=pcl.loc[["bd_rice8", "philippines", "riceleafbd"], "accuracy"].mean(),
        best_is_last=bool(DIAG[(DIAG.arm == arm) & (DIAG.seed == seed)].best_is_last.iat[0]),
        top_confusions="; ".join(f"{a}->{b} ({n})" for (a, b), n in off.items())))
VERDICT = pd.DataFrame(VERDICT)
VERDICT.to_csv(EXP_DIR / "target_diagnosis.csv", index=False)
display(VERDICT.round(4).set_index(["arm", "seed"]).T)
for v in VERDICT.itertuples():
    causes = []
    if v.single_client_recall < v.multi_client_recall - 0.15:
        causes.append(f"class coverage (single-client recall {v.single_client_recall:.2f} vs multi-client {v.multi_client_recall:.2f})")
    if v.client_aware_acc_gain > 0.02:
        causes.append(f"cross-client label-space confusion (client-aware inference would add {v.client_aware_acc_gain:+.3f})")
    if v.large_clients_acc - v.small_clients_acc > 0.15:
        causes.append(f"aggregation dominance / client heterogeneity (large clients {v.large_clients_acc:.2f} vs small {v.small_clients_acc:.2f})")
    if v.best_is_last:
        causes.append("possible under-training (best round = last round)")
    status = "MET" if v.target_met else "NOT met"
    extra = "" if not v.target_met else (" — but macro-F1 / minority recall are weak" if v.macro_f1 < 0.8 or v.min_class_recall < 0.5 else
                                         " — macro-F1 and minority recall are also acceptable")
    print(f"{v.arm} seed {v.seed}: 90% target {status} (pooled test acc {v.test_acc:.4f}, macro-F1 {v.macro_f1:.4f}){extra}")
    print("   main measured causes: " + ("; ".join(causes) if causes else "none of the screened causes stands out"))

# %% [markdown]
## 12. Saved results

# %%
# ===================== 12. Results + index =====================
results = dict(
    experiment="fedavg_masked_local_loss_efficientnetv2_s", experiment_id=EXPERIMENT_ID, exp_dir=str(EXP_DIR), smoke_test=SMOKE_TEST,
    created_at=datetime.now().isoformat(timespec="seconds"), clients=CLIENTS, class_names=CLASS_NAMES, arms=ARMS, seeds=SEEDS,
    config=json.loads(json.dumps(CONFIG, default=str)), split_fingerprint=SPLIT_FINGERPRINT, environment=ENV,
    validation_ablation=VAL_ABL.to_dict("records"), test_ablation=TEST_TBL.to_dict("records"),
    paired_bootstrap_B_minus_A=PAIRED.to_dict("records"), per_client_test=PER_CLIENT.to_dict("records"),
    per_class_test=PER_CLASS.to_dict("records"), fit_diagnostics=DIAG.to_dict("records"), target=VERDICT.to_dict("records"),
    context=CTX.to_dict("records"), test_access_count=len(access),
    note="Checkpoints selected on pooled validation (val_acc_f1_mean); test evaluated after all runs finished."
         + (" SMOKE TEST — not a valid result." if SMOKE_TEST else "") + (" SINGLE SEED." if len(SEEDS) == 1 else ""))
(EXP_DIR / "experiment_results.json").write_text(json.dumps(results, indent=2, default=float))
idx_path = EXP_ROOT / ("_smoke" if SMOKE_TEST else "") / "experiments_index.csv"
rows = [dict(experiment_id=EXPERIMENT_ID, smoke=SMOKE_TEST, profile=PROFILE, arm=r.arm, seed=r.seed, selected_round=r.round,
             test_acc=r.test_acc, test_macro_f1=r.test_macro_f1, test_mean_client_acc=r.test_mean_client_acc,
             zero_pred_classes=r.test_zero_pred_classes, target_90_met=bool(r.test_acc >= target), split_sha256=SPLIT_SHA256)
        for r in TEST_TBL.itertuples()]
idx_df = pd.concat([pd.read_csv(idx_path), pd.DataFrame(rows)]) if idx_path.exists() else pd.DataFrame(rows)
idx_df.drop_duplicates(subset=["experiment_id", "arm", "seed"], keep="last").to_csv(idx_path, index=False)
expected = ["experiment_config.json", "experiment_log.txt", "class_mapping.csv", "class_counts_client_partition.csv",
            "client_class_masks.csv", "ablation_validation.csv", "ablation_test.csv", "paired_bootstrap_B_minus_A.csv",
            "per_class_test.csv", "per_client_test.csv", "fit_diagnostics.csv", "target_diagnosis.csv", "experiment_results.json"]
expected += [f"{a}_seed{s}/{f}" for a, s in sorted(RUNS) for f in
             ("best_global.pth", "final_global.pth", "last_round.pth", "round_history.csv", "client_training_history.csv",
              "per_class_val_history.csv", "head_history.csv", "test_predictions.csv", "train_complete.json")]
missing = [f for f in expected if not (EXP_DIR / f).exists()]
print(f"{EXP_DIR}: {len(expected) - len(missing)}/{len(expected)} artifacts" + (f"; MISSING {missing}" if missing else ""))
if SMOKE_TEST:
    print("SMOKE TEST: tiny subsets and 2 rounds; numbers above are NOT results.")
for h_ in list(log.handlers):
    h_.close()
    log.removeHandler(h_)

# %% [markdown]
## 13. Limitations and threats to validity

- **Not a new method.** Masked local loss belongs to the restricted-softmax family (FedRS with α = 0; related to FedAwS, FedLC and FedVLS). The contribution is a controlled evaluation in a real five-dataset federation.
- **Single seed by default.** The bootstrap CI covers test sampling only. Seed-to-seed variation in FL fine-tuning can be of the same size as the effect, so use `FMLL_SEEDS` for firmer claims.
- **Test set not unseen at the project level.** The same test images were evaluated by the centralized runs and by the previous FedAvg run. No setting here was tuned on them, but earlier work on this split has seen them.
- **Masking side effects.**
  - Absent-class outputs receive no negative evidence from other clients, so rare-class *precision* can fall.
  - The rows of single-client classes are trained by one client and diluted by FedAvg, because the other clients return them unchanged.
  - Masking does not touch the backbone's domain shift between clients, for example sethy's lesion crops vs. philippines' whole plants.
- **Aggregation dominance is not addressed.** The primary rule stays sample-count FedAvg, as requested.
- **Simulation.** Clients run sequentially on one GPU. There is no network, dropout or secure aggregation, and no formal privacy analysis. The client mask and class weights are derived from local labels; sharing the mask with the server would reveal a client's label set.
- **Reproducibility limits.** Data order is seeded per (seed, client, round, epoch). Augmentation randomness in loader threads and cuDNN kernels is not bitwise deterministic, so reruns can differ slightly.
- **Near-duplicate leakage in the established split.** The re-audit (3d) found near-copies that the original audit missed. They are excluded from evaluation, so the primary test set is smaller than the previous run's. Look-alikes that fall below the detector's thresholds may remain.
- **Pooled metrics** are dominated by paddy_doctor (≈ 51% of the test images). Per-client results must be read alongside them.
- **Cross-dataset copies.** philippines re-uses some sethy and paddy_doctor images. They stay at both clients but always in the same split; the family-weighted accuracy counts each family once.
- **Changes from the previous run** (selection metric, no weight decay on the head) apply to both arms. The previous run is therefore context, not a third arm.

# %% [markdown]
## 14. Conclusions and next research steps

**Write the conclusions only from the tables above** (`ablation_test.csv`, `paired_bootstrap_B_minus_A.csv`, `per_class_test.csv`, `target_diagnosis.csv`). Use these rules:
- Masking *improved* a metric only if the paired 95% CI excludes 0. With several seeds, the sign must also agree across seeds.
- Report precision **and** recall for the rare classes; a recall gain bought with a precision loss must be stated.
- State whether the 90% target was met, and give macro-F1 and the minimum class recall next to it.

**Next experiments, chosen by the dominant measured cause** (each is a separate, pre-registered ablation, not mixed into this one):

| If the evidence shows… | Next experiment |
|---|---|
| Single-client classes still at low recall, head biases diluted | Class-wise head aggregation: average row *c* only over clients that hold *c* (FedVLS / FedSLA-Lite style) |
| Large client-aware gain (cross-client confusion) | Logit calibration (FedLC) or FedRS with 0 < α < 1, to give absent classes weak negative evidence |
| Large gap between big and small clients | Client re-weighting ablation (e.g. √n or uniform weights) with the masked loss fixed |
| Best round = last round | More rounds or 1 local epoch (less drift), with the same budget for both arms |
| Local-vs-global drift high | FedProx / SCAFFOLD as *separate* arms (not a replacement for the primary method) |
| Look-alike confusions dominate (brown spot vs. narrow brown spot, sheath blight vs. sheath rot) | Data-quality review of those classes; higher resolution (288–384 px) |

Also listed as follow-up: class weighting off vs. on under masking (an interaction ablation), and more seeds.
