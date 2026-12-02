"""Standalone GPU feature extraction for the rice FL project (runs on any machine with an NVIDIA GPU).

What it does
  1. Reads manifest.csv (21,731 rows: relative image path + expected md5), checks that every file exists and has the expected md5.
  2. Extracts frozen DINOv2 features exactly as the main pipeline does: RGB, EXIF-transposed, bicubic resize to 224x224
     (no crop), ImageNet normalization, feature = [CLS token, mean patch token].
  3. Saves features_<model>.npy (row i = manifest row i) and run_info_<model>.json (GPU, library versions, time, sha256 of the .npy).
No other project code is needed. Usage:
    python extract_gpu.py --data-root D:\\data --model facebook/dinov2-base --batch 16
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DS(Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = ImageOps.exif_transpose(Image.open(self.paths[i])).convert("RGB")
        im = im.resize((self.size, self.size), Image.BICUBIC)
        arr = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder that contains paddy_doctor, sethy, riceleafbd, bd_rice8, philippines")
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--manifest", default=str(Path(__file__).with_name("manifest.csv")))
    ap.add_argument("--skip-md5", action="store_true", help="skip checksum verification (not recommended)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test; output is NOT valid for the project)")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch. Install the CUDA build of PyTorch (see README.md). Stopping on purpose: CPU and GPU features must not be mixed.")
    man = pd.read_csv(a.manifest)
    if a.limit:
        man = man.iloc[: a.limit]
    root = Path(a.data_root)
    paths = [str(root / p) for p in man.rel_path]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} files missing, first: {missing[:3]}. Check --data-root and that the folders were copied completely.")

    if not a.skip_md5:
        t0 = time.time(); bad = []
        for i, (p, want) in enumerate(zip(paths, man.md5)):
            if md5_of(p) != want:
                bad.append(p)
            if i % 2000 == 0:
                print(f"md5 check {i}/{len(paths)}", flush=True)
        if bad:
            sys.exit(f"{len(bad)} files differ from the expected md5 (first: {bad[:3]}). The copy is not identical to the original data.")
        print(f"all {len(paths)} files match their md5 ({time.time() - t0:.0f}s)")

    from transformers import AutoModel
    dev = torch.device("cuda")
    model = AutoModel.from_pretrained(a.model).eval().to(dev)
    dl = DataLoader(DS(paths, a.size), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    out = []; t0 = time.time()
    with torch.inference_mode():
        for k, xb in enumerate(dl):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                h = model(pixel_values=xb.to(dev)).last_hidden_state
                f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            out.append(f.float().cpu())
            if k % 50 == 0:
                print(f"batch {k}/{len(dl)}  {time.time() - t0:.0f}s", flush=True)
    feats = torch.cat(out).numpy().astype(np.float32)
    assert feats.shape[0] == len(paths) and np.isfinite(feats).all(), "wrong shape or NaN/inf in features"

    tag = a.model.split("/")[-1] + ("_SMOKE" if a.limit else "")
    npy = Path(f"features_{tag}.npy"); np.save(npy, feats)
    info = dict(model=a.model, shape=list(feats.shape), seconds=round(time.time() - t0, 1), batch=a.batch, size=a.size,
                gpu=torch.cuda.get_device_name(0), vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
                torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(), platform=platform.platform(),
                sha256=hashlib.sha256(npy.read_bytes()).hexdigest(), md5_verified=not a.skip_md5, manifest_rows=len(man), smoke=bool(a.limit))
    Path(f"run_info_{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
