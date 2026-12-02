"""Build notebooks/FedAvg_Masked_Local_Loss_EfficientNetV2S.ipynb from its .tpl source and validate it.

Usage:  python tools/build_fedavg_masked_notebook.py [--force]
Reuses the cell parser and validator of build_combined_notebook.py (imported, not modified).
An existing notebook is not overwritten unless --force is given.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_combined_notebook import parse_cells, to_notebook, validate  # noqa: E402

import json  # noqa: E402

TPL = HERE / "fedavg_masked_local_loss_notebook.tpl"
OUT = HERE.parent / "notebooks" / "FedAvg_Masked_Local_Loss_EfficientNetV2S.ipynb"


def main(force=False):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and not force:
        print(f"skip (exists): {OUT}")
    else:
        nb = to_notebook(parse_cells(TPL.read_text(encoding="utf-8")), "fedavg-masked")
        OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote: {OUT}")
    n_cells, n_code = validate(OUT)
    print(f"  valid JSON + syntax: {n_cells} cells ({n_code} code)")


if __name__ == "__main__":
    main(force="--force" in sys.argv[1:])
