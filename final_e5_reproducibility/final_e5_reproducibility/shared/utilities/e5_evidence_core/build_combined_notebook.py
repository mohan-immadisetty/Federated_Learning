"""Build the combined-dataset EfficientNetV2-S notebooks from their .tpl sources and validate them.

Usage:  python tools/build_combined_notebook.py [v1] [v2] [fed] [--force]
With no name, all are built. An existing notebook is not overwritten unless --force is given.
"""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB_DIR = HERE.parent / "notebooks" / "combined_dataset"
NOTEBOOKS = {
    "v1": ("combined_efficientnetv2_s_notebook.tpl", NB_DIR / "EfficientNetV2_S_Combined_Rice_Datasets.ipynb"),
    "v2": ("combined_efficientnetv2_s_v2_notebook.tpl", NB_DIR / "EfficientNetV2_S_Combined_Rice_Datasets_v2.ipynb"),
    "fed": ("federated_efficientnetv2_s_notebook.tpl", HERE.parent / "notebooks" / "efficientnetv2_s_federated_five_clients.ipynb"),
}


def parse_cells(text):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind:
                cells.append((kind, "\n".join(buf).strip("\n")))
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    cells.append((kind, "\n".join(buf).strip("\n")))
    return cells


def to_notebook(cells, prefix):
    nb_cells = []
    for i, (kind, src) in enumerate(cells):
        cell = dict(cell_type=kind, id=f"{prefix}-{i:02d}", metadata={}, source=src.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb_cells.append(cell)
    return dict(
        cells=nb_cells,
        metadata=dict(kernelspec=dict(display_name="Python 3 (ipykernel)", language="python", name="python3"),
                      language_info=dict(name="python", version="3.12")),
        nbformat=4, nbformat_minor=5,
    )


def validate(path, allow_outputs=False):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and isinstance(nb["cells"], list) and nb["cells"]
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids)), "duplicate cell ids"
    code = []
    for c in nb["cells"]:
        assert c["cell_type"] in ("markdown", "code") and isinstance(c["source"], list)
        if c["cell_type"] == "code":
            if not allow_outputs:
                assert c["outputs"] == [] and c["execution_count"] is None
            src = "".join(c["source"])
            ast.parse(src)  # each cell on its own
            code.append(src)
    ast.parse("\n\n".join(code))  # and the whole notebook as one program
    return len(nb["cells"]), len(code)


def main(names, force=False):
    for name in names:
        tpl, out = NOTEBOOKS[name]
        text = (HERE / tpl).read_text(encoding="utf-8")
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and not force:
            print(f"skip (exists): {out}")
        else:
            prefix = {"v1": "combined-effnetv2s", "v2": "combined-effnetv2s-v2", "fed": "fed-effnetv2s"}[name]
            out.write_text(json.dumps(to_notebook(parse_cells(text), prefix), indent=1, ensure_ascii=False) + "\n",
                           encoding="utf-8")
            print(f"wrote: {out}")
        n_cells, n_code = validate(out)
        print(f"  valid JSON + syntax: {n_cells} cells ({n_code} code)")


if __name__ == "__main__":
    args = sys.argv[1:]
    main([a for a in args if a in NOTEBOOKS] or list(NOTEBOOKS), force="--force" in args)
