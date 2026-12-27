"""Convert kaggle/*.py (cells marked with '# %%') into importable .ipynb files.

Usage:  python tools/py2nb.py            # converts every kaggle/*.py
Edit the .py files, then re-run this. Never edit the .ipynb by hand.
"""
import json
import sys
from pathlib import Path


def convert(py: Path) -> Path:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
        lines = text.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    for line in py.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()

    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = py.with_suffix(".ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent.parent / "kaggle"
    targets = [Path(a) for a in sys.argv[1:]] or sorted(folder.glob("*.py"))
    for p in targets:
        print("wrote", convert(p))
