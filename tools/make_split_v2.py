"""Make the fixed Messidor-2 split for multi-source training (data split "split_v2").

Messidor-2 has two images per patient (left + right eye). Both eyes must land in the SAME
part, or the test set would contain eyes of patients the model saw in training (leakage).
The Kaggle copy has no patient list, so we group conservatively:
  * IMxxxxxx images (Brest part): numbers that follow each other (n, n+1, ...) form one group.
  * 2005xxxx_xxxxx_0x00_PP images (original Messidor): all images from the same DAY and the
    same department (0100/0200/0400) form one group. A patient's two eyes are always taken in
    the same session, so they can't be separated. Groups are bigger than needed, which is safe.

Groups are split 50 % train / 15 % val / 35 % test (stratified by grade, seed 42).

Output: src/splits/messidor2_split_v2.csv  (image, label, group, split)
Then:   v01's predictions are re-scored on exactly the new held-out parts, so v02 can be
        compared fairly → results/tables/v01_on_split_v2.csv

Usage:  python tools/make_split_v2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from metrics import summary_metrics  # noqa: E402

V01 = ROOT / "experiments" / "v01_effnetb3_baseline" / "predictions"
OUT = ROOT / "src" / "splits" / "messidor2_split_v2.csv"


def group_of(names: pd.Series) -> pd.Series:
    stem = names.str.split("/").str[1].str.replace(".png", "", regex=False)
    groups = pd.Series(index=names.index, dtype=object)
    im = stem.str.startswith("im")
    # Brest part: chains of consecutive numbers
    nums = stem[im].str[2:].astype(int).sort_values()
    chain = (nums.diff() != 1).cumsum()
    groups[nums.index] = "im_" + chain.astype(str)
    # original Messidor: day + department
    parts = stem[~im].str.split("_")
    groups[~im] = "m_" + parts.str[0] + "_" + parts.str[2]
    return groups


def main():
    d = pd.read_csv(V01 / "predictions_messidor2.csv")
    d["group"] = group_of(d.image)

    # 20 folds over groups: 10 → train, 3 → val, 7 → test  (50 / 15 / 35 %)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
    fold = np.empty(len(d), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(d, d.label, d.group)):
        fold[idx] = k
    d["split"] = np.where(fold < 10, "train", np.where(fold < 13, "val", "test"))

    # safety checks
    assert d.groupby("group").split.nunique().max() == 1, "a patient group crosses splits"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d[["image", "label", "group", "split"]].to_csv(OUT, index=False)

    tab = d.groupby("split").label.value_counts().unstack(fill_value=0)
    tab["total"] = tab.sum(axis=1)
    print(f"{d.group.nunique()} patient groups\n{tab}\nwrote {OUT}")

    # v01 re-scored on the new held-out parts (same images v02 will be tested on)
    probs_cols = [f"p{g}" for g in range(5)]
    rows = []
    idr = pd.read_csv(V01 / "predictions_idrid.csv")
    sets = {
        "messidor2_val": d[d.split == "val"],
        "messidor2_test": d[d.split == "test"],
        "idrid_test": idr[idr.image.str.contains("/test_")],
    }
    m2 = pd.read_csv(V01 / "predictions_messidor2.csv").set_index("image")
    for name, s in sets.items():
        src = idr.set_index("image").loc[s.image] if name.startswith("idrid") else m2.loc[s.image]
        m = summary_metrics(src[probs_cols].values, src.label.values)
        m["set"] = name
        rows.append(m)
    res = pd.DataFrame(rows).set_index("set")
    out = ROOT / "results" / "tables" / "v01_on_split_v2.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out)
    print("\nv01 on the split_v2 held-out parts:")
    print(res[["n", "qwk", "accuracy", "f1_macro", "referable_auc", "referable_sensitivity"]].round(3))


if __name__ == "__main__":
    main()
