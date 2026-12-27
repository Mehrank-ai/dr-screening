"""
Make the thesis figures that are drawn from numbers (no images needed).

Run (any Python with matplotlib + pandas, e.g. anaconda):
    python tools/make_thesis_figures.py            # uses the default experiment below
    python tools/make_thesis_figures.py v02_xxx    # figures for another experiment

Reads   experiments/<RUN>/logs/history.csv and experiments/<RUN>/tables/metrics.csv
Writes  results/figures/<RUN-version>_*.png  (300 dpi, versioned)
Copies  the same figures to ../Thesis/midterm/Figures/ under stable names used by the LaTeX.

Flow charts are NOT made here: they are vector TikZ files in Thesis/midterm/Figures/tikz/.
"""
from pathlib import Path
import shutil, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else "v01_effnetb3_baseline"
VER = RUN.split("_")[0]                     # "v01"

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / RUN
OUT = ROOT / "results" / "figures"
THESIS = ROOT.parent / "Thesis" / "midterm" / "Figures"
OUT.mkdir(parents=True, exist_ok=True); THESIS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11})
BLUE, ORANGE, GREEN, GREY = "#2563eb", "#d97706", "#059669", "#475569"


def save(fig, name, versioned=True):
    p = OUT / (f"{VER}_{name}" if versioned else name)
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    shutil.copy(p, THESIS / name)
    print("saved", p.relative_to(ROOT))


def class_distribution():
    """Data version v2 (notebook 01 version 2). Not tied to a model run."""
    # verified data-v2 counts (THESIS_LOG §1; results/tables/data_v2_distribution.csv); IDRiD = both parts
    counts = {"APTOS train": [1263, 259, 699, 135, 207], "APTOS val": [271, 55, 150, 29, 44],
              "APTOS test": [271, 56, 150, 29, 44], "Messidor-2": [1017, 270, 347, 75, 35],
              "IDRiD": [168, 25, 168, 93, 62]}
    df = pd.DataFrame(counts, index=[f"Grade {g}" for g in range(5)]).T
    pct = df.div(df.sum(1), axis=0) * 100
    colors = ["#059669", "#86efac", "#fbbf24", "#ea580c", "#dc2626"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    df.plot.bar(ax=axes[0], color=colors, width=0.8, edgecolor="white")
    axes[0].set_title("(a) Number of images per grade"); axes[0].set_ylabel("images")
    axes[0].tick_params(axis="x", rotation=0); axes[0].legend(fontsize=8, frameon=False)
    pct.plot.barh(ax=axes[1], stacked=True, color=colors, width=0.7, edgecolor="white", legend=False)
    axes[1].set_title("(b) Share of each grade (%)"); axes[1].set_xlim(0, 100); axes[1].invert_yaxis()
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "class_distribution.png", versioned=False)


def training_curves():
    h = pd.read_csv(EXP / "logs" / "history.csv")
    best = h.loc[h.val_qwk.idxmax()]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = [("train_loss", "val_loss", "Loss (error)", "(a) Loss goes down"),
              ("train_qwk", "val_qwk", "QWK", "(b) QWK goes up"),
              ("train_acc", "val_acc", "Accuracy", "(c) Accuracy goes up")]
    for ax, (tr, va, ylab, title) in zip(axes, panels):
        if tr in h:
            ax.plot(h.epoch, h[tr], "-o", ms=3, color=BLUE, label="training")
        ax.plot(h.epoch, h[va], "-o", ms=3, color=ORANGE, label="validation")
        ax.axvline(best.epoch, color=GREY, ls="--", lw=0.9)
        ax.set_xlabel("epoch"); ax.set_ylabel(ylab); ax.set_title(title)
        ax.set_xticks(range(0, int(h.epoch.max()) + 1, 5)); ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    axes[1].annotate(f"best epoch {int(best.epoch)}\nval QWK {best.val_qwk:.3f}",
                     xy=(best.epoch, best.val_qwk), xytext=(best.epoch - 9, best.val_qwk - 0.2),
                     fontsize=8.5, color=GREY, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    fig.tight_layout()
    save(fig, "training_curves.png")


def early_results():
    s = pd.read_csv(EXP / "tables" / "metrics.csv")
    s = s[s.set != "aptos_val"].reset_index(drop=True)
    names = {"aptos_test": "APTOS test\n(internal)", "messidor2": "Messidor-2\n(external)", "idrid": "IDRiD\n(external)"}
    metrics = [("qwk", "QWK"), ("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("referable_auc", "Referable AUC")]
    fig, ax = plt.subplots(figsize=(8, 3.6)); w = 0.2
    for i, (m, lab) in enumerate(metrics):
        xs = [j + (i - 1.5) * w for j in range(len(s))]
        bars = ax.bar(xs, s[m], w, label=lab, color=[BLUE, ORANGE, GREEN, GREY][i])
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=1)
    ax.set_xticks(range(len(s))); ax.set_xticklabels([names[x] for x in s.set])
    ax.set_ylim(0, 1.1); ax.legend(ncol=4, fontsize=8.5, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    save(fig, "early_results.png")


def confusion_matrix_figure():
    """Copy the run's own normalised confusion matrix for the internal test set."""
    src = EXP / "figures" / "cm_norm_aptos_test.png"
    shutil.copy(src, OUT / f"{VER}_cm_norm_aptos_test.png"); shutil.copy(src, THESIS / "cm_norm_aptos_test.png")


if __name__ == "__main__":
    print("experiment:", RUN)
    class_distribution(); training_curves(); early_results(); confusion_matrix_figure()
