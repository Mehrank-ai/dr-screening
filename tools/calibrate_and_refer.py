"""Step 5: calibration + "refer when unsure" (Objective 2). Runs on the laptop in seconds.

What it does, for one experiment:
  1. Temperature scaling: one number T that softens or sharpens the model's probabilities,
     fitted on the VALIDATION logits only (minimise negative log-likelihood).
  2. Calibration before/after on every set: ECE (15 bins), NLL, Brier score, reliability diagrams.
  3. Referral rule: if the calibrated confidence (top probability) is below a threshold tau, the image
     is not graded automatically but REFERRED to a human grader. tau is chosen on validation as the
     lowest threshold whose kept images reach the target accuracy (default 90 %).
  4. Risk-coverage (rejection) curves: accuracy / QWK on the kept images vs. the share of images kept.

Usage:  python tools/calibrate_and_refer.py v01_effnetb3_baseline [--target 0.90]
Reads   experiments/<RUN>/predictions/logits_<set>.npz      (the experiment folder is never changed)
Writes  results/calibration/<RUN>/  tables (*.csv), figures (*.png), calibration.json (T, tau: used by the app)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import qwk  # noqa: E402

N_BINS = 15
NICE = {"aptos_val": "APTOS val", "aptos_test": "APTOS test", "messidor2": "Messidor-2",
        "messidor2_val": "Messidor-2 val", "messidor2_test": "Messidor-2 test",
        "idrid": "IDRiD", "idrid_test": "IDRiD test"}


# ---------------------------------------------------------------- calibration
def nll(logits, y, T=1.0):
    return float(-log_softmax(logits / T, axis=1)[np.arange(len(y)), y].mean())


def fit_temperature(logits, y) -> float:
    r = minimize_scalar(lambda lt: nll(logits, y, np.exp(lt)), bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(r.x))


def ece(probs, y, n_bins=N_BINS):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            total += m.mean() * abs(acc - c)
            rows.append((lo, hi, int(m.sum()), acc, c))
    return float(total), pd.DataFrame(rows, columns=["bin_lo", "bin_hi", "n", "accuracy", "confidence"])


def brier(probs, y):
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


# ---------------------------------------------------------------- referral
def kept_metrics(probs, y, tau):
    conf, pred = probs.max(1), probs.argmax(1)
    keep = conf >= tau
    out = dict(tau=round(float(tau), 4), n=len(y), kept=int(keep.sum()), coverage=float(keep.mean()),
               referred=int((~keep).sum()))
    if keep.sum() >= 2:
        yk, pk = y[keep], pred[keep]
        out["accuracy_kept"] = float((pk == yk).mean())
        out["qwk_kept"] = qwk(yk, pk) if len(np.unique(yk)) > 1 else float("nan")
        ref, pref = yk >= 2, pk >= 2
        out["ref_sens_kept"] = float(pref[ref].mean()) if ref.any() else float("nan")
        out["ref_spec_kept"] = float((~pref[~ref]).mean()) if (~ref).any() else float("nan")
    if (~keep).any():
        out["accuracy_referred"] = float((pred[~keep] == y[~keep]).mean())
    # missed referable eyes that were auto-cleared (the dangerous error): referable, kept, predicted < 2
    out["missed_referable_auto"] = int(((y >= 2) & keep & (pred < 2)).sum())
    return out


def curve(probs, y, n=101):
    taus = np.unique(np.concatenate([[0.0], np.quantile(probs.max(1), np.linspace(0, 0.99, n))]))
    return pd.DataFrame([kept_metrics(probs, y, t) for t in taus])


def aurc(probs, y):
    """Area under the risk-coverage curve (lower = better ranking of errors). Reject most-unsure first."""
    order = np.argsort(-probs.max(1))
    err = (probs.argmax(1)[order] != y[order]).astype(float)
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    return float(risk.mean())


def choose_tau(probs, y, target):
    """Lowest threshold whose kept validation images reach the target accuracy (keeps the most images)."""
    for t in np.sort(np.unique(probs.max(1))):
        m = kept_metrics(probs, y, t)
        if m.get("accuracy_kept", 0) >= target and m["kept"] >= 20:
            return float(t)
    return float(np.sort(probs.max(1))[-20])


# ---------------------------------------------------------------- figures
def figures(sets, cal, T, tau, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
    BLUE, ORANGE, GREEN, GREY = "#2563eb", "#d97706", "#059669", "#475569"

    # reliability diagrams: one panel per set, before vs after
    names = list(sets)
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.4), squeeze=False)
    for ax, s in zip(axes[0], names):
        lg, y = sets[s]
        for probs, col, lab, mk in [(softmax(lg, 1), ORANGE, "before", "s"), (softmax(lg / T, 1), BLUE, "after", "o")]:
            e, b = ece(probs, y)
            ax.plot(b.confidence, b.accuracy, marker=mk, ms=4, color=col, lw=1.5, label=f"{lab} (ECE {e:.3f})")
        ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
        ax.set(xlim=(0.15, 1), ylim=(0, 1), xlabel="confidence", title=NICE.get(s, s))
        ax.grid(alpha=.3); ax.legend(fontsize=8, loc="upper left")
    axes[0][0].set_ylabel("accuracy")
    fig.suptitle(f"Reliability diagrams, before and after temperature scaling (T = {T:.2f})")
    fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=300); plt.close(fig)

    # risk-coverage: accuracy on kept images vs coverage
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    cols = [BLUE, GREEN, ORANGE, GREY, "#7c3aed", "#db2777"]
    for (s, (lg, y)), c in zip(sets.items(), cols):
        cv = curve(softmax(lg / T, 1), y)
        ax[0].plot(cv.coverage, cv.accuracy_kept, color=c, lw=1.8, label=NICE.get(s, s))
        ax[1].plot(cv.coverage, cv.qwk_kept, color=c, lw=1.8, label=NICE.get(s, s))
        p = kept_metrics(softmax(lg / T, 1), y, tau)
        ax[0].plot(p["coverage"], p["accuracy_kept"], "o", color=c, ms=6, mec="white")
    for a, t in zip(ax, ["Accuracy on kept images", "QWK on kept images"]):
        a.set(xlabel="coverage (share graded automatically)", title=t, xlim=(0.2, 1.01)); a.grid(alpha=.3)
        a.invert_xaxis()
    ax[0].legend(fontsize=8); ax[0].set_ylabel("score")
    fig.suptitle(f"Referral (rejection) curves: refer the least confident images first. Dots = chosen threshold tau = {tau:.2f}")
    fig.tight_layout(); fig.savefig(out / "risk_coverage.png", dpi=300); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--target", type=float, default=0.90, help="accuracy wanted on auto-graded val images")
    a = ap.parse_args()
    pred_dir = ROOT / "experiments" / a.run / "predictions"
    out = ROOT / "results" / "calibration" / a.run
    out.mkdir(parents=True, exist_ok=True)

    sets = {}
    for f in sorted(pred_dir.glob("logits_*.npz")):
        d = np.load(f, allow_pickle=True)
        sets[f.stem.removeprefix("logits_")] = (d["logits"].astype(np.float64), d["labels"].astype(int))
    val = [s for s in sets if s.endswith("_val")]
    assert val, "no *_val logits found"
    lv = np.concatenate([sets[s][0] for s in val]); yv = np.concatenate([sets[s][1] for s in val])

    T = fit_temperature(lv, yv)
    tau = choose_tau(softmax(lv / T, 1), yv, a.target)
    print(f"{a.run}: fitted on {val} (n={len(yv)})  ->  T = {T:.3f},  tau = {tau:.3f} for {a.target:.0%} accuracy")

    cal_rows, ref_rows = [], []
    for s, (lg, y) in sets.items():
        p0, p1 = softmax(lg, 1), softmax(lg / T, 1)
        cal_rows.append(dict(set=s, n=len(y), ece_before=ece(p0, y)[0], ece_after=ece(p1, y)[0],
                             nll_before=nll(lg, y), nll_after=nll(lg, y, T),
                             brier_before=brier(p0, y), brier_after=brier(p1, y),
                             aurc=aurc(p1, y), accuracy_all=float((p1.argmax(1) == y).mean()),
                             qwk_all=qwk(y, p1.argmax(1))))
        r = kept_metrics(p1, y, tau); r["set"] = s; ref_rows.append(r)
        curve(p1, y).to_csv(out / f"referral_curve_{s}.csv", index=False)

    cal = pd.DataFrame(cal_rows).set_index("set"); cal.to_csv(out / "calibration.csv")
    ref = pd.DataFrame(ref_rows).set_index("set"); ref.to_csv(out / "referral_summary.csv")
    (out / "calibration.json").write_text(json.dumps(dict(
        run=a.run, temperature=round(T, 4), tau=round(tau, 4), target_accuracy=a.target,
        fitted_on=val, n_val=int(len(yv)), confidence="max softmax(logits / T)"), indent=2))
    figures(sets, cal, T, tau, out)

    pd.set_option("display.width", 160)
    print("\nCalibration:\n", cal.round(3).to_string())
    cols = ["n", "coverage", "referred", "accuracy_kept", "qwk_kept", "ref_sens_kept", "ref_spec_kept",
            "accuracy_referred", "missed_referable_auto"]
    print(f"\nReferral at tau = {tau:.3f}:\n", ref[cols].round(3).to_string())
    print("\nwrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
