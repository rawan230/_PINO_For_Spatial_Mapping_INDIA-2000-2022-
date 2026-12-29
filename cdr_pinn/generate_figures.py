"""
CDR-PINO figures, drawn from RESULT FILES only. No number is hard-coded; nothing is trained.

Inputs (CDR_PINN_Data/unified/, written by run_unified_protocol.py / term_magnitudes.py):
track_{A,B1,B2,B3}.json, pred_<tag>.npz, term_magnitudes_<tag>.json, optionally ckpt_A_full_s42.pt (map only);
and the classical same-cell predictions of Integrated_Analysis (bridge12_A__<model>_pino15.npz).

Figures (to CDR_PINN_Data/unified/figures/):
  1. cdr_ablation_by_track.png    test ROC-AUC per configuration and track (mean +/- SD over seeds)
  2. cdr_roc_pr_trackA.png        ROC / PR of the full CDR, the no-physics control and the classical same-cell models
  3. cdr_term_magnitudes.png      mean |term| of the CDR residual per checkpoint (log scale)
  4. cdr_susceptibility_map.png   only with --map: CPU rollout of ckpt_A_full_s42.pt, LSE-pooled

Usage:  python generate_figures.py [--unified_dir DIR] [--map]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score  # noqa: E402

CDR_DIR = os.path.dirname(os.path.abspath(__file__))
STEP8_DIR = os.path.dirname(CDR_DIR)
sys.path.insert(0, CDR_DIR)
DATA_DIR = os.path.join(STEP8_DIR, "CDR_PINN_Data")
UNIFIED_DIR = os.path.join(DATA_DIR, "unified")
from analyze_unified import BRIDGE_PRED_DIR  # noqa: E402

CONFIG_ORDER = ["nophys", "diff", "diffadv", "full", "full_local"]
CONFIG_LABEL = {"nophys": "No physics", "diff": "Diffusion", "diffadv": "Diff + adv", "full": "Full CDR",
                "full_local": "Full CDR, local operator"}
TRACKS = ["A", "B1", "B2", "B3"]


def load_track(U, track):
    f = os.path.join(U, f"track_{track}.json")
    return json.load(open(f))["results"] if os.path.exists(f) else []


def seed_means(results, cfg):
    """B1/B2: mean over folds/regions within a seed, then over seeds."""
    by_seed = {}
    for r in results:
        if r["config"] == cfg:
            by_seed.setdefault(r["seed"], []).append(r["test_auc"])
    v = [np.mean(x) for x in by_seed.values()]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) if v else None


def fig_ablation(U, out):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    cfgs = [c for c in CONFIG_ORDER if any(seed_means(load_track(U, t), c) for t in TRACKS)]
    width = 0.8 / max(len(cfgs), 1)
    for i, cfg in enumerate(cfgs):
        for j, tr in enumerate(TRACKS):
            sm = seed_means(load_track(U, tr), cfg)
            if sm is None:
                continue
            ax.bar(j + (i - (len(cfgs) - 1) / 2) * width, sm[0], width, yerr=sm[1], capsize=2,
                   color=plt.cm.tab10(i), label=CONFIG_LABEL[cfg] if j == 0 else None)
    ax.set_xticks(range(len(TRACKS)))
    ax.set_xticklabels(["A: random cells", "B1: spatial blocks", "B2: regions", "B3: held-out years"])
    ax.set_ylabel("Test ROC-AUC (mean ± SD over seeds)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("CDR-PINO physics ablation under one protocol")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cdr_ablation_by_track.png"), dpi=150)
    plt.close(fig)
    print("Saved cdr_ablation_by_track.png")


def fig_roc_pr(U, out, seed=42):
    series = []
    for cfg, lab in (("full", "CDR-PINO (full)"), ("nophys", "CDR-PINO, no physics")):
        f = os.path.join(U, f"pred_A_{cfg}_s{seed}.npz")
        if os.path.exists(f):
            z = np.load(f); series.append((lab, z["y"].astype(int), z["p"]))
    for tag, lab in (("RF_pino15", "Random Forest"), ("MaxEnt_pino15", "MaxEnt")):
        f = os.path.join(BRIDGE_PRED_DIR, f"bridge12_A__{tag}.npz")
        if os.path.exists(f):
            z = np.load(f); series.append((lab + " (15 variables)", z["y"].astype(int), z["p"]))
    if not series:
        print("fig_roc_pr: no predictions found"); return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for lab, y, p in series:
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        a1.plot(fpr, tpr, label=f"{lab} (AUC {roc_auc_score(y, p):.3f})")
        a2.plot(rc, pr, label=f"{lab} (AP {average_precision_score(y, p):.3f})")
    a1.plot([0, 1], [0, 1], "k:", lw=0.8)
    a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate"); a1.set_title("ROC, Track A (12 km cells)")
    a2.set_xlabel("Recall"); a2.set_ylabel("Precision"); a2.set_title("Precision-recall, Track A")
    for a in (a1, a2):
        a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cdr_roc_pr_trackA.png"), dpi=150)
    plt.close(fig)
    print("Saved cdr_roc_pr_trackA.png")


def fig_terms(U, out):
    files = sorted(glob.glob(os.path.join(U, "term_magnitudes_A_*_s42.json")))
    if not files:
        print("fig_terms: no term_magnitudes json found"); return
    names, rows = [], []
    for f in files:
        o = json.load(open(f)); s = o["summary"]
        names.append(o["tag"].replace("A_", "").replace("_s42", ""))
        rows.append([s["dudt"]["mean"], s["diff"]["mean"], s["adv"]["mean"], s["react"]["mean"], s["resid"]["mean"]])
    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = ["|du/dt|", "|D lap u|", "|v.grad u|", "|reaction|", "RMS residual"]
    w = 0.16
    for k in range(5):
        ax.bar(np.arange(len(names)) + (k - 2) * w, rows[:, k], w, label=labels[k])
    ax.set_yscale("log"); ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_ylabel("Mean magnitude (per month)"); ax.set_title("Physical consistency of trained fields (Track A, seed 42)")
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cdr_term_magnitudes.png"), dpi=150)
    plt.close(fig)
    print("Saved cdr_term_magnitudes.png")


def fig_map(U, out, tag="A_full_s42"):
    import torch
    from model import CDRPINN
    from preprocessing import load_tensors, covariate_stack, grid_metadata, N_INPUT_CHANNELS
    from run_unified_protocol import WIDTH, MODES, N_LAYERS
    ck = os.path.join(U, f"ckpt_{tag}.pt")
    if not os.path.exists(ck):
        print("fig_map: checkpoint not found"); return
    tensors, _, ndvi_f1, T = load_tensors("cpu")
    m = CDRPINN(n_input_channels=N_INPUT_CHANNELS, width=WIDTH, modes_h=MODES, modes_w=MODES, n_layers=N_LAYERS,
                operator="local" if "local" in tag else "fno")
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state"]); m.eval()
    H, W = ndvi_f1.shape
    with torch.no_grad():
        u = torch.zeros(1, 1, H, W); out_s = []
        for ti in range(T - 1):
            u = m(u, covariate_stack(tensors, ti)); out_s.append(torch.sigmoid(u[0, 0]))
        s = torch.stack(out_s, 0)
        pooled = (torch.logsumexp(5.0 * s, dim=0) / 5.0 - np.log(s.shape[0]) / 5.0).numpy()
    pooled = np.where(np.isnan(ndvi_f1), np.nan, pooled)
    fig, ax = plt.subplots(figsize=(6, 6.4))
    im = ax.imshow(pooled, cmap="YlOrRd", extent=[68.20, 97.40, 6.75, 37.09])
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title(f"CDR-PINO susceptibility ({tag})")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("LSE-pooled predicted probability")
    fig.tight_layout(); fig.savefig(os.path.join(out, "cdr_susceptibility_map.png"), dpi=150); plt.close(fig)
    print("Saved cdr_susceptibility_map.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified_dir", default=UNIFIED_DIR)
    ap.add_argument("--map", action="store_true")
    args = ap.parse_args()
    out = os.path.join(args.unified_dir, "figures")
    os.makedirs(out, exist_ok=True)
    fig_ablation(args.unified_dir, out)
    fig_roc_pr(args.unified_dir, out)
    fig_terms(args.unified_dir, out)
    if args.map:
        fig_map(args.unified_dir, out)


if __name__ == "__main__":
    main()
