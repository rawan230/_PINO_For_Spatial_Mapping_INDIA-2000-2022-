"""
Three-model comparison: Random Forest, MaxEnt and CDR-PINO.

Builds THREE_MODEL_COMPARISON.csv (+ two figures) from result files only; nothing is trained.

Level 1 -- pixel level, 1 km (4.16 M cells), 55 predictors: Random Forest and MaxEnt, tracks A / B1 / B2 / B3
          (CLASSICAL_METRICS.csv of Integrated_Analysis/Model_Outputs).
Level 2 -- identical 12 km cells, partitions and the same 15 reference variables: Random Forest, MaxEnt,
          logistic regression (registry rows `bridge12_*` written by `step7_models.py bridge`) and CDR-PINO
          (unified protocol: no physics, full CDR, optional local variant; 3 seeds).
          Every number is for ALL cells and FOREST cells.

Usage (firerisk-anaconda3 or cdr_pinn_env; CPU, seconds):
    python analyze_unified.py            # first, writes the CDR tables
    python compare_three_models.py
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

CDR_DIR = os.path.dirname(os.path.abspath(__file__))
STEP8_DIR = os.path.dirname(CDR_DIR)
ROOT = os.path.dirname(STEP8_DIR)
UNI = os.path.join(STEP8_DIR, "CDR_PINN_Data", "unified", "analysis")
MO = os.path.join(ROOT, "Integrated_Analysis", "Model_Outputs")
OUTD = os.path.join(STEP8_DIR, "comparison")
os.makedirs(OUTD, exist_ok=True)

CDR_LABEL = {"nophys": "CDR-PINO, no physics (control)", "diff": "CDR-PINO, diffusion only",
             "diffadv": "CDR-PINO, diffusion + advection", "full": "CDR-PINO (full CDR)",
             "full_local": "CDR-PINO local operator (exploratory)"}


def parse_tag(tag):
    """Return (model, features) from a bridge12 tag, and the fold/region suffix."""
    m = re.match(r"^(RF|MaxEnt|LogReg)_(pino15|agg55)(?:_([fr])(\d+))?$", tag)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3), m.group(4)


def classical_same_cell():
    rows = [json.loads(l) for l in open(os.path.join(MO, "metrics", "experiment_registry.jsonl"), encoding="utf-8")]
    recs = []
    for r in rows:
        if not r["experiment"].startswith("bridge12_"):
            continue
        track = r["experiment"].split("_")[1]
        p = parse_tag(r["tag"])
        if p is None:
            model, feat, kind, k = r["tag"], "", None, None
        else:
            model, feat, kind, k = p
        for pop, m in r["metrics"].items():
            recs.append(dict(track=track, model=model, features=feat, unit=(None if k is None else int(k)), population=pop,
                             auc=m.get("roc_auc"), ap=m.get("ap"), prevalence=m["prevalence"], ece=m.get("ece")))
    D = pd.DataFrame(recs)
    # keep the last registry row per (track, model, features, unit, population)
    D = D.drop_duplicates(["track", "model", "features", "unit", "population"], keep="last")
    out = []
    for (tr, mo, fe, pop), s in D.groupby(["track", "model", "features", "population"], dropna=False):
        out.append(dict(level="12 km same cells", track=tr, model=mo, features=fe if fe else "none", population=pop,
                        auc=s.auc.mean(), auc_sd=s.auc.std(ddof=0) if len(s) > 1 else np.nan, ap=s.ap.mean(),
                        prevalence=s.prevalence.mean(), n_units=len(s)))
    return pd.DataFrame(out)


def classical_1km():
    f = os.path.join(MO, "CLASSICAL_METRICS.csv")
    M = pd.read_csv(f)
    M = M[M.experiment.isin(["trackA", "B1", "B2", "B3static"])]
    out = []
    for (ex, tag, pop), s in M.groupby(["experiment", "tag", "population"]):
        out.append(dict(level="1 km pixels", track={"trackA": "A", "B3static": "B3"}.get(ex, ex), model=tag, features="see tag",
                        population=pop, auc=s.roc_auc.mean(), auc_sd=s.roc_auc.std(ddof=0) if len(s) > 1 else np.nan,
                        ap=s.ap.mean(), prevalence=s.prevalence.mean(), n_units=len(s)))
    return pd.DataFrame(out)


def cdr_rows():
    F = pd.read_csv(os.path.join(UNI, "FOREST_POPULATION_cdr.csv"))
    out = []
    for (tr, cfg), s in F.groupby(["track", "config"]):
        for pop, col in (("all", "all_auc"), ("forest", "forest_auc")):
            per_seed = s.groupby("seed")[col].mean()
            out.append(dict(level="12 km same cells", track=tr, model=CDR_LABEL.get(cfg, cfg), features="15 variables (monthly fields)",
                            population=pop, auc=per_seed.mean(), auc_sd=per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan,
                            ap=np.nan, prevalence=np.nan, n_units=len(per_seed)))
    return pd.DataFrame(out)


def main():
    parts = []
    try:
        parts.append(classical_1km())
    except Exception as e:
        print("1 km table skipped:", e)
    parts.append(classical_same_cell())
    parts.append(cdr_rows())
    C = pd.concat(parts, ignore_index=True)
    C.to_csv(os.path.join(OUTD, "THREE_MODEL_COMPARISON.csv"), index=False)

    # compact same-cell table: rows = model, columns = track x population
    S = C[C.level == "12 km same cells"].copy()
    S["name"] = S.model + np.where(S.features.isin(["none", "", "15 variables (monthly fields)"]), "",
                                  " [" + S.features.astype(str) + "]")
    T = S.pivot_table(index="name", columns=["track", "population"], values="auc")
    T.to_csv(os.path.join(OUTD, "SAME_CELL_AUC_TABLE.csv"))
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(T.round(3).to_string())

    # ---- figure: same-cell comparison of the three model families
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tracks = ["A", "B1", "B2"]
    series = [("RF [pino15]", "Random Forest, 15 variables"), ("MaxEnt [pino15]", "MaxEnt, 15 variables"),
              ("RF [agg55]", "Random Forest, 55 predictors"), ("MaxEnt [agg55]", "MaxEnt, 55 predictors"),
              (CDR_LABEL["nophys"], "CDR-PINO, no physics"), (CDR_LABEL["full"], "CDR-PINO (full CDR)")]
    colors = ["#1b7837", "#7fbf7b", "#2166ac", "#92c5de", "#bdbdbd", "#b2182b"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, pop in zip(axes, ("all", "forest")):
        w = 0.13
        for i, ((key, lab), col) in enumerate(zip(series, colors)):
            vals = []
            for tr in tracks:
                try:
                    vals.append(float(T.loc[key, (tr, pop)]))
                except KeyError:
                    vals.append(np.nan)
            ax.bar(np.arange(len(tracks)) + (i - 2.5) * w, vals, w, label=lab, color=col)
        ax.set_xticks(range(len(tracks)))
        ax.set_xticklabels(["A: random", "B1: spatial blocks", "B2: regions"])
        ax.set_title(f"{'All cells' if pop == 'all' else 'Forest cells'} (12 km, identical cells)")
        ax.set_ylim(0.5, 1.0); ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Test ROC-AUC")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTD, "three_model_same_cells.png"), dpi=200)
    plt.close(fig)
    print("saved", OUTD)


if __name__ == "__main__":
    main()
