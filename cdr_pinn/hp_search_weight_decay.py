"""
Validation-based search of the AdamW weight decay for CDR-PINO (Track A split, 15-variable inputs).

Each candidate is trained with the unified protocol (run_unified_protocol.train_eval) on the Track A
training cells and scored on the VALIDATION cells; the test cells are never used for selection. The
candidate with the highest validation AUC, averaged over the two configurations searched (no physics,
full CDR), is the weight decay used for every reported run.

Usage (GPU, cdr_pinn_env):
  python hp_search_weight_decay.py --out CDR_PINN_Data/hp_search_tmp
Output: CDR_PINN_Data/cdr_pinn_weight_decay_search.json
"""
import argparse
import json
import os
import sys

import numpy as np

CDR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CDR_DIR)
import run_unified_protocol as rup  # noqa: E402

CANDIDATES = [0.0, 1e-5, 1e-4, 1e-3]
CONFIGS = ["nophys", "full"]
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(CDR_DIR), "CDR_PINN_Data", "hp_search_tmp"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rup.OUT = args.out
    ctx = rup.Ctx(args.device)
    tr, va, te = rup.random_pixel_split(ctx)
    rows = []
    for wd in CANDIDATES:
        rup.WEIGHT_DECAY = wd
        for cfg in CONFIGS:
            r = rup.train_eval(ctx, cfg, SEED, tr, va, te, tag=f"hp_wd{wd:g}_{cfg}")
            rows.append(dict(weight_decay=wd, config=cfg, val_auc=r["val_auc"], best_epoch=r["best_epoch"]))
    by_wd = {}
    for r in rows:
        by_wd.setdefault(r["weight_decay"], []).append(r["val_auc"])
    mean_val = {wd: float(np.mean(v)) for wd, v in by_wd.items()}
    best = max(mean_val, key=mean_val.get)
    out = dict(candidates=CANDIDATES, configs=CONFIGS, seed=SEED, selection="highest mean validation AUC (test cells unused)",
               runs=rows, mean_val_auc=mean_val, best_weight_decay=best)
    path = os.path.join(os.path.dirname(CDR_DIR), "CDR_PINN_Data", "cdr_pinn_weight_decay_search.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
