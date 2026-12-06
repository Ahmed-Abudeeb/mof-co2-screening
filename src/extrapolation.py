"""Leave-one-functional-group-out: can the model predict a chemistry it never saw?

For each linker group G, XGBoost is trained on MOFs that contain *no* G and is
evaluated on all MOFs that do contain G. This is the screening question that
matters for functionalization studies ("what would grafting -F do?"), and a
much harder test than a random split. The random-split errors on the same MOFs
are reported for comparison.

Writes results/extrapolation_functional_groups.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score

from features import PROCESSED_FILE, TARGETS, design_matrix
from train_models import XGB_PARAMS, random_split

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["fg_F", "fg_Cl", "fg_Br", "fg_NH2", "fg_OH", "fg_OCH3", "fg_CH3"]


def main() -> None:
    df = pd.read_parquet(PROCESSED_FILE)
    X, cols = design_matrix(df, "all")
    preds = pd.read_parquet(ROOT / "results" / "test_predictions.parquet")
    rng = np.random.default_rng(0)
    rows = []
    for g in GROUPS:
        has = (df[g] > 0).to_numpy()
        if has.sum() < 20:  # small subsets: too few MOFs carry this group to evaluate
            print(f"skipping {g}: only {has.sum()} MOFs")
            continue
        train_idx = np.flatnonzero(~has)
        rng.shuffle(train_idx)
        va, tr = train_idx[: len(train_idx) // 10], train_idx[len(train_idx) // 10:]
        te = np.flatnonzero(has)
        # random-split reference: same group, but seen during training
        ref = preds[preds["mofdb_id"].isin(df.loc[has, "mofdb_id"])]
        for t in TARGETS:
            m = xgb.XGBRegressor(**XGB_PARAMS)
            m.fit(X.iloc[tr], df[t].iloc[tr], eval_set=[(X.iloc[va], df[t].iloc[va])], verbose=False)
            p = m.predict(X.iloc[te])
            y = df[t].iloc[te]
            rows.append({
                "group": g[3:], "target": t, "n_held_out": int(has.sum()),
                "r2_unseen_group": r2_score(y, p), "mae_unseen_group": mean_absolute_error(y, p),
                "bias_unseen_group": float(np.mean(p - y)),
                "r2_random_split": r2_score(ref[t], ref[f"xgb_{t}"]),
                "mae_random_split": mean_absolute_error(ref[t], ref[f"xgb_{t}"]),
            })
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(ROOT / "results" / "extrapolation_functional_groups.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
