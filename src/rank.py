"""Rank all hMOFs by a predicted adsorbent performance score.

APS = working capacity x selectivity (Chung et al., Sci. Adv. 2016, 2, e1600909).

To rank the *whole* database without scoring any MOF with a model that saw it
during training, we use 5-fold out-of-fold (OOF) XGBoost predictions: each MOF
is predicted by the model trained on the other 4 folds.

Writes
  results/predictions_all.parquet   every MOF: descriptors, simulated and OOF-predicted targets
  results/top_candidates.csv        top 25 MOFs by predicted APS (with simulated values)
  results/screening_metrics.json    enrichment of the true top-1 % among predicted top-k
  app/data/app_predictions.parquet  compact subset committed for the Streamlit app
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

from features import PROCESSED_FILE, TARGETS, design_matrix
from train_models import SEED, XGB_PARAMS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

KEEP = ["mofdb_id", "name", "mofid", "node", "topology", "catenation", "lcd_A", "pld_A",
        "void_fraction", "sa_m2g", "density_gcm3", "co2_0.1bar", "co2_0.01bar", "n2_0.9bar",
        "fg_F", "fg_Cl", "fg_Br", "fg_I", "fg_NH2", "fg_OH", "fg_NO2", "fg_CN", "fg_OCH3",
        "fg_CH3", "fg_COOH", "fg_SO3H", "fg_CHO", "fg_pyridinic_N",
        "selectivity", "working_capacity", "aps"]


CO2_KINETIC_DIAMETER = 3.3  # Angstrom


def screening_quality(d: pd.DataFrame) -> dict:
    """How well does the predicted ranking recover the simulated top-1 %?"""
    n = len(d)
    sim_rank = d["aps"].rank(ascending=False, method="first")
    pred_rank = d["pred_aps"].rank(ascending=False, method="first")
    true_top = sim_rank <= int(0.01 * n)
    q = {"n_mofs": n, "spearman_aps": float(spearmanr(d["aps"], d["pred_aps"]).statistic)}
    for frac in [0.01, 0.02, 0.05, 0.10]:
        q[f"recall_true_top1pct_in_pred_top{int(frac * 100)}pct"] = float(
            (true_top & (pred_rank <= int(frac * n))).sum() / true_top.sum())
    top100 = pred_rank <= 100
    q["top100_pred_median_sim_aps"] = float(d.loc[top100, "aps"].median())
    q["median_sim_aps"] = float(d["aps"].median())
    q["top100_pred_frac_in_true_top1pct"] = float(true_top[top100].mean())
    return q


def main() -> None:
    df = pd.read_parquet(PROCESSED_FILE)
    X, _ = design_matrix(df, "all")
    metrics = json.load(open(RES / "metrics.json"))
    out = df[[c for c in KEEP if c in df]].copy()

    kf = KFold(5, shuffle=True, random_state=SEED)
    params = {k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"}
    for t in TARGETS:
        n_trees = metrics["models"]["xgb_all"][t]["best_iteration"] + 1
        oof = np.zeros(len(df))
        for k, (tr, te) in enumerate(kf.split(X)):
            m = xgb.XGBRegressor(**(params | {"n_estimators": n_trees}))
            m.fit(X.iloc[tr], df[t].iloc[tr])
            oof[te] = m.predict(X.iloc[te])
            print(f"{t} fold {k} done", flush=True)
        out[f"pred_{t}"] = oof

    out["pred_selectivity"] = 10 ** out["pred_log10_selectivity"]
    out["pred_working_capacity"] = out["pred_working_capacity"].clip(lower=0)
    out["pred_aps"] = out["pred_working_capacity"] * out["pred_selectivity"]
    # Diffusion accessibility: a pore-limiting diameter below the kinetic diameter of
    # CO2 (3.3 A) means CO2 cannot enter the pores, even though GCMC (without pocket
    # blocking) happily inserts molecules there. Such MOFs dominate the raw top of the
    # list with inflated selectivities, so the shortlist uses accessible MOFs only.
    out["co2_accessible"] = out["pld_A"] >= CO2_KINETIC_DIAMETER
    out["rank_pred"] = out["pred_aps"].rank(ascending=False, method="first").astype(int)
    out["rank_sim"] = out["aps"].rank(ascending=False, method="first").astype(int)
    acc = out["co2_accessible"]
    out.loc[acc, "rank_pred_accessible"] = out.loc[acc, "pred_aps"].rank(ascending=False, method="first")
    out.loc[acc, "rank_sim_accessible"] = out.loc[acc, "aps"].rank(ascending=False, method="first")
    out = out.drop(columns=["pred_log10_selectivity"]).sort_values("rank_pred")
    out.to_parquet(RES / "predictions_all.parquet", index=False)

    screen = {"all": screening_quality(out), "co2_accessible": screening_quality(out[out["co2_accessible"]].copy())}
    screen["n_inaccessible_pld_lt_3.3A"] = int((~acc).sum())
    screen["frac_inaccessible_in_pred_top100"] = float((~out.nsmallest(100, "rank_pred")["co2_accessible"]).mean())
    json.dump(screen, open(RES / "screening_metrics.json", "w"), indent=2)
    print(json.dumps(screen, indent=1))

    cols = ["name", "node", "topology", "functional_groups", "lcd_A", "pld_A", "void_fraction", "density_gcm3",
            "pred_selectivity", "selectivity", "pred_working_capacity", "working_capacity",
            "pred_aps", "aps", "mofid"]
    out["functional_groups"] = out.apply(
        lambda r: ", ".join(f"-{c[3:]}" for c in KEEP if c.startswith("fg_") and r.get(c, 0) > 0) or "none", axis=1)
    top = out[out["co2_accessible"]].sort_values("pred_aps", ascending=False).head(25)
    top = top[["rank_pred_accessible", "rank_sim_accessible"] + cols].astype({"rank_pred_accessible": int, "rank_sim_accessible": int})
    top.round(3).to_csv(RES / "top_candidates.csv", index=False)
    out.head(25)[["rank_pred", "rank_sim", "co2_accessible"] + cols].round(3).to_csv(
        RES / "top_candidates_unfiltered.csv", index=False)
    print(top.drop(columns=["mofid"]).head(12).round(2).to_string())

    # Compact file for the Streamlit app (committed): predicted top 3000 + random 12000.
    app_dir = ROOT / "app" / "data"
    app_dir.mkdir(parents=True, exist_ok=True)
    rest = out.iloc[3000:].sample(min(12000, max(len(out) - 3000, 0)), random_state=SEED)
    app = pd.concat([out.head(3000), rest])
    for c in app.select_dtypes("float").columns:
        app[c] = app[c].astype("float32")
    app.to_parquet(app_dir / "app_predictions.parquet", index=False, compression="zstd")


if __name__ == "__main__":
    main()
