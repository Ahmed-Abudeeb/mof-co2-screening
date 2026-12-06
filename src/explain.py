"""SHAP analysis of the XGBoost models (TreeSHAP, Lundberg et al. 2020).

Explains *which descriptors drive* CO2/N2 selectivity and working capacity on
held-out test MOFs. Writes:
  results/shap_importance.csv           mean |SHAP| per feature and target
  results/shap_functional_groups.csv    mean SHAP of each linker group when present
  results/figures/shap_*.png            beeswarm + dependence plots
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap

from model_io import load_xgb
from features import FUNCTIONAL_GROUPS, PROCESSED_FILE, TARGETS, design_matrix
from style import BLUE, RED, apply_style, pretty
from train_models import random_split

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
N_EXPLAIN = 6000

DIVERGING = LinearSegmentedColormap.from_list("bluered", [BLUE, "#d9d9d9", RED])


def main() -> None:
    apply_style()
    df = pd.read_parquet(PROCESSED_FILE)
    X, cols = design_matrix(df, "all")
    _, _, te = random_split(len(df))
    rng = np.random.default_rng(0)
    sample = rng.choice(te, size=min(N_EXPLAIN, len(te)), replace=False)
    Xs = X.iloc[sample]
    Xs_pretty = Xs.rename(columns=pretty)

    importance, fg_rows = {}, []
    for t in TARGETS:
        model = load_xgb(RES / "models" / f"xgb_{t}.ubj.gz")
        sv = shap.TreeExplainer(model).shap_values(Xs)
        importance[t] = np.abs(sv).mean(0)

        plt.figure()
        shap.summary_plot(sv, Xs_pretty, max_display=15, show=False, cmap=DIVERGING, plot_size=(7.5, 6))
        label = {"log10_selectivity": "log$_{10}$ CO$_2$/N$_2$ selectivity",
                 "working_capacity": "CO$_2$ working capacity (mol/kg)"}[t]
        plt.title(f"SHAP: what drives {label}", fontsize=12, loc="left")
        plt.tight_layout()
        plt.savefig(FIG / f"shap_beeswarm_{t}.png", dpi=200)
        plt.close("all")

        # Contribution of each linker functional group where it is present
        for fg in FUNCTIONAL_GROUPS:
            # Halogens are also encoded by their atom fraction (frac_F, ...); the model
            # splits credit between the two correlated columns, so we sum both.
            js = [cols.index(fg)] + ([cols.index(f"frac_{fg[3:]}")] if f"frac_{fg[3:]}" in cols else [])
            present = Xs[fg].to_numpy() > 0
            contrib = sv[:, js].sum(1)
            if present.sum() >= 30:
                fg_rows.append({
                    "target": t, "group": {"fg_CN": "-CN / nitrile*", "fg_pyridinic_N": "pyridine-N*"}.get(fg, fg.replace("fg_", "-")), "n_present": int(present.sum()),
                    "mean_shap_present": float(contrib[present].mean()),
                    "mean_shap_absent": float(contrib[~present].mean()),
                })

        # Dependence plots for the top-3 features
        top = np.argsort(-importance[t])[:3]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, j in zip(axes, top):
            ax.scatter(Xs.iloc[:, j], sv[:, j], s=4, alpha=0.35, color=BLUE, linewidths=0)
            ax.axhline(0, color="#999999", lw=0.8)
            ax.set_xlabel(pretty(cols[j]))
            ax.set_ylabel("SHAP value")
        fig.suptitle(f"SHAP dependence - {label}", x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG / f"shap_dependence_{t}.png", dpi=200)
        plt.close(fig)

    imp = pd.DataFrame(importance, index=cols)
    imp["feature"] = [pretty(c) for c in cols]
    imp.sort_values("log10_selectivity", ascending=False).to_csv(RES / "shap_importance.csv", index_label="column")
    fg = pd.DataFrame(fg_rows)
    fg.to_csv(RES / "shap_functional_groups.csv", index=False)

    # Functional-group effect on selectivity (literature comparison figure).
    # Small subsets (e.g. --max-pages 5) may have no group with >= 30 MOFs.
    if fg.empty:
        print("too few functionalized MOFs in the SHAP sample; skipping functional-group figure")
    else:
        d = fg[fg.target == "log10_selectivity"].sort_values("mean_shap_present")
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        colors = [RED if v > 0 else BLUE for v in d["mean_shap_present"]]
        ax.barh(d["group"], d["mean_shap_present"], color=colors, height=0.6)
        ax.axvline(0, color="#666666", lw=0.8)
        for y, (v, n) in enumerate(zip(d["mean_shap_present"], d["n_present"])):
            ax.text(v + (0.004 if v >= 0 else -0.004), y, f"{v:+.3f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8, color="#333333")
        ax.set_xlabel("mean SHAP on log$_{10}$ S when the group is present")
        ax.set_title("Linker functional groups: effect on CO$_2$/N$_2$ selectivity", loc="left", fontsize=11)
        lo, hi = d["mean_shap_present"].min(), d["mean_shap_present"].max()
        ax.set_xlim(min(lo * 1.7, -0.02), max(hi * 1.3, 0.02))
        fig.tight_layout()
        fig.savefig(FIG / "functional_group_effects.png", dpi=200)
        plt.close(fig)

    print(imp.sort_values("log10_selectivity", ascending=False).head(12).round(4).to_string())
    print(fg.round(4).to_string())
    json.dump({t: list(imp.sort_values(t, ascending=False)["feature"].head(10)) for t in TARGETS},
              open(RES / "shap_top_features.json", "w"), indent=1)


if __name__ == "__main__":
    main()
