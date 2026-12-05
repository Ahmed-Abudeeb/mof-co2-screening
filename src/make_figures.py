"""README figures: model comparison, parity plots, trade-off map, enrichment curve."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import AQUA, BLUE, ORANGE, RED, TEXT2, apply_style

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
LABEL = {"log10_selectivity": "log$_{10}$ selectivity (CO$_2$/N$_2$)",
         "working_capacity": "CO$_2$ working capacity (mol/kg)"}


def model_comparison(m: dict) -> pd.DataFrame:
    order = [("xgb_geometry", "XGBoost · geometry only"), ("xgb_chemistry", "XGBoost · chemistry only"),
             ("xgb_all", "XGBoost · geometry + chemistry"), ("mlp_all", "MLP · geometry + chemistry"),
             ("gnn_graph+geometry", "GNN · building-block graph + geometry")]
    rows = []
    for key, name in order:
        for t in LABEL:
            r = m["models"][key][t]
            rows.append({"model": name, "target": t, "R2": r["r2"], "MAE": r["mae"], "Spearman": r["spearman"]})
    tab = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, t in zip(axes, LABEL):
        d = tab[tab.target == t]
        colors = [TEXT2, TEXT2, BLUE, ORANGE, AQUA]
        ax.barh(d["model"], d["R2"], color=colors, height=0.6)
        for y, v in enumerate(d["R2"]):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
        lo = max(0.0, d["R2"].min() - 0.08)
        ax.set_xlim(lo, 1.0)
        ax.set_title(LABEL[t], loc="left")
        ax.set_xlabel("test R²")
        ax.invert_yaxis()
    fig.suptitle("Model comparison on held-out hMOFs (random 10 % test split)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=200)
    plt.close(fig)
    return tab


def parity(pred: pd.DataFrame, m: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, t in zip(axes, LABEL):
        y, p = pred[t], pred[f"xgb_{t}"]
        hb = ax.hexbin(y, p, gridsize=70, bins="log", cmap="Blues", mincnt=1, linewidths=0)
        lo, hi = np.percentile(np.r_[y, p], [0.1, 99.9])
        ax.plot([lo, hi], [lo, hi], color=RED, lw=1.2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        r = m["models"]["xgb_all"][t]
        ax.text(0.04, 0.95, f"R² = {r['r2']:.3f}\nMAE = {r['mae']:.3f}\nn = {len(y):,}",
                transform=ax.transAxes, va="top", fontsize=9)
        ax.set_xlabel(f"GCMC  {LABEL[t]}")
        ax.set_ylabel("XGBoost prediction")
        ax.grid(False)
        fig.colorbar(hb, ax=ax, label="MOFs per bin (log)")
    fig.suptitle("XGBoost parity plots (test set)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "parity_xgb.png", dpi=200)
    plt.close(fig)


def tradeoff(allp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hexbin(allp["working_capacity"], np.log10(allp["selectivity"]), gridsize=80, bins="log",
              cmap="Greys", mincnt=1, linewidths=0)
    top = allp[allp.co2_accessible].nsmallest(100, "rank_pred_accessible")
    ax.scatter(top["working_capacity"], np.log10(top["selectivity"]), s=16, color=ORANGE,
               edgecolor="white", linewidth=0.6, label="top 100 by predicted APS, PLD ≥ 3.3 Å (simulated values)")
    ax.set_xlabel("CO$_2$ working capacity, 0.1 → 0.01 bar (mol/kg)")
    ax.set_ylabel("log$_{10}$ CO$_2$/N$_2$ selectivity")
    ax.set_title(f"Selectivity–capacity trade-off across {len(allp):,} hMOFs", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / "tradeoff_map.png", dpi=200)
    plt.close(fig)


def enrichment(allp: pd.DataFrame) -> None:
    allp = allp[allp.co2_accessible]
    n = len(allp)
    true_top = allp["rank_sim_accessible"] <= int(0.01 * n)
    order = allp.sort_values("rank_pred_accessible")
    found = np.cumsum(true_top.loc[order.index].to_numpy()) / true_top.sum()
    frac = np.arange(1, n + 1) / n
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(frac * 100, found * 100, color=BLUE, lw=2, label="XGBoost (out-of-fold) ranking")
    ax.plot([0, 100], [0, 100], color=TEXT2, lw=1, ls="--", label="random screening")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 100)
    for f in (1, 2, 5):
        k = int(f / 100 * n)
        ax.plot(f, found[k - 1] * 100, "o", color=BLUE, ms=6)
        ax.annotate(f"{found[k - 1] * 100:.0f} %", (f, found[k - 1] * 100), textcoords="offset points",
                    xytext=(6, -12), fontsize=9)
    ax.set_xlabel("% of database selected by the model")
    ax.set_ylabel("% of true top-1 % APS MOFs recovered")
    ax.set_title(f"Virtual-screening enrichment ({n:,} CO$_2$-accessible MOFs)", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "enrichment_curve.png", dpi=200)
    plt.close(fig)


def main() -> None:
    apply_style()
    m = json.load(open(RES / "metrics.json"))
    tab = model_comparison(m)
    tab.round(3).to_csv(RES / "model_comparison.csv", index=False)
    parity(pd.read_parquet(RES / "test_predictions.parquet"), m)
    allp = pd.read_parquet(RES / "predictions_all.parquet")
    tradeoff(allp)
    enrichment(allp)
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
