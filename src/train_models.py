"""Train and compare XGBoost, an MLP and a building-block GNN.

Split: random 80/10/10 (train/val/test, seed 42). The validation set is used
only for early stopping; all reported numbers are on the untouched test set.

Experiments
  1. XGBoost on three feature blocks (geometry / chemistry / all)  -> ablation
  2. MLP (multitask) on all tabular features
  3. GNN on the MOFid building-block graph + geometry block
  4. XGBoost with a *grouped* split: MOFs that share a linker set never appear
     in both train and test -> how well does the model transfer to unseen
     linker chemistry (a harder, more honest test than a random split)?

Outputs: results/metrics.json, results/test_predictions.parquet,
         results/models/*.json|*.pt
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from features import GEOMETRY_FEATURES, PROCESSED_FILE, TARGETS, design_matrix
from gnn import GraphStore, MOFGNN
from model_io import save_xgb

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = RES / "models"
SEED = 42
torch.set_num_threads(4)

XGB_PARAMS = dict(
    n_estimators=3000, learning_rate=0.05, max_depth=8, min_child_weight=3,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
    n_jobs=4, random_state=SEED, early_stopping_rounds=100,
)


def metrics(y, p) -> dict:
    return {
        "r2": float(r2_score(y, p)),
        "mae": float(mean_absolute_error(y, p)),
        "spearman": float(spearmanr(y, p).statistic),
    }


def random_split(n: int, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def fit_xgb(X, y, tr, va):
    m = xgb.XGBRegressor(**XGB_PARAMS)
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
    return m


# ---------------------------------------------------------------- neural nets
def _standardize_targets(Y, tr):
    mu, sd = Y[tr].mean(0), Y[tr].std(0)
    return (Y - mu) / sd, mu, sd


def train_torch(model, make_batch, n_rows, tr, va, Yz, epochs=60, bs=512, lr=2e-3, patience=8, label=""):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    Yt = torch.from_numpy(Yz.astype(np.float32))
    best, best_state, bad = np.inf, None, 0
    rng = np.random.default_rng(SEED)
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), bs):
            rows = perm[i:i + bs]
            if len(rows) < 2:
                continue
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(*make_batch(rows)), Yt[rows])
            loss.backward()
            opt.step()
        va_pred = predict_torch(model, make_batch, va, bs=2048)
        va_loss = float(((va_pred - Yz[va]) ** 2).mean())
        sched.step(va_loss)
        if va_loss < best - 1e-4:
            best, bad = va_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"  [{label}] epoch {ep:02d} val_mse={va_loss:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_torch(model, make_batch, rows, bs=2048):
    model.eval()
    out = [model(*make_batch(rows[i:i + bs])).numpy() for i in range(0, len(rows), bs)]
    return np.concatenate(out)


class MLP(nn.Module):
    def __init__(self, n_in, n_out=2, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, n_out),
        )

    def forward(self, x):
        return self.net(x)


def main() -> None:
    torch.manual_seed(SEED)
    MODELS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED_FILE)
    print(f"{len(df):,} MOFs")
    tr, va, te = random_split(len(df))
    Y = df[TARGETS].to_numpy()
    results: dict = {"n_mofs": len(df), "n_train": len(tr), "n_val": len(va), "n_test": len(te), "models": {}}
    preds = df.loc[te, ["mofdb_id", "name"] + TARGETS].reset_index(drop=True)

    # 1. XGBoost feature-block ablation ------------------------------------
    for fs in ["geometry", "chemistry", "all"]:
        X, cols = design_matrix(df, fs)
        for j, t in enumerate(TARGETS):
            t0 = time.time()
            m = fit_xgb(X, Y[:, j], tr, va)
            p = m.predict(X.iloc[te])
            key = f"xgb_{fs}"
            results["models"].setdefault(key, {})[t] = metrics(Y[te, j], p) | {
                "n_features": len(cols), "best_iteration": int(m.best_iteration)}
            print(f"XGB {fs:9s} {t:18s} {results['models'][key][t]}  ({time.time() - t0:.0f}s)", flush=True)
            if fs == "all":
                save_xgb(m, MODELS / f"xgb_{t}.ubj.gz")
                preds[f"xgb_{t}"] = p
    X_all, cols_all = design_matrix(df, "all")
    json.dump(cols_all, open(MODELS / "feature_columns.json", "w"), indent=1)
    # medians are the defaults for the app's what-if predictor
    json.dump(X_all.iloc[tr].median().round(5).to_dict(), open(MODELS / "feature_medians.json", "w"), indent=1)

    # 2. MLP (multitask, all tabular features) ------------------------------
    sx = StandardScaler().fit(X_all.iloc[tr])
    Xs = torch.from_numpy(sx.transform(X_all).astype(np.float32))
    Yz, mu, sd = _standardize_targets(Y, tr)
    mlp = MLP(Xs.shape[1])
    mlp = train_torch(mlp, lambda r: (Xs[r],), len(df), tr, va, Yz, label="MLP")
    p = predict_torch(mlp, lambda r: (Xs[r],), te) * sd + mu
    results["models"]["mlp_all"] = {t: metrics(Y[te, j], p[:, j]) for j, t in enumerate(TARGETS)}
    for j, t in enumerate(TARGETS):
        preds[f"mlp_{t}"] = p[:, j]
    torch.save(mlp.state_dict(), MODELS / "mlp.pt")
    print("MLP", results["models"]["mlp_all"], flush=True)

    # 3. GNN on building-block graph + geometry block -----------------------
    t0 = time.time()
    store = GraphStore(df["mofid"].tolist())
    print(f"built {len(store.graphs):,} unique building-block graphs ({time.time() - t0:.0f}s)")
    tab_cols = GEOMETRY_FEATURES + ["catenation"] + [c for c in X_all.columns if c.startswith("topo_")]
    tab = X_all[tab_cols]
    st = StandardScaler().fit(tab.iloc[tr])
    T = torch.from_numpy(st.transform(tab).astype(np.float32))

    def gnn_batch(rows):
        x, ei, b = store.batch(rows)
        return x, ei, b, T[rows]

    gnn = MOFGNN(n_tab=T.shape[1])
    gnn = train_torch(gnn, gnn_batch, len(df), tr, va, Yz, epochs=40, bs=256, lr=1e-3, patience=6, label="GNN")
    p = predict_torch(gnn, gnn_batch, te, bs=1024) * sd + mu
    results["models"]["gnn_graph+geometry"] = {t: metrics(Y[te, j], p[:, j]) for j, t in enumerate(TARGETS)}
    for j, t in enumerate(TARGETS):
        preds[f"gnn_{t}"] = p[:, j]
    torch.save(gnn.state_dict(), MODELS / "gnn.pt")
    print("GNN", results["models"]["gnn_graph+geometry"], flush=True)

    # 4. Grouped split: unseen linker sets ----------------------------------
    linker_set = df["mofid"].str.partition(" ")[0].str.split(".").map(lambda c: ".".join(sorted(c)))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)
    trg, teg = next(gss.split(X_all, groups=linker_set))
    rng = np.random.default_rng(SEED)
    trg = rng.permutation(trg)
    n_va = len(trg) // 9
    vag, trg = trg[:n_va], trg[n_va:]
    results["grouped_split"] = {"n_linker_sets": int(linker_set.nunique()), "n_test": len(teg)}
    for j, t in enumerate(TARGETS):
        m = fit_xgb(X_all, Y[:, j], trg, vag)
        results["grouped_split"][t] = metrics(Y[teg, j], m.predict(X_all.iloc[teg]))
        print("XGB grouped", t, results["grouped_split"][t], flush=True)

    # Derived APS on the random test set for every model ---------------------
    true_aps = df.loc[te, "aps"].to_numpy()
    preds["aps"] = true_aps
    for m in ["xgb", "mlp", "gnn"]:
        aps_hat = preds[f"{m}_working_capacity"].clip(lower=0) * 10 ** preds[f"{m}_log10_selectivity"]
        preds[f"{m}_aps"] = aps_hat
        k = max(1, int(0.01 * len(te)))
        top_true = set(np.argsort(-true_aps)[:k])
        top_hat = set(np.argsort(-aps_hat.to_numpy())[:k])
        results.setdefault("aps_screening", {})[m] = {
            "spearman": float(spearmanr(true_aps, aps_hat).statistic),
            "top1pct_recall": len(top_true & top_hat) / k,
            "top1pct_k": k,
        }
    preds.to_parquet(RES / "test_predictions.parquet", index=False)
    json.dump(results, open(RES / "metrics.json", "w"), indent=2)
    print(json.dumps(results["aps_screening"], indent=1))


if __name__ == "__main__":
    main()
