"""Explore ML-predicted CO2/N2 performance of hypothetical MOFs.

Run:  streamlit run app/streamlit_app.py
Uses results/predictions_all.parquet if you ran the pipeline, otherwise the
compact app/data/app_predictions.parquet shipped with the repo.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "predictions_all.parquet"
SMALL = ROOT / "app" / "data" / "app_predictions.parquet"
MODELS = ROOT / "results" / "models"
FG = ["F", "Cl", "Br", "I", "NH2", "OH", "NO2", "CN", "OCH3", "CH3", "COOH", "SO3H", "CHO", "pyridinic_N"]

st.set_page_config(page_title="MOF CO₂ screening", page_icon="🧪", layout="wide")


@st.cache_data
def load() -> tuple[pd.DataFrame, str]:
    path = FULL if FULL.exists() else SMALL
    df = pd.read_parquet(path)
    df["log10_pred_selectivity"] = np.log10(df["pred_selectivity"].clip(lower=1e-3))
    df["functional_groups"] = df.apply(
        lambda r: ", ".join(f"-{g}" for g in FG if r.get(f"fg_{g}", 0) > 0) or "none", axis=1)
    return df, path.name


@st.cache_resource
def load_models():
    needed = ["xgb_log10_selectivity.ubj.gz", "xgb_working_capacity.ubj.gz", "feature_columns.json", "feature_medians.json"]
    if not all((MODELS / n).exists() for n in needed):
        return None
    ms = {}
    for t in ("log10_selectivity", "working_capacity"):
        m = xgb.XGBRegressor()
        with gzip.open(MODELS / f"xgb_{t}.ubj.gz", "rb") as fh:
            m.load_model(bytearray(fh.read()))
        ms[t] = m
    cols = json.load(open(MODELS / "feature_columns.json"))
    med = json.load(open(MODELS / "feature_medians.json"))
    return ms, cols, med


df, source = load()
st.title("ML screening of MOFs for post-combustion CO₂ capture")
st.caption(
    "Predictions for hypothetical MOFs (hMOF, Wilmer et al. 2012), using GCMC data from MOFXDB. "
    "Selectivity = ideal CO₂/N₂ selectivity at 0.1/0.9 bar, 298 K. Working capacity = q(0.1 bar) − q(0.01 bar) CO₂. "
    "APS = working capacity × selectivity. Predictions are 5-fold out-of-fold XGBoost estimates. "
    f"Data file: `{source}` ({len(df):,} MOFs)."
)

# ------------------------------------------------------------------ filters
with st.sidebar:
    st.header("Filters")
    nodes = st.multiselect("Metal node", sorted(df["node"].unique()), default=[])
    topos = st.multiselect("Topology", sorted(df["topology"].unique()), default=[])
    groups = st.multiselect("Must contain functional group", FG, default=[])
    lcd = st.slider("Largest cavity diameter (Å)", float(df.lcd_A.min()), float(df.lcd_A.max()),
                    (float(df.lcd_A.min()), float(df.lcd_A.max())))
    dens = st.slider("Density (g/cm³)", float(df.density_gcm3.min()), float(df.density_gcm3.max()),
                     (float(df.density_gcm3.min()), float(df.density_gcm3.max())))
    min_wc = st.slider("Min. predicted working capacity (mol/kg)", 0.0, 3.0, 0.0, 0.1)
    accessible = st.checkbox("Only CO₂-accessible pores (PLD ≥ 3.3 Å)", value=True,
                             help="GCMC without pocket blocking inserts CO₂ into pores narrower than its "
                                  "kinetic diameter (3.3 Å). Those MOFs show inflated selectivities and "
                                  "make up 95 % of the unfiltered top 100.")

f = df[df.lcd_A.between(*lcd) & df.density_gcm3.between(*dens) & (df.pred_working_capacity >= min_wc)]
if accessible:
    f = f[f["pld_A"] >= 3.3]
if nodes:
    f = f[f["node"].isin(nodes)]
if topos:
    f = f[f["topology"].isin(topos)]
for g in groups:
    f = f[f[f"fg_{g}"] > 0]

tab1, tab2, tab3 = st.tabs(["Explore & rank", "MOF details", "What-if predictor"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MOFs matching filters", f"{len(f):,}")
    c2.metric("Best predicted APS", f"{f.pred_aps.max():,.0f}" if len(f) else "–")
    c3.metric("Median predicted selectivity", f"{f.pred_selectivity.median():.1f}" if len(f) else "–")
    c4.metric("Median predicted ΔN (mol/kg)", f"{f.pred_working_capacity.median():.2f}" if len(f) else "–")

    left, right = st.columns(2)
    plot_df = f.sample(min(len(f), 8000), random_state=0) if len(f) else f
    with left:
        st.subheader("Selectivity–capacity trade-off (predicted)")
        fig = px.scatter(
            plot_df, x="pred_working_capacity", y="log10_pred_selectivity", color="pred_aps",
            color_continuous_scale="Blues", hover_name="name",
            hover_data={"lcd_A": ":.2f", "density_gcm3": ":.2f", "functional_groups": True, "pred_aps": ":.0f"},
            labels={"pred_working_capacity": "Predicted ΔN CO₂ (mol/kg)",
                    "log10_pred_selectivity": "log₁₀ predicted selectivity", "pred_aps": "Pred. APS"},
            height=430,
        )
        fig.update_traces(marker=dict(size=5, line=dict(width=0)))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Prediction vs GCMC (APS)")
        fig2 = px.scatter(
            plot_df, x="aps", y="pred_aps", hover_name="name", log_x=True, log_y=True,
            labels={"aps": "GCMC APS", "pred_aps": "Predicted APS"}, height=430,
            color_discrete_sequence=["#257de0"],
        )
        fig2.update_traces(marker=dict(size=4, opacity=0.5, line=dict(width=0)))
        lo, hi = max(plot_df[["aps", "pred_aps"]].min().min(), 1e-2), plot_df[["aps", "pred_aps"]].max().max()
        fig2.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="#ec4647", width=1.5))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top candidates by predicted APS")
    n_show = st.slider("Rows", 10, 200, 25, 5)
    cols = ["rank_pred", "name", "node", "topology", "functional_groups", "lcd_A", "pld_A", "void_fraction",
            "density_gcm3", "pred_selectivity", "selectivity", "pred_working_capacity", "working_capacity",
            "pred_aps", "aps", "rank_sim"]
    st.dataframe(
        f.sort_values("pred_aps", ascending=False).head(n_show)[cols].round(3),
        use_container_width=True, hide_index=True,
        column_config={"rank_pred": "pred. rank", "rank_sim": "GCMC rank", "pred_aps": "pred. APS",
                       "aps": "GCMC APS", "selectivity": "GCMC S", "pred_selectivity": "pred. S",
                       "working_capacity": "GCMC ΔN", "pred_working_capacity": "pred. ΔN"},
    )
    st.download_button("Download filtered table (CSV)", f[cols + ["mofid"]].to_csv(index=False),
                       "mof_candidates.csv", "text/csv")

with tab2:
    if len(f):
        name = st.selectbox("Choose a MOF", f.sort_values("pred_aps", ascending=False)["name"].head(500))
        r = f[f["name"] == name].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Predicted selectivity", f"{r.pred_selectivity:.1f}", f"GCMC {r.selectivity:.1f}", delta_color="off")
        b.metric("Predicted ΔN (mol/kg)", f"{r.pred_working_capacity:.2f}", f"GCMC {r.working_capacity:.2f}",
                 delta_color="off")
        c.metric("Predicted APS", f"{r.pred_aps:.0f}", f"GCMC {r.aps:.0f}", delta_color="off")
        st.write(f"**Node:** {r.node} · **Topology:** {r.topology} · **Catenation:** {int(r.catenation)} · "
                 f"**Functional groups:** {r.functional_groups}")
        st.write(f"**LCD / PLD:** {r.lcd_A:.2f} / {r.pld_A:.2f} Å · **Void fraction:** {r.void_fraction:.3f} · "
                 f"**SA:** {r.sa_m2g:.0f} m²/g · **Density:** {r.density_gcm3:.3f} g/cm³")
        st.markdown("**MOFid** (building blocks, Bucior et al. 2019):")
        st.code(r.mofid, language=None)
        st.markdown(f"[Open in MOFXDB](https://mof.tech.northwestern.edu/mofs/{int(r.mofdb_id)})")
    else:
        st.info("No MOF matches the filters.")

with tab3:
    loaded = load_models()
    if loaded is None:
        st.info("Run `python src/train_models.py` to create the models used by the what-if predictor.")
    else:
        models, fcols, med = loaded
        st.write("Change the pore geometry and linker chemistry of a median hMOF and see how the "
                 "XGBoost models respond. Features not shown stay at their training-set median. "
                 "This only interpolates within the hMOF design space; it is not a structure generator.")
        a, b, c = st.columns(3)
        x = dict(med)
        x["lcd_A"] = a.slider("LCD (Å)", 3.0, 25.0, float(med["lcd_A"]), 0.25)
        x["pld_A"] = a.slider("PLD (Å)", 2.0, 22.0, float(min(med["pld_A"], x["lcd_A"])), 0.25)
        x["void_fraction"] = a.slider("Void fraction", 0.1, 0.95, float(med["void_fraction"]), 0.01)
        x["density_gcm3"] = b.slider("Density (g/cm³)", 0.15, 2.5, float(med["density_gcm3"]), 0.01)
        x["sa_m2g"] = b.slider("Surface area (m²/g)", 0.0, 7000.0, float(med["sa_m2g"]), 50.0)
        x["sa_m2cm3"] = x["sa_m2g"] * x["density_gcm3"]
        x["catenation"] = b.selectbox("Catenation", [0, 1, 2, 3], index=0)
        x["lcd_pld_ratio"] = x["lcd_A"] / max(x["pld_A"], 0.5)
        for g in ["F", "Cl", "Br", "NH2", "OH", "CN", "CH3", "OCH3"]:
            k = f"fg_{g}"
            if k in x:
                x[k] = c.number_input(f"# –{g} groups per linker set", 0, 8, 0, key=k)
        x["fg_total"] = sum(x.get(f"fg_{g}", 0) for g in FG)
        x["fg_polar"] = sum(x.get(f"fg_{g}", 0) for g in ["NH2", "OH", "NO2", "CN", "COOH", "SO3H", "CHO", "pyridinic_N"])
        X = pd.DataFrame([x])[fcols].astype(float)
        logs = float(models["log10_selectivity"].predict(X)[0])
        wc = max(float(models["working_capacity"].predict(X)[0]), 0.0)
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted selectivity", f"{10 ** logs:.1f}")
        m2.metric("Predicted ΔN (mol/kg)", f"{wc:.2f}")
        m3.metric("Predicted APS", f"{wc * 10 ** logs:.0f}")
        st.caption("Element fractions (frac_F etc.) stay at their median, so the groups act only through the "
                   "linker-count features; real fluorination also changes density and atom fractions.")
