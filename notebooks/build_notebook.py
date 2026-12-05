"""Generate notebooks/01_results_walkthrough.ipynb (run once; then execute with nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# ML screening of MOFs for CO₂/N₂ separation — results walkthrough\n\n"
       "This notebook reads the outputs of `run_pipeline.sh` and walks through the data, models, SHAP analysis "
       "and ranking. Run the pipeline first (it downloads the data from MOFXDB)."),
    code("import json, sys\nimport numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "sys.path.insert(0, '../src')\nfrom style import apply_style, BLUE, ORANGE, RED\napply_style()\n"
         "df = pd.read_parquet('../data/processed/hmof_features.parquet')\n"
         "print(f'{len(df):,} hMOFs with valid CO2/N2 targets')\n"
         "df[['lcd_A','pld_A','void_fraction','sa_m2g','density_gcm3','selectivity','working_capacity','aps']].describe().round(2)"),
    md("## 1. Targets\n\nSelectivity is heavily right-skewed (a few ultra-micro-porous MOFs reach S > 1000), "
       "so models are trained on **log₁₀ S**. Working capacity is the VSA swing between 0.1 bar CO₂ (flue gas) "
       "and 0.01 bar CO₂ (vacuum)."),
    code("fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))\n"
         "ax[0].hist(df.log10_selectivity, bins=80, color=BLUE); ax[0].set_xlabel('log10 selectivity')\n"
         "ax[1].hist(df.working_capacity, bins=80, color=BLUE); ax[1].set_xlabel('working capacity (mol/kg)')\n"
         "ax[2].hist(np.log10(df.aps.clip(lower=1e-2)), bins=80, color=BLUE); ax[2].set_xlabel('log10 APS')\n"
         "for a in ax: a.set_ylabel('MOFs')\nplt.tight_layout()"),
    md("## 2. Pore size controls selectivity\n\nWilmer et al. (EES 2012) showed that low-pressure CO₂ "
       "selectivity peaks in narrow pores, where overlapping wall potentials favour the more strongly "
       "interacting CO₂ (quadrupole moment and polarizability). Binning by the largest cavity diameter "
       "shows the same thing here."),
    code("bins = np.arange(3, 16, 1.0)\n"
         "g = df.groupby(pd.cut(df.lcd_A, bins), observed=True)\n"
         "summary = g.agg(n=('aps','size'), median_S=('selectivity','median'), median_dN=('working_capacity','median'), median_APS=('aps','median'))\n"
         "summary.round(2)"),
    code("fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))\n"
         "mid = [b.mid for b in summary.index]\n"
         "ax[0].plot(mid, summary.median_S, 'o-', color=BLUE); ax[0].set_xlabel('LCD (Å)'); ax[0].set_ylabel('median selectivity')\n"
         "ax[1].plot(mid, summary.median_dN, 'o-', color=ORANGE); ax[1].set_xlabel('LCD (Å)'); ax[1].set_ylabel('median ΔN (mol/kg)')\n"
         "plt.tight_layout()"),
    md("## 3. Functional groups (raw data, before any model)\n\nThe median APS of MOFs carrying each linker "
       "group, compared with unfunctionalized MOFs. This is confounded by pore size (bulky groups shrink pores), "
       "which is why the SHAP analysis below is the cleaner comparison.\n\n"
       "*Caveat:* in MOFid, the pillars of paddlewheel MOFs bind through nitrile or pyridyl ends, so `CN` and "
       "`pyridinic_N` count both grafted groups and metal-binding sites."),
    code("fgs = [c for c in df if c.startswith('fg_') and c not in ('fg_total','fg_polar')]\n"
         "base = df[df.fg_total == 0]\n"
         "rows = [{'group': 'none', 'n': len(base), 'median_S': base.selectivity.median(), 'median_APS': base.aps.median()}]\n"
         "for c in fgs:\n    s = df[df[c] > 0]\n"
         "    if len(s) > 100: rows.append({'group': c[3:], 'n': len(s), 'median_S': s.selectivity.median(), 'median_APS': s.aps.median()})\n"
         "pd.DataFrame(rows).sort_values('median_APS', ascending=False).round(2)"),
    md("## 4. Model comparison"),
    code("pd.read_csv('../results/model_comparison.csv')"),
    code("m = json.load(open('../results/metrics.json'))\n"
         "print('grouped split (unseen linker sets):', json.dumps(m['grouped_split'], indent=1))"),
    md("![](../results/figures/model_comparison.png)\n\n![](../results/figures/parity_xgb.png)"),
    md("## 5. SHAP\n\n![](../results/figures/shap_beeswarm_log10_selectivity.png)\n\n"
       "![](../results/figures/shap_beeswarm_working_capacity.png)\n\n"
       "![](../results/figures/functional_group_effects.png)"),
    code("pd.read_csv('../results/shap_importance.csv').head(15).round(4)"),
    code("pd.read_csv('../results/shap_functional_groups.csv').round(4)"),
    md("## 6. Ranking"),
    code("print(json.dumps(json.load(open('../results/screening_metrics.json')), indent=1))\n"
         "pd.read_csv('../results/top_candidates.csv').drop(columns=['mofid']).head(15)"),
    md("![](../results/figures/tradeoff_map.png)\n\n![](../results/figures/enrichment_curve.png)"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("01_results_walkthrough.ipynb")
nbf.write(nb, out)
print("wrote", out)
