# ML Screening of Metal Organic Frameworks for Post Combustion CO₂ Capture

[![tests](https://github.com/Ahmed-Abudeeb/mof-co2-screening/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahmed-Abudeeb/mof-co2-screening/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Machine-learning surrogate models that predict **CO₂/N₂ selectivity** and **CO₂ working capacity** for
**115,536 hypothetical MOFs** from cheap pore and chemistry descriptors. The models are explained with
**SHAP** and used to rank the whole database by an **adsorbent performance score** (working capacity × selectivity).

| | |
|---|---|
| **Data** | hMOF database (Wilmer *et al.*, *Nat. Chem.* 2012) with GCMC isotherms at 298 K (Wilmer *et al.*, *Energy Environ. Sci.* 2012), downloaded from [MOFX-DB](https://mof.tech.northwestern.edu) |
| **Models** | XGBoost · multitask MLP · building-block graph neural network (pure PyTorch) |
| **Best test R²** | 0.908 for log₁₀ selectivity (XGBoost), 0.902 for working capacity (MLP), on 11,555 held-out MOFs |
| **Screening** | among CO₂-accessible MOFs, the model's top 5 % contains **96 %** of the true top-1 % performers |
| **App** | Streamlit explorer for filtering, ranking and what-if predictions (`streamlit run app/streamlit_app.py`) |
| **Author** | Ahmed Abudeeb, M.S. Chemical Engineering ([GitHub](https://github.com/Ahmed-Abudeeb)); author of a 2025 review on functionalized MOFs for CO₂ capture ([doi:10.1016/j.surfin.2025.107381](https://doi.org/10.1016/j.surfin.2025.107381)) |

### Key findings

- **Accurate, cheap surrogates.** Pore geometry plus linker chemistry predicts selectivity and working capacity with R² ≈ 0.90. XGBoost, a neural network and a graph neural network all reach the same ceiling (section 3).
- **What makes a good CO₂ sorbent here.** Narrow pores (largest cavity 4–6 Å) and fluorinated linkers. Bromination lowers capacity per kilogram, and amine groups barely help, because the simulations contain no chemisorption (sections 4–5).
- **A trap in the data.** 95 of the raw top 100 MOFs have pore windows narrower than a CO₂ molecule (3.3 Å). After removing them, the model's top 5 % still captures 96 % of the true best 1 % (section 6).
- **Where the model breaks.** Asked about a functional group it has never seen, it underestimates –F and fails for –Br. Real functionalization studies need a few simulations of the new chemistry first (section 5).

![Model comparison](results/figures/model_comparison.png)

---

## 1. Problem and targets

Post-combustion flue gas is roughly 10–15 % CO₂ in N₂ at about 1 bar. A good physisorbent must take up CO₂
**selectively** and release it in a cheap **vacuum swing**. Every target below comes from single-component GCMC
isotherms at 298 K, which MOFX-DB stores for hMOFs: CO₂ at 0.01, 0.05, 0.1, 0.5 and 2.5 bar, and N₂ at 0.09 and 0.9 bar.

| Target | Definition | Why |
|---|---|---|
| Selectivity *S* | $\dfrac{q_{CO_2}(0.1\,\text{bar}) / q_{N_2}(0.9\,\text{bar})}{0.1/0.9}$ | Ideal selectivity for a 10:90 CO₂:N₂ feed at 1 bar. Modelled as log₁₀ *S* because *S* spans 0.3 to 10⁴. |
| Working capacity ΔN | $q_{CO_2}(0.1\,\text{bar}) - q_{CO_2}(0.01\,\text{bar})$ (mol/kg) | Vacuum-swing adsorption (VSA): adsorb from flue gas, regenerate at 0.01 bar CO₂. |
| APS | ΔN × *S* | Adsorbent performance score (Chung *et al.*, *Sci. Adv.* 2016). It rewards materials that are both selective and productive. |

**Abbreviations.** GCMC: grand canonical Monte Carlo (the molecular simulation that produced the uptakes). LCD / PLD: largest cavity diameter and pore limiting diameter, the widest pore and the narrowest window a molecule must pass. VSA: vacuum swing adsorption. APS: adsorbent performance score. SHAP: SHapley Additive exPlanations. MOFid: a text identifier listing a MOF's building blocks.

**Choices and their limits.**

- The selectivity is *ideal*: it uses pure-component isotherms, not mixture GCMC or IAST.
- The gas is dry. Water, the main real-world failure mode for many MOFs in flue gas, is not modelled.
- The data are simulated with classical force fields (UFF/TraPPE), so they describe **physisorption only**. Section 5 discusses what this means for amine-functionalized MOFs.

## 2. Data pipeline

```
MOFX-DB API ──► src/download_data.py ──► data/raw/hmof_co2_n2.parquet (22 MB, git-ignored)
  690 pages × ~6 MB JSON (CIF embedded)      parsed on the fly: descriptors, uptakes,
  ≈ 4.4 GB, never stored                     density and composition from the CIF
                     ──► src/features.py ──► data/processed/hmof_features.parquet
```

Of 137,652 hMOFs, the pipeline keeps **115,536**:

- **17,638 dropped (12.8 %):** their MOFid decomposition failed (`* MOFid-v1.NA.NA`), so there are no building blocks and therefore no chemistry features or graph.
- **6,059 dropped (4.4 %):** they adsorb essentially no N₂ or CO₂ (q ≤ 10⁻³ mol/kg), so selectivity is undefined.
- The two groups overlap by 1,581 structures.

**Features.** No isotherm value is ever used as a feature. The heats of adsorption stored in MOFX-DB are excluded too, because they come from the same simulations as the targets.

| Block | Features (n) | Source |
|---|---|---|
| Geometry (8) | LCD, PLD, LCD/PLD, void fraction, gravimetric and volumetric surface area, crystal density, cell volume | MOFX-DB (Zeo++), CIF |
| Chemistry (57) | Metal node (Zn₄O, Cu/Zn paddlewheel, V, Zr₆), topology, catenation; linker MW, length, aromatic rings, rotatable bonds, heteroatom fraction; **counts of the grafted groups** –F, –Cl, –Br, –NH₂, –OH, –CN, –CH₃, –OCH₃, –COOH; atom fractions of H, C, N, O, F, Cl, Br | MOFid string (Bucior *et al.*, *Cryst. Growth Des.* 2019) parsed with RDKit SMARTS, plus the CIF |

*Caveat.* In the MOFid representation, the pillars of paddlewheel MOFs bind to the metal through nitrile or pyridyl ends.
The `–CN` and `pyridine-N` counts therefore mix grafted groups with metal-binding sites. These are marked with \* in the figures.

## 3. Models

All models use the same random 80/10/10 split (92,428 / 11,553 / 11,555 MOFs). The validation set is used only for
early stopping, and every number below is on the untouched test set.

- **XGBoost:** one model per target, 2,000–2,200 trees (set by early stopping), depth 8. It is also run on each feature block on its own as an ablation.
- **MLP:** multitask (both targets at once), 256-256-128 SiLU network on standardized features, AdamW with early stopping.
- **GNN:** a 4-layer GIN-style message-passing network (Xu *et al.*, ICLR 2019) written in plain PyTorch. It runs on the **building-block graph**: the molecular graphs of every linker plus the metal-node fragment, taken from the MOFid. The pooled graph embedding is joined with the geometry block plus topology and catenation, which a molecular graph cannot see. The hand-made functional-group counts are *not* given to the GNN, so it has to learn the chemistry from the graph.
  - *Why not a periodic crystal graph (CGCNN, MOFTransformer)?* With 50–450 atoms per cell and about 10⁵ structures, crystal graphs need hours of GPU time. The building-block graph keeps the chemistry at a fraction of the cost and trains in about 50 minutes on a 4-core CPU.

### Results (test set, n = 11,555)

| Model | Features | log₁₀ *S* R² | log₁₀ *S* MAE | ΔN R² | ΔN MAE (mol/kg) | Spearman ρ (APS) | Top-1 % recall (APS) |
|---|---|---|---|---|---|---|---|
| XGBoost | geometry only | 0.798 | 0.123 | 0.742 | 0.165 | – | – |
| XGBoost | chemistry only | 0.807 | 0.116 | 0.638 | 0.190 | – | – |
| **XGBoost** | **geometry + chemistry** | **0.908** | **0.076** | 0.893 | 0.100 | 0.955 | 0.57 |
| **MLP** | geometry + chemistry | 0.904 | 0.077 | **0.902** | **0.096** | 0.953 | 0.56 |
| **GNN** | building-block graph + geometry | 0.904 | 0.078 | 0.899 | 0.097 | 0.954 | **0.58** |
| XGBoost, *grouped split* | geometry + chemistry, 74,018 linker sets never shared between train and test | 0.904 | 0.078 | 0.898 | 0.101 | – | – |

![Parity plots](results/figures/parity_xgb.png)

**What the table shows**

1. **Geometry and chemistry carry complementary information.** Each block alone explains about 80 % of the variance in log *S*. Together they explain 91 %, which cuts the selectivity MAE by 38 %. Working capacity depends more on pore geometry (R² 0.74 from geometry alone vs 0.64 from chemistry alone).
2. **The three model families tie** to within about 0.01 R². With ~10⁵ structures and informative descriptors, the descriptors set the ceiling, not the model. The GNN matches the hand-engineered models without being given any functional-group counts; its validation loss had plateaued by epoch 36 of 40. XGBoost is the practical choice: it trains in about 20 s and supports exact TreeSHAP.
3. **Generalization to unseen linker combinations is robust.** On the grouped split, R² drops by less than 0.005.

## 4. What drives selectivity and capacity? (SHAP)

TreeSHAP (Lundberg *et al.*, *Nat. Mach. Intell.* 2020) was computed on 6,000 test MOFs.

![SHAP selectivity](results/figures/shap_beeswarm_log10_selectivity.png)

| Rank | log₁₀ selectivity | Working capacity |
|---|---|---|
| 1 | Density (high → more selective) | Density |
| 2 | Gravimetric surface area (high → less selective) | Void fraction |
| 3 | Zn₄O node | Gravimetric surface area |
| 4 | Atom fraction F | Atom fraction H |
| 5 | PLD | LCD |

- **Pore confinement is the first-order effect.** Dense frameworks with small cavities have overlapping wall potentials, and these favour CO₂ (larger quadrupole and polarizability) over N₂.
- The raw data show a clear sweet spot: median APS peaks at **LCD ≈ 4–6 Å**. Below that, capacity collapses; above it, selectivity decays monotonically. This is the trend Wilmer *et al.* (EES 2012) reported for the same database.

![SHAP capacity](results/figures/shap_beeswarm_working_capacity.png)

## 5. Functional groups: model results vs. literature

The SHAP contribution of each linker group, summed over the group-count and atom-fraction columns:

![Functional group effects](results/figures/functional_group_effects.png)

| Group | Δlog₁₀ *S* | ΔN (mol/kg) | Interpretation |
|---|---|---|---|
| **–F** | **+0.23** (≈ ×1.7) | **+0.21** | Strong C–F bond dipoles interact with the CO₂ quadrupole. The fluorine atoms are small and light, so pores are not blocked and there is little mass penalty. This is consistent with the success of fluorinated frameworks such as SIFSIX-3 (Nugent *et al.*, *Nature* 2013) and NbOFFIVE-1-Ni (Bhatt *et al.*, *JACS* 2016), although those use inorganic fluoride pillars rather than C–F linkers. |
| –Cl | +0.05 | +0.02 | Same mechanism, weaker. |
| **–Br** | **−0.08** | **−0.22** | Highly polarizable, but heavy. In **gravimetric** units (mol/kg) the added mass outweighs the stronger interaction. A volumetric metric would rank these MOFs differently. |
| –NH₂, –OH | ≈ 0 | +0.01 | Little effect **within physisorption**. Real amine-functionalized MOFs owe their high low-pressure CO₂ uptake largely to **chemisorption** (carbamate and carbamic-acid formation, e.g. mmen-Mg₂(dobpdc), McDonald *et al.*, *Nature* 2015). Classical GCMC cannot capture this, so any model trained on such data will undervalue amines. |
| –OCH₃, –CH₃ | +0.02 / +0.005 | +0.03 | Small gains from pore partitioning. |

> This connects to my review on functionalized MOFs for CO₂ capture
> ([*Surfaces and Interfaces*, 2025](https://doi.org/10.1016/j.surfin.2025.107381)). Data-driven screening on physisorption-only
> GCMC reproduces the literature trend for **halogenation and pore-size tuning**. It is blind to the chemisorptive
> mechanisms that make amine grafting effective in experiments. Closing that gap needs training data with
> chemisorption (DFT/QM-MM binding energies) or experimental isotherms.

### Can the model predict a functional group it has never seen?

The key question for a functionalization study is "what would grafting group X do?". To test it, the model was trained on all MOFs **without** group X and then predicted every MOF **with** X (`src/extrapolation.py`).

| Held-out group | n | R² log *S* (unseen / seen) | R² ΔN (unseen / seen) | Bias in ΔN when unseen |
|---|---|---|---|---|
| –NH₂ | 9,335 | 0.91 / 0.94 | 0.87 / 0.91 | −0.02 |
| –OH | 10,934 | 0.90 / 0.92 | 0.86 / 0.89 | +0.00 |
| –Cl | 12,787 | 0.88 / 0.89 | 0.85 / 0.90 | +0.02 |
| –OCH₃ | 5,023 | 0.86 / 0.89 | 0.83 / 0.86 | −0.05 |
| –CH₃ | 25,677 | 0.85 / 0.91 | 0.79 / 0.89 | −0.09 |
| **–F** | 13,866 | 0.79 / 0.87 | **0.61** / 0.85 | **−0.18** (benefit underestimated) |
| **–Br** | 12,658 | 0.66 / 0.89 | **−0.79** / 0.91 | **+0.35** (mass penalty missed) |

Groups whose effect is mostly steric or weakly electrostatic transfer well. The two most distinctive groups do not:

- **–F:** the model underestimates the benefit, because its specific electrostatics have to be *seen* in training to be learned.
- **–Br:** the model fails badly on working capacity. Trained without heavy atoms, it learned "dense ⇒ narrow pores ⇒ high uptake". In brominated MOFs, density comes from atomic mass instead.

So **crystal density is a confounded descriptor**, and atom-number density or volumetric targets are the natural next step.
In practice, an ML screen should only propose new functionalizations after a small number of simulations for that chemistry have been added to the training set.

## 6. Ranking the database

Every MOF is scored with **5-fold out-of-fold** predictions, so no MOF is ranked by a model that saw it in training (`src/rank.py`).

**Accessibility filter.** The raw top of the list is dominated by MOFs with a pore-limiting diameter **below the kinetic diameter of CO₂ (3.3 Å)**.
GCMC without pocket blocking happily inserts molecules into such cages, which inflates their selectivity. In reality CO₂ cannot get in.
**95 of the raw predicted top 100 are such MOFs**, so the shortlist uses only the 99,258 MOFs with PLD ≥ 3.3 Å.
Both lists are saved: `results/top_candidates.csv` (filtered) and `results/top_candidates_unfiltered.csv`.

| Screening metric (CO₂-accessible MOFs, n = 99,258) | Value |
|---|---|
| Spearman ρ, predicted vs. simulated APS | **0.964** |
| True top-1 % recovered in the predicted top 1 % / 2 % / 5 % | **62 % / 82 % / 96 %** |
| Predicted top 100 that are truly in the top 1 % | **96 / 100** |
| Median simulated *S* and ΔN of the predicted top 100 | 119 and 2.17 mol/kg, vs. 10.7 and 0.28 for the database (11× and 8×) |

![Enrichment](results/figures/enrichment_curve.png)
![Trade-off](results/figures/tradeoff_map.png)

### Top 10 candidates (predicted APS, CO₂-accessible)

| Pred. rank | GCMC rank† | MOF | Node / topology | Groups | LCD / PLD (Å) | *S* pred / GCMC | ΔN pred / GCMC (mol/kg) | APS pred / GCMC |
|---|---|---|---|---|---|---|---|---|
| 1 | 16 | [hMOF-5000014](https://mof.tech.northwestern.edu/mofs/60459) | Zn₄O / pcu | –F | 4.75 / 3.75 | 186 / 180 | 2.64 / 2.18 | 490 / 393 |
| 2 | 56 | [hMOF-5010648](https://mof.tech.northwestern.edu/mofs/70534) | Zn₄O / pcu | –F | 4.25 / 3.75 | 189 / 165 | 2.38 / 1.85 | 449 / 305 |
| 3 | 299 | [hMOF-5011050](https://mof.tech.northwestern.edu/mofs/70936) | Zn₄O / pcu | –F | 10.25 / 9.25 | 220 / 147 | 2.00 / 1.25 | 439 / 183 |
| 4 | 72 | [hMOF-5019395](https://mof.tech.northwestern.edu/mofs/79252) | Zn₄O / pcu | –F | 5.25 / 3.75 | 129 / 109 | 2.85 / 2.59 | 368 / 281 |
| 5 | 28 | [hMOF-5010210](https://mof.tech.northwestern.edu/mofs/70097) | Zn₄O / pcu | –F | 10.25 / 9.25 | 219 / 224 | 1.68 / 1.55 | 368 / 347 |
| 6 | 1,923 | [hMOF-5010131](https://mof.tech.northwestern.edu/mofs/70018) | Zn₄O / pcu | –F | 9.25 / 8.25 | 196 / 128 | 1.85 / 0.69 | 362 / 88 |
| 7 | 14 | [hMOF-5011048](https://mof.tech.northwestern.edu/mofs/70932) | Zn₄O / pcu | –F | 10.25 / 9.25 | 222 / 241 | 1.62 / 1.64 | 359 / 395 |
| 8 | 19 | [hMOF-5001661](https://mof.tech.northwestern.edu/mofs/62013) | Zn₄O / pcu | –F | 5.25 / 3.75 | 162 / 173 | 2.19 / 2.16 | 355 / 373 |
| 9 | **1** | [hMOF-6172](https://mof.tech.northwestern.edu/mofs/21484) | Zn₄O / pcu | –F | 4.75 / 3.75 | 167 / 245 | 1.98 / 3.50 | 331 / 856 |
| 10 | 113 | [hMOF-5019402](https://mof.tech.northwestern.edu/mofs/79260) | Zn₄O / pcu | –F | 5.25 / 3.75 | 126 / 103 | 2.57 / 2.36 | 325 / 242 |

† Rank among the 99,258 CO₂-accessible MOFs by simulated APS. Names link to each structure's MOFX-DB page.

**What the shortlist looks like.** 99 of the top 100 are **fluorinated Zn₄O-pcu** frameworks, mostly with
LCD 4–6 Å and PLD 3.75–4.25 Å: pores just wide enough for CO₂ and lined with C–F dipoles. The MOF ranked first by GCMC
(hMOF-6172) is found at predicted rank 9. The main failure is #6, where working capacity is overpredicted 2.7×.
The full ranked list is in `results/top_candidates.csv` and in the app.

## 7. Streamlit app

```bash
streamlit run app/streamlit_app.py
```

![Streamlit app](results/figures/app_screenshot.png)

- **Explore & rank:** filter by metal node, topology, functional groups, LCD, density, minimum ΔN and CO₂ accessibility; see the predicted trade-off map, predicted vs. GCMC APS, and a downloadable ranked table.
- **MOF details:** descriptors, MOFid building blocks, predicted vs. simulated values, and a link to MOFX-DB.
- **What-if predictor:** change the pore geometry and functional-group counts of a median hMOF and see the XGBoost predictions update.

The repository ships a compact 15,000-MOF prediction file (`app/data/app_predictions.parquet`, 2 MB): the top 3,000 plus a random 12,000.
After running the pipeline, the app switches automatically to the full 115k-MOF file.

## 8. Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_pipeline.sh   # download → features → train → SHAP → rank → figures → extrapolation (~1.5 h on 4 CPU cores; GNN ≈ 50 min)
pytest -q tests
```

`./run_pipeline.sh --max-pages 5` runs the whole pipeline on ~1,000 MOFs in about 2 minutes, which is useful as a smoke test (the numbers will of course differ from the full run). The downloader resumes
interrupted runs and keeps only the parsed table (22 MB), not the 4.4 GB of raw API pages.
If MOFX-DB is slow, use `--workers 2`: requests stalled with 6 parallel workers during development.

The XGBoost models in `results/models/` load directly (`src/model_io.py`, also used by the app). `mlp.pt` and `gnn.pt` are state dicts only: their input scalers are refitted deterministically on the seed-42 training split by `src/train_models.py`.

```
├── app/                  Streamlit app + compact prediction file
├── data/raw, processed/  created by the pipeline (git-ignored)
├── notebooks/            01_results_walkthrough.ipynb (executed), build_notebook.py
├── results/              metrics.json, CSV tables, figures/, models/ (XGBoost .ubj.gz, MLP/GNN weights)
├── src/
│   ├── download_data.py  MOFX-DB API → compact parquet (CIF → density, composition)
│   ├── features.py       targets, geometry + MOFid/RDKit chemistry descriptors
│   ├── gnn.py            building-block graph + GIN network (pure PyTorch)
│   ├── train_models.py   XGBoost ablation, MLP, GNN, grouped split
│   ├── explain.py        SHAP
│   ├── extrapolation.py  leave-one-functional-group-out
│   ├── rank.py           out-of-fold APS ranking, accessibility filter
│   ├── make_figures.py
│   └── model_io.py       compact XGBoost save/load
└── tests/                unit tests for parsing and targets
```

## 9. Limitations and next steps

- **Hypothetical structures.** hMOFs are generated from building blocks; some may not be synthesizable or stable once activated. A natural extension is to apply the model to the CoRE MOF 2019 experimental structures. MOFX-DB has no CO₂/N₂ data at 298 K for those, so that would be a pure prediction exercise with a domain-shift caveat.
- **Simulation assumptions.** These include rigid frameworks, generic force fields, framework charges from a charge-equilibration scheme, ideal rather than mixture selectivity, no pocket blocking, and dry gas. Mixture GCMC/IAST and humid-gas simulations would change the ranking. Hydrophobic fluorinated pores may be an advantage under humid conditions.
- **Gravimetric bias.** mol/kg favours light frameworks. A volumetric APS is a one-line change in `features.py`.
- **Chemisorption is invisible** to the data. See section 5.

## References

1. C. E. Wilmer *et al.*, Large-scale screening of hypothetical metal–organic frameworks, *Nat. Chem.* 2012, 4, 83.
2. C. E. Wilmer, O. K. Farha, Y.-S. Bae, J. T. Hupp, R. Q. Snurr, Structure–property relationships of porous materials for carbon dioxide separation and capture, *Energy Environ. Sci.* 2012, 5, 9849.
3. N. S. Bobbitt *et al.*, MOFX-DB: an online database of computational adsorption data for nanoporous materials, *J. Chem. Eng. Data* 2023.
4. B. J. Bucior *et al.*, Identification schemes for metal–organic frameworks to enable rapid search and cheminformatics analysis, *Cryst. Growth Des.* 2019, 19, 6682.
5. Y. G. Chung *et al.*, In silico discovery of metal–organic frameworks for precombustion CO₂ capture using a genetic algorithm, *Sci. Adv.* 2016, 2, e1600909.
6. S. M. Lundberg *et al.*, From local explanations to global understanding with explainable AI for trees, *Nat. Mach. Intell.* 2020, 2, 56.
7. K. Xu, W. Hu, J. Leskovec, S. Jegelka, How powerful are graph neural networks?, *ICLR* 2019.
8. P. Nugent *et al.*, Porous materials with optimal adsorption thermodynamics and kinetics for CO₂ separation, *Nature* 2013, 495, 80.
9. Y. Kang *et al.*, A multi-modal pre-training transformer for universal transfer learning in metal–organic frameworks, *Nat. Mach. Intell.* 2023.
10. T. M. McDonald *et al.*, Cooperative insertion of CO₂ in diamine-appended metal–organic frameworks, *Nature* 2015, 519, 303.
11. P. M. Bhatt *et al.*, A fine-tuned fluorinated MOF addresses the needs for trace CO₂ removal and air capture using physisorption, *J. Am. Chem. Soc.* 2016, 138, 9301.
12. Review on functionalized MOFs for CO₂ capture (by the author of this repository), *Surfaces and Interfaces*, 2025, [doi:10.1016/j.surfin.2025.107381](https://doi.org/10.1016/j.surfin.2025.107381).

Data © the MOFX-DB and hMOF authors; please cite refs. 1–3 if you use the data. Code: MIT licence (see `LICENSE`).
