"""Targets and descriptors for CO2/N2 screening of hMOFs.

Targets (all from single-component GCMC at 298 K, Wilmer et al. EES 2012):
  * selectivity  S = [q_CO2(0.1 bar) / q_N2(0.9 bar)] / (0.1 / 0.9)
      ideal (pure-component) selectivity for a 10:90 CO2:N2 flue gas at 1 bar
  * working capacity  dN = q_CO2(0.1 bar) - q_CO2(0.01 bar)   [mol/kg]
      vacuum-swing adsorption: adsorb from flue gas, desorb at 0.01 bar CO2
  * APS = dN * S   adsorbent performance score (Chung et al., Sci. Adv. 2016)

Features never use any isotherm value (no leakage). Two blocks:
  * geometry  - pore size, void fraction, surface area, density
  * chemistry - parsed from the MOFid string (Bucior et al., Cryst. Growth Des.
                2019): metal node, topology, catenation, linker size/aromaticity
                and counts of the linker functional groups grafted in hMOF.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "hmof_co2_n2.parquet"
PROCESSED_FILE = ROOT / "data" / "processed" / "hmof_features.parquet"

METALS = {"Zn", "Cu", "V", "Zr", "Co", "Ni", "Fe", "Mn", "Cr", "Mg", "Cd", "Al", "Ti"}

# Functional groups grafted on hMOF linkers (Wilmer et al., Nat. Chem. 2012).
# SMARTS are written to be robust to the radical/aromaticity quirks in MOFid SMILES.
FUNCTIONAL_GROUPS = {
    "fg_F": "[F]",
    "fg_Cl": "[Cl]",
    "fg_Br": "[Br]",
    "fg_I": "[I]",
    "fg_NH2": "[NX3;H2;!$(NC=O)]",
    "fg_OH": "[OX2;H1;!$(OC=O);!$(OS)]",
    "fg_NO2": "[$([N+](=O)[O-]),$(N(=O)=O)]",
    "fg_CN": "C#N",
    "fg_OCH3": "[CH3][OX2]",
    "fg_CH3": "[CH3;!$(C[O,N,S])]",
    "fg_COOH": "[CX3](=O)[OX2H1]",
    "fg_SO3H": "S(=O)(=O)[OX2H1]",
    "fg_CHO": "[CX3H1](=O)",
    "fg_pyridinic_N": "[n;X2]",
}
_FG_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in FUNCTIONAL_GROUPS.items()}

GEOMETRY_FEATURES = [
    "lcd_A", "pld_A", "void_fraction", "sa_m2g", "sa_m2cm3",
    "density_gcm3", "cell_volume_A3", "lcd_pld_ratio",
]
ELEMENT_FEATURES = [f"frac_{e}" for e in ["H", "C", "N", "O", "F", "Cl", "Br", "I", "S"]]


def compute_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["selectivity"] = (df["co2_0.1bar"] / df["n2_0.9bar"]) / (0.1 / 0.9)
    df["working_capacity"] = df["co2_0.1bar"] - df["co2_0.01bar"]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["log10_selectivity"] = np.log10(df["selectivity"])
    df["aps"] = df["working_capacity"] * df["selectivity"]
    return df


def split_mofid(mofid: str) -> tuple[list[str], str, int]:
    """'smi1.smi2.node MOFid-v1.pcu.cat0' -> (components, topology, catenation)."""
    smiles, _, meta = mofid.partition(" ")
    meta = meta.split(";")[0]
    parts = meta.split(".")
    topology = parts[1] if len(parts) > 1 else "UNKNOWN"
    cat = parts[2] if len(parts) > 2 else "cat0"
    m = re.search(r"cat(\d+)", cat)
    return smiles.split("."), topology, int(m.group(1)) if m else 0


def _mol(smi: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:  # radicals / odd valences in MOFid fragments
        mol = Chem.MolFromSmiles(smi, sanitize=False)
        if mol is not None:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(
                mol,
                Chem.SanitizeFlags.SANITIZE_FINDRADICALS
                | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
                | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
                | Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
                catchErrors=True,
            )
    return mol


def node_label(node_smiles: list[str]) -> str:
    """Coarse SBU label from metal-containing fragments."""
    if not node_smiles:
        return "none"
    smi = node_smiles[0]
    metals = re.findall(r"\[(Zn|Cu|V|Zr|Co|Ni|Fe|Mn|Cr|Mg|Cd|Al|Ti)", smi)
    metal = max(set(metals), key=metals.count) if metals else "X"
    n = len(metals)
    if metal == "Zn" and n == 4:
        return "Zn4O"
    if n == 2 and metal in {"Cu", "Zn"}:
        return f"{metal}2_paddlewheel"
    if metal == "Zr":
        return "Zr6"
    return f"{metal}{n}"


@lru_cache(maxsize=None)
def chemistry_from_mofid(mofid: str) -> dict:
    comps, topology, cat = split_mofid(mofid)
    nodes = [c for c in comps if any(f"[{m}" in c for m in METALS)]
    linkers = [c for c in comps if c not in nodes]

    feats: dict = {k: 0 for k in FUNCTIONAL_GROUPS}
    feats.update(
        topology=topology,
        catenation=cat,
        node=node_label(nodes),
        n_linkers=len(linkers),
        linker_mw_mean=0.0,
        linker_mw_max=0.0,
        linker_heavy_atoms_max=0,
        linker_aromatic_rings=0,
        linker_rotatable_bonds=0,
        linker_heteroatom_frac=0.0,
        linker_length_bonds=0,
    )
    mws, hets, heavy = [], 0, 0
    for smi in linkers:
        mol = _mol(smi)
        if mol is None:
            continue
        for k, patt in _FG_PATTERNS.items():
            feats[k] += len(mol.GetSubstructMatches(patt))
        try:
            mws.append(Descriptors.MolWt(mol))
            feats["linker_aromatic_rings"] += rdMolDescriptors.CalcNumAromaticRings(mol)
            feats["linker_rotatable_bonds"] += rdMolDescriptors.CalcNumRotatableBonds(mol)
        except Exception:
            pass
        n_heavy = mol.GetNumHeavyAtoms()
        heavy += n_heavy
        feats["linker_heavy_atoms_max"] = max(feats["linker_heavy_atoms_max"], n_heavy)
        hets += sum(a.GetSymbol() not in ("C", "H") for a in mol.GetAtoms())
        if n_heavy > 1:
            dm = Chem.GetDistanceMatrix(mol)
            dm[dm > 1e3] = 0
            feats["linker_length_bonds"] = max(feats["linker_length_bonds"], int(dm.max()))
    if mws:
        feats["linker_mw_mean"] = float(np.mean(mws))
        feats["linker_mw_max"] = float(np.max(mws))
    feats["linker_heteroatom_frac"] = hets / heavy if heavy else 0.0
    # carboxylate O's are counted by fg_OH-like patterns only if protonated; MOFid
    # writes them as [O-], so the linker binding groups do not inflate fg counts.
    feats["fg_total"] = sum(feats[k] for k in FUNCTIONAL_GROUPS)
    feats["fg_polar"] = sum(
        feats[k] for k in ("fg_NH2", "fg_OH", "fg_NO2", "fg_CN", "fg_COOH", "fg_SO3H", "fg_CHO", "fg_pyridinic_N")
    )
    return feats


def build_feature_table(raw: pd.DataFrame) -> pd.DataFrame:
    df = compute_targets(raw)
    n0 = len(df)
    # Keep only MOFs where both isotherms are meaningful: pores that admit N2
    # and a finite selectivity. Removes non-porous frameworks (q ~ 0).
    df = df[(df["n2_0.9bar"] > 1e-3) & (df["co2_0.1bar"] > 1e-3) & df["mofid"].notna()]
    # ~5% of hMOFs have a failed MOFid decomposition ("* MOFid-v1.NA.NA"):
    # no building blocks -> no chemistry features or graph, so they are dropped.
    df = df[~df["mofid"].str.startswith("*")]
    df = df[np.isfinite(df["log10_selectivity"]) & (df["working_capacity"] > -0.05)]
    df = df.dropna(subset=["lcd_A", "pld_A", "void_fraction", "density_gcm3"]).copy()
    print(f"filtered {n0:,} -> {len(df):,} MOFs with valid CO2/N2 targets")
    df["lcd_pld_ratio"] = df["lcd_A"] / df["pld_A"].clip(lower=0.5)

    chem = pd.DataFrame([chemistry_from_mofid(m) for m in df["mofid"]], index=df.index)
    df = pd.concat([df, chem], axis=1)
    return df.reset_index(drop=True)


def chemistry_feature_names(df: pd.DataFrame) -> list[str]:
    return (
        list(FUNCTIONAL_GROUPS) + ["fg_total", "fg_polar", "catenation", "n_linkers",
        "linker_mw_mean", "linker_mw_max", "linker_heavy_atoms_max", "linker_aromatic_rings",
        "linker_rotatable_bonds", "linker_heteroatom_frac", "linker_length_bonds"]
        + ELEMENT_FEATURES
        + [c for c in df.columns if c.startswith("node_") or c.startswith("topo_")]
    )


def design_matrix(df: pd.DataFrame, feature_set: str = "all") -> tuple[pd.DataFrame, list[str]]:
    """One-hot node/topology and return X with the requested feature block."""
    X = df.copy()
    top_topos = X["topology"].value_counts().index[:8]
    X["topology"] = X["topology"].where(X["topology"].isin(top_topos), "other")
    X = pd.get_dummies(X, columns=["node", "topology"], prefix=["node", "topo"], dtype=float)
    geom = GEOMETRY_FEATURES
    chem = chemistry_feature_names(X)
    cols = {"geometry": geom, "chemistry": chem, "all": geom + chem}[feature_set]
    return X[cols].astype(float), cols


TARGETS = ["log10_selectivity", "working_capacity"]


def main() -> None:
    raw = pd.read_parquet(RAW_FILE)
    df = build_feature_table(raw)
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_FILE, index=False)
    print(f"wrote {PROCESSED_FILE.relative_to(ROOT)}: {df.shape}")


if __name__ == "__main__":
    main()
