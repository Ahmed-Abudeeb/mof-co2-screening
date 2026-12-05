"""Unit tests for descriptor parsing (run: pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from download_data import parse_cif  # noqa: E402
from features import chemistry_from_mofid, compute_targets, node_label, split_mofid  # noqa: E402

IRMOF1_LIKE = (
    "[O-]C(=O)c1ccc(cc1)C(=O)[O-].[Zn][O]([Zn])([Zn])[Zn] MOFid-v1.pcu.cat0"
)
F_LINKER = (
    "[O-]C(=O)c1cc(F)c(cc1F)C(=O)[O-].[Zn][O]([Zn])([Zn])[Zn] MOFid-v1.pcu.cat1"
)
NH2_LINKER = (
    "[O-]C(=O)c1ccc(c(c1)N)C(=O)[O-].[Zn][O]([Zn])([Zn])[Zn] MOFid-v1.pcu.cat0"
)


def test_parse_cif_cubic_cell():
    cif = """data_x
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.0 0.0 0.0
O1 O 0.5 0.5 0.5
"""
    d = parse_cif(cif)
    assert d["cell_volume_A3"] == pytest.approx(1000.0)
    assert d["n_atoms_cell"] == 2
    assert d["density_gcm3"] == pytest.approx((12.011 + 15.999) / 1000 * 1.66054, rel=1e-6)
    assert d["frac_C"] == 0.5 and d["frac_O"] == 0.5


def test_split_mofid():
    comps, topo, cat = split_mofid(F_LINKER)
    assert len(comps) == 2 and topo == "pcu" and cat == 1


def test_node_label():
    assert node_label(["[Zn][O]([Zn])([Zn])[Zn]"]) == "Zn4O"
    assert node_label([]) == "none"


def test_functional_groups_not_triggered_by_carboxylates():
    f = chemistry_from_mofid(IRMOF1_LIKE)
    assert f["fg_total"] == 0
    assert f["linker_aromatic_rings"] == 1


def test_fluoro_and_amino_detected():
    assert chemistry_from_mofid(F_LINKER)["fg_F"] == 2
    f = chemistry_from_mofid(NH2_LINKER)
    assert f["fg_NH2"] == 1 and f["fg_polar"] == 1


def test_targets():
    df = pd.DataFrame({"co2_0.1bar": [1.0], "co2_0.01bar": [0.2], "n2_0.9bar": [0.3]})
    t = compute_targets(df).iloc[0]
    assert t["selectivity"] == pytest.approx((1.0 / 0.3) / (0.1 / 0.9))
    assert t["working_capacity"] == pytest.approx(0.8)
    assert t["aps"] == pytest.approx(0.8 * t["selectivity"])
    assert t["log10_selectivity"] == pytest.approx(np.log10(t["selectivity"]))
