"""Shared plotting style and human-readable feature names."""
import matplotlib.pyplot as plt

# Validated categorical palette (light mode), fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

PRETTY = {
    "lcd_A": "Largest cavity diameter (Å)",
    "pld_A": "Pore limiting diameter (Å)",
    "void_fraction": "Void fraction",
    "sa_m2g": "Surface area (m²/g)",
    "sa_m2cm3": "Surface area (m²/cm³)",
    "density_gcm3": "Density (g/cm³)",
    "cell_volume_A3": "Cell volume (Å³)",
    "lcd_pld_ratio": "LCD / PLD",
    "catenation": "Catenation (interpenetration)",
    "n_linkers": "# distinct linkers",
    "linker_mw_mean": "Linker MW (mean)",
    "linker_mw_max": "Linker MW (max)",
    "linker_heavy_atoms_max": "Linker heavy atoms (max)",
    "linker_aromatic_rings": "Linker aromatic rings",
    "linker_rotatable_bonds": "Linker rotatable bonds",
    "linker_heteroatom_frac": "Linker heteroatom fraction",
    "linker_length_bonds": "Linker length (bonds)",
    "fg_total": "# functional groups",
    "fg_polar": "# polar functional groups",
    "fg_CN": "–C≡N (graft or pillar end)",
    "fg_pyridinic_N": "Pyridine-type N (mostly pillars)",
}


def pretty(col: str) -> str:
    if col in PRETTY:
        return PRETTY[col]
    if col.startswith("fg_"):
        return f"–{col[3:]} groups"
    if col.startswith("frac_"):
        return f"Atom fraction {col[5:]}"
    if col.startswith("node_"):
        return f"Node: {col[5:]}"
    if col.startswith("topo_"):
        return f"Topology: {col[5:]}"
    return col


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
    })
