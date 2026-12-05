"""Download hMOF records from MOFXDB and reduce them to a compact table.

MOFXDB (Bobbitt et al., "MOFX-DB", J. Chem. Eng. Data 2023)
serves the hypothetical MOF (hMOF) database of Wilmer et al. (Nat. Chem. 2012)
together with the GCMC isotherms of Wilmer et al., Energy Environ. Sci. 2012,
5, 9849 (doi:10.1039/C2EE23201D): pure CO2 at 0.01/0.05/0.1/0.5/2.5 bar and
pure N2 at 0.09/0.9 bar, all at 298 K.

The raw API pages are ~6 MB each (they embed the CIF), ~4.4 GB in total, so we
never keep them: each page is parsed on the fly and only the descriptors and
uptakes we need are written to data/raw/pages/page_XXXX.parquet (resumable).
Those chunks are then merged into data/raw/hmof_co2_n2.parquet.

Usage:
    python src/download_data.py                 # all ~690 pages (~15 min)
    python src/download_data.py --max-pages 50  # quick subset (~10k MOFs)
"""
from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://mof.tech.northwestern.edu/mofs.json"
WILMER_DOI = "10.1039/C2EE23201D"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PAGES = RAW / "pages"

ATOMIC_MASS = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
    "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Br": 79.904, "I": 126.90,
    "V": 50.942, "Cu": 63.546, "Zn": 65.38, "Zr": 91.224, "Co": 58.933,
    "Ni": 58.693, "Fe": 55.845, "Mn": 54.938, "Cr": 51.996, "Mg": 24.305,
    "Cd": 112.41, "Al": 26.982, "Ti": 47.867, "Li": 6.94, "Na": 22.990,
}
TRACKED_ELEMENTS = ["H", "C", "N", "O", "F", "Cl", "Br", "I", "S", "Zn", "Cu", "V", "Zr"]


def parse_cif(cif: str) -> dict:
    """Cell volume, density and elemental composition from a P1 hMOF CIF."""
    cell = {}
    symbols: list[str] = []
    in_atoms = False
    n_header = 0
    for line in cif.splitlines():
        s = line.strip()
        if s.startswith("_cell_length_") or s.startswith("_cell_angle_"):
            k, v = s.split()[:2]
            cell[k] = float(v.split("(")[0])
        elif s.startswith("_atom_site_"):
            in_atoms = True
            n_header += 1
        elif in_atoms and s and not s.startswith(("_", "loop_", "#")):
            parts = s.split()
            if len(parts) >= n_header:
                symbols.append(parts[1])
        elif in_atoms and s.startswith("loop_"):
            break
    a, b, c = (cell[f"_cell_length_{x}"] for x in "abc")
    al, be, ga = (math.radians(cell[f"_cell_angle_{x}"]) for x in ("alpha", "beta", "gamma"))
    vol = a * b * c * math.sqrt(
        1 - math.cos(al) ** 2 - math.cos(be) ** 2 - math.cos(ga) ** 2
        + 2 * math.cos(al) * math.cos(be) * math.cos(ga)
    )
    mass = sum(ATOMIC_MASS.get(el, 0.0) for el in symbols)
    out = {
        "cell_volume_A3": vol,
        "n_atoms_cell": len(symbols),
        "density_gcm3": mass / vol * 1.66054,  # amu/A^3 -> g/cm^3
    }
    n = max(len(symbols), 1)
    for el in TRACKED_ELEMENTS:
        out[f"frac_{el}"] = symbols.count(el) / n
    return out


def uptake_at(iso: dict, pressure: float) -> float:
    for pt in iso["isotherm_data"]:
        if abs(pt["pressure"] - pressure) < 1e-6:
            return pt["total_adsorption"]
    return np.nan


def parse_record(r: dict) -> dict | None:
    row = {
        "mofdb_id": r["id"],
        "name": r["name"],
        "lcd_A": r.get("lcd"),
        "pld_A": r.get("pld"),
        "void_fraction": r.get("void_fraction"),
        "sa_m2g": r.get("surface_area_m2g"),
        "sa_m2cm3": r.get("surface_area_m2cm3"),
        "mofid": r.get("mofid"),
        "mofkey": r.get("mofkey"),
    }
    co2 = n2 = None
    for iso in r.get("isotherms", []):
        if iso.get("DOI") != WILMER_DOI or float(iso.get("temperature", 0)) != 298.0:
            continue
        if iso.get("adsorptionUnits") != "mol/kg":
            continue
        formulas = [a["formula"] for a in iso["adsorbates"]]
        if formulas == ["CO2"]:
            co2 = iso
        elif formulas == ["N2"]:
            n2 = iso
    if co2 is None or n2 is None:
        return None
    for p in (0.01, 0.05, 0.1, 0.5, 2.5):
        row[f"co2_{p}bar"] = uptake_at(co2, p)
    for p in (0.09, 0.9):
        row[f"n2_{p}bar"] = uptake_at(n2, p)
    try:
        row.update(parse_cif(r["cif"]))
    except Exception:  # malformed CIF -> descriptors left as NaN
        pass
    return row


def fetch_page(session: requests.Session, page: int, database: str, retries: int = 5) -> list[dict]:
    for attempt in range(retries):
        try:
            resp = session.get(API, params={"database": database, "page": page}, timeout=180)
            resp.raise_for_status()
            return resp.json()["results"]
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return []


def download_page(page: int, database: str) -> int:
    out = PAGES / f"page_{page:04d}.parquet"
    if out.exists():
        return -1
    with requests.Session() as s:
        recs = fetch_page(s, page, database)
    rows = [row for r in recs if (row := parse_record(r)) is not None]
    pd.DataFrame(rows).to_parquet(out, index=False)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--database", default="hMOF")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    PAGES.mkdir(parents=True, exist_ok=True)
    first = requests.get(API, params={"database": args.database, "page": 1}, timeout=180).json()
    n_pages = first["pages"] if args.max_pages is None else min(first["pages"], args.max_pages)
    print(f"{args.database}: downloading {n_pages} pages with {args.workers} workers")

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(download_page, p, args.database): p for p in range(1, n_pages + 1)}
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 25 == 0 or done == n_pages:
                print(f"  {done}/{n_pages} pages  ({time.time() - t0:.0f} s)", flush=True)

    files = sorted(PAGES.glob("page_*.parquet"))[: n_pages]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates("mofdb_id").reset_index(drop=True)
    out = RAW / "hmof_co2_n2.parquet"
    df.to_parquet(out, index=False)
    print(f"wrote {out.relative_to(ROOT)}: {len(df):,} MOFs, {df.shape[1]} columns")


if __name__ == "__main__":
    main()
