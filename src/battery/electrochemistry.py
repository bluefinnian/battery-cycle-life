"""How the discharge dQ/dV curve and resistance change by cycle 100, and what that suggests.

Run with:  python -m battery.electrochemistry
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

from battery.features import repaired
from battery.load import ROOT, VOLTAGE, load_cells, row

RESULTS = ROOT / "results"
MEASURES = {"peak_height_pct": "Change in main peak height (%)",
            "peak_shift_mv": "Shift in main peak voltage (mV)",
            "resistance_pct": "Change in internal resistance (%)",
            "capacity_pct": "Change in discharge capacity (%)"}


def dqdv(cell: dict, cycle: int) -> np.ndarray:
    """-dQ/dV (Ah/V) of the 4C discharge, smoothed over 41 points (about 60 mV)."""
    q = cell["Qdlin"][row(cycle)].astype(float)
    return -savgol_filter(np.gradient(q, VOLTAGE), 41, 3)


def changes(cell: dict, first: int = 10, last: int = 100) -> dict[str, float]:
    a, b = dqdv(cell, first), dqdv(cell, last)
    r = repaired(cell, last)
    at = lambda name, n: r[name][row(n) - row(2)]  # noqa: E731
    return {
        "peak_height_pct": 100 * (b.max() / a.max() - 1),
        "peak_shift_mv": 1000 * (VOLTAGE[b.argmax()] - VOLTAGE[a.argmax()]),
        "resistance_pct": 100 * (at("IR", last) / at("IR", first) - 1),
        "capacity_pct": 100 * (at("QD", last) / at("QD", first) - 1),
    }


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.DataFrame([{"cell_id": c["cell_id"], "batch": c["batch"], "cycle_life": c["cycle_life"],
                       **changes(c)} for c in load_cells()]).set_index("cell_id")
    groups = pd.qcut(d["cycle_life"], 3, labels=["short", "middle", "long"])
    rows = {k: {"spearman": spearmanr(d[k], d["cycle_life"]).statistic,
                **{f"median_{g}": d.loc[groups == g, k].median() for g in ("short", "middle", "long")},
                **{f"spearman_batch{b}": spearmanr(*d.loc[d["batch"] == b, [k, "cycle_life"]].to_numpy().T).statistic
                   for b in (1, 2, 3)}} for k in MEASURES}
    return d, pd.DataFrame(rows).T


if __name__ == "__main__":
    cells, summary = run()
    cells.round(4).to_csv(RESULTS / "electrochemistry_cells.csv")
    summary.round(4).to_csv(RESULTS / "electrochemistry.csv", index_label="measure")
    print(summary.round(2).to_string())
    print(cells.groupby(pd.qcut(cells["cycle_life"], 3))["cycle_life"].agg(["min", "max", "size"]).to_string())
