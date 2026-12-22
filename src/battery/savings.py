"""Testing time saved by predicting from 100 cycles instead of cycling to end of life.

Each cell's cycle time is its median over cycles 2-100, from the temperature-time integral divided
by the mean temperature. Pauses between cycles are not counted.  Run: python -m battery.savings
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from battery.load import ROOT, load_cells, row


def cycle_minutes(cell: dict) -> float:
    w = slice(row(2), row(100) + 1)
    return float(np.median(cell["T_integral_nogap"][w] / cell["summary"]["Tavg"][w]))


def run() -> pd.Series:
    cells = load_cells()
    minutes = np.array([cycle_minutes(c) for c in cells])
    life = np.array([c["cycle_life"] for c in cells])
    early, full = minutes * 100 / 1440, minutes * life / 1440
    return pd.Series({
        "cells": len(cells), "median_cycle_minutes": np.median(minutes),
        "median_days_100_cycles": np.median(early), "median_days_to_end_of_life": np.median(full),
        "longest_days_to_end_of_life": full.max(),
        "total_channel_days_100_cycles": early.sum(), "total_channel_days_to_end_of_life": full.sum(),
        "saved_pct": 100 * (1 - early.sum() / full.sum()),
    })


if __name__ == "__main__":
    out = run()
    out.round(3).to_csv(ROOT / "results" / "time_saved.csv", header=["value"], index_label="quantity")
    print(out.round(2).to_string())
