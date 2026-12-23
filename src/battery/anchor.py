"""Capacity loss of real LG M50T cells, used as the starting point of the design tool.

The simulator loses far too little capacity, so it only compares designs here: a design that it says
loses r times as much is treated as aging r times faster than the measured cells. Rules in NOTES.md
("Fifth round").

    python -m battery.anchor sensitivity   # simulate design effects with other aging rates (about 25 min)
"""
from __future__ import annotations

import multiprocessing
import sys

import numpy as np
import pandas as pd

from battery.calibrate import PARAMETERS, RATES, RESULTS, SCORES, measured
from battery.design import CYCLES, EDGES, INPUTS, REFERENCE, SWEEP, simulate

FADE = f"fade_{CYCLES}_pct"
TUNED_EDGES = RESULTS / "design_edges_tuned.csv"
CHECKED = [k for k in INPUTS if k != "temp_c"]  # the effect of temperature is measured instead


# ---- do the design effects depend on the aging rates? ----------------------------------------
def tuned_rates() -> dict[str, float]:
    """The aging rates at 25 C from the fourth round's tuning."""
    log = pd.read_csv(PARAMETERS, index_col=0)["value"]
    return {name: value * 10 ** log[f"{k}_log10_factor_25c"] for k, (name, value) in RATES.items()}


def _job(job: tuple[int, dict, dict]) -> tuple[int, dict]:
    return job[0], simulate(job[1], changes=job[2])


def simulate_sensitivity(workers: int = 5) -> pd.DataFrame:
    names = [("reference", "")] + [(k, end) for k in CHECKED for end in ("low", "high")]
    designs = [{}] + [{k: INPUTS[k][i]} for k in CHECKED for i in (1, 2)]
    rates, done = tuned_rates(), {}
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for i, r in pool.imap_unordered(_job, [(i, d, rates) for i, d in enumerate(designs)]):
            done[i] = r
            print(f"{len(done)}/{len(designs)} {names[i]} {r['status']}", flush=True)
    table = pd.DataFrame([{"input": a, "end": b, **done[i]} for i, (a, b) in enumerate(names)])
    table.round(6).to_csv(TUNED_EDGES, index=False)
    return table


if __name__ == "__main__":
    if sys.argv[1:] != ["sensitivity"]:
        sys.exit(__doc__)
    print(simulate_sensitivity()[["input", "end", "status", FADE]].to_string())
