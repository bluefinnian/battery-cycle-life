"""Capacity loss of real LG M50T cells, used as the starting point of the design tool.

The simulator loses far too little capacity, so it only compares designs here: a design that it says
loses r times as much is treated as aging r times faster than the measured cells. Rules in NOTES.md
("Fifth round").

    python -m battery.anchor sensitivity   # simulate design effects with other aging rates (about 25 min)
"""
from __future__ import annotations

import functools
import json
import multiprocessing
import sys

import numpy as np
import pandas as pd

from battery.calibrate import PARAMETERS, RATES, RESULTS, SCORES, measured
from battery.design import CYCLES, EDGES, INPUTS, REFERENCE, SWEEP, simulate

FADE = f"fade_{CYCLES}_pct"
TUNED_EDGES = RESULTS / "design_edges_tuned.csv"
CURVES, CHECKS = RESULTS / "measured_loss.json", RESULTS / "measured_loss_checks.csv"
ROBUST = RESULTS / "design_effects_robust.csv"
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


# ---- the measured starting point -------------------------------------------------------------
def curves(d: pd.DataFrame) -> dict:
    """Average loss against cycles at each temperature, starting from no loss at cycle 0."""
    g = d.groupby(["set_c", "cycles"])["capacity"].mean()
    warm = d.groupby("set_c")["surface_c"].mean()
    return {"temps": [round(float(warm[t]), 1) for t in warm.index], "cycles": [int(c) for c in g.loc[warm.index[0]].index],
            "loss": [[round(float(v), 4) for v in g.loc[t]] for t in warm.index]}


@functools.cache
def baseline() -> dict:
    return json.loads(CURVES.read_text())


def loss(cycles: float, temp_c: float, speed: float = 1.0, table: dict | None = None) -> tuple[float, bool]:
    """Capacity lost in percent, and whether that is only a lower limit because the measurements ended first."""
    b = table or baseline()
    if not b["temps"][0] <= temp_c <= b["temps"][-1]:
        raise ValueError(f"real cells were only measured between {b['temps'][0]} and {b['temps'][-1]} °C")
    n = cycles * speed
    at = [np.interp(n, b["cycles"], row) for row in b["loss"]]
    return float(np.interp(temp_c, b["temps"], at)), n > b["cycles"][-1]


def check() -> pd.DataFrame:
    """How well measured cells predict other measured cells, in percentage points of capacity."""
    d, rows = measured("5"), []
    d = d.assign(cell=d["cell"] + d["set_c"].astype(str))
    for cell, g in d.groupby("cell"):
        t = g["set_c"].iloc[0]
        others = d[(d["set_c"] == t) & (d["cell"] != cell)].groupby("cycles")["capacity"].mean()
        miss = (g.set_index("cycles")["capacity"] - others).loc[lambda x: x.index > 0]
        rows.append({"check": "other cells", "set_c": t, "cell": cell, "error": miss.abs().mean(), "worst": miss.abs().max()})
    ends = curves(d[d["set_c"] != 25])
    room = d[(d["set_c"] == 25) & (d["cycles"] > 0)].groupby("cycles")["capacity"].mean()
    miss = room - [loss(c, curves(d)["temps"][1], table=ends)[0] for c in room.index]
    rows.append({"check": "other temperatures", "set_c": 25, "cell": "average", "error": miss.abs().mean(), "worst": miss.abs().max()})
    s = pd.read_csv(SCORES, dtype={"experiment": str}).query("experiment == '4'")
    for t, g in s.groupby("set_c"):
        miss = (g["baseline_capacity"] - g["measured_capacity"]).abs()
        rows.append({"check": "drive cycle", "set_c": t, "cell": "average", "error": miss.mean(), "worst": miss.max()})
    return pd.DataFrame(rows)


def compare_settings() -> pd.DataFrame:
    """Each design effect with published and with tuned aging rates, by the rule in NOTES.md."""
    a, b = pd.read_csv(TUNED_EDGES).set_index(["input", "end"])[FADE], pd.read_csv(EDGES, index_col=0)[FADE]
    base = pd.read_csv(SWEEP, index_col=0)[FADE].iloc[0]
    rows = []
    for i, k in enumerate(INPUTS):
        for j, end in enumerate(("low", "high")):
            if k in CHECKED:
                p, t = b.iloc[2 * i + j] / base, a[k, end] / a["reference"].iloc[0]
                same = (p - 1) * (t - 1) > 0 or max(abs(p - 1), abs(t - 1)) <= 0.1
                rows.append({"input": k, "end": end, "value": INPUTS[k][j + 1], "published": p, "tuned": t,
                             "robust": bool(same and max(p / t, t / p) < 1.5)})
    return pd.DataFrame(rows)


def save() -> None:
    """Measured curves, checks and the comparison of settings, from the raw tables and saved simulations."""
    CURVES.write_text(json.dumps(curves(measured("5")), indent=1))
    baseline.cache_clear()
    check().round(3).to_csv(CHECKS, index=False)
    compare_settings().round(4).to_csv(ROBUST, index=False)


def typical_error() -> list[float]:
    """Average and worst miss on real cells used another way (the drive cycle), in percentage points."""
    e = pd.read_csv(CHECKS).query("check == 'drive cycle'")
    return [float(e["error"].mean()), float(e["worst"].max())]


def fragile() -> list[dict]:
    """Design effects that change with the simulator's settings."""
    d = pd.read_csv(ROBUST)
    return d.loc[~d["robust"], ["input", "end"]].to_dict("records")


if __name__ == "__main__":
    if sys.argv[1:] != ["sensitivity"]:
        sys.exit(__doc__)
    print(simulate_sensitivity()[["input", "end", "status", FADE]].to_string())
