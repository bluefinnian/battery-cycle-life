"""Simulated effect of electrode design on aging: the simulated half of the design tool.

No measured data in this project links electrode design to cycle life. These are physics
simulations with published parameters for one cell type (O'Kane et al. 2022: NMC811 against
graphite-silicon oxide, LG M50), so read them as trends against a reference cell, not lifetimes.

Regenerate the sweep with:  python -m battery.design
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing
import os

os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"  # PyBaMM reports usage by default

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from battery import SEED
from battery.load import ROOT

SWEEP = ROOT / "results" / "design_sweep.csv"
EDGES = ROOT / "results" / "design_edges.csv"
PARTIAL = ROOT / "data" / "processed" / "design_partial.jsonl"
STALL_S = 3600  # no simulation finishing for this long means the pool has stalled
FARADAY = 96485.0
CHECKPOINTS = (100, 200, 300, 400, 500)
CYCLES = CHECKPOINTS[-1]
BLOCK = 14
STATE = {
    "sei": "Loss of capacity to negative SEI [A.h]",
    "plating": "Loss of capacity to negative lithium plating [A.h]",
    "lam_neg": "Loss of active material in negative electrode [%]",
    "lam_pos": "Loss of active material in positive electrode [%]",
}

# name: (reference value, low, high)
INPUTS = {
    "loading_mah_cm2": (4.87, 2.5, 6.0),
    "np_ratio": (1.165, 1.08, 1.35),
    "neg_porosity": (0.25, 0.20, 0.40),
    "pos_porosity": (0.335, 0.22, 0.42),
    "neg_radius_um": (5.86, 3.0, 10.0),
    "pos_radius_um": (5.22, 2.0, 8.0),
    "charge_c": (1.0, 0.5, 2.0),
    "temp_c": (25.0, 10.0, 45.0),
}
REFERENCE = {k: v[0] for k, v in INPUTS.items()}
OPTIONS = {
    "SEI": "solvent-diffusion limited", "SEI porosity change": "true",
    "lithium plating": "partially reversible", "lithium plating porosity change": "true",
    "particle mechanics": "swelling only", "loss of active material": "stress-driven",
    "calculate discharge energy": "true",
}


def cell_parameters(design: dict):
    """Turn loading, N/P ratio, porosity and particle size into model parameters.

    Loading is the cell's rated capacity per electrode area. A denser electrode of the same
    loading is thinner. Lithium in the full negative electrode is fixed by the loading, so a
    larger N/P ratio leaves the graphite less full.
    """
    import pybamm

    p = pybamm.ParameterValues("OKane2022")
    d = {**REFERENCE, **design}
    q, ref_q = d["loading_mah_cm2"], REFERENCE["loading_mah_cm2"]
    area = p["Electrode height [m]"] * p["Electrode width [m]"]
    eps_n, eps_p = 1 - d["neg_porosity"], 1 - d["pos_porosity"]
    c_max = p["Maximum concentration in negative electrode [mol.m-3]"]
    neg = d["np_ratio"] * q * 36_000 / (FARADAY * c_max * eps_n)
    pos = p["Positive electrode thickness [m]"] * (q / ref_q) * (1 - REFERENCE["pos_porosity"]) / eps_p
    full = p["Initial concentration in negative electrode [mol.m-3]"] * REFERENCE["np_ratio"] / d["np_ratio"]
    p.update({
        "Negative electrode thickness [m]": neg, "Positive electrode thickness [m]": pos,
        "Negative electrode porosity": d["neg_porosity"], "Positive electrode porosity": d["pos_porosity"],
        "Negative electrode active material volume fraction": eps_n,
        "Positive electrode active material volume fraction": eps_p,
        "Negative particle radius [m]": d["neg_radius_um"] * 1e-6,
        "Positive particle radius [m]": d["pos_radius_um"] * 1e-6,
        "Initial concentration in negative electrode [mol.m-3]": full,
        "Nominal cell capacity [A.h]": q * area * 10,
        "Ambient temperature [K]": 273.15 + d["temp_c"], "Initial temperature [K]": 273.15 + d["temp_c"],
    })
    return p


def simulate(design: dict, cycles: int = CYCLES, changes: dict | None = None) -> dict:
    """Cycle one design and compare its state after cycle 2 with its state at each checkpoint.

    changes: model parameters to replace, for checking how much the aging rates matter.

    The cell is held at one temperature. A design that stops early keeps the checkpoints it reached.

    Runs in blocks that pass on only the final state, freeing memory after each: one long
    solve keeps every cycle and grew to about 4 GB per design.
    """
    import pybamm

    pybamm.set_logging_level("ERROR")
    d = {**REFERENCE, **design}
    p = cell_parameters(d)
    p.update(changes or {})
    step = ("Discharge at 1C until 2.5 V", f"Charge at {d['charge_c']:.4f}C until 4.2 V", "Hold at 4.2 V until C/20")
    area = p["Electrode height [m]"] * p["Electrode width [m]"]
    stack = p["Negative electrode thickness [m]"] + p["Positive electrode thickness [m]"] + p["Separator thickness [m]"]
    rated = p["Nominal cell capacity [A.h]"]
    fresh = model = pybamm.lithium_ion.DFN(OPTIONS)
    done, seen = 0, {}
    marks = [2, *(c for c in CHECKPOINTS if c < cycles), cycles]

    def result(status):
        if 2 not in seen:
            return {**d, "status": status}
        a, last = seen[2], max(seen)
        out = {**d, "status": status, "capacity_ah": a["q"], "rated_ah": rated,
               "energy_wh_per_l": a["e"] / (area * stack * 1000)}
        out.update({f"fade_{c}_pct": 100 * (1 - seen[c]["q"] / a["q"]) for c in marks[1:] if c in seen})
        if last == cycles:
            b = seen[last]
            out.update({
                "sei_pct": 100 * (b["sei"] - a["sei"]) / rated,
                "plating_pct": 100 * (b["plating"] - a["plating"]) / rated,
                "lam_neg_pct": b["lam_neg"] - a["lam_neg"], "lam_pos_pct": b["lam_pos"] - a["lam_pos"]})
        return out

    try:
        while done < cycles:
            n = min(BLOCK, next(m for m in marks if m > done) - done)
            s = pybamm.Simulation(model, parameter_values=p, experiment=pybamm.Experiment([step] * n),
                                  solver=pybamm.IDAKLUSolver()).solve(calc_esoh=False, save_at_cycles=[n])
            if len(s.cycles) < n or s.cycles[-1] is None:
                return result(f"stopped after {done + len(s.cycles)} cycles")
            done += n
            if done in marks:
                first, v = s.cycles[-1].steps[0], s.summary_variables
                seen[done] = {
                    "q": float(np.ptp(first["Discharge capacity [A.h]"].entries)),
                    "e": float(np.ptp(first["Discharge energy [W.h]"].entries)),
                    **{k: float(np.asarray(v[name])[-1]) for k, name in STATE.items()}}
                del first, v
            model = fresh.set_initial_conditions_from(s.last_state, inplace=False)
            del s
            gc.collect()
    except Exception as err:  # a failed solve is recorded, never dropped silently
        return result(f"{type(err).__name__} after {done} cycles: {str(err)[:80]}")
    return result("ok")


def designs(n: int) -> list[dict]:
    low, high = np.array([v[1:] for v in INPUTS.values()]).T
    points = qmc.scale(qmc.LatinHypercube(len(INPUTS), seed=SEED).random(n), low, high)
    return [REFERENCE] + [dict(zip(INPUTS, map(float, row))) for row in points]


def _numbered(job: tuple[int, dict]) -> tuple[int, dict]:
    return job[0], simulate(job[1])


def edge_designs() -> list[dict]:
    """Each input at the bottom and top of its range, the others at the reference."""
    return [{**REFERENCE, k: v[end]} for k, v in INPUTS.items() for end in (1, 2)]


def run(todo: list[dict], out: Path, workers: int = 5) -> pd.DataFrame:
    """Simulate every design and save the table, using up to about 0.7 GB of memory per worker.

    Each simulation gets a fresh process, so memory cannot build up. Finished ones are saved at
    once, and a restarted run reuses them if this file and the list of designs are unchanged.
    """
    code = hashlib.sha256(Path(__file__).read_bytes() + json.dumps(todo).encode()).hexdigest()
    done = {}
    if PARTIAL.exists():
        rows = [json.loads(line) for line in PARTIAL.read_text().splitlines() if line.endswith("}")]
        done = {r["design"]: r["result"] for r in rows if r["code"] == code}
    PARTIAL.parent.mkdir(parents=True, exist_ok=True)
    left = [(k, d) for k, d in enumerate(todo) if k not in done]
    # Not ProcessPoolExecutor(max_tasks_per_child=...): on Python 3.11 it hangs once every
    # worker has been retired.
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool, PARTIAL.open("a") as log:
        results = pool.imap_unordered(_numbered, left)
        for _ in left:
            k, done[k] = results.next(timeout=STALL_S)
            # Newline first, so a line cut off by a crash stays on its own.
            log.write("\n" + json.dumps({"code": code, "design": k, "result": done[k]}))
            log.flush()
            print(f"{len(done)}/{len(todo)}", flush=True)
    table = pd.DataFrame([done[k] for k in sorted(done)])
    table.round(6).to_csv(out, index_label="design")
    PARTIAL.unlink()
    return table


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "sweep"):
        print(run(designs(96), SWEEP)["status"].value_counts().to_string())
    if part in ("all", "edges"):
        print(run(edge_designs(), EDGES)["status"].value_counts().to_string())
