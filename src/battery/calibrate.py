"""Tune the aging simulator to measured LG M50T cells, then test it on conditions it never saw.

Rules fixed in NOTES.md ("Fourth round") before tuning.

Regenerate with:  python -m battery.calibrate [fit] [predict] [score]
"""
from __future__ import annotations

import gc
import json
import multiprocessing
import os
import sys
import warnings
from pathlib import Path

os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel

from battery import SEED
from battery.design import BLOCK, FARADAY, OPTIONS, cell_parameters
from battery.load import RAW, ROOT

MEASURED = RAW / "lgm50t"
CACHE = ROOT / "data" / "processed" / "calibration_runs.jsonl"
RESULTS = ROOT / "results"
GAS = 8.314
# Tuned rates: name -> (model parameter, published value)
RATES = {
    "sei": ("SEI solvent diffusivity [m2.s-1]", 2.5e-22),
    "plating": ("Lithium plating kinetic rate constant [m.s-1]", 1e-9),
    "lam_neg": ("Negative electrode LAM constant proportional term [s-1]", 2.7778e-7),
    "lam_pos": ("Positive electrode LAM constant proportional term [s-1]", 2.7778e-7),
}
SEI_ENERGY = "SEI growth activation energy [J.mol-1]"
OUTPUTS = ["capacity", "lithium", "lam_neg", "lam_pos"]
COLUMNS = {"SoH": "capacity", "LLI": "lithium", "LAM NE_tot": "lam_neg", "LAM PE": "lam_pos"}
STANDARD = ("Discharge at 1C until 2.5 V", "Charge at 0.3C until 4.2 V", "Hold at 4.2 V until C/100")


def measured(experiment: str) -> pd.DataFrame:
    """Loss in percent of the starting value, per cell and check-up."""
    rows = []
    for path in sorted(MEASURED.glob(f"Expt {experiment} - *Processed Data.csv")):
        d = pd.read_csv(path)
        d.columns = [c.split(" [")[0] for c in d.columns]
        out = pd.DataFrame({"block": d["Ageing Sets"], "cycles": d["Ageing Cycles"], "throughput": d["Charge Throughput"],
                            "surface_c": d["Age set av. temperature"], **{v: 100 * d[k] for k, v in COLUMNS.items()}})
        out["capacity"] = 100 - out["capacity"]
        name = path.name.split("cell ")[1]
        rows.append(out.assign(cell=name[0], set_c=int(name.split("(")[1].split("deg")[0])))
    return pd.concat(rows, ignore_index=True)


def simulate(job: dict) -> dict:
    """Age one cell, with a C/10 check-up at 25 C at each mark that does not feed back.

    job: temp_c, step (one cycle), marks, and factors, which multiply the published rates at this temperature.
    """
    import pybamm

    pybamm.set_logging_level("ERROR")
    p = cell_parameters({"temp_c": job["temp_c"]})
    p.update({RATES[k][0]: RATES[k][1] * f for k, f in job["factors"].items()})
    if "sei" in job["factors"]:
        p.update({SEI_ENERGY: 0.0})  # the factor already includes the effect of temperature
    room = p.copy()
    room.update({"Ambient temperature [K]": 298.15, "Initial temperature [K]": 298.15})
    fresh = model = pybamm.lithium_ion.DFN(OPTIONS)
    names = {"lithium": "Total lithium lost [mol]", "lam_neg": "Loss of active material in negative electrode [%]",
             "lam_pos": "Loss of active material in positive electrode [%]",
             "sei": "Loss of capacity to negative SEI [A.h]", "plating": "Loss of capacity to negative lithium plating [A.h]"}

    def capacity(m):
        s = pybamm.Simulation(m, parameter_values=room, solver=pybamm.IDAKLUSolver(), experiment=pybamm.Experiment(
            [("Charge at 0.3C until 4.2 V", "Hold at 4.2 V until C/100", "Discharge at C/10 until 2.5 V")])).solve(calc_esoh=False)
        return float(np.ptp(s.cycles[-1].steps[-1]["Discharge capacity [A.h]"].entries))

    done, rows, status = 0, [], "ok"
    try:
        # A short discharge first, so the check-up's charge step has something to do.
        s = pybamm.Simulation(model, parameter_values=room, solver=pybamm.IDAKLUSolver(),
                              experiment=pybamm.Experiment(["Discharge at C/10 for 1 hour"])).solve(calc_esoh=False)
        start = capacity(fresh.set_initial_conditions_from(s.last_state, inplace=False))
        while done < max(job["marks"]):
            n = min(BLOCK, next(m for m in job["marks"] if m > done) - done)
            s = pybamm.Simulation(model, parameter_values=p, experiment=pybamm.Experiment([tuple(job["step"])] * n),
                                  solver=pybamm.IDAKLUSolver()).solve(calc_esoh=False, save_at_cycles=[n])
            if len(s.cycles) < n or s.cycles[-1] is None:
                status = f"stopped after {done + len(s.cycles)} cycles"
                break
            done += n
            model = fresh.set_initial_conditions_from(s.last_state, inplace=False)
            if done in job["marks"]:
                v = {k: float(np.asarray(s.summary_variables[name])[-1]) for k, name in names.items()}
                rows.append({"cycles": done, "capacity": 100 * (1 - capacity(model) / start),
                             "lithium": 100 * v["lithium"] * FARADAY / 3600 / start, "lam_neg": v["lam_neg"],
                             "lam_pos": v["lam_pos"], "sei": 100 * v["sei"] / start, "plating": 100 * v["plating"] / start})
            del s
            gc.collect()
    except Exception as err:  # a failed solve is recorded, never dropped silently
        status = f"{type(err).__name__} after {done} cycles: {str(err)[:80]}"
    return {"status": status, "marks": rows}


def _keyed(job: dict) -> tuple[str, dict]:
    return json.dumps(job, sort_keys=True), simulate(job)


def run(jobs: list[dict], workers: int = 5) -> list[dict]:
    """Simulate every job, reusing finished ones, and save each result as soon as it is ready."""
    done = {}
    if CACHE.exists():
        rows = [json.loads(x) for x in CACHE.read_text().splitlines() if x.endswith("}")]
        done = {json.dumps(r["job"], sort_keys=True): r["result"] for r in rows}
    keys = [json.dumps(j, sort_keys=True) for j in jobs]
    left = [j for k, j in zip(keys, jobs) if k not in done]
    if left:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool, CACHE.open("a") as log:
            results = pool.imap_unordered(_keyed, left)
            for _ in left:
                k, done[k] = results.next(timeout=7200)
                log.write("\n" + json.dumps({"job": json.loads(k), "result": done[k]}))
                log.flush()
                print(f"{sum(x in done for x in keys)}/{len(jobs)} {done[k]['status']}", flush=True)
    return [done[k] for k in keys]


# ---- tuning --------------------------------------------------------------------------------
TEMPS = {10: 16.6, 25: 28.2, 40: 41.8}  # chamber setting: measured average surface temperature
MARKS = [234, 468, 780, 1170]
SPREAD = 7  # simulations per temperature before the first fit
ROUNDS = 4
# Factors on the published rates to search at each temperature. Faster SEI growth than these upper limits
# blocks the negative electrode's pores and kills the simulated cell early (first attempt, NOTES.md).
SEARCH = {10: {"sei": (15, 120), "plating": (0.03, 30), "lam_neg": (1, 30), "lam_pos": (3, 80)},
          25: {"sei": (20, 165), "plating": (0.03, 30), "lam_neg": (3, 60), "lam_pos": (5, 150)},
          40: {"sei": (25, 195), "plating": (0.03, 30), "lam_neg": (8, 250), "lam_pos": (10, 400)}}


def job(temp_c: float, factors: dict, step=STANDARD, marks=MARKS) -> dict:
    return {"temp_c": temp_c, "step": list(step), "marks": list(marks),
            "factors": {k: float(f"{v:.6g}") for k, v in factors.items()}}


def spread_jobs() -> list[tuple[int, dict]]:
    """The published settings, then points spread over the search ranges, at each temperature."""
    out = []
    for t, ranges in SEARCH.items():
        low, high = np.log10(np.array(list(ranges.values()))).T
        points = 10 ** qmc.scale(qmc.LatinHypercube(len(RATES), seed=SEED + t).random(SPREAD), low, high)
        out += [(t, job(TEMPS[t], {}))] + [(t, job(TEMPS[t], dict(zip(RATES, x)))) for x in points]
    return out


def target() -> pd.DataFrame:
    """Measured losses averaged over the cells at each temperature, indexed by (set_c, cycles)."""
    d = measured("5")
    return d[d["cycles"].isin(MARKS)].groupby(["set_c", "cycles"])[OUTPUTS].mean()


def factors_at(theta: np.ndarray, temp_c: float) -> np.ndarray:
    """log10 of each factor, from four log10 factors at 25 C and four activation energies in kJ/mol."""
    return theta[:4] + theta[4:] * 1000 / GAS * (1 / 298.15 - 1 / (273.15 + temp_c)) / np.log(10)


def emulator(runs: list[tuple[int, dict, dict]]) -> dict:
    """One small regression per temperature, output and mark, on the log of the four factors."""
    models = {}
    for t in TEMPS:
        for m in MARKS:
            for o in OUTPUTS:
                x, y = [], []
                for s, j, r in runs:
                    row = next((q for q in r["marks"] if q["cycles"] == m), None)
                    if s == t and j["factors"] and row:
                        x.append(np.log10(list(j["factors"].values())))
                        y.append(np.log(max(row[o], 0) + 0.5))
                kernel = ConstantKernel(1.0) * RBF(np.ones(4), (0.3, 100)) + DotProduct() + WhiteKernel(1e-4, (1e-8, 1e-1))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    models[t, m, o] = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1,
                                                               random_state=SEED).fit(np.array(x), np.array(y))
    return models


def best_fit(models: dict, goal: pd.DataFrame) -> np.ndarray:
    """The eight shared numbers that bring the fast model closest to the measurements."""
    low = np.r_[[np.log10(SEARCH[25][k][0]) for k in RATES], np.zeros(4)]
    high = np.r_[[np.log10(SEARCH[25][k][1]) for k in RATES], np.full(4, 150.0)]

    def miss(theta):
        out = []
        for t, temp in TEMPS.items():
            x = factors_at(theta, temp)
            edge = np.log10(np.array(list(SEARCH[t].values()))).T
            out += list(200 * np.maximum(0, np.maximum(edge[0] - x, x - edge[1])))  # stay where simulations exist
            out += [np.exp(models[t, m, o].predict(x[None])[0]) - 0.5 - goal.loc[(t, m), o] for m in MARKS for o in OUTPUTS]
        return np.array(out)

    starts = qmc.scale(qmc.LatinHypercube(8, seed=SEED).random(6), low, high)
    fits = [least_squares(miss, s, bounds=(low, high), x_scale=np.r_[np.ones(4), np.full(4, 50.0)], max_nfev=60) for s in starts]
    return min(fits, key=lambda f: f.cost).x


def error(results: dict[int, dict], goal: pd.DataFrame) -> float:
    """Root-mean-square miss in percentage points; infinite if a run did not finish."""
    miss = [q[o] - goal.loc[(t, q["cycles"]), o] for t, r in results.items() for q in r["marks"] for o in OUTPUTS]
    return float(np.sqrt(np.mean(np.square(miss)))) if len(miss) == len(goal) * len(OUTPUTS) else np.inf


def fit(simulator=run) -> tuple[np.ndarray, pd.DataFrame]:
    goal, plan = target(), spread_jobs()
    runs = [(t, j, r) for (t, j), r in zip(plan, simulator([j for _, j in plan]))]
    tried = []
    for k in range(ROUNDS):
        theta = best_fit(emulator(runs), goal)
        jobs = [(t, job(temp, dict(zip(RATES, 10 ** factors_at(theta, temp))))) for t, temp in TEMPS.items()]
        new = [(t, j, r) for (t, j), r in zip(jobs, simulator([j for _, j in jobs]))]
        runs += new
        tried.append((error({t: r for t, _, r in new}, goal), theta, {t: r for t, _, r in new}))
        print(f"round {k + 1}: miss {tried[-1][0]:.2f} points", np.round(theta, 2), flush=True)
    best, theta, chosen = min(tried, key=lambda x: x[0])
    if not np.isfinite(best):
        raise RuntimeError("no tuned settings finished at every temperature")
    published = {t: r for t, j, r in runs if not j["factors"]}
    rows = [{"set_c": t, "cycles": q["cycles"], "settings": name, **q}
            for name, group in (("published", published), ("tuned", chosen)) for t, r in group.items() for q in r["marks"]]
    rows += [{"set_c": t, "cycles": m, "settings": "measured", **v} for (t, m), v in goal.to_dict("index").items()]
    return theta, pd.DataFrame(rows).sort_values(["set_c", "cycles", "settings"]).reset_index(drop=True)


# ---- blind test ----------------------------------------------------------------------------
BLIND_TEMPS = {10: 16.3, 25: 28.7, 40: 40.6}
BLIND = {  # experiment: (one cycle, marks), as written in NOTES.md before opening the results
    "4": (("Discharge at 0.16C until 2.5 V", "Charge at 0.3C until 4.2 V", "Hold at 4.2 V until C/100"), [234, 468, 702]),
    "1": (("Discharge at 1C until 2.5 V", "Charge at 0.3C for 1 hour or until 4.2 V"), [1028, 2570]),
    "3": (("Discharge at 1C for 9 minutes or until 2.5 V", "Charge at 0.3C until 4.2 V"), [1030, 5150]),
}
# Experiment 4's cycle column does not count full cycles, so its checkpoints are matched by block of 78 cycles.
BLIND_BLOCKS = {"4": [3, 6, 9]}
AH_PER_CYCLE = 9.4  # charge plus discharge, only for the check that matches by throughput
FIT, PARAMETERS = RESULTS / "calibration_fit.csv", RESULTS / "calibration_parameters.csv"
PREDICTIONS, SCORES = RESULTS / "calibration_predictions.csv", RESULTS / "calibration_blind.csv"
NAMES = [f"{k}_log10_factor_25c" for k in RATES] + [f"{k}_kj_per_mol" for k in RATES]


def predict() -> pd.DataFrame:
    """Simulate every blind condition with published and tuned settings. Opens no blind results."""
    theta = pd.read_csv(PARAMETERS, index_col=0)["value"].loc[NAMES].to_numpy()
    plan = [(e, t, name, job(temp, dict(zip(RATES, 10 ** factors_at(theta, temp))) if name == "tuned" else {}, step, marks))
            for e, (step, marks) in BLIND.items() for name in ("tuned", "published") for t, temp in BLIND_TEMPS.items()]
    rows = []
    for (e, t, name, _), r in zip(plan, run([p[-1] for p in plan])):
        rows += [{"experiment": e, "set_c": t, "settings": name, "status": r["status"], **q} for q in r["marks"]]
        if not r["marks"]:
            rows.append({"experiment": e, "set_c": t, "settings": name, "status": r["status"]})
    return pd.DataFrame(rows)


def score() -> pd.DataFrame:
    """Compare the saved predictions, frozen before the blind results were opened, with those results."""
    guess = pd.read_csv(PREDICTIONS, dtype={"experiment": str})
    tuned_on = measured("5").groupby(["set_c", "cycles"])[["throughput", "capacity"]].mean()
    rows = []
    for e, (_, marks) in BLIND.items():
        real = measured(e)
        for (t, m) in [(t, m) for t in BLIND_TEMPS for m in marks]:
            here = real[real["set_c"] == t]
            if e in BLIND_BLOCKS:
                near = here[here["block"] == BLIND_BLOCKS[e][marks.index(m)]]
            else:
                near = here[(here["cycles"] - m).abs() <= 0.02 * m]
            if near.empty:
                raise ValueError(f"no measurements for experiment {e} at {t} C, {m} cycles")
            row = {"experiment": e, "set_c": t, "cycles": m, "cells": near["cell"].nunique(),
                   **{f"measured_{o}": near[o].mean() for o in OUTPUTS}, "cell_spread": np.ptp(near["capacity"])}
            for name in ("tuned", "published"):
                g = guess[(guess["experiment"] == e) & (guess["set_c"] == t) & (guess["settings"] == name) & (guess["cycles"] == m)]
                row.update({f"{name}_{o}": g[o].iloc[0] if len(g) else np.nan for o in OUTPUTS})
            same = tuned_on.loc[t]
            row["baseline_capacity"] = np.interp(near["throughput"].mean(), same["throughput"], same["capacity"])
            by_cell = [np.interp(AH_PER_CYCLE * m, g["throughput"], g["capacity"]) for _, g in here.groupby("cell")]
            row["measured_same_throughput"] = np.mean(by_cell) if e in BLIND_BLOCKS else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def verdict(scores: pd.DataFrame) -> dict:
    """The pass rule for the primary test (Experiment 4), as written in NOTES.md."""
    d = scores[scores["experiment"] == "4"]
    miss = {k: float((d[f"{k}_capacity"] - d["measured_capacity"]).abs().mean(skipna=False)) for k in ("tuned", "published", "baseline")}
    last = d[d["cycles"] == d["cycles"].max()].set_index("set_c")
    worst = bool(last["tuned_capacity"].notna().all() and last["tuned_capacity"].idxmax() == 10)
    sign = bool(np.sign(last.at[40, "tuned_capacity"] - last.at[25, "tuned_capacity"])
                == np.sign(last.at[40, "measured_capacity"] - last.at[25, "measured_capacity"]))
    by_charge = float((d["tuned_capacity"] - d["measured_same_throughput"]).abs().mean(skipna=False))
    return {**{f"{k}_error": v for k, v in miss.items()}, "tuned_error_same_throughput": by_charge, "cold_is_worst": worst, "hot_vs_room_sign_right": sign,
            "passed": bool(miss["tuned"] <= 3 and miss["tuned"] < miss["published"] and worst)}


def main() -> None:
    for part in sys.argv[1:] or ["fit", "predict", "score"]:
        if part == "fit":
            theta, table = fit()
            table.round(4).to_csv(FIT, index=False)
            pd.DataFrame({"value": theta}, index=NAMES).to_csv(PARAMETERS, index_label="parameter")
        elif part == "predict":
            predict().round(4).to_csv(PREDICTIONS, index=False)
        elif part == "score":
            scores = score()
            scores.round(4).to_csv(SCORES, index=False)
            print(json.dumps(verdict(scores), indent=1))


if __name__ == "__main__":
    main()
