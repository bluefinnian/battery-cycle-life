"""Phase 3: uncertainty, earliness, transfer and baseline.

Run everything:  python -m battery.extend
Run some parts:  python -m battery.extend conformal earliness transfer baseline report
Each part saves its tables in results/. Every choice was fixed in NOTES.md beforehand.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small problems: BLAS threads only add overhead

import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RepeatedKFold

from battery import SEED
from battery.features import FULL, build_features
from battery.load import ROOT, load_cells
from battery.models import bootstrap_ci, fit_elastic_net, percent_errors, predict_life
from battery.reproduce import subsets

RESULTS = ROOT / "results"
TESTS = ["Primary test", "Primary test, excl. b2c1", "Secondary test"]
COVERAGE, N_CAL = 0.90, 14
CYCLES = [10, 20, 30, 50, 75, 100]
GOOD_ENOUGH = 12.0
FAST_C_RATE, N_TRAIN = 5.0, 32


# --- 9. Split conformal prediction -------------------------------------------------------

def conformal_quantile(scores: np.ndarray, coverage: float = COVERAGE) -> float:
    """The ceil((n + 1) * coverage)-th smallest calibration score."""
    k = int(np.ceil((scores.size + 1) * coverage))
    return float(np.sort(scores)[k - 1]) if k <= scores.size else float("inf")


def conformal_split(x: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Fit on 27 training cells, calibrate on 14, and return intervals for every test cell."""
    train = x[x["split"] == "train"]
    order = np.random.default_rng(seed).permutation(len(train))
    cal, fit = train.iloc[order[:N_CAL]], train.iloc[order[N_CAL:]]
    model = fit_elastic_net(fit, FULL)
    q = conformal_quantile(np.abs(model.predict(cal[FULL]) - np.log10(cal["cycle_life"].to_numpy())))
    test = x[x["split"] != "train"]
    log_pred = model.predict(test[FULL])
    out = test[["split", "cycle_life"]].copy()
    out["predicted"], out["low"], out["high"] = 10**log_pred, 10 ** (log_pred - q), 10 ** (log_pred + q)
    out["covered"] = out["cycle_life"].between(out["low"], out["high"])
    out["factor"] = 10**q
    return out


def _coverages(args) -> dict:
    out = conformal_split(*args)
    return {**{s: g["covered"].mean() for s, g in out.groupby("split")}, "factor": out["factor"].iloc[0]}


def conformal() -> None:
    x = build_features(load_cells())
    out = conformal_split(x, SEED)
    out.round(3).to_csv(RESULTS / "conformal_intervals.csv")
    with ProcessPoolExecutor(3) as pool:
        many = pd.DataFrame(pool.map(_coverages, [(x, SEED + 1 + i) for i in range(100)]))
    many.round(4).to_csv(RESULTS / "conformal_100_splits.csv", index=False)
    rows = []
    for split, label in (("primary", "Primary test"), ("secondary", "Secondary test")):
        d = out[out["split"] == split]
        ci = binomtest(int(d["covered"].sum()), len(d)).proportion_ci(method="exact")
        rows.append({"Split": label, "n": len(d), "covered": int(d["covered"].sum()),
                     "coverage": 100 * d["covered"].mean(), "lo": 100 * ci.low, "hi": 100 * ci.high,
                     "off": not ci.low <= COVERAGE <= ci.high, "factor": d["factor"].iloc[0],
                     "point_error": percent_errors(d["cycle_life"], d["predicted"]).mean(),
                     "splits_median": 100 * many[split].median(),
                     "splits_p5": 100 * many[split].quantile(0.05),
                     "splits_p95": 100 * many[split].quantile(0.95)})
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "conformal_coverage.csv", index=False)


# --- 10. Earliness curve -----------------------------------------------------------------

def base_cycle(last: int) -> int:
    return max(2, round(last / 10))


def _earliness(args) -> list[dict]:
    last, base, rule = args
    x = build_features(load_cells(), last=last, base=base)
    parts = subsets(x)
    model = fit_elastic_net(parts["Train"], FULL)
    rows = []
    for label in ["Train", *TESTS]:
        err = percent_errors(parts[label]["cycle_life"], predict_life(model, parts[label], FULL))
        lo, hi = bootstrap_ci(err)
        rows.append({"rule": rule, "cycles": last, "base": base, "Split": label,
                     "error": err.mean(), "lo": lo, "hi": hi, "cv_rmse": model.cv_rmse_})
    return rows


def earliest_good_enough(curve: pd.DataFrame) -> int | None:
    """Smallest count from which both test sets stay at or under the threshold."""
    worst = curve[curve["Split"].isin(["Primary test", "Secondary test"])].groupby("cycles")["error"].max()
    answer = None
    for n in sorted(worst.index, reverse=True):
        if worst[n] > GOOD_ENOUGH:
            break
        answer = int(n)
    return answer


def earliness() -> None:
    jobs = [(n, base_cycle(n), "scaled base") for n in CYCLES]
    jobs += [(n, 10, "fixed base 10") for n in CYCLES if n > 10]
    with ProcessPoolExecutor(2) as pool:
        rows = sum(pool.map(_earliness, jobs), [])
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "earliness.csv", index=False)


# --- 11. Transfer across charging policy ---------------------------------------------------

def first_step_c_rate(policy: str) -> float:
    return float(re.match(r"[\d.]+", policy).group())


def _errors(args) -> pd.Series:
    train, test = args
    model = fit_elastic_net(train, FULL, repeats=3)
    return pd.Series(percent_errors(test["cycle_life"], predict_life(model, test, FULL)), index=test.index)


def transfer() -> None:
    x = build_features(load_cells())
    fast = x["policy"].map(first_step_c_rate) >= FAST_C_RATE
    groups = {"Gentle start (< 5C)": x[~fast], "Fast start (>= 5C)": x[fast]}
    rng = np.random.default_rng(SEED)
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for name, test in groups.items():
            other = next(g for k, g in groups.items() if k != name)
            within = []
            for fit, val in RepeatedKFold(n_splits=5, n_repeats=4, random_state=SEED).split(test):
                within.append((test.iloc[rng.permutation(fit)[:N_TRAIN]], test.iloc[val]))
            across = [(other.iloc[rng.permutation(len(other))[:N_TRAIN]], test) for _ in range(20)]
            w, a = (pd.concat(pool.map(_errors, jobs)).groupby(level=0).mean() for jobs in (within, across))
            full = _errors((other, test))
            for label, keep in (("all cells", w.index), ("excl. b2c1", w.index.difference(["b2c1"]))):
                if label != "all cells" and len(keep) == len(w):
                    continue
                gap = (a - w)[keep].to_numpy()
                lo, hi = bootstrap_ci(gap)
                rows.append({"test_group": name, "cells": label, "n": len(keep), "within": w[keep].mean(),
                             "transfer": a[keep].mean(), "gap": gap.mean(), "gap_lo": lo, "gap_hi": hi,
                             "transfer_all_cells": full[keep].mean(), "n_other": len(other)})
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "transfer.csv", index=False)


# --- 12. Gradient boosting baseline --------------------------------------------------------

BOOST_GRID = [(r, d, m) for r in (0.03, 0.1) for d in (1, 2, 3) for m in (1, 3, 5)]
MAX_TREES = 400


def _booster(params, trees: int) -> GradientBoostingRegressor:
    rate, depth, leaf = params
    return GradientBoostingRegressor(learning_rate=rate, max_depth=depth, min_samples_leaf=leaf,
                                     n_estimators=trees, random_state=SEED)


def _boost_cv(args) -> np.ndarray:
    """CV squared error after 1..MAX_TREES trees for one grid point."""
    params, x, y = args
    folds = RepeatedKFold(n_splits=4, n_repeats=5, random_state=SEED)
    total = np.zeros(MAX_TREES)
    for fit, val in folds.split(x):
        model = _booster(params, MAX_TREES).fit(x[fit], y[fit])
        total += [np.mean((p - y[val]) ** 2) for p in model.staged_predict(x[val])]
    return total / folds.get_n_splits()


def baseline() -> None:
    x = build_features(load_cells())
    parts = subsets(x)
    train = parts["Train"]
    xt, y = train[FULL].to_numpy(), np.log10(train["cycle_life"].to_numpy())
    with ProcessPoolExecutor(3) as pool:
        error = np.array(list(pool.map(_boost_cv, [(p, xt, y) for p in BOOST_GRID])))
    i, t = np.unravel_index(error.argmin(), error.shape)
    boost, net = _booster(BOOST_GRID[i], t + 1).fit(xt, y), fit_elastic_net(train, FULL)
    rows = []
    for label, part in parts.items():
        e_net = percent_errors(part["cycle_life"], predict_life(net, part, FULL))
        e_boost = percent_errors(part["cycle_life"], 10 ** boost.predict(part[FULL].to_numpy()))
        gap = bootstrap_ci(e_boost - e_net)
        ci = bootstrap_ci(e_boost)
        rows.append({"Split": label, "n": len(part), "full": e_net.mean(), "boost": e_boost.mean(),
                     "boost_lo": ci[0], "boost_hi": ci[1], "gap": (e_boost - e_net).mean(),
                     "gap_lo": gap[0], "gap_hi": gap[1], "cv_rmse_full": net.cv_rmse_,
                     "cv_rmse_boost": float(np.sqrt(error[i, t])),
                     "boost_params": f"rate {BOOST_GRID[i][0]}, depth {BOOST_GRID[i][1]}, "
                                     f"leaf {BOOST_GRID[i][2]}, {t + 1} trees"})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "baseline.csv", index=False)


# --- Written summary -----------------------------------------------------------------------

def report() -> None:
    cov, curve, trans, base = (pd.read_csv(RESULTS / f"{n}.csv") for n in
                               ("conformal_coverage", "earliness", "transfer", "baseline"))
    main = curve[curve["rule"] == "scaled base"]
    q = cov["factor"].iloc[0]
    lines = [
        "# Uncertainty, earliness, transfer and baseline", "",
        "Generated by `python -m battery.extend`. Errors are mean percent errors, in %.",
        "Choices were fixed in NOTES.md before running.", "",
        "## 90% prediction intervals", "",
        "Split conformal prediction needs no assumption about the shape of the errors and works",
        "around any model, which suits 41 training cells and a penalized fit. Its 90% guarantee",
        "holds only when new cells resemble the calibration cells, so the secondary test, a later",
        "batch, is a check on it and not a given.", "",
        "| Split | Covered | Coverage | Exact 95% CI | Off from 90%? | Error of the 27-cell model |",
        "|---|---|---|---|---|---|",
        *[f"| {r.Split} | {r.covered} of {r.n} | {r.coverage:.1f} | {r.lo:.1f} to {r.hi:.1f} | "
          f"{'Yes' if r.off else 'No'} | {r.point_error:.1f} |" for r in cov.itertuples()], "",
        f"Intervals run from {100 * (1 / q - 1):.0f}% to +{100 * (q - 1):.0f}% around each prediction.", "",
        "Coverage depends on which 14 cells calibrate. Over 100 random splits, the middle 90% of",
        "coverage values was " + " and ".join(
            f"{r.splits_p5:.0f} to {r.splits_p95:.0f}% ({r.Split.lower()}, median {r.splits_median:.0f}%)"
            for r in cov.itertuples()) + ".", "",
        "## Earliness", "",
        "| Cycles used | Primary test | Primary, excl. b2c1 | Secondary test |", "|---|---|---|---|",
    ]
    for n, d in main.groupby("cycles"):
        d = d.set_index("Split")
        lines.append(f"| {n} | " + " | ".join(
            f"{d.loc[t, 'error']:.1f} ({d.loc[t, 'lo']:.1f} to {d.loc[t, 'hi']:.1f})" for t in TESTS) + " |")
    lines += [
        "", f"Earliest count at or under {GOOD_ENOUGH:.0f}% on both test sets: "
        f"**{earliest_good_enough(main)} cycles** (same with a fixed base cycle of 10: "
        f"{earliest_good_enough(curve[curve['rule'] == 'fixed base 10'])}).", "",
        "## Transfer across charging policy", "",
        "Groups by first charging step. Every model trains on 32 cells except the last column.", "",
        "| Test group | Cells | Within-group error | Transfer error | Gap (95% CI) | Transfer, all other cells |",
        "|---|---|---|---|---|---|",
        *[f"| {r.test_group}, {r.cells} | {r.n} | {r.within:.1f} | {r.transfer:.1f} | {r.gap:+.1f} "
          f"({r.gap_lo:+.1f} to {r.gap_hi:+.1f}) | {r.transfer_all_cells:.1f} (n = {r.n_other}) |"
          for r in trans.itertuples()], "",
        "A company whose cells or charging protocols differ from the paper's cannot assume the",
        "published error carries over, because a model can meet fade behavior it never saw in",
        "training. Here the penalty ran one way and shrank with more training cells, so a buyer",
        "should test on a small sample of its own cells before trusting the predictions.", "",
        "## Gradient boosting baseline", "",
        "| Split | Full (elastic net) | Gradient boosting | Boosting minus Full (95% CI) |", "|---|---|---|---|",
        *[f"| {r.Split} | {r.full:.1f} | {r.boost:.1f} | {r.gap:+.1f} ({r.gap_lo:+.1f} to {r.gap_hi:+.1f}) |"
          for r in base.itertuples()], "",
        f"Boosting settings: {base['boost_params'].iloc[0]}. Cross-validated error on the training cells",
        f"was {base['cv_rmse_boost'].iloc[0]:.3f} log10 units against {base['cv_rmse_full'].iloc[0]:.3f} for the Full model.", "",
    ]
    (RESULTS / "contribution.md").write_text("\n".join(lines))


PARTS = {"conformal": conformal, "earliness": earliness, "transfer": transfer, "baseline": baseline,
         "report": report}

def run(names: list[str] | None = None) -> None:
    """Run the named parts side by side (default: all), then the report if asked for."""
    names = names or list(PARTS)
    with ThreadPoolExecutor(4) as threads:  # each part does its work in its own processes
        list(threads.map(lambda n: PARTS[n](), [n for n in names if n != "report"]))
    if "report" in names:
        report()


if __name__ == "__main__":
    run(sys.argv[1:])
    print("results/contribution.md")
