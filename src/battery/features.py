"""Early-cycle features, as defined in the paper's Supplementary Information.

References are to Severson et al. (2019): "SI Table 1" is Supplementary Table 1 (which
model uses which feature) and "SI Note 1" is Supplementary Note 1 (the formulas).
All logs are base 10. Only cycles 2 to `last` are ever read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from battery.load import row

BASE_CYCLE = 10  # the "10" in deltaQ_100-10(V)
ANOMALOUS_CELL = "b2c1"  # 148 cycles; the paper reports results with and without it

VARIANCE = ["dq_log_var"]
DISCHARGE = VARIANCE + ["dq_log_min", "dq_log_skew", "dq_log_kurt", "qd_2", "qd_max_minus_2"]
FULL = VARIANCE + ["dq_log_min", "fade_slope", "fade_intercept", "qd_2",
                   "charge_time", "temp_integral", "ir_min", "ir_diff"]
FEATURE_SETS = {"Variance": VARIANCE, "Discharge": DISCHARGE, "Full": FULL}


def running_median(x: np.ndarray, half_width: int = 5) -> np.ndarray:
    return np.array([np.median(x[max(0, k - half_width): k + half_width + 1]) for k in range(x.size)])


def fill(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Replace flagged readings with the mean of the nearest valid cycle on each side.

    If no reading is valid the sensor was not recorded, and the result is all missing.
    """
    if bad.all():
        return np.full(x.shape, np.nan)
    out, good = x.copy(), np.flatnonzero(~bad)
    for k in np.flatnonzero(bad):
        before, after = good[good < k], good[good > k]
        out[k] = x[[*before[-1:], *after[:1]]].mean()
    return out


def repaired(cell: dict, last: int) -> dict[str, np.ndarray]:
    """Cycles 2..last with sensor glitches repaired by the rule fixed in NOTES.md."""
    w = slice(row(2), row(last) + 1)
    qd, ir, ti = cell["summary"]["QD"][w], cell["summary"]["IR"][w], cell["T_integral_nogap"][w]
    return {
        "QD": fill(qd, np.abs(qd - running_median(qd)) > 0.1),
        "IR": fill(ir, ir <= 0),
        "TI": fill(ti, ti > 1.5 * running_median(ti)),
    }


def raw(cell: dict, last: int) -> dict[str, np.ndarray]:
    w = slice(row(2), row(last) + 1)
    return {"QD": cell["summary"]["QD"][w], "IR": cell["summary"]["IR"][w], "TI": cell["T_integral"][w]}


def delta_q_features(cell: dict, last: int, base: int = BASE_CYCLE) -> dict[str, float]:
    """Summary statistics of deltaQ(V) = Q_last(V) - Q_base(V); the paper uses 100 and 10.

    SI Table 1, "deltaQ100-10(V) features"; formulas in SI Note 1. Each is the log10 of
    an absolute value: minimum, variance (p - 1 denominator), skewness and kurtosis.
    SI Note 1 prints the skewness denominator without 1/p, which only shifts the log
    feature by a constant that the regression intercept absorbs.
    """
    dq = cell["Qdlin"][row(last)].astype(float) - cell["Qdlin"][row(base)].astype(float)
    d = dq - dq.mean()
    m2 = np.mean(d**2)
    return {
        "dq_log_var": np.log10(np.var(dq, ddof=1)),
        "dq_log_min": np.log10(np.abs(dq.min())),
        "dq_log_skew": np.log10(np.abs(np.mean(d**3) / m2**1.5)),
        "dq_log_kurt": np.log10(np.mean(d**4) / m2**2),
    }


def fade_features(qd: np.ndarray) -> dict[str, float]:
    """Discharge capacity fade curve features, cycles 2 to `last`.

    SI Table 1, "Discharge capacity fade curve features"; SI Note 1, eq. 3 for the
    least-squares slope and intercept, then Q(n=2) and max Q(n) - Q(n=2).
    """
    slope, intercept = np.polyfit(np.arange(2, 2 + qd.size), qd, 1)
    return {"fade_slope": slope, "fade_intercept": intercept,
            "qd_2": qd[0], "qd_max_minus_2": qd.max() - qd[0]}


def other_features(cell: dict, series: dict[str, np.ndarray]) -> dict[str, float]:
    """Charge time, temperature and internal resistance features.

    SI Table 1, "Other features"; SI Note 1. Average charge time is the mean over cycles
    2 to 6 ("first 5 cycles"); the temperature integral is over time, summed from cycle 2
    to `last`; resistance features are the minimum and the last value minus cycle 2.
    """
    return {
        "charge_time": cell["summary"]["chargetime"][row(2): row(6) + 1].mean(),
        "temp_integral": series["TI"].sum(),
        "ir_min": series["IR"].min(),
        "ir_diff": series["IR"][-1] - series["IR"][0],
    }


def build_features(cells: list[dict], last: int = 100, repair: bool = True,
                   base: int = BASE_CYCLE) -> pd.DataFrame:
    """One row per cell, using cycles 2 to `last` only."""
    rows = []
    for c in cells:
        series = repaired(c, last) if repair else raw(c, last)
        rows.append({
            "cell_id": c["cell_id"], "split": c["split"], "batch": c["batch"],
            "policy": c["policy"], "cycle_life": c["cycle_life"],
            **delta_q_features(c, last, base), **fade_features(series["QD"]), **other_features(c, series),
        })
    return pd.DataFrame(rows).set_index("cell_id")
