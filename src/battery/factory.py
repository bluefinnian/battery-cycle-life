"""Formation time, reliability of the formation model, and suggested recipes.

Rules fixed in NOTES.md ("Third round") before running.  Run with:  python -m battery.factory
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from battery.formation import ARCHIVE, FOLDER, ONE_C_AMP, RESULTS, SETTINGS, design_matrix, load_formation

SLOW_HOURS = 0.25 / 0.048  # one 0.2C discharge or charge: 0.25 Ah at 0.048 A
GRID = 24  # charge currents tried per step, evenly spaced on a log scale
NEIGHBORS = 5


# ---- time ----------------------------------------------------------------------------------
def measured_charge_hours() -> np.ndarray:
    """First charge to 4.4 V, including the 1 h hold (the last voltage step takes that hour)."""
    with zipfile.ZipFile(ARCHIVE) as z:
        t = pd.read_excel(io.BytesIO(z.read(FOLDER + "data_formation/A_t_V_all.xlsx")))
        d = pd.read_excel(io.BytesIO(z.read(FOLDER + "R_LS_formation_dataset.xlsx")))
    if not (t["y"].to_numpy() == d["y"].to_numpy()).all():
        raise ValueError("charging times and recipes do not line up")
    return t.drop(columns=["y", "protocol", "group"]).iloc[:, -1].to_numpy(float)


def _time_terms(d: pd.DataFrame) -> np.ndarray:
    """Hours = (a + b v) / I1 + (c + e v) / I2 + hold, with v the switch voltage around 3.85 V."""
    i1, i2, v = d["charge_1_c"] * ONE_C_AMP, d["charge_2_c"] * ONE_C_AMP, d["switch_v"] - 3.85
    return np.column_stack([1 / i1, v / i1, 1 / i2, v / i2, np.ones(len(d))])


def fit_time(d: pd.DataFrame, hours: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(_time_terms(d) / hours[:, None], np.ones(len(d)), rcond=None)[0]


def formation_hours(d: pd.DataFrame, coef: np.ndarray) -> pd.DataFrame:
    """Equipment time (charge and hold, discharge, extra cycles) and total time with the rest."""
    charge = _time_terms(d) @ coef
    equipment = charge + SLOW_HOURS + 2 * SLOW_HOURS * d["extra_cycles"].to_numpy(float)
    return pd.DataFrame({"charge": charge, "equipment": equipment, "total": equipment + d["rest_h"].to_numpy(float)},
                        index=d.index)


def check_time(d: pd.DataFrame, hours: np.ndarray) -> pd.DataFrame:
    p = np.empty(len(d))
    for f in range(5):
        test = (d["fold"] == f).to_numpy()
        p[test] = _time_terms(d[test]) @ fit_time(d[~test], hours[~test])
    return pd.DataFrame({"measured_h": hours, "predicted_h": p}, index=d.index)


# ---- reliability ---------------------------------------------------------------------------
def distances(x: np.ndarray, to: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.sqrt((((x[:, None] - to) / scale) ** 2).sum(-1))


def reliability(d: pd.DataFrame, predicted: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Does held-out error grow away from tested recipes, or near badly predicted ones?"""
    g = d.assign(error=np.abs(np.log10(predicted / d["cycle_life"]))).groupby("recipe")
    r = g[[*SETTINGS, "fold"]].first().assign(error=g["error"].mean())
    x = design_matrix(r)
    dist = distances(x, x, x.std(axis=0))
    other = r["fold"].to_numpy()[:, None] != r["fold"].to_numpy()
    dist = np.where(other, dist, np.inf)
    r["distance"] = dist.min(axis=1)
    near = np.argsort(dist, axis=1)[:, :NEIGHBORS]
    r["neighbor_error"] = r["error"].to_numpy()[near].mean(axis=1)
    rows = []
    for m in ("distance", "neighbor_error"):
        s = spearmanr(r[m], r["error"], alternative="greater")
        rows.append({"measure": m, "spearman": s.statistic, "p_one_sided": s.pvalue, "sets_width": s.pvalue < 0.05})
    return r, pd.DataFrame(rows).set_index("measure")


def picks(d: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    """In each outer fold, the actual life of the three held-out recipes predicted best."""
    r = d.assign(predicted=predicted).groupby("recipe")[["fold", "cycle_life", "predicted"]].mean()
    rows = []
    for f, g in r.groupby("fold"):
        rows.append({"fold": int(f), "recipes": len(g), "average": g["cycle_life"].mean(),
                     "picked": g.nlargest(3, "predicted")["cycle_life"].mean(),
                     "picked_predicted": g["predicted"].nlargest(3).mean(),
                     "best_possible": g["cycle_life"].nlargest(3).mean()})
    return pd.DataFrame(rows).set_index("fold")


# ---- suggestions ---------------------------------------------------------------------------
def frontier(d: pd.DataFrame, predict, coef: np.ndarray, limit: float) -> pd.DataFrame:
    """Candidates that no other candidate beats on both total time and predicted life.

    Each step must add at least 1% life; steps within 2% of the same time are merged.
    """
    r = d.groupby("recipe")[SETTINGS].first()
    axes = {k: np.geomspace(r[k].min(), r[k].max(), GRID) for k in ("charge_1_c", "charge_2_c")}
    axes["switch_v"] = np.linspace(r["switch_v"].min(), r["switch_v"].max(), 11).round(2)
    axes |= {k: np.sort(r[k].unique()) for k in ("extra_cycles", "temp_c", "rest_h")}
    c = pd.DataFrame(np.stack(np.meshgrid(*axes.values(), indexing="ij"), -1).reshape(-1, len(axes)), columns=list(axes))
    x = design_matrix(r)
    c = pd.concat([part[distances(design_matrix(part), x, x.std(axis=0)).min(axis=1) <= limit]
                   for part in (c.iloc[i:i + 25_000] for i in range(0, len(c), 25_000))], ignore_index=True)
    c = c.assign(cycle_life=predict(design_matrix(c)), **formation_hours(c, coef)[["equipment", "total"]])
    c = c.sort_values(["total", "cycle_life"], ascending=[True, False])
    best = c["cycle_life"].cummax()
    kept = []
    for i in c.index[best > best.shift(fill_value=0)]:
        if kept and c.at[i, "total"] <= 1.02 * c.at[kept[-1], "total"]:
            kept[-1] = i
        elif not kept or c.at[i, "cycle_life"] >= 1.01 * c.at[kept[-1], "cycle_life"]:
            kept.append(i)
    return c.loc[kept].reset_index(drop=True)


def main() -> None:
    d, hours = load_formation(), measured_charge_hours()
    predicted = pd.read_csv(RESULTS / "formation_predictions.csv", index_col=0)["predicted"].to_numpy()
    t = check_time(d, hours)
    t.round(4).to_csv(RESULTS / "formation_time.csv", index_label="cell")
    r, tests = reliability(d, predicted)
    r.round(5).to_csv(RESULTS / "formation_reliability.csv")
    tests.round(5).to_csv(RESULTS / "formation_reliability_tests.csv")
    p = picks(d, predicted)
    p.round(1).to_csv(RESULTS / "formation_picks.csv")
    from battery.tool import formation_model  # here because the tool also imports this module

    limit = r["distance"].quantile(0.9)
    f = frontier(d, formation_model().predict, fit_time(d, hours), limit)
    f.round(4).to_csv(RESULTS / "formation_frontier.csv", index=False)
    e = (t["predicted_h"] / t["measured_h"] - 1).abs() * 100
    print(f"time error: median {e.median():.1f}%, 90th percentile {e.quantile(0.9):.1f}%, max {e.max():.1f}%")
    print("distance limit", round(limit, 2), "| recipes on the frontier", len(f))
    print(tests.round(4).to_string())
    print(p.round(0).to_string())


if __name__ == "__main__":
    main()
