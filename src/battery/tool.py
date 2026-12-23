"""Cell life from fabrication and design choices.

Formation: measured. Predicts cycle life from the six formation settings (178 real cells).
Electrode design: starts from the measured loss of real cells. The effect of a design is simulated.

    python -m battery.tool formation --charge_1_c 1.0 --temp_c 45
    python -m battery.tool design --loading_mah_cm2 3.5 --charge_c 2
    python -m battery.tool build        # checks both models, writes tool/index.html
"""
from __future__ import annotations

import argparse
import functools
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.model_selection import KFold

from battery import SEED
from battery.design import CHECKPOINTS, CYCLES, EDGES, INPUTS, REFERENCE, SWEEP
from battery import anchor, factory
from battery.formation import ONE_C_AMP, RESULTS, SETTINGS, design_matrix, load_formation, search
from battery.load import ROOT

PAGE = ROOT / "tool" / "index.html"
TEMPLATE = ROOT / "src" / "battery" / "tool_page.html"

FORMATION_LABELS = {
    "charge_1_c": ("First charge, step 1", "C"), "charge_2_c": ("First charge, step 2", "C"),
    "switch_v": ("Voltage between steps", "V"), "extra_cycles": ("Extra formation cycles", ""),
    "temp_c": ("Formation temperature", "°C"), "rest_h": ("Rest after formation", "h"),
}
DESIGN_LABELS = {
    "loading_mah_cm2": ("Electrode loading", "mAh/cm²"), "np_ratio": ("N/P capacity ratio", ""),
    "neg_porosity": ("Negative porosity", ""), "pos_porosity": ("Positive porosity", ""),
    "neg_radius_um": ("Negative particle radius", "µm"), "pos_radius_um": ("Positive particle radius", "µm"),
    "charge_c": ("Charge rate in use", "C"), "temp_c": ("Cell temperature in use", "°C"),
}
FADE = f"fade_{CYCLES}_pct"
TEMPS = (17, 41)  # whole degrees inside the range where real cells were measured
# output: (label, fitted on a log scale)
DESIGN_OUTPUTS = {
    **{f"fade_{c}_pct": (f"Capacity lost after {c} cycles", True) for c in CHECKPOINTS}, "sei_pct": ("Lithium lost to SEI growth", True),
    "plating_pct": ("Lithium lost to plating", True),
    "lam_neg_pct": ("Negative active material lost", True),
    "energy_wh_per_l": ("Energy density", False),
}


# ---- formation -----------------------------------------------------------------------------
@functools.cache
def formation_model():
    """Gradient boosting, the candidate chosen in every outer fold, refitted on all 178 cells."""
    return search("Gradient boosting", load_formation()).best_estimator_


@functools.cache
def formation_spread() -> float:
    """90th percentile of |log10 error| on held-out recipes: the half-width of the range shown."""
    d = pd.read_csv(RESULTS / "formation_predictions.csv")
    return float(np.quantile(np.abs(np.log10(d["predicted"] / d["cycle_life"])), 0.9))


def recipes() -> pd.DataFrame:
    g = load_formation().groupby("recipe")
    return g[SETTINGS].first().assign(cycle_life=g["cycle_life"].mean(), cells=g.size())


def formation_defaults() -> dict[str, float]:
    return recipes()[SETTINGS].median().to_dict()


def nearest_recipe(settings: dict) -> pd.Series:
    r = recipes()
    x, q = design_matrix(r), design_matrix(pd.DataFrame([settings]))
    return r.iloc[int((((x - q) / x.std(axis=0)) ** 2).sum(axis=1).argmin())]


@functools.cache
def time_model() -> np.ndarray:
    return factory.fit_time(load_formation(), factory.measured_charge_hours())


@functools.cache
def distance_limit() -> float:
    """Past this, a recipe is less like the tested ones than the held-out recipes were."""
    return float(pd.read_csv(RESULTS / "formation_reliability.csv")["distance"].quantile(0.9))


def pick_gain() -> int:
    """How much longer the model's three best held-out picks lived than the average recipe, in %."""
    p = pd.read_csv(RESULTS / "formation_picks.csv")
    return round(100 * (p["picked"].mean() / p["average"].mean() - 1))


def predict_formation(settings: dict) -> dict[str, float]:
    s = {**formation_defaults(), **settings}
    r = recipes()
    for k, v in s.items():
        if not r[k].min() <= v <= r[k].max():
            raise ValueError(f"{k} = {v} is outside the tested range {r[k].min():g} to {r[k].max():g}")
    life = float(formation_model().predict(design_matrix(pd.DataFrame([s])))[0])
    x = design_matrix(r)
    away = factory.distances(design_matrix(pd.DataFrame([s])), x, x.std(axis=0))[0]
    stretch = max(1.0, away.min() / distance_limit())  # a precaution: see NOTES.md, "Reliability"
    w = 10 ** (formation_spread() * stretch)
    hours = factory.formation_hours(pd.DataFrame([s]), time_model()).iloc[0]
    return {"cycle_life": life, "low": life / w, "high": life * w, "similar": int((away <= distance_limit()).sum()),
            "stretch": float(stretch), "equipment_h": float(hours["equipment"]), "total_h": float(hours["total"])}


# ---- electrode design ----------------------------------------------------------------------
def load_sweep() -> pd.DataFrame:
    return pd.read_csv(SWEEP, index_col=0)


def load_runs() -> pd.DataFrame:
    """Every simulation: the sweep, then each input alone at both ends of its range."""
    return pd.concat([load_sweep(), pd.read_csv(EDGES, index_col=0)], ignore_index=True)


def _unit(x) -> np.ndarray:
    low, high = np.array([v[1:] for v in INPUTS.values()]).T
    return (np.asarray(x, float) - low) / (high - low)


def fit_surrogate(x: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
    n = len(INPUTS)
    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(np.ones(n), (0.1, 100)) + WhiteKernel(1e-3, (1e-7, 1))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return gp.fit(x, y)


def _target(d: pd.DataFrame, output: str) -> np.ndarray:
    y = d[output].to_numpy(float)
    return np.log10(y) if DESIGN_OUTPUTS[output][1] else y


def _value(y, output: str):
    return 10.0**y if DESIGN_OUTPUTS[output][1] else y


@functools.cache
def surrogates() -> dict[str, GaussianProcessRegressor]:
    d = load_runs().query("status == 'ok'")
    return {o: fit_surrogate(_unit(d[list(INPUTS)]), _target(d, o)) for o in DESIGN_OUTPUTS}


def surrogate_check() -> pd.DataFrame:
    """Error of the fast model against the simulator. Says nothing about real cells.

    10-fold on the sweep, then on the 16 edge designs with a model that has seen only the sweep.
    """
    d = load_sweep().query("status == 'ok'")
    edge = load_runs().iloc[len(load_sweep()):].query("status == 'ok'")
    x, rows = _unit(d[list(INPUTS)]), []
    for o in DESIGN_OUTPUTS:
        y, p = _target(d, o), np.empty(len(d))
        for a, b in KFold(10, shuffle=True, random_state=SEED).split(x):
            p[b] = fit_surrogate(x[a], y[a]).predict(x[b])
        actual, predicted = _value(y, o), _value(p, o)
        at_edge = _value(fit_surrogate(x, y).predict(_unit(edge[list(INPUTS)])), o) / edge[o].to_numpy() - 1
        rows.append({"output": o, "designs": len(d),
                     "median_error_pct": 100 * np.median(np.abs(predicted / actual - 1)),
                     "p90_error_pct": 100 * np.quantile(np.abs(predicted / actual - 1), 0.9),
                     "r2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                     "edge_median_error_pct": 100 * np.median(np.abs(at_edge)),
                     "edge_max_error_pct": 100 * np.abs(at_edge).max()})
    return pd.DataFrame(rows).set_index("output")


def predict_design(design: dict) -> dict[str, float]:
    d = {**REFERENCE, **design}
    for k, v in d.items():
        if not INPUTS[k][1] <= v <= INPUTS[k][2]:
            raise ValueError(f"{k} = {v} is outside the simulated range {INPUTS[k][1]:g} to {INPUTS[k][2]:g}")
    x = _unit([[d[k] for k in INPUTS]])
    return {o: float(_value(gp.predict(x)[0], o)) for o, gp in surrogates().items()}


def design_loss(design: dict) -> dict:
    """Capacity lost by a design: the measured loss of real cells, reached faster or slower as simulated.

    speed is the simulated loss over that of the design closest to the measured cells, at the same temperature.
    """
    d = {**REFERENCE, **design}
    closest = predict_design({"charge_c": INPUTS["charge_c"][1], "temp_c": d["temp_c"]})
    speed = predict_design(d)[FADE] / closest[FADE]
    lost, at_least = anchor.loss(CYCLES, d["temp_c"], speed)
    return {"speed": speed, "lost": lost, "at_least": at_least, "measured": anchor.loss(CYCLES, d["temp_c"])[0]}


def shaky(design: dict) -> list[dict]:
    """Inputs moved toward an end where the simulated effect depends on the simulator's settings."""
    d = {**REFERENCE, **design}
    return [r for r in anchor.fragile() if (d[r["input"]] - REFERENCE[r["input"]]) * (1 if r["end"] == "high" else -1) > 0]


def effects() -> pd.DataFrame:
    """Each design input at both ends of its range, simulated directly, relative to the reference."""
    base, edge = load_sweep().iloc[0], pd.read_csv(EDGES, index_col=0)
    names = [(k, end, v) for k, (_, low, high) in INPUTS.items() for end, v in (("low", low), ("high", high))]
    return pd.DataFrame([
        {"input": k, "end": end, "value": v, **{o: row[o] / base[o] for o in DESIGN_OUTPUTS}}
        for (k, end, v), (_, row) in zip(names, edge.iterrows(), strict=True)])


def real_check() -> list[float]:
    """Capacity lost after 468 cycles at 25 C, in percent: simulated with published settings, then measured."""
    d = pd.read_csv(RESULTS / "calibration_fit.csv").query("set_c == 25 and cycles == 468").set_index("settings")["capacity"]
    return [round(float(d[k]), 1) for k in ("published", "measured")]


# ---- page ----------------------------------------------------------------------------------
def payload() -> dict:
    """Both fitted models as plain numbers, so the page runs without Python or a server."""
    r, gb = recipes(), formation_model().regressor_
    trees = [{"f": t.feature.tolist(), "t": t.threshold.tolist(), "l": t.children_left.tolist(),
              "r": t.children_right.tolist(), "v": t.value.ravel().round(8).tolist()}
             for t in (e.tree_ for e in gb.estimators_[:, 0])]
    steps = {"charge_1_c": 0.02, "charge_2_c": 0.02, "switch_v": 0.01, "extra_cycles": 1, "temp_c": 1, "rest_h": 1}
    gps = {}
    for o, gp in surrogates().items():
        k = gp.kernel_
        gps[o] = {"label": DESIGN_OUTPUTS[o][0], "log": DESIGN_OUTPUTS[o][1], "c": k.k1.k1.constant_value,
                  "len": np.atleast_1d(k.k1.k2.length_scale).tolist(), "alpha": gp.alpha_.ravel().tolist(),
                  "mean": float(gp._y_train_mean), "sd": float(gp._y_train_std)}
    runs = load_runs()
    folds = pd.read_csv(RESULTS / "formation_folds.csv")["predicted"]
    x = design_matrix(r)
    return {
        "formation": {
            "inputs": [{"key": k, "label": FORMATION_LABELS[k][0], "unit": FORMATION_LABELS[k][1],
                        "min": float(r[k].min()), "max": float(r[k].max()), "step": steps[k],
                        "value": formation_defaults()[k]} for k in SETTINGS],
            "init": float(gb.init_.constant_.ravel()[0]), "rate": gb.learning_rate, "trees": trees,
            "spread": formation_spread(), "sd": x.std(axis=0).tolist(),
            "recipes": r[SETTINGS + ["cycle_life", "cells"]].round(5).to_numpy().tolist(),
            "time": time_model().tolist(), "slow": factory.SLOW_HOURS, "limit": distance_limit(),
            "suggested": pd.read_csv(RESULTS / "formation_frontier.csv")[
                [*SETTINGS, "cycle_life", "total"]].to_numpy().tolist(),
            "one_c_amp": ONE_C_AMP, "pick_gain": pick_gain(),
            "error": [float(folds.median()), float(folds.max())],
        },
        "design": {
            "inputs": [{"key": k, "label": DESIGN_LABELS[k][0], "unit": DESIGN_LABELS[k][1],
                        "min": v[1], "max": v[2], **({"from": TEMPS[0], "to": TEMPS[1]} if k == "temp_c" else {}), "step": 0.01 if v[2] < 3 else 1 if k == "temp_c" else 0.05, "value": v[0]}
                       for k, v in INPUTS.items()],
            "x": _unit(runs.query("status == 'ok'")[list(INPUTS)]).round(8).tolist(), "gps": gps,
            "failed": _unit(runs.query("status != 'ok'")[list(INPUTS)]).round(4).tolist(),
            "count": len(runs), "checkpoints": list(CHECKPOINTS), "check": real_check(),
            "real": anchor.baseline(), "real_error": anchor.typical_error(), "fragile": anchor.fragile(),
        },
    }


def build() -> None:
    check = surrogate_check()
    check.round(3).to_csv(RESULTS / "design_surrogate.csv")
    effects().round(4).to_csv(RESULTS / "design_effects.csv", index=False)
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(payload(), separators=(",", ":"))))
    print(check.round(2).to_string())
    print(f"wrote {PAGE.relative_to(ROOT)} ({PAGE.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cell life from fabrication and design choices.")
    sub = parser.add_subparsers(dest="part", required=True)
    f = sub.add_parser("formation", help="measured: cycle life from formation settings")
    g = sub.add_parser("design", help="capacity loss: measured starting point, simulated design effect")
    sub.add_parser("build", help="check the models and write tool/index.html")
    for k, (label, unit) in FORMATION_LABELS.items():
        f.add_argument(f"--{k}", type=float, help=f"{label} {unit}".strip())
    for k, (label, unit) in DESIGN_LABELS.items():
        g.add_argument(f"--{k}", type=float, help=f"{label} {unit}".strip())
    args = vars(parser.parse_args())
    part = args.pop("part")
    given = {k: v for k, v in args.items() if v is not None}
    try:
        if part == "build":
            build()
        elif part == "formation":
            p = predict_formation(given)
            near = nearest_recipe({**formation_defaults(), **given})
            print(f"Predicted cycle life: {p['cycle_life']:.0f} (90% range {p['low']:.0f} to {p['high']:.0f})")
            print(f"Factory time: about {p['equipment_h']:.0f} h on equipment, {p['total_h']:.0f} h with the rest")
            print(f"Similar recipes tested: {p['similar']} of 62"
                  + (". Few similar cells were tested, so the range is widened." if p["stretch"] > 1 else ""))
            print(f"Closest recipe actually tested: {near['cycle_life']:.0f} cycles on average ({near['cells']:.0f} cells)")
            print("Based on measured NMC532/graphite pouch cells.")
        else:
            out = design_loss(given)
            p, base = predict_design(given), predict_design({"temp_c": given.get("temp_c", REFERENCE["temp_c"])})
            print(f"Estimated capacity lost after {CYCLES} cycles: {'more than ' if out['at_least'] else ''}{out['lost']:.1f}%")
            print(f"Real cells of the reference type lost {out['measured']:.1f}% at this temperature. This design is simulated to age {out['speed']:.2f}x as fast.")
            print("Simulated, against the reference design at the same temperature:")
            for o, (label, _) in DESIGN_OUTPUTS.items():
                if not o.startswith("fade_"):
                    print(f"  {label:32s} {p[o] / base[o]:.2f}x")
            for r in shaky(given):
                print(f"How much a {'larger' if r['end'] == 'high' else 'smaller'} {DESIGN_LABELS[r['input']][0].lower()} matters is uncertain: it depends on the simulator's settings.")
            print("The starting loss is measured. The effect of the design is simulated and has not been checked on real cells.")
    except ValueError as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
