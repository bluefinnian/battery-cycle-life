"""Cycle life from the six formation settings: the measured half of the design tool.

Data: 178 NMC532/graphite pouch cells, 62 formation recipes. Experiments by Cui et al., Joule
(2024); table published by Rhyu et al., Joule 9, 101884 (2025), Zenodo 14916092, CC BY 4.0.
Protocol fixed in NOTES.md before any result.  Run with:  python -m battery.formation
"""
from __future__ import annotations

import io
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from battery import SEED
from battery.load import RAW, ROOT

ARCHIVE = RAW / "formation" / "Systematic_Feature_Design_Framework_Formation_main.zip"
FOLDER = "Systematic_Feature_Design_Framework_Formation-main/"
RESULTS = ROOT / "results"

ONE_C_AMP = 0.24  # regular cycling charges at 0.24 A = 1C and discharges at 0.18 A = 0.75C
SETTINGS = ["charge_1_c", "charge_2_c", "switch_v", "extra_cycles", "temp_c", "rest_h"]
PUBLISHED = {"median": 11.06, "max": 11.35}  # Rhyu et al., best model using settings only


def load_formation() -> pd.DataFrame:
    with zipfile.ZipFile(ARCHIVE) as z:
        def sheet(name):
            return pd.read_excel(io.BytesIO(z.read(FOLDER + name)))
        d = sheet("R_LS_formation_dataset.xlsx")
        fold = sheet("tsfresh_feature_extraction/protocol_label.xlsx")
    if not (d["Protocol"].to_numpy() == fold["protocol"].to_numpy()).all():
        raise ValueError("recipe labels and folds do not line up")
    return pd.DataFrame({
        "charge_1_c": d["CC1"] / ONE_C_AMP, "charge_2_c": d["CC2"] / ONE_C_AMP, "switch_v": d["CV"],
        "extra_cycles": d["n"], "temp_c": d["T"], "rest_h": d["t_OCV"],
        "cycle_life": d["y"].astype(float), "recipe": d["Protocol"], "fold": fold["group"],
    })


def design_matrix(d: pd.DataFrame) -> np.ndarray:
    x = d[SETTINGS].astype(float).copy()
    x[["charge_1_c", "charge_2_c"]] = np.log10(x[["charge_1_c", "charge_2_c"]])
    return x.to_numpy()


def candidates() -> dict[str, tuple]:
    gp = ConstantKernel(1.0) * RBF(np.full(6, 3.0), (0.3, 1e3)) + WhiteKernel(0.3, (1e-3, 3.0))
    return {
        "Elastic net": (
            make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                          ElasticNet(max_iter=50_000)),
            {"elasticnet__alpha": [0.001, 0.003, 0.01, 0.03], "elasticnet__l1_ratio": [0.1, 0.5, 0.9]}),
        "Gaussian process": (
            make_pipeline(StandardScaler(), GaussianProcessRegressor(gp, normalize_y=True)), {}),
        "Gradient boosting": (
            GradientBoostingRegressor(subsample=0.7, learning_rate=0.05, random_state=SEED),
            {"n_estimators": [100, 200], "max_depth": [2, 3]}),
    }


def search(name: str, d: pd.DataFrame) -> GridSearchCV:
    """Tune one candidate by CV that never splits a recipe, scored by percent error."""
    model, grid = candidates()[name]
    model = TransformedTargetRegressor(model, func=np.log10, inverse_func=_power10, check_inverse=False)
    s = GridSearchCV(model, {f"regressor__{k}": v for k, v in grid.items()},
                     scoring="neg_mean_absolute_percentage_error", cv=GroupKFold(5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return s.fit(design_matrix(d), d["cycle_life"], groups=d["recipe"])


def _power10(v):
    return 10.0**v


def _outer_fold(fold: int) -> dict:
    d = load_formation()
    train, test = d[d["fold"] != fold], d[d["fold"] == fold]
    fits = {name: search(name, train) for name in candidates()}
    chosen = max(fits, key=lambda k: fits[k].best_score_)
    return {"fold": fold, "chosen": chosen, "index": test.index,
            "predictions": {k: s.predict(design_matrix(test)) for k, s in fits.items()}}


def evaluate() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = load_formation()
    with ProcessPoolExecutor(5) as pool:
        folds = list(pool.map(_outer_fold, range(5)))
    rows = []
    for f in folds:
        y, idx = d.loc[f["index"], "cycle_life"], f["index"]
        for name, p in f["predictions"].items():
            d.loc[idx, name] = p
        d.loc[idx, "predicted"] = f["predictions"][f["chosen"]]
        d.loc[idx, "constant"] = d.loc[d["fold"] != f["fold"], "cycle_life"].median()
        rows.append({"fold": f["fold"], "chosen": f["chosen"], "cells": len(idx), **{
            k: 100 * ((d.loc[idx, k] - y).abs() / y).mean()
            for k in ("predicted", *f["predictions"], "constant")}})
    return d, pd.DataFrame(rows).set_index("fold")


if __name__ == "__main__":
    cells, folds = evaluate()
    cells.round(4).to_csv(RESULTS / "formation_predictions.csv", index_label="cell")
    folds.round(3).to_csv(RESULTS / "formation_folds.csv")
    print(folds.round(2).to_string())
    print("median %.2f, max %.2f (published %.2f, %.2f)" % (
        folds["predicted"].median(), folds["predicted"].max(), PUBLISHED["median"], PUBLISHED["max"]))
    error = (np.log10(cells["predicted"]) - np.log10(cells["cycle_life"])).abs()
    print("rank correlation", round(cells["predicted"].corr(cells["cycle_life"], "spearman"), 3),
          "| pooled error", round(100 * ((cells["predicted"] / cells["cycle_life"]) - 1).abs().mean(), 2))
