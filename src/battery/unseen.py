"""One-shot test of the frozen model on the 2019 batch, plus the new intervals and flag.

Run with:  python -m battery.unseen   (protocol and amendment: NOTES.md)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from battery.features import build_features
from battery.frozen import predict, predict_simple
from battery.load import ROOT, load_cells, load_unseen
from battery.models import bootstrap_ci, percent_errors

RESULTS = ROOT / "results"


def run(first_run: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """first_run=True is the one-shot test; False repeats it after the clock-jump fix (post-hoc)."""
    x = pd.concat([build_features(load_cells()), build_features(load_unseen(first_run))])
    typical = 10 ** np.log10(x.loc[x["split"] == "train", "cycle_life"]).mean()
    p = pd.concat([x[["split", "policy", "cycle_life"]], predict(x)], axis=1)
    p["Variance"], p["Discharge"] = predict_simple(x, "Variance"), predict_simple(x, "Discharge")
    p["covered"] = p["cycle_life"].between(p["low"], p["high"])
    rows = []
    for split in ("primary", "secondary", "unseen"):
        d = p[p["split"] == split]
        y = d["cycle_life"].to_numpy()
        error = percent_errors(y, d["predicted"].to_numpy())
        low, high = bootstrap_ci(error)
        ci = binomtest(int(d["covered"].sum()), len(d)).proportion_ci()
        rows.append({
            "split": split, "cells": len(d), "error": error.mean(), "error_low": low, "error_high": high,
            "error_variance": percent_errors(y, d["Variance"].to_numpy()).mean(),
            "error_discharge": percent_errors(y, d["Discharge"].to_numpy()).mean(),
            "error_constant": percent_errors(y, np.full(len(d), typical)).mean(),
            "bias": 100 * (d["predicted"] / d["cycle_life"] - 1).mean(),
            "rank_correlation": spearmanr(d["predicted"], y).statistic,
            "covered": int(d["covered"].sum()), "coverage": 100 * d["covered"].mean(),
            "coverage_low": 100 * ci.low, "coverage_high": 100 * ci.high,
            "width_low": 100 * (d["low"] / d["predicted"] - 1).median(),
            "width_high": 100 * (d["high"] / d["predicted"] - 1).median(),
            "flagged": int(d["flagged"].sum()),
            "error_flagged": percent_errors(y, d["predicted"].to_numpy())[d["flagged"].to_numpy()].mean()
            if d["flagged"].any() else np.nan,
            "error_unflagged": error[~d["flagged"].to_numpy()].mean() if not d["flagged"].all() else np.nan,
        })
    return p, pd.DataFrame(rows).set_index("split")


if __name__ == "__main__":
    for name, first_run in (("unseen", True), ("unseen_fixed", False)):
        predictions, summary = run(first_run)
        predictions[predictions["split"] != "train"].round(4).to_csv(RESULTS / f"{name}_predictions.csv")
        summary.round(3).to_csv(RESULTS / f"{name}_summary.csv")
        print(name, summary.round(2).T.to_string(), sep="\n")
