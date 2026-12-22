"""The Full model, frozen to a file before the 2019 batch was opened, and its safeguards.

Run once:  python -m battery.frozen   (writes results/frozen_model.json)
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from battery.features import FEATURE_SETS, FULL, build_features
from battery.load import ROOT, load_cells
from battery.models import fit_elastic_net

PATH = ROOT / "results" / "frozen_model.json"
ALPHA = 0.10


def _export(model) -> dict:
    """Weights in raw feature units plus an intercept: log10(life) = b + sum(w * x)."""
    scaler, net = model[0], model[-1]
    w = net.coef_ / scaler.scale_
    return {"weights": w.tolist(), "intercept": float(net.intercept_ - w @ scaler.mean_)}


def _leave_one_out(args) -> dict:
    train, i = args
    rest, cell = train.drop(index=train.index[i]), train.iloc[[i]]
    model = fit_elastic_net(rest, FULL, repeats=3)
    miss = abs(float(model.predict(cell[FULL])[0]) - np.log10(cell["cycle_life"].iloc[0]))
    return {**_export(model), "residual": miss}


def freeze() -> dict:
    x = build_features(load_cells())
    train = x[x["split"] == "train"]
    with ProcessPoolExecutor(4) as pool:
        loo = list(pool.map(_leave_one_out, [(train, i) for i in range(len(train))]))
    z = (train[FULL] - train[FULL].mean()) / train[FULL].std(ddof=0)
    frozen = {
        "features": FULL,
        "target": "log10(cycle life)",
        "full": _export(fit_elastic_net(train, FULL)),
        "simple": {k: {"features": FEATURE_SETS[k], **_export(fit_elastic_net(train, FEATURE_SETS[k]))}
                   for k in ("Variance", "Discharge")},
        "leave_one_out": loo,
        "train_mean": train[FULL].mean().tolist(),
        "train_sd": train[FULL].std(ddof=0).tolist(),
        "flag_limit": float(z.abs().to_numpy().max()),
    }
    PATH.write_text(json.dumps(frozen, indent=1))
    return frozen


def load_frozen() -> dict:
    return json.loads(PATH.read_text())


def predict(x: pd.DataFrame, frozen: dict | None = None) -> pd.DataFrame:
    """Predicted life, a jackknife+ 90% interval and the 'unlike training' flag.

    A feature that was not recorded is set to its training mean, so it has no influence.
    """
    m = frozen or load_frozen()
    values = x[m["features"]].to_numpy(float)
    values = np.where(np.isnan(values), m["train_mean"], values)
    each = np.array([values @ np.array(k["weights"]) + k["intercept"] for k in m["leave_one_out"]])
    miss = np.array([k["residual"] for k in m["leave_one_out"]])[:, None]
    n = len(miss)
    low = np.sort(each - miss, axis=0)[int(np.floor(ALPHA * (n + 1))) - 1]
    high = np.sort(each + miss, axis=0)[int(np.ceil((1 - ALPHA) * (n + 1))) - 1]
    z = np.abs((values - np.array(m["train_mean"])) / np.array(m["train_sd"]))
    return pd.DataFrame({
        "predicted": 10 ** (values @ np.array(m["full"]["weights"]) + m["full"]["intercept"]),
        "low": 10**low, "high": 10**high,
        "max_z": z.max(axis=1), "worst_feature": np.array(m["features"])[z.argmax(axis=1)],
        "flagged": z.max(axis=1) > m["flag_limit"],
    }, index=x.index)



def predict_simple(x: pd.DataFrame, name: str, frozen: dict | None = None) -> np.ndarray:
    """The frozen Variance or Discharge model, neither of which uses resistance."""
    m = (frozen or load_frozen())["simple"][name]
    return 10 ** (x[m["features"]].to_numpy(float) @ np.array(m["weights"]) + m["intercept"])


if __name__ == "__main__":
    print(f"frozen; flag limit {freeze()['flag_limit']:.2f} training standard deviations")
