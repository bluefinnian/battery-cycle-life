import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from battery import design
from battery.features import FULL, build_features, fill
from battery.formation import SETTINGS, load_formation
from battery.frozen import load_frozen, predict
from battery.load import ROOT, load_cells, load_unseen, temperature_time_integral


def test_clock_jumps_are_dropped_in_both_directions():
    t = np.array([0.0, 1.0, 2.0, -1846.0, -1845.0, 4.0, 5.0])
    temp = np.full(t.size, 30.0)
    assert temperature_time_integral(t, temp, 10.0) == pytest.approx(30 * 4)
    assert temperature_time_integral(t, temp, 10.0, backward=True) < 0  # the first-run bug


def test_unrecorded_sensor_stays_missing():
    assert np.isnan(fill(np.zeros(5), np.ones(5, bool))).all()


def test_frozen_model_is_the_reproduced_full_model():
    x = build_features(load_cells())
    saved = pd.read_csv(ROOT / "results" / "predictions.csv", index_col=0)["Full"]
    assert np.allclose(predict(x)["predicted"], saved.loc[x.index], atol=0.01)


def test_missing_feature_has_no_influence():
    m = load_frozen()
    x = pd.DataFrame([m["train_mean"]], columns=FULL)
    gone = x.assign(ir_min=np.nan, ir_diff=np.nan)
    assert predict(gone)["predicted"].iloc[0] == pytest.approx(predict(x)["predicted"].iloc[0])
    assert predict(gone)["max_z"].iloc[0] == pytest.approx(0)


def test_unseen_cells_are_new():
    unseen = load_unseen()
    assert len(unseen) == 45
    assert not {c["barcode"] for c in unseen} & {c["barcode"] for c in load_cells()}


def test_formation_folds_never_split_a_recipe():
    d = load_formation()
    assert (len(d), d["recipe"].nunique()) == (178, 62)
    assert (d.groupby("recipe")["fold"].nunique() == 1).all()
    assert (d.groupby("recipe")[SETTINGS].nunique() == 1).all().all()


def test_reference_design_reproduces_published_parameters():
    pybamm = pytest.importorskip("pybamm")
    from battery.design import cell_parameters

    ours, theirs = cell_parameters({}), pybamm.ParameterValues("OKane2022")
    for k in ("Negative electrode thickness [m]", "Positive electrode thickness [m]", "Nominal cell capacity [A.h]"):
        assert ours[k] == pytest.approx(theirs[k], rel=0.005)


def test_stopped_sweep_resumes_from_saved_results(tmp_path, monkeypatch):
    out, todo = tmp_path / "sweep.csv", design.designs(2)
    monkeypatch.setattr(design, "PARTIAL", tmp_path / "partial.jsonl")
    code = hashlib.sha256(Path(design.__file__).read_bytes() + json.dumps(todo).encode()).hexdigest()
    rows = [{"code": code, "design": k, "result": {**d, "status": "ok", "fade_pct": float(k)}}
            for k, d in enumerate(todo)]
    cut_off = '{"code": "' + code[:9]
    design.PARTIAL.write_text("\n".join([cut_off] + [json.dumps(r) for r in rows]))
    table = design.run(todo, out, workers=1)  # every design is saved, so nothing is simulated
    assert table["fade_pct"].tolist() == [0, 1, 2]
    assert out.exists() and not design.PARTIAL.exists()


def test_tool_rejects_values_outside_the_data():
    from battery.tool import predict_design, predict_formation

    with pytest.raises(ValueError):
        predict_formation({"temp_c": 80})
    with pytest.raises(ValueError):
        predict_design({"np_ratio": 0.9})


def test_tool_agrees_with_direct_simulations_at_the_range_ends():
    from battery.tool import FADE, effects, predict_design

    base = predict_design({})[FADE]
    for r in effects().itertuples():
        assert predict_design({r.input: r.value})[FADE] / base == pytest.approx(getattr(r, FADE), rel=0.05)


def test_charging_time_estimate_matches_measured_time():
    t = pd.read_csv(ROOT / "results" / "formation_time.csv")
    assert (t["predicted_h"] / t["measured_h"] - 1).abs().median() < 0.06


def test_range_widens_only_far_from_tested_recipes():
    from battery.tool import predict_formation, recipes

    at_recipe = predict_formation(recipes()[SETTINGS].iloc[0].to_dict())
    far = predict_formation({"charge_1_c": 2.75, "charge_2_c": 0.02, "switch_v": 3.6, "extra_cycles": 5,
                             "temp_c": 25, "rest_h": 168})
    assert at_recipe["stretch"] == 1 and at_recipe["similar"] >= 1
    assert far["stretch"] > 1
    assert np.log(far["high"] / far["low"]) == pytest.approx(
        far["stretch"] * np.log(at_recipe["high"] / at_recipe["low"]))


def test_page_holds_the_current_models():
    from battery.tool import FADE, PAGE, payload

    text = PAGE.read_text()
    saved = json.loads(text.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    now = json.loads(json.dumps(payload()))
    assert saved["formation"]["recipes"] == now["formation"]["recipes"]
    assert np.allclose(saved["design"]["gps"][FADE]["alpha"], now["design"]["gps"][FADE]["alpha"], rtol=1e-3)
