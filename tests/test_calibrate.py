"""Tuning and blind-test scoring, on invented numbers (no simulations, no raw data)."""
import numpy as np
import pandas as pd
import pytest

from battery import calibrate as c


def test_rate_factors_follow_arrhenius():
    theta = np.array([2.0, 0.0, 1.0, 1.0, 50.0, 0.0, 100.0, 150.0])
    assert np.allclose(c.factors_at(theta, 25.0), theta[:4])
    hot, cold = c.factors_at(theta, 40.0), c.factors_at(theta, 10.0)
    expected = 2 + 50_000 / 8.314 * (1 / 298.15 - 1 / 313.15) / np.log(10)
    assert hot[0] == pytest.approx(expected)
    assert hot[1] == cold[1] == 0  # no activation energy, no temperature effect
    assert (hot[2:] > theta[2:4]).all() and (cold[2:] < theta[2:4]).all()


def test_unfinished_runs_are_never_accepted():
    goal = pd.DataFrame({o: 1.0 for o in c.OUTPUTS}, index=pd.MultiIndex.from_product([c.TEMPS, c.MARKS]))
    full = {t: {"marks": [{"cycles": m, **dict.fromkeys(c.OUTPUTS, 3.0)} for m in c.MARKS]} for t in c.TEMPS}
    assert c.error(full, goal) == pytest.approx(2.0)
    full[40]["marks"].pop()
    assert c.error(full, goal) == np.inf


def fake_measured(experiment):
    marks = c.MARKS if experiment == "5" else c.BLIND[experiment][1]
    return pd.DataFrame([{"block": m // 78, "cycles": 517 if experiment == "4" else m, "throughput": 9.4 * m, "cell": cell, "set_c": t, "capacity": m / 100 + 2 * (t == 10) + extra,
                          "lithium": 1.0, "lam_neg": 1.0, "lam_pos": 1.0}
                         for t in c.BLIND_TEMPS for m in marks for cell, extra in (("A", 0.0), ("B", 1.0))])


@pytest.mark.parametrize("offset, dies, passed", [(1.0, False, True), (4.0, False, False), (1.0, True, False)])
def test_pass_rule(monkeypatch, tmp_path, offset, dies, passed):
    rows = [{"experiment": e, "set_c": t, "settings": s, "cycles": m, "lithium": 1.0, "lam_neg": 1.0, "lam_pos": 1.0,
             "capacity": m / 100 + 2 * (t == 10) + 0.5 + (offset if s == "tuned" else 6.0)}
            for e, (_, marks) in c.BLIND.items() for t in c.BLIND_TEMPS for s in ("tuned", "published") for m in marks
            if not (dies and s == "tuned" and t == 40)]
    pd.DataFrame(rows).to_csv(tmp_path / "p.csv", index=False)
    monkeypatch.setattr(c, "PREDICTIONS", tmp_path / "p.csv")
    monkeypatch.setattr(c, "measured", fake_measured)
    result = c.verdict(c.score())
    assert result["passed"] is passed
    assert result["published_error"] == pytest.approx(6.0)
    assert result["baseline_error"] == pytest.approx(0.0, abs=1e-9)
    if not dies:
        assert result["tuned_error"] == pytest.approx(offset)


def test_measured_loss_is_reached_faster_and_never_extrapolated():
    from battery import anchor

    table = {"temps": [10.0, 30.0], "cycles": [0, 100, 200], "loss": [[0, 8, 12], [0, 4, 6]]}
    assert anchor.loss(100, 10, table=table) == (8.0, False)
    assert anchor.loss(100, 20, table=table) == (6.0, False)
    assert anchor.loss(100, 30, speed=2, table=table) == (6.0, False)
    assert anchor.loss(100, 30, speed=3, table=table) == (6.0, True)
    with pytest.raises(ValueError):
        anchor.loss(100, 45, table=table)


def test_tool_loss_matches_the_measured_cells():
    from battery import anchor
    from battery.tool import design_loss

    out = design_loss({"charge_c": 0.5, "temp_c": 28.2})  # the simulated design closest to the measured cells
    assert out["speed"] == pytest.approx(1)
    fit = pd.read_csv(c.FIT).query("settings == 'measured' and set_c == 25").set_index("cycles")["capacity"]
    assert fit[468] < out["lost"] < fit[780]
    assert anchor.loss(468, 28.2)[0] == pytest.approx(fit[468], abs=0.01)
