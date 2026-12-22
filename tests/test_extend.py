import numpy as np
import pandas as pd

from battery.extend import (FAST_C_RATE, RESULTS, base_cycle, conformal_quantile,
                            earliest_good_enough, first_step_c_rate)
from battery.features import build_features
from battery.load import load_cells


def test_conformal_quantile_rank():
    assert conformal_quantile(np.arange(1.0, 15.0)) == 14  # ceil(15 * 0.9) = 14th of 14
    assert conformal_quantile(np.arange(1.0, 100.0)) == 90
    assert conformal_quantile(np.arange(1.0, 6.0)) == np.inf  # too few cells for 90%


def test_conformal_coverage_on_exchangeable_data():
    """On simulated exchangeable scores the average coverage must be at least 90%."""
    rng = np.random.default_rng(0)
    hits = [rng.exponential() <= conformal_quantile(rng.exponential(size=14)) for _ in range(20_000)]
    assert 0.90 <= np.mean(hits) <= 0.95


def test_base_cycle_matches_paper_at_100():
    assert [base_cycle(n) for n in (10, 20, 30, 50, 75, 100)] == [2, 2, 3, 5, 8, 10]


def test_good_enough_must_hold_at_every_later_count():
    def curve(primary, secondary):
        return pd.DataFrame({"cycles": [10, 50, 100] * 2, "error": primary + secondary,
                             "Split": ["Primary test"] * 3 + ["Secondary test"] * 3})
    assert earliest_good_enough(curve([11, 13, 11], [9, 9, 9])) == 100
    assert earliest_good_enough(curve([15, 12, 11], [15, 11, 9])) == 50
    assert earliest_good_enough(curve([15, 12, 13], [15, 11, 9])) is None


def test_policy_groups():
    cells = load_cells()
    fast = [first_step_c_rate(c["policy"]) >= FAST_C_RATE for c in cells]
    assert (sum(fast), len(fast) - sum(fast)) == (84, 40)


def test_early_features_ignore_later_cycles():
    import copy
    cells = load_cells()[:8]
    damaged = copy.deepcopy(cells)
    for c in damaged:
        for v in c["summary"].values():
            v[10:] = 1e6
        for k in ("Qdlin", "T_integral_nogap"):
            c[k][10:] = 1e6
    a, b = (build_features(d, last=10, base=2).select_dtypes("number").drop(columns="cycle_life")
            for d in (cells, damaged))
    np.testing.assert_array_equal(a, b)


def test_curve_ends_at_the_reproduced_full_model():
    """The 100-cycle point must equal the Phase 2 Full model."""
    curve = pd.read_csv(RESULTS / "earliness.csv").query("rule == 'scaled base' and cycles == 100")
    pred = pd.read_csv(RESULTS / "predictions.csv").query("split == 'secondary'")
    err = ((pred["Full"] - pred["cycle_life"]).abs() / pred["cycle_life"]).mean() * 100
    assert abs(curve.set_index("Split").loc["Secondary test", "error"] - err) < 0.01
