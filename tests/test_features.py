"""Checks on feature definitions, the repair rule and the 100-cycle limit."""
import copy

import numpy as np
import pytest

from battery.features import DISCHARGE, FULL, build_features, fill, raw, repaired
from battery.load import load_cells, row


@pytest.fixture(scope="module")
def cells():
    return load_cells()


@pytest.mark.parametrize("repair", [True, False])
def test_features_are_finite(cells, repair):
    x = build_features(cells, repair=repair)[sorted(set(DISCHARGE + FULL))]
    assert x.shape == (124, 12)
    assert np.isfinite(x.to_numpy()).all()


def test_nothing_after_cycle_100_is_used(cells):
    """Corrupt every reading after cycle 100: the features must not change."""
    damaged = copy.deepcopy(cells[:10])
    for c in damaged:
        for v in c["summary"].values():
            v[row(101):] = 1e6
        for k in ("Qdlin", "T_integral", "T_integral_nogap"):
            c[k][row(101):] = 1e6
    a, b = build_features(cells[:10]), build_features(damaged)
    np.testing.assert_array_equal(a.select_dtypes("number"), b.select_dtypes("number"))


def test_repair_touches_only_the_logged_glitches(cells):
    changed = {k: set() for k in ("QD", "IR", "TI")}
    for c in cells:
        before, after = raw(c, 100), repaired(c, 100)
        for k in changed:
            if not np.array_equal(before[k], after[k]):
                changed[k].add(c["cell_id"])
    pause = {f"b1c{i}" for i in (0, 1, 2, 3, 4, 5, 6, 7, 11, 14, 15, 16, 20, 21)}
    assert changed["QD"] == {"b1c0", "b1c18"}
    assert changed["IR"] == {f"b1c{i}" for i in (1, 2, 3, 4, 6, 7, 11, 16, 20, 21)}
    assert changed["TI"] == pause | {"b1c18", "b3c17"}


def test_fill_averages_the_neighbors():
    x = np.array([1.0, 9.0, 3.0, 4.0])
    np.testing.assert_allclose(fill(x, x > 5), [1, 2, 3, 4])
