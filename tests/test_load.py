"""Checks on the processed cells, including a cell-by-cell match to the paper."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from battery.load import ROOT, load_cells, row


@pytest.fixture(scope="module")
def cells():
    return load_cells()


@pytest.fixture(scope="module")
def paper():
    return pd.read_csv(ROOT / "tests/fixtures/paper_table_s9.csv").set_index("barcode")


def test_counts_per_split(cells):
    assert Counter(c["split"] for c in cells) == {"train": 41, "primary": 43, "secondary": 40}


def test_counts_per_batch(cells):
    assert Counter(c["batch"] for c in cells) == {1: 41, 2: 43, 3: 40}


def test_cycle_life_range(cells):
    life = np.array([c["cycle_life"] for c in cells])
    assert np.isfinite(life).all()
    assert life.min() >= 140 and life.max() <= 2300


def test_every_cell_matches_paper_table_s9(cells, paper):
    """Barcode, split, batch and cycle life against Supplementary Table 9."""
    got = pd.DataFrame(cells).set_index("barcode")[["split", "batch_date", "cycle_life"]]
    assert set(got.index) == set(paper.index)
    joined = got.join(paper.add_suffix("_paper"))
    assert (joined["split"] == joined["split_paper"]).all()
    assert (joined["batch_date"] == joined["batch_paper"]).all()
    diff = (joined["cycle_life"] - joined["cycle_life_paper"]).abs()
    assert diff.max() <= 1, joined[diff > 1]


def test_first_100_cycles_present(cells):
    for c in cells:
        assert c["Qdlin"].shape[0] >= 101 and c["Qdlin"].shape[1] == 1000, c["cell_id"]
        assert c["summary"]["QD"].size >= 101, c["cell_id"]


def test_cycle_numbers_start_at_one(cells):
    """row(n) must return cycle n, not cycle n + 1."""
    for c in cells:
        assert (c["summary"]["cycle"][:101] == np.arange(1, 102)).all(), c["cell_id"]
        assert c["summary"]["cycle"][row(100)] == 100


def test_feature_inputs_are_finite(cells):
    """No NaN or infinity in cycles 2-100 of anything the features will read."""
    window = slice(row(2), row(100) + 1)
    for c in cells:
        for key in ("QD", "IR", "Tavg", "Tmin", "Tmax", "chargetime"):
            assert np.isfinite(c["summary"][key][window]).all(), (c["cell_id"], key)
        assert np.isfinite(c["Qdlin"][window]).all(), c["cell_id"]
        assert np.isfinite(c["T_integral"][window]).all(), c["cell_id"]
