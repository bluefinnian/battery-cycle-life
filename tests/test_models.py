import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from battery import SEED
from battery.models import ALPHAS, L1_RATIOS, bootstrap_ci, cv_error, percent_errors


def test_cv_matches_sklearn_grid_search():
    """The fast path solver must give the same CV errors as an ordinary grid search."""
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(41, 5)) * [1, 10, 0.1, 5, 2] + 3
    y = 3 + x @ [0.1, 0.02, 0, 0, -0.05] + rng.normal(scale=0.05, size=41)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), ElasticNet(max_iter=100_000)),
        {"elasticnet__l1_ratio": L1_RATIOS, "elasticnet__alpha": ALPHAS[::4]},
        scoring="neg_mean_squared_error",
        cv=RepeatedKFold(n_splits=4, n_repeats=1, random_state=SEED),
    ).fit(x, y)
    # ParameterGrid varies the last key (alphabetically) fastest: alpha outer, l1 inner.
    slow = -search.cv_results_["mean_test_score"].reshape(ALPHAS[::4].size, len(L1_RATIOS)).T
    np.testing.assert_allclose(cv_error(x, y, repeats=1)[:, ::4], slow, rtol=2e-2)


def test_percent_error_and_interval():
    err = percent_errors([100, 200], [110, 150])
    np.testing.assert_allclose(err, [10, 25])
    lo, hi = bootstrap_ci(err)
    assert 10 <= lo < hi <= 25
