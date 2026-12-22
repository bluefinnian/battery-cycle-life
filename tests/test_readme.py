"""Every headline number in the README must match the saved results."""
import re

import pandas as pd

from battery.load import ROOT
from battery.models import percent_errors
from battery.reproduce import PAPER, subsets

README = re.sub(r"\s+", " ", (ROOT / "README.md").read_text().replace("**", ""))
R = ROOT / "results"


def test_results_table():
    parts = subsets(pd.read_csv(R / "predictions.csv", index_col=0))
    for model, title in (("Variance", "Variance (1 feature)"), ("Discharge", "Discharge (6 features)"),
                         ("Full", "Full (9 features)")):
        cells = [f"{percent_errors(parts[s]['cycle_life'], parts[s][model]).mean():.1f} (paper {PAPER[model, s]})"
                 for s in ("Primary test", "Primary test, excl. b2c1", "Secondary test")]
        assert f"| {title} | " + " | ".join(cells) + " |" in README


def test_contribution_numbers():
    cov = pd.read_csv(R / "conformal_coverage.csv")["coverage"]
    assert f"covered {cov[0]:.1f}% of primary and {cov[1]:.1f}% of secondary" in README
    curve = pd.read_csv(R / "earliness.csv").query("rule == 'scaled base'").set_index(["cycles", "Split"])
    p, s = (curve.loc[(50, f"{t} test"), "error"] for t in ("Primary", "Secondary"))
    assert f"{p:.1f}% and {s:.1f}%" in README
    full = curve.loc[(100, "Primary test")]
    assert f"{full['lo']:.1f} to {full['hi']:.1f}%" in README
    t = pd.read_csv(R / "transfer.csv").set_index("cells").loc["excl. b2c1"]
    assert f"from {t['within']:.1f}% to {t['transfer']:.1f}%" in README
    b = pd.read_csv(R / "baseline.csv").set_index("Split")["boost"]
    assert f"primary test ({b['Primary test']:.1f}%) and worse on the secondary ({b['Secondary test']:.1f}%)" in README
    many = pd.read_csv(R / "conformal_100_splits.csv")["secondary"]
    assert f"below 80% in {(many < 0.8).sum()}." in README
