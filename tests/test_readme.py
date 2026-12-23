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


def test_improvement_numbers():
    first, fixed = (pd.read_csv(R / f"{n}_summary.csv", index_col=0).loc["unseen"] for n in ("unseen", "unseen_fixed"))
    assert f"It failed: {first['error']:.1f}% error" in README
    assert first["flagged"] == first["cells"] == 45
    assert f"error is {fixed['error']:.1f}%, just over my 12% target" in README
    assert f"still run {fixed['bias']:.0f}% high" in README
    assert f"held only {fixed['covered']:.0f} of 45 cells" in README
    t = pd.read_csv(R / "time_saved.csv", index_col=0)["value"]
    assert (f"about {t['saved_pct']:.0f}%: roughly {t['median_days_100_cycles']:.0f} days per cell "
            f"instead of {t['median_days_to_end_of_life']:.0f}") in README
    f = pd.read_csv(R / "formation_folds.csv")["predicted"]
    assert f"Median error is {f.median():.1f}% on recipes it never saw and {f.max():.1f}% in the worst" in README
    shift = pd.read_csv(R / "electrochemistry.csv", index_col=0).loc["peak_shift_mv", "spearman"]
    assert f"(rank correlation {shift:.2f})" in README
    e = pd.read_csv(R / "design_effects.csv").set_index(["input", "end"])["fade_500_pct"]
    assert e.idxmax() == ("neg_radius_um", "high")
    assert f"gave {e['neg_radius_um', 'high']:.1f}x the simulated capacity loss" in README
    from battery import anchor, calibrate, factory, tool
    from battery.formation import load_formation

    d = load_formation()
    g = d.assign(total=factory.formation_hours(d, tool.time_model())["total"]).groupby("recipe")[["cycle_life", "total"]].mean()
    assert (f"took about {g.loc[g['cycle_life'].idxmax(), 'total']:.0f} hours, against a median of "
            f"{g['total'].median():.0f}:") in README
    fit = pd.read_csv(calibrate.FIT).set_index(["settings", "set_c", "cycles"])["capacity"]
    assert (f"{fit['published', 25, 468]:.1f}% after 468 cycles at 25 °C, against {fit['measured', 25, 468]:.1f}% measured") in README
    scores = pd.read_csv(calibrate.SCORES, dtype={"experiment": str})
    v = calibrate.verdict(scores)
    assert not v["passed"]
    assert f"it missed by {v['tuned_error']:.1f} percentage points" in README
    assert f"measured loss got {v['baseline_error']:.1f}." in README
    low, high = ((g["tuned_capacity"] - g["measured_capacity"]).abs().mean() for e in "13" for g in [scores[scores["experiment"] == e]])
    assert f"1C charging loses about {tool.design_loss({})['lost']:.1f}%" in README
    robust = pd.read_csv(anchor.ROBUST)
    assert f"{robust['robust'].sum()} of the {len(robust)} design effects" in README
    assert f"near full charge ({high:.1f} points) and worse at low charge ({low:.1f})" in README
