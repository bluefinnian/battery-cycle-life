"""Second-round analyses and their report, results/improvements.md.

Run with:  python -m battery.improve
The electrode simulations are read from results/design_sweep.csv and design_edges.csv; to redo
them (about 35 minutes) run python -m battery.design first.
"""
from __future__ import annotations

import pandas as pd

from battery import electrochemistry, formation, savings, tool, unseen
from battery.load import ROOT

RESULTS = ROOT / "results"


def compute() -> None:
    cells, summary = electrochemistry.run()
    cells.round(4).to_csv(RESULTS / "electrochemistry_cells.csv")
    summary.round(4).to_csv(RESULTS / "electrochemistry.csv", index_label="measure")
    savings.run().round(3).to_csv(RESULTS / "time_saved.csv", header=["value"], index_label="quantity")
    for name, first_run in (("unseen", True), ("unseen_fixed", False)):
        p, s = unseen.run(first_run)
        p[p["split"] != "train"].round(4).to_csv(RESULTS / f"{name}_predictions.csv")
        s.round(3).to_csv(RESULTS / f"{name}_summary.csv")
    cells, folds = formation.evaluate()
    cells.round(4).to_csv(RESULTS / "formation_predictions.csv", index_label="cell")
    folds.round(3).to_csv(RESULTS / "formation_folds.csv")
    tool.build()


def report() -> None:
    def read(name):
        return pd.read_csv(RESULTS / f"{name}.csv", index_col=0)

    first, fixed = read("unseen_summary"), read("unseen_fixed_summary")
    e, t, folds = read("electrochemistry"), read("time_saved")["value"], read("formation_folds")
    check, sweep, eff = read("design_surrogate"), tool.load_runs(), pd.read_csv(RESULTS / "design_effects.csv")
    f = folds["predicted"]
    ok = (sweep["status"] == "ok").sum()
    lines = [
        "# Improvements", "",
        "Method choices were written in [NOTES.md](../NOTES.md) before the results. Anything marked",
        "post-hoc was done after seeing a result.", "",
        "## Test on a batch the model had never seen", "",
        "45 cells of the same type, tested about 19 months after the training cells. The model was",
        "frozen first and run once.", "",
        "| | One-time test | After the clock fix (post-hoc) |", "|---|---|---|",
    ]
    a, b = first.loc["unseen"], fixed.loc["unseen"]
    lines += [
        f"| Full model error | **{a.error:.1f}%** ({a.error_low:.1f} to {a.error_high:.1f}) | {b.error:.1f}% ({b.error_low:.1f} to {b.error_high:.1f}) |",
        f"| Average bias | {a.bias:+.1f}% | {b.bias:+.1f}% |",
        f"| Rank correlation with actual life | {a.rank_correlation:.2f} | {b.rank_correlation:.2f} |",
        f"| Inside the 90% interval | {a.covered:.0f} of {a.cells:.0f} | {b.covered:.0f} of {b.cells:.0f} |",
        f"| Flagged as unlike training | {a.flagged:.0f} of {a.cells:.0f} | {b.flagged:.0f} of {b.cells:.0f} |",
        f"| Variance / Discharge model error | {a.error_variance:.1f}% / {a.error_discharge:.1f}% | same |",
        f"| Same guess for every cell | {a.error_constant:.1f}% | same |", "",
        "The one-time test failed. Every new cell has a cycle whose clock jumps backward by about",
        "1,849 minutes, which the data filter missed. The warning flag named the affected feature on",
        "all 45 cells. With the filter fixed and the model unchanged, the error just misses the 12%",
        "threshold and predictions still run high. The batch's own authors saw the same bias and",
        "attributed it to longer storage before testing. Resistance was not recorded for this batch,",
        "so its two features were held at their training averages.", "",
        "## Intervals and warning flag on the original test sets (exploratory)", "",
        "Leave-one-out (jackknife+) intervals use all 41 training cells. They are narrower than the",
        f"split-conformal intervals but covered {first.loc['primary', 'covered']:.0f} of 43 primary and "
        f"{first.loc['secondary', 'covered']:.0f} of 40 secondary cells, so they are not",
        "an improvement. The flag marked "
        f"{first.loc['primary', 'flagged']:.0f} primary cells (including the anomalous b2c1) and "
        f"{first.loc['secondary', 'flagged']:.0f} secondary.", "",
        "## What changes inside the cell by cycle 100", "",
        "Medians by cycle-life third, and Spearman rank correlation with cycle life (124 cells):", "",
        "| Change, cycle 10 to 100 | Shortest-lived | Middle | Longest-lived | Correlation |", "|---|---|---|---|---|",
        *[f"| {label} | {e.loc[k, 'median_short']:+.1f} | {e.loc[k, 'median_middle']:+.1f} | "
          f"{e.loc[k, 'median_long']:+.1f} | {e.loc[k, 'spearman']:.2f} |" for k, label in electrochemistry.MEASURES.items()], "",
        "Short-lived cells show a lower, shifted main dQ/dV peak while capacity and resistance have",
        "barely changed. That is consistent with loss of negative-electrode active material, which",
        "alters the voltage curve before it costs capacity, and is the explanation the paper favors.",
        "It is not proof: these are fast 4C discharges, where rate effects blur the peaks. The link is",
        f"also weaker inside single batches (peak shift: {e.loc['peak_shift_mv', 'spearman_batch1']:.2f}, "
        f"{e.loc['peak_shift_mv', 'spearman_batch2']:.2f} and {e.loc['peak_shift_mv', 'spearman_batch3']:.2f}).", "",
        "## Testing time saved", "",
        f"A median cell takes about {t['median_days_to_end_of_life']:.0f} days of cycling to reach end of life and "
        f"{t['median_days_100_cycles']:.1f} days to reach cycle 100. For",
        f"all {t['cells']:.0f} cells, stopping at cycle 100 would cut tester time by about {t['saved_pct']:.0f}%. This",
        "uses early cycle times; four cells checked against full records were overestimated by 1 to 10%.", "",
        "## Tool: cell life from fabrication and design", "",
        "Open `tool/index.html`, or run `python -m battery.tool --help`.", "",
        "**Formation (measured).** Six formation settings predict cycle life for NMC532/graphite pouch",
        f"cells. On recipes held out in five groups, median error is {f.median():.1f}% and the worst group {f.max():.1f}%.",
        f"The best published settings-only model has {formation.PUBLISHED['median']}% and {formation.PUBLISHED['max']}% on the same groups.",
        f"Guessing the typical life gives {folds['constant'].median():.1f}%. It underestimates the longest-lived cells.", "",
        f"**Electrode design (simulated).** {ok} of {len(sweep)} simulated designs finished 100 cycles: 97 spread",
        "across the ranges, then 14 with one input at an end of its range and the rest at the reference.",
        "Fade in those 14, against the reference:", "",
        "| Input | Lowest | Fade | Highest | Fade |", "|---|---|---|---|---|",
    ]
    for k, g in eff.groupby("input", sort=False):
        lo, hi = g.set_index("end").loc["low"], g.set_index("end").loc["high"]
        label, unit = tool.DESIGN_LABELS[k]
        lines.append(f"| {label}{f' ({unit})' if unit else ''} | {lo['value']:g} | {lo['fade_pct']:.2f}x | {hi['value']:g} | {hi['fade_pct']:.2f}x |")
    lines += [
        "", f"The fast model matches the simulator's fade to a median {check.loc['fade_pct', 'median_error_pct']:.1f}% "
        f"(90th percentile {check.loc['fade_pct', 'p90_error_pct']:.1f}%).",
        f"At the ends of the ranges it was off by up to {check.loc['fade_pct', 'edge_max_error_pct']:.0f}%, so those 14 simulations were added to",
        "its final fit (post-hoc). None of this says anything",
        "about real cells: no measured data here links electrode design to aging, and the simulated",
        "chemistry (NMC811/graphite-silicon) differs from both measured datasets.", "",
    ]
    (RESULTS / "improvements.md").write_text("\n".join(lines))


def run() -> None:
    compute()
    report()


if __name__ == "__main__":
    run()
