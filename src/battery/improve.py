"""Second-round analyses and their report, results/improvements.md.

Run with:  python -m battery.improve
The electrode simulations are read from results/design_sweep.csv and design_edges.csv; to redo
them (about 3 hours) run python -m battery.design first.
"""
from __future__ import annotations

import pandas as pd

from battery import anchor, calibrate, electrochemistry, factory, formation, savings, tool, unseen
from battery.design import CYCLES
from battery.formation import load_formation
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
    factory.main()
    calibrate.score().round(4).to_csv(calibrate.SCORES, index=False)
    anchor.save()
    tool.build()


def factory_lines() -> list[str]:
    """Formation time, recipe picks and reliability, from battery.factory's saved results."""
    t, p, r = (pd.read_csv(RESULTS / f"formation_{n}.csv") for n in ("time", "picks", "reliability"))
    test = pd.read_csv(RESULTS / "formation_reliability_tests.csv", index_col=0)["spearman"]
    d = load_formation()
    hours = factory.formation_hours(d, tool.time_model())["total"]
    g = d.assign(total=hours).groupby("recipe")[["charge_1_c", "charge_2_c", "cycle_life", "total"]].mean()
    top, fast = g.loc[g["cycle_life"].idxmax()], (g["charge_1_c"] >= 1) & (g["charge_2_c"] >= 1)
    error = 100 * (t["predicted_h"] / t["measured_h"] - 1).abs()
    return [
        f"**Factory time.** The longest-lived recipe tested ({top['cycle_life']:,.0f} cycles on average, 3 cells) took only about "
        f"{top['total']:.0f} hours,",
        f"against a median of {g['total'].median():.0f}. The {fast.sum()} recipes with both charge steps at 1C or faster averaged "
        f"{g.loc[fast, 'cycle_life'].mean():.0f} cycles, against",
        f"{g.loc[~fast, 'cycle_life'].mean():.0f} for the rest. They also skipped the rest period, so speed is not the only difference, but the data's",
        "authors report the same effect. Charging time is estimated from the settings with a median error of "
        f"{error.median():.1f}%.",
        "", f"In each of the five held-out groups, the three recipes predicted best outlived the group average, by {tool.pick_gain()}% overall.",
        "The tool also names an untested recipe worth trying. That one is a guess to check, not a recommendation.",
        "", f"Prediction error did not grow with distance from tested recipes (rank correlation {round(test['distance'], 2) + 0.0:.2f}), so the 90% range",
        f"has one width inside the tested region. It widens past a distance of {r['distance'].quantile(0.9):.1f}, as a precaution.",
    ]


def calibration_lines() -> list[str]:
    """The simulator against measured cells of the same type, from the saved simulations."""
    fit = pd.read_csv(calibrate.FIT).set_index(["settings", "set_c", "cycles"])["capacity"]
    scores = pd.read_csv(calibrate.SCORES, dtype={"experiment": str})
    v = calibrate.verdict(scores)
    lines = [
        "## Checking the simulator against real cells", "",
        "The simulator describes a commercial cell (LG M50T) that Kirkaldy et al. (2024) aged at three temperatures. With its published",
        f"settings it lost {fit['published', 25, 468]:.1f}% after 468 cycles at 25 °C. The real cells lost {fit['measured', 25, 468]:.1f}%.", "",
        "I tuned eight numbers (four aging rates and how each changes with temperature) on one experiment, committed the predictions for",
        "three others, then opened their results. The first tuning attempt failed because fast SEI growth blocked the simulated pores, and one",
        "repair was made before any blind result was opened. Mean absolute error in capacity lost, in percentage points:", "",
        "| Blind test | Tuned | Published settings | Copy the tuning cells |", "|---|---|---|---|",
    ]
    names = {"4": "**Drive cycle, 0-100% charge (primary)**", "1": "Low charge only, 0-30%", "3": "High charge only, 85-100%"}
    for e, name in names.items():
        g = scores[scores["experiment"] == e]
        lines.append(f"| {name} | " + " | ".join(f"{(g[f'{k}_capacity'] - g['measured_capacity']).abs().mean():.1f}" for k in ("tuned", "published", "baseline")) + " |")
    last = scores[(scores["experiment"] == "4") & (scores["cycles"] == 702)].set_index("set_c")
    lines += [
        "", f"**The primary test {'passed' if v['passed'] else 'failed'}.** The limit was 3 points. \"Copy the tuning cells\" reuses their measured loss at the same temperature and",
        "charge moved, and it beat the tuned simulator on two of the three tests. So the tuned settings were dropped, as decided beforehand, and",
        "the tool now starts from the measured loss instead (previous section).", "",
        "The tuned model blames most of the damage on high current, so at the drive cycle's low average rate it lost "
        f"{last['tuned_lam_neg'].min():.0f} to {last['tuned_lam_neg'].max():.0f}% of the",
        f"negative electrode's active material where {last['measured_lam_neg'].min():.0f} to {last['measured_lam_neg'].max():.0f}% was measured (block 9). The drive cycle was simulated as a constant current, without its",
        "peaks, which adds some of the error. Faster SEI growth could make up the difference, but it blocks the pores.", "",
        "Real cells lost this much capacity in the tuning experiment, against the published settings:", "",
        "| Cycles | 10 °C | 25 °C | 40 °C |", "|---|---|---|---|",
        *[f"| {m:,} | " + " | ".join(f"{fit['measured', t, m]:.1f}% (simulated {fit['published', t, m]:.1f}%)" for t in calibrate.TEMPS) + " |" for m in calibrate.MARKS], "",
        "The simulator has cold as the worst case, as measured. It has heat slowing aging, while the real cells at 40 °C kept level with 25 °C early",
        "and fell behind later.", "",
    ]
    return lines


def anchor_lines() -> list[str]:
    """The design tool's measured starting point, and whether the design effects depend on the simulator's settings."""
    c = pd.read_csv(anchor.CHECKS).groupby("check").agg(error=("error", "mean"), worst=("worst", "max"))
    r = pd.read_csv(anchor.ROBUST)
    out = tool.design_loss({})
    lines = [
        "## Starting the tool from measured losses", "",
        "Retuning failed, so the design tool now starts from the measured loss of the 8 standard-cycling cells at the chosen temperature",
        "(16.6 to 41.8 °C). The simulator only says how much faster or slower a design ages: one that it says loses twice as much is",
        "treated as aging twice as fast. Past the last measurement the tool says \"more than\". The reference design at 25 °C and 1C charging",
        f"now shows {out['lost']:.1f}% after {CYCLES} cycles.", "",
        "| Check of the measured curve | Average miss (points) | Largest |", "|---|---|---|",
        *[f"| {label} | {c.loc[k, 'error']:.1f} | {c.loc[k, 'worst']:.1f} |" for k, label in (
            ("other cells", "Each cell predicted from the others at its temperature"),
            ("other temperatures", "25 °C predicted from 10 and 40 °C"),
            ("drive cycle", "Different use: the drive-cycle cells (scored in the blind test below)"))], "",
        "**The design effects are still unchecked on real cells.** As a partial check, I simulated them again at 25 °C with the tuned aging rates.",
        f"By the rule set beforehand, {r['robust'].sum()} of {len(r)} held up: same direction, and within 1.5 times of each other.", "",
        "| Input | Value | Published settings | Tuned settings | Holds up |", "|---|---|---|---|---|",
    ]
    for x in r.itertuples():
        label, unit = tool.DESIGN_LABELS[x.input]
        lines.append(f"| {label} | {x.value:g}{f' {unit}' if unit else ''} | {x.published:.2f}x | {'stopped early' if pd.isna(x.tuned) else f'{x.tuned:.2f}x'} | {'yes' if x.robust else '**no**'} |")
    return [*lines, "", "Larger particles aged faster with both settings, but by very different amounts, so the tool warns when they are chosen. With tuned rates the cell",
            "with 10 µm negative particles lost nearly all its capacity, and the one with 8 µm positive particles stopped before 500 cycles.", ""]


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
        *factory_lines(), "",
        f"**Electrode design (simulated).** {ok} of {len(sweep)} simulated designs finished {CYCLES} cycles: 97 spread",
        "across the ranges, then 16 with one input at an end of its range and the rest at the reference.",
        f"Capacity lost after {CYCLES} cycles in those 16, against the reference:", "",
        "| Input | Lowest | Fade | Highest | Fade |", "|---|---|---|---|---|",
    ]
    for k, g in eff.groupby("input", sort=False):
        lo, hi = g.set_index("end").loc["low"], g.set_index("end").loc["high"]
        label, unit = tool.DESIGN_LABELS[k]
        lines.append(f"| {label}{f' ({unit})' if unit else ''} | {lo['value']:g} | {lo[tool.FADE]:.2f}x | {hi['value']:g} | {hi[tool.FADE]:.2f}x |")
    temp = eff[eff["input"] == "temp_c"].set_index("end").stack()
    lines += [
        "", f"The fast model matches the simulator's fade to a median {check.loc[tool.FADE, 'median_error_pct']:.1f}% "
        f"(90th percentile {check.loc[tool.FADE, 'p90_error_pct']:.1f}%).",
        f"At the ends of the ranges it was off by up to {check.loc[tool.FADE, 'edge_max_error_pct']:.0f}%, so those 16 simulations were added to",
        "its final fit (post-hoc).",
        "", f"Temperature needs care. At 45 °C the simulated cell lost less than at 25 °C ({temp['high', tool.FADE]:.2f}x): SEI growth rose to "
        f"{temp['high', 'sei_pct']:.1f}x, but plating fell to {temp['high', 'plating_pct']:.2f}x",
        f"and loss of negative active material to {temp['high', 'lam_neg_pct']:.2f}x. Measured cells of this type do not show that benefit, so the tool takes the effect of temperature from them.",
        "", "No measured data here links electrode design to aging, so the design effects themselves are unchecked. The next section",
        "explains how the tool uses them.", "",
        *anchor_lines(), *calibration_lines(),
    ]
    (RESULTS / "improvements.md").write_text("\n".join(lines))


def run() -> None:
    compute()
    report()


if __name__ == "__main__":
    run()
