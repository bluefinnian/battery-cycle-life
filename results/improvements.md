# Improvements

Method choices were written in [NOTES.md](../NOTES.md) before the results. Anything marked
post-hoc was done after seeing a result.

## Test on a batch the model had never seen

45 cells of the same type, tested about 19 months after the training cells. The model was
frozen first and run once.

| | One-time test | After the clock fix (post-hoc) |
|---|---|---|
| Full model error | **55.5%** (49.7 to 62.3) | 12.7% (10.1 to 15.4) |
| Average bias | +55.5% | +10.1% |
| Rank correlation with actual life | 0.89 | 0.85 |
| Inside the 90% interval | 1 of 45 | 31 of 45 |
| Flagged as unlike training | 45 of 45 | 8 of 45 |
| Variance / Discharge model error | 27.1% / 64.5% | same |
| Same guess for every cell | 23.5% | same |

The one-time test failed. Every new cell has a cycle whose clock jumps backward by about
1,849 minutes, which the data filter missed. The warning flag named the affected feature on
all 45 cells. With the filter fixed and the model unchanged, the error just misses the 12%
threshold and predictions still run high. The batch's own authors saw the same bias and
attributed it to longer storage before testing. Resistance was not recorded for this batch,
so its two features were held at their training averages.

## Intervals and warning flag on the original test sets (exploratory)

Leave-one-out (jackknife+) intervals use all 41 training cells. They are narrower than the
split-conformal intervals but covered 39 of 43 primary and 32 of 40 secondary cells, so they are not
an improvement. The flag marked 3 primary cells (including the anomalous b2c1) and 2 secondary.

## What changes inside the cell by cycle 100

Medians by cycle-life third, and Spearman rank correlation with cycle life (124 cells):

| Change, cycle 10 to 100 | Shortest-lived | Middle | Longest-lived | Correlation |
|---|---|---|---|---|
| Change in main peak height (%) | -5.6 | -3.8 | -2.9 | 0.71 |
| Shift in main peak voltage (mV) | -5.3 | -3.0 | +0.0 | 0.81 |
| Change in internal resistance (%) | -0.2 | +0.8 | +0.4 | 0.08 |
| Change in discharge capacity (%) | -0.1 | -0.1 | -0.1 | 0.11 |

Short-lived cells show a lower, shifted main dQ/dV peak while capacity and resistance have
barely changed. That is consistent with loss of negative-electrode active material, which
alters the voltage curve before it costs capacity, and is the explanation the paper favors.
It is not proof: these are fast 4C discharges, where rate effects blur the peaks. The link is
also weaker inside single batches (peak shift: 0.73, 0.33 and 0.72).

## Testing time saved

A median cell takes about 26 days of cycling to reach end of life and 3.6 days to reach cycle 100. For
all 124 cells, stopping at cycle 100 would cut tester time by about 87%. This
uses early cycle times; four cells checked against full records were overestimated by 1 to 10%.

## Tool: cell life from fabrication and design

Open `tool/index.html`, or run `python -m battery.tool --help`.

**Formation (measured).** Six formation settings predict cycle life for NMC532/graphite pouch
cells. On recipes held out in five groups, median error is 10.4% and the worst group 13.8%.
The best published settings-only model has 11.06% and 11.35% on the same groups.
Guessing the typical life gives 17.4%. It underestimates the longest-lived cells.

**Factory time.** The longest-lived recipe tested (1,173 cycles on average, 3 cells) took only about 17 hours,
against a median of 115. The 10 recipes with both charge steps at 1C or faster averaged 941 cycles, against
718 for the rest. They also skipped the rest period, so speed is not the only difference, but the data's
authors report the same effect. Charging time is estimated from the settings with a median error of 5.1%.

In each of the five held-out groups, the three recipes predicted best outlived the group average, by 29% overall.
The tool also names an untested recipe worth trying. That one is a guess to check, not a recommendation.

Prediction error did not grow with distance from tested recipes (rank correlation 0.00), so the 90% range
has one width inside the tested region. It widens past a distance of 2.0, as a precaution.

**Electrode design (simulated).** 113 of 113 simulated designs finished 500 cycles: 97 spread
across the ranges, then 16 with one input at an end of its range and the rest at the reference.
Capacity lost after 500 cycles in those 16, against the reference:

| Input | Lowest | Fade | Highest | Fade |
|---|---|---|---|---|
| Electrode loading (mAh/cm²) | 2.5 | 0.94x | 6 | 1.12x |
| N/P capacity ratio | 1.08 | 1.08x | 1.35 | 0.87x |
| Negative porosity | 0.2 | 1.05x | 0.4 | 1.07x |
| Positive porosity | 0.22 | 0.98x | 0.42 | 1.02x |
| Negative particle radius (µm) | 3 | 0.81x | 10 | 3.30x |
| Positive particle radius (µm) | 2 | 0.90x | 8 | 1.47x |
| Charge rate in use (C) | 0.5 | 0.89x | 2 | 1.33x |
| Cell temperature in use (°C) | 10 | 2.71x | 45 | 0.66x |

The fast model matches the simulator's fade to a median 2.3% (90th percentile 7.3%).
At the ends of the ranges it was off by up to 8%, so those 16 simulations were added to
its final fit (post-hoc).

Temperature needs care. At 45 °C the simulated cell lost less than at 25 °C (0.66x): SEI growth rose to 1.7x, but plating fell to 0.25x
and loss of negative active material to 0.23x. Real cells usually age faster when hot. The model leaves out other
reactions that heat speeds up, and the simulated cells never rest. Cold is uncertain too, because the model's plating
reaction does not slow with temperature.

None of this says anything about real cells: no measured data here links electrode design to aging, and the simulated
chemistry (NMC811/graphite-silicon) differs from both measured datasets.
