# Project log

Running record of decisions, problems and checks. Newest entries go at the bottom.

## 2026-12-21: sources checked

- Read Table 1 and Methods in the MIT-hosted copy of the paper, plus the supplement.
- **Brief corrected.** 8.6% secondary error is the Discharge model. Full is 10.7%.
  See `results/paper_values.md`.
- The paper's modeling code is licensed and was not obtained or viewed. Only the authors'
  public "Load Data" notebook was read, for exclusions, merges and split indices.

## Feature definitions in the supplement that differ from the plain wording of the brief

From Supplementary Table 1 and Supplementary Note 1:

- All deltaQ(V) features are log10 of absolute values, not only the variance.
- Average charge time: the note's formula sums cycles 2 to 6 while the table calls it
  "first 5 cycles". Its printed prefactor extracts as 1/6, which does not match a sum
  of five terms. We use the plain mean of cycles 2-6.
- The skewness denominator is printed without the 1/p factor. That only shifts the log
  feature by a constant for fixed p, which a linear model's intercept absorbs.
- The temperature integral is over time, from cycle 2 to cycle 100.
- The paper offered 13 candidates to the Discharge model and 20 to the Full model; the
  elastic net kept 6 and 9. The brief lists the kept features plus some others.

## Phase 1: loading

**Download check.** All three files match the server's size and multipart MD5.

**Cycle numbering.** The files count cycles from 1, so cycle n is row n-1. The paper's
analysis was in MATLAB (1-based), so its cycle 100 is row 99. Using Python index 100 would
read cycle 101 and break the "first 100 cycles only" rule. `load.row()` does the mapping.
In batch 1, cycle 1 is an all-zero placeholder, so features start at cycle 2.

**Excluded cells (11).** Same list as the authors' public "Load Data" notebook.

| Cell (batch, 0-based position) | Reason given in the notebook |
|---|---|
| b1c8, b1c10, b1c12, b1c13, b1c22 | Never reached 80% capacity |
| b3c2, b3c23, b3c32, b3c37, b3c42, b3c43 | Noisy channel |

The paper's Methods mention four noisy cells; the notebook drops six from batch 3. We
follow the notebook because it yields the paper's 124 cells exactly (see check below).

**Merged cells (5).** b2c7, b2c8, b2c9, b2c15 and b2c16 are later cycles of b1c0 to b1c4,
not separate cells. Barcodes confirm each pair. Raw 46 + 48 + 46 = 140 entries, minus 5
continuations, minus 11 exclusions = 124.

**Split.** Batches 1 and 2 alternate primary test / train, with the last cell also primary
test. Batch 3 is the secondary test.

**Independent check.** Supplementary Table 9 was parsed to
`tests/fixtures/paper_table_s9.csv`. All 124 cells match it on barcode, split, batch and
cycle life (within 1 cycle).

**Stored data.** Q(V) and the temperature integral are kept for cycles 1-110 only, to keep
`cells.pkl` small. Summary data covers every cycle.

**Glitches found in cycles 2-100 (raw values kept in cells.pkl).**

| Cells | Problem | Feature it would corrupt |
|---|---|---|
| b1c1-4, b1c6, b1c7, b1c11, b1c16, b1c20, b1c21 | IR = 0 at cycle 12 or 13 | Minimum IR |
| b1c0 (cycle 12), b1c18 (cycle 40) | Capacity spikes to 1.54 and 2.88 Ah | Max minus cycle-2 capacity; slope; intercept |
| 14 batch 1 cells (cycle 12 or 13); b3c17 (cycle 16) | One interrupted, very long cycle | Temperature integral |
| b1c18 (cycles 2-53) | Stray last time stamp up to ~65 h late in every cycle, inflating the integral up to ~75x | Temperature integral |
| b1c5, b1c14, b1c15 (cycle 13) | 419-420 min charge time | None: only cycles 2-6 are used |

Most trace to one interruption of about 6 hours that hit 14 batch 1 cells at cycle 12 or 13. How to treat
these is a Checkpoint 1 decision, to be made before any model is run.

**Policy labels.** Batch 3 names in the files end in "-newstructure". Four cells
(b3c7, b3c10, b3c16, b3c45) are 4.8C(80%)-4.8C in the file but 4.36C(80%)-4.36C in
Supplementary Table 9.
Resolve before the Phase 3 transfer test.

## Phase 2: choices fixed on 2026-12-22, before any model was run

**Repair rule (approved at Checkpoint 1).** Same rule for every cell, no reference to cycle
life or split. Applied to cycles 2-100 when features are built; `cells.pkl` keeps raw values.

| Reading | Flagged when | Repair |
|---|---|---|
| Internal resistance | <= 0 | Mean of the nearest valid cycles on each side |
| Discharge capacity | > 0.1 Ah from the cell's 11-cycle running median | Same |
| Temperature integral | Samples > 10 min apart | That gap is left out of the integral |
| Temperature integral | Then still > 1.5x the 11-cycle running median | Mean of nearest valid cycles |

The thresholds sit in wide empty gaps. Normal samples are about 0.08 min apart and every bad
gap exceeds 100 min; normal capacity is within 0.02 Ah of the running median and the two
spikes are 0.47 and 1.82 Ah off.

**Feature sets.** The sets the paper reports as selected (Supplementary Table 1): Variance 1,
Discharge 6, Full 9. The paper chose them on its training data.

**Fitting.** Standardize, then elastic net on log10(cycle life). Alpha (30 values, 1e-4 to 1)
and l1 ratio (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 1) chosen by 4-fold cross-validation repeated
10 times on the 41 training cells, minimizing squared error in log10 units. The scaler is
refitted inside each fold. Seed 42.

**Reporting.** Mean percent error as in the paper's eq. 7. 95% interval: percentile bootstrap
over test cells, 10,000 resamples, model held fixed. The anomalous primary-test cell is taken
to be b2c1 (148 cycles), the one that "reaches 80% state-of-health rapidly"; results are shown
with and without it. The paper also drops four unnamed cells from its Full model because of
lost temperature probes. We cannot identify them, so our Full model uses every cell.

## Phase 2: results and checks

- **Solver.** The first run used scikit-learn's grid search, was too slow and was stopped
  before it printed any result. It was replaced by a warm-started path solver with the same
  grid, folds and objective; a test checks it against grid search.
- **Outcome.** 11 of 12 model/split results are within 2 points of the paper. See
  `results/reproduction.md`.
- **Gap over 2 points.** Full, primary test with b2c1: 11.0 vs 14.1. All of it comes from
  that one cell (about 135% error here, about 291% implied by the paper).
- **Diagnostic, not used for selection.** To explain the gap, the Full model was refitted at
  other penalty strengths and test errors were seen. Some gave 7.5-7.9% on the primary test
  without b2c1. The model stays as cross-validation chose it (8.1%).
- **Glitch repair matters.** Without it, Discharge on the primary test is 16.6% against the
  paper's 13.0%, from the two capacity spikes. With it, 12.7%. This suggests the authors
  also cleaned those readings, though the paper does not say so.
- **Cause confirmed.** The paper's Full weights (Supplementary Figure 5) applied to our
  features give 13.6 / 7.9 / 10.8% on primary, primary without b2c1, and secondary (paper:
  14.1 / 7.5 / 10.7). They predict 524 cycles for b2c1, or 344 without the slope term, so the
  gap comes from the weight on slope, not from a feature definition or preprocessing step.

## Phase 3: choices fixed on 2026-12-22, before any Phase 3 result

**Known beforehand.** From Phase 2, the 100-cycle Full model has 11.0% error on both test sets.
Only group sizes were looked at to choose the policy split, never errors.

**Policy labels resolved.** b3c7, b3c10, b3c16 and b3c45 are labeled 4.8C in the files, but
their measured charging current is 4.36C, matching the paper. The loader corrects them.

**Uncertainty.** Split conformal prediction around the Full model. The 41 training cells are
split at random (seed 42) into 27 to fit and 14 to calibrate; hyperparameters come from
cross-validation on the 27. Score: absolute error in log10 cycle life, so intervals are
multiplicative. With 14 calibration cells the 90% level needs the 14th smallest score, i.e. the
largest. Coverage is called "off" if its exact 95% binomial interval excludes 90%. As a
sensitivity check the random split is repeated 100 times. The headline stays seed 42.

**Earliness.** "Good enough" means mean percent error of 12% or less. It must hold on both test
sets, b2c1 included, at that cycle count and at every larger count tested. Cycles: 10, 20, 30,
50, 75, 100, hyperparameters re-chosen by training CV each time. deltaQ is Q_n - Q_b with
b = max(2, round(n/10)): this gives the paper's 100-10 at n = 100 and still exists at n = 10,
where a fixed cycle 10 would give zero. A fixed base of 10 is reported as a sensitivity check
for n >= 20.

**Transfer.** Groups by first charging step: "gentle start" below 5C (40 cells) and "fast start"
5C or above (84 cells). All 124 cells are used, as a separate experiment that informs no other
model. Transfer: train on one group, test on the other. Within-group: 5-fold cross-validation,
repeated 4 times. Every model trains on 32 cells (random subsets, 20 fits per entry), so the
comparison is not driven by training size. Transfer using all cells of the other group is
reported too. Hyperparameters: CV inside each training set only. Batch mix differs between
groups, so batch effects are part of the measured shift.

**Baseline.** scikit-learn gradient boosting on the same 9 features and log10 target. Grid: rate
0.03 or 0.1, depth 1-3, minimum leaf 1, 3 or 5, up to 400 trees; 4-fold training CV repeated
5 times. Compared with a paired bootstrap over the same cells.

## Phase 3: results and checks

- **Uncertainty.** Coverage 95.3% (primary) and 92.5% (secondary): neither is off from 90%.
  This rests on 14 calibration cells. Over 100 other random splits, secondary coverage fell
  below 80% in 17 of them. Holding out 14 cells also raises point error (14.0 and 12.4%).
- **Earliness.** 100 cycles is the earliest count meeting 12% on both test sets. The primary
  test alone passes at 75 (11.8%); the secondary misses there (13.1%).
- **Transfer.** The 78.8% error on gentle-start cells was traced before being accepted. It is
  mostly b2c1, whose error ran from 95% to 14,460% depending on the random 32 training cells.
  Same mechanism as Phase 2: fast-start cells fade little by cycle 100, so b2c1 lies 46 of
  their standard deviations out on fade slope and any slope weight is extrapolated. Without
  b2c1 the gap is +6.1 points. Trained on all 84 fast-start cells there is no visible
  penalty (10.8%), so small training sets are a large part of it.
- **Baseline.** Boosting fits the training cells far better (2.0% vs 6.9%) but does not
  predict better: no clear difference on the primary test, worse on the secondary.

## Phase 4: reproducibility check, 2026-12-22

The README's three commands were run in a fresh clone with a new environment, starting from
the raw files. Every file in `results/` and `figures/` came out byte-identical to the
committed version, and all 23 tests passed. The notebook took about 3.5 minutes. One raw file
was cut short beforehand to confirm that the download step resumes and passes the checksum.

# Second round: improvements after the first finished version (2026-12-22)

## Choices fixed before any second-round result

**Unseen batch (one-shot test).** The 2019-01-24 batch from Attia et al., *Nature* 578, 397-402
(2020) was downloaded and checksummed but not opened when this was written. The Phase 2 Full
model was exported to `results/frozen_model.json` first and is not refitted. Same feature code,
cycle numbering and glitch-repair rule. Cells are dropped only if they lack a cycle life or 100
cycles of data. Primary number: mean percent error with a 95% bootstrap interval over all
remaining cells. It "holds up" if that error is 12% or less, the threshold used before. The
result is reported whatever it is, and nothing is changed and rerun because of it.

**Steadier intervals.** Jackknife+ (leave-one-out) on all 41 training cells replaces the
27/14 split. Its formal guarantee is 80% for a 90% target, weaker than split conformal, though
coverage is usually near 90%. This idea came after seeing the first round's test results, so its
coverage on the primary and secondary tests is exploratory. The unseen batch is the fair test.

**Warning flag.** A cell is flagged when any feature lies further from the training mean, in
training standard deviations, than any feature of any training cell does. No tuning constant.
Also conceived after seeing b2c1, so the unseen batch is the fair test here too.

**Electrochemistry.** Per cell, from the smoothed 4C discharge dQ/dV at cycles 10 and 100:
change in main peak height (%) and shift in peak voltage (mV), plus change in internal
resistance. Relation to cycle life by Spearman rank correlation on all 124 cells. At 4C, rate
effects mix with aging, so results are described as consistent with a mechanism, not proof.

**Formation model (design tool, measured part).** Data: 178 NMC532/graphite pouch cells, 62
formation recipes (Cui et al. 2024; processed data from Rhyu et al. 2025, Zenodo, CC BY 4.0).
Inputs: the six recipe settings, currents on a log scale. Target: log10 cycle life. Candidates:
elastic net with squares and interactions, Gaussian process, gradient boosting. Scored on the
five published outer folds, which keep cells of one recipe together; settings and candidate are
chosen by inner CV grouped by recipe. Benchmark: their best settings-only model, 11.06% median and
11.35% maximum fold error.

**Electrode design model (design tool, simulated part).** PyBaMM with a published aging parameter
set. No measured data here links electrode design to life, so outputs are trends relative to a
reference cell and must be labeled as simulated and unvalidated.

**Amendment, made after opening the unseen file and before any prediction on it.** While
checking the file's structure I saw its charging policies and cycle lives, and found that internal
resistance reads zero for every cycle of all 45 cells: it was not recorded. The Full model uses two
resistance features (`ir_min`, `ir_diff`). They are set to their training means, which removes
their influence without refitting anything. The same rule applies to the intervals and flag. As a
check that needs no such patch, the Phase 2 Variance and Discharge models were added to
`results/frozen_model.json`; the Full model's stored numbers did not change. The Full model
remains the primary result and the 12% threshold stands.

## Unseen batch: one-shot result (2026-12-22)

**The frozen model did not hold up.** Mean percent error 55.5% (95% interval 49.7-62.3) on all 45
cells, against the 12% threshold. All 45 were overpredicted. Predicting the same typical training
life for every cell would have given 23.5%. The 90% intervals held 1 of 45 cells. The Variance and
Discharge models, which need no resistance, also failed (27.1% and 64.5%).
What survived: the warning flag marked all 45 cells as unlike training, and the ranking of cells
was still good (Spearman 0.89). Files: `results/unseen_predictions.csv`, `unseen_summary.csv`.
On the first dataset the jackknife+ intervals are narrower than the split-conformal ones, but held
39 of 43 primary and 32 of 40 secondary cells (80%), so they are not an improvement there.
Anything below that explains or corrects this failure is post-hoc and does not replace it.

**Electrode design sweep, fixed before running it.** 96 Latin hypercube designs plus the
reference, seed 42, Doyle-Fuller-Newman model, O'Kane 2022 parameters (NMC811 / graphite-SiOx), 25 C,
100 cycles of 1C discharge and 0.5-2C charge. Inputs and ranges are in `design.py`. Output: capacity
fade between cycles 2 and 100, split into its causes, and stack energy density. It is not
extrapolated to a cycle life. Designs that cannot complete the test are kept and reported.
A Gaussian process fitted to the sweep makes the tool instant; its error is measured by
cross-validation against the simulator, which says nothing about agreement with real cells.

## Why it failed: a bug the warning flag pointed to (post-hoc)

The flag named `temp_integral` as the most unusual feature on all 45 cells. In every one of them, at
least one cycle's clock jumps back by about 1,849 minutes and later forward again. The filter in
`temperature_time_integral` dropped jumps over 10 minutes forward but kept backward ones, so each
total was thousands of minutes too low, and the model read that as long life. The filter now drops
jumps in both directions. All 124 original cells rebuild to identical values, so nothing reported
earlier changes. The buggy total is kept under its own name so the one-shot result regenerates.

With the fix and the same frozen weights: error **12.7%** (10.1-15.4), rank correlation 0.85, intervals
hold 31 of 45 cells (69%), 8 cells flagged. **This is post-hoc, and still just misses 12%.** The
flag did not separate good from bad predictions here (12.3% flagged, 12.8% not).
Predictions remain 10% high on average. Attia et al. (Supplementary Discussion 4) saw the same
direction of bias on this batch with their own model (20.1% error, 9.46% after removing the bias)
and attributed it to nearly 20 more months of storage before testing. Our data agree with their
premise: capacity at cycle 2 averages 1.051 Ah here against 1.074 Ah in training.
Lesson: with one feature reading one sensor, a range check at load time would have caught this.

## Second-round results and checks (2026-12-22)

- **Electrochemistry.** Peak shift (rank correlation with life 0.81) and peak height (0.71) separate
  short- from long-lived cells by cycle 100; capacity (0.11) and resistance (0.08) do not. Peak shift
  comes in 1.5 mV steps, the voltage grid spacing. Within batches the link is weaker (0.73, 0.33, 0.72).
- **Time saved.** 87% of tester time over 124 cells. Checked against full time records on four
  cells: estimates were 1 to 10% high, because cycles get shorter as cells fade.
- **Formation model.** Gradient boosting was chosen in all five outer folds: median 10.4%, worst
  13.8%, against the published 11.06% and 11.35%. Better in the middle, worse in the worst fold.
  Spread between cells of the same recipe is 5.6%, the floor for any settings-only model.
- **Electrode sweep, first attempt stopped.** The simulator kept every cycle in memory, about 4 GB per
  design, and filled the machine. It now runs in 14-cycle blocks that pass on only the final state
  (about 0.7 GB peak). Over 44 cycles both ways give the same fade (0.1882% and 0.1883%).
- **Electrode sweep, second attempt hung.** It stopped at 25 of 97 and sat idle for 13 hours. On
  Python 3.11, `ProcessPoolExecutor(max_tasks_per_child=5)` stops replacing retired workers, so 5
  workers did 5 jobs each and then nothing. Trivial jobs hang at the same count. Results were saved
  only at the end, so those 25 were lost. The sweep now gives each design a fresh process from
  `multiprocessing.Pool`, saves each result as it finishes, resumes if stopped, and raises an error
  if nothing finishes for 30 minutes. Designs, seed and physics are unchanged.
- **Electrode sweep result.** All 97 designs finished 100 cycles, in 30 minutes. The fast model's
  cross-validated error in fade is 2.6% median, 7.9% at the 90th percentile.
- **Range ends were worse than that (post-hoc fix).** Its one-input-at-a-time table was checked
  against new direct simulations and was off by up to 10% (1.46x against 1.35x for 2C charging).
  The table, chart and README now use 14 direct simulations, and the tool's final fit includes them.
  After that it is within 5% at every end, but it has seen those points, so 10% is the fair figure.
- **Tool page.** Its JavaScript was compared with Python at 122 formation settings and 61 designs;
  the largest relative difference was 0.002%.

## Third round: choices fixed before running (2026-12-22)

**Formation time.** Protocol, from the archive's parameter table: step 1 current to the switch voltage,
step 2 current to 4.4 V, 1 h hold, discharge at 0.2C, then n extra 0.2C cycles, then the rest.
Charging time is measured for all 178 cells, so it is estimated as Q1/I1 + Q2/I2, with the charge
split Q1, Q2 linear in switch voltage, fitted to relative error and checked on held-out recipes in
the same five folds. Discharge and extra cycles are computed from 0.25 Ah at 0.048 A (5.2 h each way).
I assume the extra cycles have no hold. The 24 h wetting step is the same for every cell and left out.
Equipment time is charge, hold and cycles. Total time adds the rest.

**Suggested recipes.** For a total time limit, the tool suggests the recipe with the longest predicted life among
20,000 random candidates (seed 42). Extra cycles, temperature and rest use only tested levels, and
candidates past the distance limit below are dropped. The best *tested* recipe within the same time
is always shown beside it. Choosing the best of many predictions is optimistic, so the check is: in each outer fold, do
the three held-out recipes predicted best really live longer than the fold average?

**Reliability.** Distance is measured to the nearest tested recipe, in the model's standardized inputs.
The 62 recipes are spread evenly: random slider positions sit at a median distance of 1.38, closer
than the recipes are to each other (1.58), so most slider positions are not a stretch. A warning
appears past the 90th percentile of held-out-to-training distances, beyond which the published error was never tested.
Two measures could justify wider ranges: that distance, and the average held-out error of the five
nearest recipes from other folds. Each is tested over the 62 recipes with a one-sided Spearman test at 0.05. A measure that
passes sets the width. If neither passes, the width stays constant and grows in proportion
to distance only past the warning limit, as a precaution rather than a finding.

**Longer simulations with temperature.** Same model, inputs, ranges and seed, plus cell temperature
(10 to 45 C, reference 25 C, held constant), for 500 cycles with fade recorded every 100. 97 designs and
16 range ends. Diffusion, reaction rates, electrolyte and SEI growth respond to temperature in this
parameter set. Plating and stripping rates do not, so cold plating is probably understated.
Check: the reference at 100 cycles must repeat the earlier 0.3761% fade.

**Correction to the time estimate.** The measured charging time already includes the 1 h hold (the last
voltage step takes that hour), so adding it again was wrong: fast recipes came out up to 58% too
short. The fit now has a constant for the hold instead. Median error went from 14.9% to 5.1%.

**Correction to the suggestion search.** 20,000 random candidates were too few for six settings: they
missed the region of the best tested recipe, which the model rates highly. The search now
covers a full grid (24 x 24 currents, 11 voltages, every tested level of the rest).

**Reliability result.** Neither measure passed (distance: rank correlation 0.00; neighbors' error: -0.23), so
errors show no pattern that would justify wider ranges by region. The range stays constant and
widens only past the distance limit, which about 3% of random slider positions exceed.
**Recipe picks.** In all five folds the three held-out recipes predicted best outlived the fold average, by 29%
overall, and came close to the best three possible.

The full grid's favorite is untested: both steps fast at 55 C, 6.5 h in total, 1,272 cycles predicted with two similar
recipes behind it. The tool therefore labels these as experiments worth running, not
recommendations, and always shows the best tested recipe beside them. Steps adding under 1% are dropped.

**Longer simulations, result (2026-12-22).** 113 of 113 finished in 3 h 7 min with five workers. The reference repeats
0.3761% at 100 cycles. The fast model's median error at 500 cycles is 2.3% (7.6% at worst at the range ends, before
those runs were added to its fit). Largest effects: negative particle radius 10 um 3.3x, 10 C 2.7x, positive radius 8 um 1.5x.
45 C came out at 0.66x: SEI growth 1.7x, but plating and active-material loss fell by about three quarters. Real cells
usually age faster when hot. The model has no electrolyte breakdown or positive-electrode side reactions and the cells
never rest, so the page, report and README all warn against reading this as "hot is better".
**Clean rebuild.** A clean copy with only the raw data rebuilt every results table identically in 2 min 22 s, reading the saved
simulations. The numbers inside the tool page differ by under 1e-6 (optimizer rounding). 37 tests pass in both copies.

## Fourth round: calibrating the simulator to real cells (2026-12-22, written before any tuning)

**Why.** With published settings the reference cell loses 1.3% in 500 cycles and ages more slowly when hot. Measured data exists for
the same cell type (LG M50T): Kirkaldy et al., J. Power Sources 603, 234185 (2024), Zenodo 10637534, CC BY 4.0. Only the
summary tables are used (4.4 MB of 49 GB, read out of the archives by range request).

**Seen before these rules:** all of Experiment 5 (0-100% charge, 0.3C charge, 1C discharge, 8 cells). Average capacity lost after
468 cycles was 16.7 / 12.3 / 12.7% at 10 / 25 / 40 C, and after 1,170 cycles 24.2 / 18.7 / 22.9%. So heat barely matters early and
hurts later. A paper's remark that this cell type fades fastest at 10, then 40, then 25 C was also seen.
**Not opened:** results of Experiments 1, 2.2, 3 and 4.

**Tuning data:** Experiment 5 only, average of the cells at each temperature, at 234, 468, 780 and 1,170 cycles: capacity lost (C/10
at 25 C), lithium lost, and active material lost in each electrode, all in percentage points and equally weighted.
**Tuned:** eight numbers shared by all temperatures. Rates at 25 C and activation energies (0 to 150 kJ/mol) for SEI
growth, plating, and active-material loss in each electrode. Nothing else changes; the stress exponent stays at 2. If the fit is poor,
the misfit is reported and no parameters are added. Cells run at their measured average surface temperature
(16.6 / 28.2 / 41.8 C), because they were cooled at the base and warmed themselves.
**Method:** simulations spread over the rates at each temperature, a fast model of their results, then up to four rounds of
simulating the predicted best fit and refitting.

**Blind test, primary:** Experiment 4 (0-100%, drive-cycle discharge, 8 cells). The drive profile is not in the summary tables, so
it is run as a constant current at the average discharge rate, worked out from the dates and throughput of the first block only. Pass if, over
the three temperatures at 234, 468 and 702 cycles, the mean absolute error in capacity lost is at most 3 points and
smaller than the published settings give, and if the model puts 10 C as the worst of the three at 702 cycles, as the paper's remark implies.
Also reported, without deciding the pass: whether 40 against 25 C has the right sign, and a simple baseline that
copies Experiment 5's loss at the same throughput and temperature.
**Blind test, harder:** Experiments 1 (0-30%) and 3 (85-100%). Reported whatever they show. The model has one blended
graphite-silicon material, and silicon dominates at low charge, so Experiment 1 may well fail. Experiment 2.2 is left out
because its protocol is not described where I could read it.
**Consequence:** if the primary test passes, the 113 design simulations are rerun with the tuned settings. If it fails, the tool keeps the published
settings and the failure is reported. Each blind test is run once.
**Blind-test inputs (still no results opened).** First-block dates give 9.6 h per drive cycle against 4.8 h for standard cycling.
The charge is the same and a 1C discharge takes about 0.95 h, so the drive discharge lasts about 5.75 h for 4.7 Ah: 0.16C on
average. It has regeneration and peaks that a constant current leaves out. First-block temperatures: 16.3 / 28.7 / 40.6 C, used for the blind runs.
Reading those dates also showed the first block's throughput, which is not used. Experiment 1: 1C to 2.5 V, then 1 h at 0.3C, compared
at 1,028 and 2,570 cycles. Experiment 3: 1C for 9 min, then 0.3C to 4.2 V (assumed no hold), compared at 1,030 and 5,150 cycles.

**First tuning attempt failed (2026-12-23). Amendment written before the second attempt, with the blind results still unopened.**
- What happened: none of the four rounds gave settings that reached 1,170 cycles at all three temperatures, so every round scored
  infinity and the code kept the first by default. The blind predictions made from it are not a valid test and are replaced.
- Why: fast SEI growth fills the negative electrode's pores. In a check of three failed cells the lowest porosity went from 0.25 to between
  0.001 and 0.045 just before the solver stopped; the same settings at 28 and 42 C with pore blocking off ran to the end of the check
  (350 cycles). Every tuning run with SEI growth above 143 / 194 / 255 times the published rate (10 / 25 / 40 C) died, and every run
  below 102 / 144 / 149 times finished. The fast model learned only from checkpoints that were reached, so it kept proposing cells that die.
- The one repair: the SEI search range now stops midway between the two (120 / 165 / 195 times), a new spread of runs fills that range,
  leaving it is penalized ten times harder, and settings are only accepted if all three temperatures finish. If none do, tuning has failed.
- Unchanged: tuning data, the eight tuned numbers, pore blocking (it stays on), four rounds, the blind tests and the pass rule.
- Made explicit: a tuned cell that dies before a blind checkpoint counts as a failed primary test. There is no third attempt.

**Second attempt (2026-12-23, written before opening the blind results).** All four rounds finished at every temperature. Typical miss on the tuning
cells: 4.94, 4.89, 4.80, 4.77 points; the last is used. The shape is wrong: real cells lose much of their capacity early and then slow
down, while the tuned cell starts too slowly (25 C: 4.4% against 9.0% at 234 cycles, 20.2% against 18.7% at 1,170). Active-material loss is the
reason, since the model makes it nearly linear in cycles. SEI growth came out almost independent of temperature and plating's activation energy
sits on its 150 kJ/mol limit, so neither should be read as a physical value. Predictions for the blind conditions are committed before scoring.

**Checkpoint matching fixed before seeing Experiment 4's losses.** The scoring step was run once and opened Experiments 1 and 3, but matched no rows of
Experiment 4, so the primary test was not scored. Its "Ageing Cycles" column rises by 517 per block, identical to Experiment 3's, so it
does not count full cycles. The planned checkpoints came from blocks of 78 cycles, so 234, 468 and 702 cycles are blocks 3, 6 and 9.
The primary test uses those blocks. As a check that does not decide the pass, the measured losses are also read at the same charge throughput,
taking 9.4 Ah per simulated full cycle. Only the cycle, date and throughput columns of Experiment 4 were read to decide this. The
predictions and the pass rule are unchanged.

**Blind result (2026-12-23): the primary test failed.** Mean absolute error in capacity lost, Experiment 4, nine points:
tuned 8.0 points, published 12.5, simple baseline 3.0 (limit 3.0). Matched by charge throughput the tuned error is 7.4. The tuned model did put 10 C
worst at the last checkpoint, but by 0.3 points against a measured gap of 16, because two of the three 10 C cells
collapsed after about 400 cycles while the third did not (spread 27 points). Leaving 10 C out, the tuned error is still 6.6. Real cells aged faster at 40 than at 25 C; the tuned model had the
opposite sign.
Harder tests, reported whatever they show: Experiment 1 (0-30%) tuned 7.7, published 16.3, baseline 6.1; Experiment 3 (85-100%) tuned 1.6,
published 9.1, baseline 3.3. So the tuning helped everywhere, but only beat simply copying Experiment 5 near full charge.
**Reading.** Tuned on 1C discharges, the model put most active-material loss down to stress at high current, so at the drive cycle's low average
rate it predicted 1 to 2% loss of negative active material where 11 to 31% was measured. Running the drive cycle as a constant current leaves out its current peaks,
which adds to that error by an unknown amount. The SEI limit (pore blocking) stops the model making up the difference with lithium loss.
**Consequence, as written beforehand:** the tool keeps the published settings and the 113 simulations are not rerun. No third attempt.
**Correction.** The README said real cells usually age faster when hot. In this data that depends on the test: with full charges, 40 C was level with 25 C early and worse later
(standard cycling) or worse throughout (drive cycle); near full charge it was slightly better. The wording is changed everywhere.

## Fifth round: anchoring the tool to measured losses (2026-12-23, written before the runs below)

**Why.** Retuning the physics failed, so the tool still showed losses about 13 times too small. The one approach that met the 3-point
level in the fourth round's blind test was the plain baseline: reuse the measured loss of real cells at the same temperature and
charge moved. The tool will now start from those measurements and use the simulator only to compare one design with another.
**Loss model.** Average measured loss of Experiment 5 (0-100% charge, 0.3C charge, 1C discharge, 8 cells) against cycles, at average surface
temperatures of 16.6, 28.2 and 41.8 C, linear in between. No estimate outside those temperatures.
**Design effect.** r = simulated loss at 500 cycles of the design over that of the reference electrode charged at 0.5C (the lowest rate simulated;
the real cells had 0.3C), both at the chosen temperature. A design is treated as aging r times faster: its loss after N cycles is the measured
loss after r x N cycles. This cannot exceed what was measured. Past 1,170 cycles the tool says "more than" instead of extrapolating.
So the effect of temperature is measured, and the effects of electrode design and charge rate stay simulated and unchecked.
**Checks.** (1) Each Experiment 5 cell predicted from the others at its temperature. (2) The 25 C cells predicted from the 10 and 40 C ones.
(3) Experiment 4, already scored in the fourth round: this is that baseline, so it is not a new blind test.
**Do the design effects depend on the simulator's settings?** Reference and both ends of the seven inputs other than temperature are simulated again at
25 C with the fourth round's tuned rates. This is a sensitivity check, not another tuning attempt. An effect counts as robust if both settings
agree on its direction (or both are within 10% of no effect) and their ratios differ by less than 1.5 times. The tool names any input that fails.
**Still sealed:** the losses in Experiment 2.2 (70-85% charge, 6 cells). Only its cycle, throughput and temperature columns were read. It is kept
for a future physics model, since the tool makes no claim about partial charging.

**Result (2026-12-23).** The measured curve misses held-out cells at the same temperature by 0.6 points on average (5.3 at worst, one 10 C cell),
25 C predicted from 10 and 40 C by 3.0 (4.9 at worst), and the drive cycle by 3.0 (7.0 at worst, at 10 C). 14 of 15 tuned-rate simulations finished.
12 of 14 design effects held up. The two that did not are the largest particles: 10 um negative (3.3 times with published rates, 8.9 with tuned
rates, where the cell lost all its capacity) and 8 um positive (1.5 times, against a cell that stopped after 438 cycles). Both settings
agree that larger particles age faster, not by how much. The tool warns when a particle slider moves above the reference.
The tool shows 14.4% after 500 cycles for the reference design at 25 C and 1C charging, against 1.3% from the simulator alone and 13.8% measured (between
the 16.6 and 28.2 C curves). These checks cover the starting curve only: no real cells with other designs were available.
**Clean rebuild.** The repo and a clean copy, both reading the saved simulations, gave identical results, figures and tool files. 44 tests pass in both.
