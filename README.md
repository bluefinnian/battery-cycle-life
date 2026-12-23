# Predicting lithium-ion battery life from the first 100 cycles

**From a cell's first 100 cycles, this model predicts how many it will last with 11.0% mean
error on each of two held-out test sets (8.1% on the first without its one anomalous cell),
close to the published benchmark.** Actual lifetimes ran from 148 to 2,237 cycles. Stopping tests
at 100 cycles would cut tester time by about 87%: roughly 4 days per cell instead of 26.

![Predicted against observed cycle life](figures/predicted_vs_actual.png)

I reproduced Severson, Attia et al. (*Nature Energy*, 2019) from the raw data with my own
model code. I then tested it on a batch it had never seen, added prediction intervals and a
warning flag, and built a tool that estimates cell life from manufacturing choices.

**[Try the tool in your browser](https://bluefinnian.github.io/battery-cycle-life/tool/)**

## Results

Mean percent error on cells the model never saw:

| Model | Primary test (43 cells) | Primary, without the anomalous cell | Secondary test (40 cells) |
|---|---|---|---|
| Variance (1 feature) | 14.8 (paper 14.7) | 13.2 (paper 13.2) | 11.4 (paper 11.4) |
| Discharge (6 features) | 12.7 (paper 13.0) | 9.5 (paper 10.1) | 9.6 (paper 8.6) |
| **Full (9 features)** | **11.0** (paper 14.1) | **8.1** (paper 7.5) | **11.0** (paper 10.7) |

One result differs from the paper by more than 2 points. I traced it to that single cell and
to one model weight: [results/reproduction.md](results/reproduction.md).

**What I added** ([details](results/contribution.md)):

- **Uncertainty.** 90% prediction intervals covered 95.3% of primary and 92.5% of secondary
  test cells.
- **Earliness.** All 100 cycles are needed to get under 12% error on both test sets. At 50
  cycles the errors are 13.4% and 17.2%.
- **Transfer.** With 32 training cells, training on fast-start policies (first step 5C or more)
  instead of gentle ones raised error on gentle-start cells from 11.1% to 17.2% (anomalous cell
  excluded). Training on all 84 fast-start cells removed the gap.
- **Baseline.** Gradient boosting was no better on the primary test (10.1%) and worse on the
  secondary (13.2%). With 41 training cells, the simpler model wins.

![Test error against early cycles used](figures/earliness.png)

## Test on a batch it had never seen

I froze the model, then ran it once on 45 newer cells of the same type. **It failed: 55.5% error.**
A warning flag I had added beforehand marked all 45 cells as unlike the training data and named the
feature responsible. That led to a bug: my data filter missed clocks that jump backward, which
every new cell has and which left the original 124 cells unaffected.

With the filter fixed and the model unchanged, error is 12.7%, just over my 12% target. This second
number came after seeing the first, so it is weaker evidence. Predictions still run 10% high. The
batch's authors saw the same bias and attributed it to longer storage before testing.

![Unseen batch, before and after the fix](figures/unseen.png)

## Tool: cell life from manufacturing choices

[Open the tool](https://bluefinnian.github.io/battery-cycle-life/tool/) and move the sliders. Offline, open `tool/index.html` or run
`.venv/bin/python -m battery.tool --help`. It has two parts, which describe different cells:

- **Formation, from measured data.** Predicts cycle life from six settings of the first factory
  charge, using 178 lab-made NMC532/graphite cells. Median error is 10.4% on recipes it never saw
  and 13.8% in the worst of five groups (published: 11.06% and 11.35%). It also estimates factory
  time. The longest-lived recipe tested took about 17 hours, against a median of 115: here, slower
  formation did not buy longer life. Given a time limit, the tool shows the best tested recipe and
  an untested one worth trying, and warns when few similar cells were tested.
- **Electrode design, from measured cells and simulation.** Estimates capacity lost over 500
  cycles. It starts from the measured loss of 8 real LG M50T cells between 17 and 41 °C. Physics
  simulations (PyBaMM) then say how much faster or slower a cell ages when loading, N/P ratio,
  porosity, particle size or charge rate changes. The reference design at 25 °C and 1C charging
  loses about 14.4%. The design effects are simulated and not checked on real cells. Negative
  particle size mattered most: a 10 µm radius instead of 5.86 µm gave 3.3x the simulated capacity
  loss. With a second set of aging rates, 12 of the 14 design effects held up. Larger particles
  still aged faster, but by very different amounts, so the tool warns when you choose them.

![Simulated effect of electrode design](figures/design_effects.png)

## Checking the simulator against real cells

I compared the simulator with published aging data for the same commercial cell (LG M50T). **It lost
far too little capacity:** 0.9% after 468 cycles at 25 °C, against 12.3% measured. I then tuned its
aging rates on one experiment, committed its predictions for three others and only then opened their
results.

**The tuned simulator failed.** On the main blind test, a drive cycle, it missed by 8.0 percentage
points on average. My limit was 3, and simply copying the tuning cells' measured loss got 3.0. It did
better near full charge (1.6 points) and worse at low charge (7.7). The tuned model blames most
damage on high current, so it underestimates aging at gentle rates.

**So the tool now starts from the measured losses themselves,** the approach that got 3.0, and uses the
simulator only to compare designs.

![Simulated against measured capacity loss](figures/simulator_check.png)

## What changes inside the cell

By cycle 100, short-lived cells already show a lower, shifted peak in the dQ/dV curve, while their
capacity has barely moved. The size of that shift tracks cycle life (rank correlation 0.81). This is
consistent with loss of active material in the negative electrode, though fast discharge data
cannot prove it.

![dQ/dV at cycles 10 and 100](figures/dqdv.png)

Details for these four sections: [results/improvements.md](results/improvements.md).

## Method

- **Data.** 124 commercial LFP/graphite cells (A123, 1.1 Ah), fast-charged under many
  policies until capacity fell to 80% of nominal. Exclusions and the 41/43/40 split follow the
  paper, and all 124 cells match its published table on barcode, split and cycle life.
- **Features.** Mainly how the discharge curve shifts between cycles 10 and 100, plus capacity
  fade, charge time, temperature and internal resistance.
- **Models.** Elastic net on log cycle life. Settings were chosen by cross-validation on the 41
  training cells only.
- **Safeguards.** The paper's numbers, the data-repair rule and the 12% threshold were written
  down before the models they affect were run. The log is in [NOTES.md](NOTES.md).

## Reproduce it

Needs Python 3.11, curl and about 12 GB of disk. The second command downloads and verifies the
data. The third rebuilds every table and figure from the raw files in a few minutes. The one exception
is the physics simulations, whose saved results are used. `.venv/bin/python -m battery.design` reruns
the design sweep in about 3 hours, `.venv/bin/python -m battery.calibrate` the tuning in about 1.5, and
`.venv/bin/python -m battery.anchor sensitivity` the check of the design effects in about half an hour.

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m battery.source
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb
```

Random seed: 42. Tests: `.venv/bin/python -m pytest`.

## Limitations

- The early-cycle model covers one cell type, one temperature (30 °C) and lab cycling. Nothing here
  shows it works on other chemistries or field data.
- On the unseen batch, the 90% intervals held only 31 of 45 cells even after the fix.
- Small samples. The Full model's 95% interval on the primary test is 6.7 to 17.8%.
- The interval widths rest on 14 calibration cells. Across 100 other random splits, coverage on
  the secondary test fell below 80% in 17.
- In the formation data, the fastest recipes also skipped the rest period, so their longer life
  cannot be credited to speed alone.
- The Full model underestimates most of the longest-lived cells.
- I used the feature sets the paper selected, so feature selection was not reproduced.

## Credit

Data and benchmark: K. A. Severson, P. M. Attia, et al., "Data-driven prediction of battery cycle
life before capacity degradation", *Nature Energy* 4, 383-391 (2019),
[doi:10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8). Raw files:
[data.matr.io/1](https://data.matr.io/1/), listed in [data/SOURCE.md](data/SOURCE.md). Exclusions,
merges and split indices follow the authors' public
[data-loading notebook](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation).
Their licensed modeling code was not used.

Unseen batch: Attia et al., *Nature* 578, 397-402 (2020). Formation data: Cui et al., *Joule* (2024),
as processed by Rhyu et al., *Joule* 9, 101884 (2025),
[Zenodo 14916092](https://doi.org/10.5281/zenodo.14916092), CC BY 4.0. LG M50T aging data: Kirkaldy
et al., *J. Power Sources* 603, 234185 (2024),
[Zenodo 10637534](https://doi.org/10.5281/zenodo.10637534), CC BY 4.0. Simulator:
[PyBaMM](https://www.pybamm.org) with the O'Kane et al. (2022) parameters.

## License

The code is under the [MIT License](LICENSE). The datasets keep their owners' terms.
