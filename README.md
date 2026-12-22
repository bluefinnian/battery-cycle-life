# Predicting lithium-ion battery life from the first 100 cycles

**From a cell's first 100 cycles, this model predicts how many it will last with 11.0% mean
error on each of two held-out test sets (8.1% on the first without its one anomalous cell),
close to the published benchmark.** Actual lifetimes ran from 148 to 2,237 cycles.

![Predicted against observed cycle life](figures/predicted_vs_actual.png)

I reproduced Severson, Attia et al. (*Nature Energy*, 2019) from the raw data with my own
model code, then added prediction intervals, an earliness curve, a transfer test and a
gradient boosting baseline.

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

Needs Python 3.11, curl and about 9 GB of disk. The second command downloads and verifies the
data. The third rebuilds every table and figure from the raw files in a few minutes.

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m battery.source
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/report.ipynb
```

Random seed: 42. Tests: `.venv/bin/python -m pytest`.

## Limitations

- One cell type, one temperature (30 °C) and lab cycling. Nothing here shows it works on other
  chemistries or field data.
- Small samples. The Full model's 95% interval on the primary test is 6.7 to 17.8%.
- The interval widths rest on 14 calibration cells. Across 100 other random splits, coverage on
  the secondary test fell below 80% in 17.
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
