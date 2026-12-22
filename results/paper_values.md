# Published values (written before any model was run)

Source: Severson, Attia et al., "Data-driven prediction of battery cycle life before
capacity degradation", *Nature Energy* 4, 383-391 (2019), Table 1.
Recorded 2026-12-21, before any model in this repo was fitted.
Parentheses: the paper's result with one anomalous primary-test cell excluded.

## Mean percent error (%)

| Model | Train | Primary test | Secondary test |
|---|---|---|---|
| Variance | 14.1 | 14.7 (13.2) | 11.4 |
| Discharge | 9.8 | 13.0 (10.1) | 8.6 |
| Full | 5.6 | 14.1 (7.5) | 10.7 |

## RMSE (cycles)

| Model | Train | Primary test | Secondary test |
|---|---|---|---|
| Variance | 103 | 138 (138) | 196 |
| Discharge | 76 | 91 (86) | 173 |
| Full | 51 | 118 (100) | 214 |

## Correction to the project brief

The brief listed 8.6% as the Full model's secondary-test error. In Table 1, 8.6% is the
Discharge model; the Full model is 10.7%. Supplementary Note 2 repeats both numbers and
discusses why the Full model is worse there. 10.7% is the reference used in this repo.

## Conditions attached to these numbers

- Split: 41 train, 43 primary test, 40 secondary test (124 cells).
- Four cells are left out of the paper's Full model because temperature probes lost
  contact (Fig. 3 caption), so its errors may cover fewer than 41/43/40 cells.
- Mean percent error = mean(|predicted - observed| / observed) x 100 (Methods, eq. 7).
- Naive benchmark (predict the training mean): about 30% primary, 36% secondary.
