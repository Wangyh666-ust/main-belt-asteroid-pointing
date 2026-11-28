# Single-field pointing from single-night main-belt tracklets

Each target received one seven-day pointing at its archived follow-up station and epoch. The classical centre maximized the number of retained grid members within a 5 arcmin radius. The ML model and evaluation cohorts were frozen. The aperture had been used in the preceding analysis.

| Sample | Eligible | With centre | Classical inside | ML inside | Both inside | Entered | Left | Both outside | Net gain, pp (95% CI) | Exact paired p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent | 96 | 96 | 23 | 79 | 21 | 58 | 2 | 15 | 58.3 (47.9, 68.8) | 3.18e-15 |
| ml_test | 745 | 745 | 242 | 597 | 215 | 382 | 27 | 121 | 47.7 (43.6, 51.7) | 2.04e-81 |

The following angular comparisons use objects for which both methods issued a pointing.

- independent (96 paired). Median errors were 6.75 arcmin for the family centre and 2.38 arcmin for ML. The median objectwise gain was 4.18 arcmin (95% CI 3.32 to 4.78).
- independent family status counts: {'ok': 96}.
- ml_test (745 paired). Median errors were 6.46 arcmin for the family centre and 2.47 arcmin for ML. The median objectwise gain was 3.70 arcmin (95% CI 3.41 to 3.96).
- ml_test family status counts: {'ok': 745}.

## Grid sensitivity and verification

With the finer grid, the classical field covered 25/96 independent targets. Coverage status changed for 2. The median centre displacement was 0.24 arcmin across 96 objects with two centres.

The archived representative-direction replay checked 96 asteroids. The largest discrepancy was 1.64e-10 arcsec. An all-pairs angular enumeration and reversed-order test checked 12 real fields.

These are retrospective geometric-coverage results for this grid, centre rule and cohort. Counts of grid members depend on the sampling measure. Actual detection yield would require records of all attempted observations.

Figure option: add a row to panel 3(c) for the independent sample, labelled “vs. orbit-family field centre”. Use the entered and left counts in the primary table.
