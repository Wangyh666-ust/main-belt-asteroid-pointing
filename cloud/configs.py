# -*- coding: utf-8 -*-
"""configs.py -- single source of truth for the window / ranging experiment.

Every script imports the grid from here so the paper's tables and the inference
refer to exactly the same configuration set.
"""

# arc-length grids [days]: 1 and 3 d resolve the rise of the curvature lever
# between a single-night tracklet and a one-week arc; 90 d is the long-arc
# anchor where a 6-parameter orbit is well determined.
WS = [1, 3, 7, 14, 30, 90]

# number of observations sub-sampled inside each window
N_BY_W = {1: [3, 5, 8], 3: [3, 5, 8], 7: [3, 5, 8, 15],
          14: [5, 8, 15, 30], 30: [8, 15, 30], 90: [15, 30, 60]}

# prediction horizons [days] after the end of the training window
HORIZONS = [7, 14, 21, 30, 90, 180, 365]

MIN_EVAL_OBS = 3       # held-out points needed to define an eval rms
MAX_EVAL_OBS = 40      # cap so that cost per horizon stays flat
USEFUL_RMS = 100.0     # arcsec, "this tracklet is usable" operational threshold

# prior switch: None = pure admissible region (Milani 2004);
# 'mainbelt' = the same family filtered to the sample's main-belt box.
PRIORS = [None, 'mainbelt']
MAINBELT_BOX = (1.8, 3.6)      # AU, the selection box of fetch_batch.py

# ranging.py grid sizes (production): the family statistics are quantile-based,
# so they must be grid converged -- validated in g0_validate.py check (c).
N_RHO_B, N_RDOT_B = 60, 40

RMS_MAX_AS = 3.0               # arcsec; the family acceptance threshold
RMS_FLOOR_AS = 10.0            # arcsec; cap of the adaptive threshold when the
                               # attributable cannot fit the arc below RMS_MAX
FD_STEP = 1e-6                 # numerical-difference step for attributable params

# attributable-only baseline (no dynamics at all): constant angular velocity
BASELINE = 'attr_linear'


def cells():
    """All (W, n) configurations."""
    return [(W, n) for W in WS for n in N_BY_W[W]]


def key(W, n, prior):
    return '%d_%d_%s' % (W, n, 'none' if prior is None else prior)
