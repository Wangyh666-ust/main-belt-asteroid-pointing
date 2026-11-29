# A learned correction improves week-ahead position forecasts for main-belt asteroids

Yuheng Wang · Department of Mathematics, The Hong Kong University of Science and Technology

[Read the paper (PDF)](manuscript_v2/manuscript.pdf) · [Read the research note (PDF)](manuscript_v2/research_note.pdf) · [Browse the data and code](cloud/) · [Revision checks and results](analysis/revision/)

Given three measurements of an asteroid's sky position from one night, where should a telescope point a week later? We compare constant-angular-velocity extrapolation, a two-body orbit fit and a learned correction to that fit. The forecasts use the same follow-up time and observing station. On 96 held-out main-belt asteroids, median seven-day errors were 5.20, 6.17 and 2.38 arcmin, respectively. A circular field of radius 5 arcmin centred on the corrected pointing contained 79 of the 96 recorded follow-up positions.

## Data behind the paper

| File | Contents |
| --- | --- |
| [Per-object observations and model inputs](cloud/position_samples_cpu.jsonl) | One JSON object per asteroid. Includes the group, selected input observations when available, and forecast cases with their actual lead times. |
| [Frozen sample assignments](cloud/frozen_targets_v5c.json) | Training, internal test, pilot and independent asteroid identifiers. |
| [Predictions](cloud/position_correction_cpu.json) and [summary](cloud/position_correction_summary.json) | Per-asteroid forecasts, evaluation directions, angular errors and aggregated comparisons. |
| [Saved models](cloud/position_correction_models.json.gz) | Fitted LightGBM models, predictor order and settings by forecast horizon. |
| [Blend and station controls](cloud/verified_controls.json) and [field diagnostics](cloud/referee_diagnostics.json) | Comparisons with the training-selected blend, held-out input stations and circular-field coverage. |
| [Orbit-family centres](cloud/field_center_v1/centers.json) and [paired scores](cloud/field_center_v1/scores.json) | Frozen classical pointings and object-level comparisons at 7 days and a 5 arcmin radius. A [short report](cloud/field_center_v1/report.md) gives counts and units. |
| [Supplementary script](analysis/revision/supplementary_checks.py) and [numerical results](analysis/revision/supplementary_checks.json) | Refit on earlier observing years, compare the same asteroids at all four dates, and count the follow-up positions inside fields of several radii. |

## Reproduce the results

From the repository root, install the [Python dependencies](requirements.txt) in a Python 3.13 environment with `python -m pip install -r requirements.txt`. In a working copy, the following commands replay the saved models against the archived forecasts, then regenerate the three results figures. The plotting script also exports the original three-method table. The four-method comparison in the revised paper adds the blend from the saved control results.

```sh
cd cloud
python position_report.py
cd ../manuscript_v2
python paper_figures.py
```

From the repository root, run the supplementary checks with the command below. It writes a fresh JSON file for comparison with the archived results under `analysis/revision/`.

```sh
python analysis/revision/supplementary_checks.py --output recomputed_checks.json
```

To score the orbit-family pointings, run `python family_field_center.py score --out field_center_v1` from `cloud/`. To retrain from the frozen feature vectors, run `python position_correction.py` in a separate working copy because training writes new result and model files. To typeset either document, run `tectonic manuscript.tex` or `tectonic research_note.tex` from `manuscript_v2/`.

The repository includes the selected observations, frozen training inputs and test predictions used in the paper. Repeating the earlier archive search and rebuilding the features from raw observations requires the upstream per-asteroid observation histories and catalogue. Astrometry and station information come from the [Minor Planet Center](https://minorplanetcenter.net/), and Earth vectors from [NASA/JPL Horizons](https://ssd.jpl.nasa.gov/horizons/).

## License

The [MIT License](LICENSE) applies to the original analysis and plotting code. The manuscript and research note are credited to Yuheng Wang. Upstream observations and ephemerides retain their source attribution and terms.
