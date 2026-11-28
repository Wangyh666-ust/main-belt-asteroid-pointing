"""Post hoc diagnostics on the frozen forecasts. Angular errors are in arcseconds."""
import json
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
from scipy.stats import binomtest

import position_correction as experiment
import position_report as report
import position_samples as data
from verified_controls import score_segment, segment


def coverage(base_error, corrected_error, radius=300):
    before = base_error <= radius
    after = corrected_error <= radius
    diff = after.astype(int) - before.astype(int)
    gained, lost = int(sum(diff > 0)), int(sum(diff < 0))
    rng = np.random.default_rng(report.SEED)
    boot = np.concatenate([rng.choice(diff, (500, len(diff))).mean(axis=1) for _ in range(20)])
    return dict(base=int(sum(before)), corrected=int(sum(after)), gained=gained, lost=lost,
                difference=float(diff.mean()), ci95=np.percentile(boot,[2.5,97.5]).tolist(),
                p=float(binomtest(gained, gained+lost).pvalue) if gained+lost else 1.0)


def clustered_interval(rows, gain, by_id):
    groups = {}
    for row, delta in zip(rows, gain):
        jd, site, _ = by_id[row["num"]]["train"][-1]
        groups.setdefault((site, int(np.floor(jd + .5))), []).append(delta)
    blocks = [np.array(v) for v in groups.values()]
    rng = np.random.default_rng(report.SEED)
    draws = rng.integers(len(blocks),size=(10000,len(blocks)))
    boot = [np.median(np.concatenate([blocks[i] for i in draw])) for draw in draws]
    return dict(blocks=len(blocks), max_block=max(map(len,blocks)),
                ci95=np.percentile(boot,[2.5,97.5]).tolist())


def main():
    records, rows, _ = experiment.load_and_check()
    by_id = {r["num"]: r for r in records}
    frozen = json.loads(experiment.RESULT.read_bytes())
    blend_weight = json.loads((data.HERE / "verified_controls.json").read_bytes())["leads"]["7"]["weight"]
    verified = report.verify(frozen)
    saved = {(r["num"],r["h"]): r for r in frozen["predictions"]}
    names = ["linear_minus_orbit_east_per_day", "linear_minus_orbit_north_per_day"]
    indices = [data.FEATURES.index(k) for k in names]
    week = [dict(r,features=[r["features"][i] for i in indices]) for r in rows
            if r["h"] == 7 and "features" in r]
    models, spec = experiment.fit_horizon([r for r in week if r["group"] == "ml_train"])
    result = dict(verification=verified, reduced_features=names, selection=spec, groups={})
    for g in ("independent","ml_test"):
        subset = [r for r in week if r["group"] == g]
        forecast = experiment.evaluate(models,spec["chosen"]["scale"],subset)
        reduced = np.array([r["errors"]["ml"] for r in forecast])
        full = np.array([saved[r["num"],7]["errors"]["ml"] for r in subset])
        orbit = np.array([r["errors"]["orbit"] for r in forecast])
        lin = np.array([r["errors"]["linear"] for r in forecast])
        blend = score_segment(segment(subset), blend_weight)
        result["groups"][g] = dict(n=len(subset), reduced_arcmin=np.median(reduced)/60,
                                  full_over_reduced=report.comparison(reduced,full),
                                  input_night_bootstrap=clustered_interval(subset,orbit-full,by_id),
                                  field_vs_orbit=coverage(orbit,full), field_vs_linear=coverage(lin,full),
                                  field_vs_blend=coverage(blend,full))
    archive=json.loads((data.HERE/"point_results_v5c.json").read_bytes())["predictions"]
    epoch = datetime(2000, 1, 1, 12)
    result["input_years"] = {}
    for group_name in ("ml_train", "ml_test", "independent"):
        dates = [by_id[r["num"]]["train"][-1][0] for r in week if r["group"] == group_name]
        result["input_years"][group_name] = dict(sorted(Counter(
            (epoch + timedelta(days=jd-2451545)).year for jd in dates).items()))
    result["family"]={}
    for h in (7,30):
        group=[r for r in archive if r["cohort"]=="independent" and r["config"]=="tracklet_3"
               and r["horizon_days"]==h]
        expected={r["num"] for r in rows if r["group"]=="independent" and r["h"]==h and "features" in r}
        assert len(group)==len(expected) and {r["target"] for r in group}==expected
        full = np.array([saved[r["target"],h]["errors"]["ml"] for r in group])
        result["family"][h]={}
        for method in ("ar_unfiltered","ar_mainbelt"):
            errors=[]
            for r in group:
                main_row=saved[r["target"],h]
                assert [r["eval_jd_utc"],r["eval_station"],r["observed_radec_deg"]] == [main_row["epoch"],main_row["site"],main_row["actual"]]
                pred=r["forecasts"][method]
                err=data.pilot.sky_error(data.unit(pred["radec_deg"]),data.unit(main_row["actual"]))
                assert abs(err-pred["error_arcsec"])<1e-5
                errors.append(float(err))
            errors=np.array(errors)
            result["family"][h][method]=dict(median_arcmin=np.median(errors)/60,full_over_family=report.comparison(errors,full))
    (data.HERE/"referee_diagnostics.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
