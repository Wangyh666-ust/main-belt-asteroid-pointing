"""Supplementary controls on the frozen object splits. Errors are in arcseconds unless named otherwise."""
import json

import numpy as np

import position_correction as experiment
import position_report as report
import position_samples as data


def segment(rows):
    orbit, linear, actual = (np.array([data.unit(r[key]) for r in rows])
                             for key in ("orbit", "linear", "actual"))
    cosine = np.sum(orbit * linear, axis=1, keepdims=True)
    tangent = linear - cosine * orbit
    sine = np.linalg.norm(tangent, axis=1, keepdims=True)
    direction = np.divide(tangent, sine, out=np.zeros_like(tangent), where=sine > 0)
    return orbit, direction, np.arctan2(sine, cosine), actual


def score_segment(arc, w):
    origin, direction, length, actual = arc
    angle = length * w
    point = np.cos(angle) * origin + np.sin(angle) * direction
    return data.pilot.sky_error(point, actual)


def main():
    records, rows, _ = experiment.load_and_check()
    saved = json.loads(experiment.RESULT.read_bytes())
    verify = report.verify(saved)
    frozen = {(r["num"], r["h"]): r for r in saved["predictions"]}
    sites = {r["num"]: {t[1] for t in r["train"]} for r in records if r.get("train")}
    held_sites = {"703", "G96"}
    weights = np.arange(41)/40
    results = {"frozen_audit": verify, "leads": {}}
    for h in (7, 14, 21, 30):
        usable = [r for r in rows if r["h"] == h and "features" in r]
        train = [r for r in usable if r["group"] == "ml_train"]
        fit_arc = segment(train)
        losses = [np.median(score_segment(fit_arc, w)) for w in weights]
        w = weights[np.argmin(losses)]
        cell = {"weight": w, "training_n": len(train), "groups": {}}
        results["leads"][h] = cell
        if h in (7, 30):
            retained = [r for r in train if sites[r["num"]].isdisjoint(held_sites)]
            models, selection = experiment.fit_horizon(retained)
            cell["station_fit"] = selection
            cell["retained_followups_at_held_sites"] = sum(r["site"] in held_sites for r in retained)
            # Sensitivity check holding the full-data hyperparameters fixed.
            chosen = saved["selection"][str(h)]["chosen"]
            training = sorted(retained, key=lambda r: r["num"])
            features = np.array([r["features"] for r in training])
            labels = np.array([data.offset(data.unit(r["orbit"]), data.unit(r["actual"]))/r["lead"]
                               for r in training])
            fixed = [experiment.estimator(chosen["leaves"],chosen["rounds"]).fit(features,axis).booster_
                     for axis in labels.T]
        for group in ("ml_test", "independent"):
            test = [r for r in usable if r["group"] == group]
            arc = segment(test)
            blend = score_segment(arc, w)
            ml = np.array([frozen[r["num"], h]["errors"]["ml"] for r in test])
            stats = dict(n=len(test), blend_arcmin=np.median(blend)/60, ml_arcmin=np.median(ml)/60,
                         ml_vs_blend=report.comparison(blend, ml))
            cell["groups"][group] = stats
            if h == 7 and group == "independent":
                origin, direction, length, actual = arc
                # All targets in this diagnostic lie on the same hemisphere as the forecasts.
                dot = np.sum(origin * actual, axis=1, keepdims=True)
                assert np.all(dot > 0) and np.all(length > 0) and np.all(length < np.pi/2)
                angle = np.arctan2(np.sum(direction * actual, axis=1, keepdims=True), dot)
                oracle = score_segment(arc, np.clip(angle/length, 0, 1))
                stats["midpoint_arcmin"] = np.median(score_segment(arc, 0.5))/60
                stats["oracle_arcmin"] = np.median(oracle)/60
                stats["ml_vs_oracle"] = report.comparison(oracle, ml)
            if h not in (7, 30):
                continue
            station_test = [r for r in test if not sites[r["num"]].isdisjoint(held_sites)]
            rescored = experiment.evaluate(models, selection["chosen"]["scale"], station_test)
            orbit, new = (np.array([r["errors"][m] for r in rescored]) for m in ("orbit", "ml"))
            orig = np.array([frozen[r["num"],h]["errors"]["ml"] for r in rescored])
            fixed_rows = experiment.evaluate(fixed, chosen["scale"], station_test)
            fixed_errors = np.array([r["errors"]["ml"] for r in fixed_rows])
            stats["station_fixed_settings"] = dict(median_arcmin=np.median(fixed_errors)/60,
                                                   vs_orbit=report.comparison(orbit,fixed_errors))
            stats["station"] = dict(n=len(new), orbit_arcmin=np.median(orbit)/60,
                                    frozen_arcmin=np.median(orig)/60, withheld_arcmin=np.median(new)/60,
                                    withheld_vs_orbit=report.comparison(orbit,new),
                                    withheld_vs_frozen=report.comparison(orig,new))
    (data.HERE/"verified_controls.json").write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
