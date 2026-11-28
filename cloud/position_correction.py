"""Train CPU residual models on frozen training asteroids, then score paired sky positions."""
import gzip
import json
from collections import Counter
from pathlib import Path

import position_samples as data
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import KFold

HERE = data.HERE
RESULT = HERE / "position_correction_cpu.json"
MODELS = HERE / "position_correction_models.json.gz"
SEED = 20261128
LEAVES = (7, 15)
ROUNDS = (80, 200)
SCALES = (0., 0.5, 1.)


def load_and_check():
    records = [json.loads(line) for line in data.SAMPLES.read_bytes().splitlines()]
    assigned = data.groups()
    expected = {(g, n) for g, ids in assigned.items() for n in ids}
    if {(r["group"], r["num"]) for r in records} != expected or len(records) != len(expected):
        raise ValueError("Incomplete or duplicated frozen target list")
    reference = json.loads((HERE / "point_results_v5c.json").read_bytes())["predictions"]
    anchors = {(r["target"], r["horizon_days"]):r for r in reference if r["config"] == "tracklet_3"}
    split = json.loads(data.SPLIT.read_bytes())
    max_delta, max_inverse, matched = 0., 0., set()
    rows = []
    for rec in records:
        n, group = rec["num"], rec["group"]
        if group == "independent" and rec.get("cache_sha256") != split["independent"][str(n)]["cache_sha256"]:
            raise ValueError(f"Independent observation cache changed for {n}")
        seen = set()
        for r in rec["rows"]:
            h = r["h"]
            if h in seen or abs(r["lead"]-h) > data.TOLERANCE[h] or r["epoch"] != rec["train"][-1][0]+r["lead"]:
                raise ValueError("Invalid forecast epoch")
            seen.add(h)
            if "orbit" in r:
                u, v = data.unit(r["orbit"]), data.unit(r["actual"])
                inverse_err = data.pilot.sky_error(data.corrected(u, data.offset(u, v)), v)
                max_inverse = max(max_inverse, inverse_err)
            if (n,h) in anchors:
                old = anchors[n,h]
                keys = list(zip(old["train_jd_utc"], old["train_stations"], old["training_radec_deg"]))
                if ([list(k) for k in keys] != rec["train"] or rec["status"] != old["fit_status"]
                    or [r["epoch"],r["site"],r["actual"]] != [old["eval_jd_utc"],old["eval_station"],old["observed_radec_deg"]]):
                    raise ValueError(f"Frozen inputs changed for {n}/{h}")
                for key, prev in (("linear","constant_angular_velocity"),("orbit","two_body")):
                    if key in r:
                        previous = old["forecasts"][prev]
                        new_error = data.pilot.sky_error(data.unit(r[key]), data.unit(r["actual"]))
                        max_delta = max(max_delta, abs(new_error-previous["error_arcsec"]),
                                        data.pilot.sky_error(data.unit(r[key]),data.unit(previous["radec_deg"])))
                matched.add((n,h))
            rows.append(dict(r, num=n, group=group))
    if matched != set(anchors) or max_delta > 1e-4 or max_inverse > 1e-6:
        raise ValueError(f"Control check failed: {len(matched)}, {max_delta}, {max_inverse}")
    return records, rows, dict(archived_epochs=len(matched), max_baseline_difference_arcsec=max_delta,
                               max_spherical_roundtrip_arcsec=max_inverse)


def estimator(leaves, rounds):
    return lgb.LGBMRegressor(objective="regression_l1", n_estimators=rounds, num_leaves=leaves,
                             learning_rate=0.04, min_child_samples=25, reg_lambda=1.,
                             deterministic=True, force_col_wise=True, random_state=SEED,
                             n_jobs=4, verbosity=-1, device_type="cpu")


def local_directions(offsets):
    """Unit vectors expressed in the forecast's own (radial, east, north) basis."""
    radians = offsets / data.pilot.AS
    angle = np.linalg.norm(radians, axis=1)
    return np.column_stack([np.cos(angle), radians*np.sinc(angle[:,None]/np.pi)])


def fit_horizon(train):
    # Exactly one row per object at a horizon; each fold holds out complete asteroids.
    train = sorted(train, key=lambda r:r["num"])
    if len({r["num"] for r in train}) != len(train) or any(r["group"] != "ml_train" for r in train):
        raise ValueError("Unexpected membership in training sample")
    x = np.array([r["features"] for r in train])
    lead = np.array([r["lead"] for r in train])[:,None]
    offsets = np.array([data.offset(data.unit(r["orbit"]),data.unit(r["actual"])) for r in train])
    y = offsets/lead
    truth = local_directions(offsets)
    folds = list(KFold(4, shuffle=True, random_state=SEED).split(x))
    trials = []
    for leaves in LEAVES:
        oof = {k:np.full_like(y,np.nan) for k in ROUNDS}
        for it, iv in folds:
            for axis in range(2):
                model = estimator(leaves, max(ROUNDS)).fit(x[it], y[it,axis])
                for k in ROUNDS:
                    oof[k][iv,axis] = model.booster_.predict(x[iv], num_iteration=k, num_threads=4)
        for k, prediction in oof.items():
            if not np.all(np.isfinite(prediction)):
                raise ValueError("Missing out-of-fold prediction")
            for scale in SCALES:
                pred_dir = local_directions(prediction*scale*lead)
                err = data.pilot.sky_error(pred_dir, truth)
                trials.append(dict(leaves=leaves, rounds=k, scale=scale, median=float(np.median(err))))
    best = min(trials, key=lambda t:(t["median"], t["leaves"], t["rounds"], t["scale"]))
    models = [estimator(best["leaves"],best["rounds"]).fit(x,y[:,axis]).booster_ for axis in range(2)]
    return models, dict(n_train=len(train), chosen=best, cv=trials)


def evaluate(models, scale, test):
    x = np.array([r["features"] for r in test])
    daily = np.column_stack([m.predict(x, num_threads=4) for m in models])
    output = []
    for r, movement in zip(test, daily):
        delta = movement*r["lead"]*scale
        point = data.corrected(data.unit(r["orbit"]),delta)
        predicted = data.equatorial_radec(point)
        row = {k:r[k] for k in ("group","num","h","lead","epoch","site","actual","linear","orbit")}
        row.update(ml=predicted, correction_east_north_arcsec=delta.tolist())
        row["errors"] = {k:float(data.pilot.sky_error(data.unit(row[k]),data.unit(row["actual"])))
                         for k in ("linear","orbit","ml")}
        output.append(row)
    return output


def main():
    records, rows, checks = load_and_check()
    splits = data.groups()
    external = [r for r in rows if r["group"] != "ml_train"]
    estimates, tuning, stored_models = [], {}, {}
    for h in data.TOLERANCE:
        train = [r for r in rows if r["h"] == h and r["group"] == "ml_train" and "orbit" in r]
        models, tuning[h] = fit_horizon(train)
        best = tuning[h]["chosen"]
        print(f"{h}d, train={len(train)}, training-only choice={best}", flush=True)
        stored_models[h] = dict(east=models[0].model_to_string(), north=models[1].model_to_string(),
                                scale=best["scale"])
        estimates.extend(evaluate(models, best["scale"], [r for r in external if r["h"]==h and "orbit" in r]))
    for r in external:
        if "orbit" not in r:
            estimates.append(dict(r, errors={"linear":float(data.pilot.sky_error(data.unit(r["linear"]),data.unit(r["actual"]))) }))
    provenance = {p.name:data.digest(p) for p in (Path(__file__),Path(data.__file__),data.SAMPLES,
                  data.SPLIT,HERE/"short_arc_pilot.py",HERE/"point_results_v5c.json")}
    inventory = {}
    for g, ids in splits.items():
        group_rows = [r for r in rows if r["group"] == g]
        inventory[g] = dict(assigned=len(ids), status=dict(Counter(r["status"] for r in records if r["group"]==g)),
                            with_followup={h:sum(r["h"]==h for r in group_rows) for h in data.TOLERANCE})
    model_file = MODELS.with_suffix(".tmp")
    with gzip.open(model_file,"wt",encoding="utf-8") as f:
        json.dump(dict(features=data.FEATURES, horizons=stored_models),f)
    model_file.replace(MODELS)
    provenance[MODELS.name] = data.digest(MODELS)
    result = dict(seed=SEED, tolerances=data.TOLERANCE, checks=checks, sha256=provenance,
                  inventory=inventory, features=data.FEATURES, selection=tuning, predictions=estimates)
    pending = RESULT.with_suffix(".tmp")
    pending.write_text(json.dumps(result,allow_nan=False,separators=(",",":")),encoding="utf-8")
    pending.replace(RESULT)
    print(f"Wrote {len(estimates)} forecast rows",flush=True)


if __name__ == "__main__":
    main()
