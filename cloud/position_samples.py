"""Build one single-night position experiment from the frozen v5c asteroid IDs."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import short_arc_pilot as pilot

HERE = Path(__file__).resolve().parent
SPLIT = HERE / "frozen_targets_v5c.json"
SAMPLES = HERE / "position_samples_cpu.jsonl"
TOLERANCE = {7: 2, 14: 2, 21: 2, 30: 5}
FEATURES = [
    "lead_days", "span_minutes", "middle_time_fraction", "fit_rms_arcsec",
    "rate_east", "rate_north", "middle_offset_east", "middle_offset_north",
    "last_dir_x", "last_dir_y", "last_dir_z", "ecliptic_latitude_sine",
    "sunward_east", "sunward_north", "sunward_radial",
    "observer_speed_east", "observer_speed_north", "observer_speed_radial",
    "diurnal_speed_east", "diurnal_speed_north", "station_latitude_sine",
    "linear_minus_orbit_east_per_day", "linear_minus_orbit_north_per_day",
    "orbit_motion_east_per_day", "orbit_motion_north_per_day",
    "observer_displacement_east", "observer_displacement_north",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(radec):
    ra, dec = np.radians(radec)
    return np.array([np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)])


def to_equatorial(vector):
    x, y, z = vector
    s, c = np.sin(pilot.OBL), np.cos(pilot.OBL)
    return np.array([x, c*y - s*z, s*y + c*z])


def offset(origin, destination):
    """Spherical logarithm in equatorial east/north arcseconds."""
    axes = np.stack(pilot.tangent_basis(origin))
    xy = axes @ destination
    size = np.linalg.norm(xy)
    if size < 1e-15:
        if origin @ destination < 0:
            raise ValueError("Offset at antipode is undefined")
        return np.zeros(2)
    angle = np.arctan2(size, origin @ destination)
    return xy * (angle * pilot.AS / size)


def corrected(origin, delta):
    """Spherical exponential inverse to offset()."""
    delta = np.asarray(delta) / pilot.AS
    angle = np.linalg.norm(delta)
    tangent = delta @ np.stack(pilot.tangent_basis(origin))
    return pilot.normalized(np.cos(angle)*origin + np.sinc(angle/np.pi)*tangent)


def equatorial_radec(u):
    return [float(np.degrees(np.arctan2(u[1], u[0])) % 360),
            float(np.degrees(np.arctan2(u[2], np.hypot(u[0], u[1]))))]


def features(train, epoch, site, linear, orbit, fit_rms):
    """Only three input directions, known pointing time/site and pre-observation predictions."""
    t = np.array([o["t"] for o in train])
    dirs = [to_equatorial(o["u"]) for o in train]
    span = t[-1] - t[0]
    fraction = (t[1] - t[0])/span
    first_from_last = offset(dirs[-1], dirs[0])
    middle = offset(dirs[-1], dirs[1]) - (1-fraction)*first_from_last
    code = train[-1]["code"]
    earth, stations = pilot.load_earth(), pilot.load_stations()
    epochs = t[-1] + np.array([-0.001, 0., 0.001])
    observer = pilot.observer_positions(epochs, [code]*3, earth, stations)
    velocity = (observer[2] - observer[0])/0.002
    earth_velocity = earth(t[-1] + pilot.TT_MINUS_UTC, 1)
    forecast_site = pilot.observer_positions(np.array([epoch]), [site], earth, stations)[0]
    basis = np.stack([*pilot.tangent_basis(dirs[-1]), dirs[-1]])
    lead = epoch-t[-1]
    values = [lead, span*1440, fraction, fit_rms, *(-first_from_last/span), *middle,
              *dirs[-1], train[-1]["u"][2],
              *(basis @ to_equatorial(pilot.normalized(-observer[1]))),
              *(basis @ to_equatorial(velocity)),
              *(basis[:2] @ to_equatorial(velocity-earth_velocity)), stations[code]["sin_phi"],
              *(offset(orbit, linear)/lead), *(offset(dirs[-1], orbit)/lead),
              *(basis[:2] @ to_equatorial(forecast_site-observer[1]))]
    if len(values) != len(FEATURES) or not np.all(np.isfinite(values)):
        raise ValueError("Invalid position feature vector")
    return list(map(float, values))


def job(item):
    group, num, eligible = item
    record = dict(group=group, num=num, status="outside_population", rows=[])
    if not eligible:
        return record
    path = HERE / "obs_cache" / f"{num}.json"
    raw = path.read_bytes()
    record["cache_sha256"] = hashlib.sha256(raw).hexdigest()
    stations = pilot.load_stations()
    unique = {}
    for ob in pilot.parse_obs80(json.loads(raw)):
        if (pilot.START_JD <= ob["t"] <= pilot.STOP_JD
                and ob["code"] in stations and ob["method"] == "C"):
            unique.setdefault(ob["t"], ob)
    observations = list(unique.values())
    window = pilot.choose_window(observations)
    if window is None:
        record["status"] = "no_eligible_window"
        return record
    train = window[0]["tracklet_3"]
    evaluation = dict(window[1])
    end = train[-1]["t"]
    for h in (14, 21):
        near = min(observations, key=lambda o: (abs(o["t"]-end-h), o["t"]))
        if abs(near["t"]-end-h) <= TOLERANCE[h]:
            evaluation[h] = near
    if len(train) != 3 or len({o["code"] for o in train}) != 1 or not 0 < end-train[0]["t"] <= 4/24:
        raise ValueError(f"Invalid single-night inputs for {num}")
    record["train"] = [[o["t"], o["code"], pilot.radec(o["u"])] for o in train]
    result = pilot.run_job((num, {"tracklet_3":train}, dict(sorted(evaluation.items()))))
    record["status"] = result[0]["fit_status"]
    for r in result:
        h = r["horizon_days"]
        lin = r["forecasts"]["constant_angular_velocity"]
        out = dict(h=h, lead=r["lead_days"], epoch=r["eval_jd_utc"], site=r["eval_station"],
                   actual=r["observed_radec_deg"], linear=lin["radec_deg"])
        if "two_body" in r["forecasts"]:
            out["orbit"] = r["forecasts"]["two_body"]["radec_deg"]
            out["features"] = features(train, out["epoch"], out["site"], unit(out["linear"]),
                                       unit(out["orbit"]), r["train_rms_arcsec"])
        record["rows"].append(out)
    return record


def groups():
    split = json.loads(SPLIT.read_bytes())
    out = {k: list(map(int, split[k])) for k in ("ml_train", "ml_test", "pilot_ids", "independent")}
    ids = [x for group in out.values() for x in group]
    if len(set(ids)) != len(ids):
        raise ValueError("Frozen groups overlap")
    return out


def build(workers):
    catalogue = json.loads((HERE / "parts_dl/batch_targets_v3.json").read_bytes())
    eligible = {r["num"] for r in catalogue if r["a"]*(1-r["e"]) >= 1.3}
    jobs = [(g, n, n in eligible) for g, ids in groups().items() for n in ids]
    temp = SAMPLES.with_suffix(".tmp")
    start = perf_counter()
    with temp.open("w", encoding="utf-8") as f, ProcessPoolExecutor(max_workers=workers) as pool:
        for i, rec in enumerate(pool.map(job, jobs, chunksize=3), 1):
            f.write(json.dumps(rec, allow_nan=False, separators=(",", ":"))+"\n")
            if i % 250 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} targets, {perf_counter()-start:.0f} s", flush=True)
    temp.replace(SAMPLES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    build(parser.parse_args().workers)
