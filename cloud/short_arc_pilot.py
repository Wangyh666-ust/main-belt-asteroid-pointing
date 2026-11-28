"""Reproduce the PHYS1002 blind short-arc sky-position pilot from local caches."""
import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from pipeline_core import AS, C_LD, GM, OBL, jd, parse_obs80, station_ecl


ROOT = Path(__file__).resolve().parent.parent
TT_MINUS_UTC = 69.184 / 86400  # constant for all observation dates in this pilot
START_JD = jd(2017, 1, 2)
STOP_JD = jd(2025, 12, 31)
HORIZONS = ((7, 2), (30, 5))
CONFIGS = ("tracklet_3", "week_8", "fortnight_8")
MAX_TRAIN_RMS = 3.0  # arcsec, pilot acceptance threshold


def normalized(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tangent_basis(u):
    east = normalized(np.cross([0.0, 0.0, 1.0], u))
    return east, np.cross(u, east)


def sky_error(pred, observed):
    return np.arctan2(np.linalg.norm(np.cross(pred, observed), axis=-1),
                      np.sum(pred * observed, axis=-1)) * AS


def radec(u):
    x, y, z = u
    y_eq = y * np.cos(OBL) - z * np.sin(OBL)
    z_eq = y * np.sin(OBL) + z * np.cos(OBL)
    return [float(np.degrees(np.arctan2(y_eq, x)) % 360),
            float(np.degrees(np.arctan2(z_eq, np.hypot(x, y_eq))))]


def representative_indices(times, first, last, span_min, span_max):
    """Use a fixed end, actual span in the specified range, and at least 3 dates."""
    t_end = times[last]
    older = first[(times[first] >= t_end - span_max) & (times[first] <= t_end - span_min)]
    if not len(older):
        return None

    obs_start = older[0]
    pool = np.arange(obs_start, last + 1)
    if len(pool) < 8:
        return None
    # Match a grid in elapsed time rather than equally spaced observation indices.
    picked = [obs_start]
    for j, epoch in enumerate(np.linspace(times[obs_start], t_end, 8)[1:-1], 1):
        remaining = np.arange(picked[-1] + 1, last - (7 - j) + 1)
        # Keep enough unused indices for every later grid point.
        nearest = np.clip(np.searchsorted(times, epoch), remaining[0], remaining[-1])
        before = max(nearest - 1, remaining[0])
        picked.append(int(nearest if abs(times[nearest] - epoch) < abs(times[before] - epoch)
                          else before))
    picked.append(last)
    if np.unique(np.floor(times[picked] + 0.5)).size >= 3:
        return np.array(picked)
    return None


def choose_window(observations):
    """Select the earliest eligible common cutoff and one held-out point per horizon."""
    times = np.array([o["t"] for o in observations])
    codes = np.array([o["code"] for o in observations])
    first_candidate = np.searchsorted(times, START_JD + 14)
    stop_candidate = np.searchsorted(times, STOP_JD - 35)

    for last in range(first_candidate, stop_candidate):
        t_end = times[last]
        tracklet_start = np.searchsorted(times, t_end - 4 / 24)
        tracklet = np.flatnonzero(codes[tracklet_start:last] == codes[last]) + tracklet_start
        if len(tracklet) < 2 or t_end - times[tracklet[0]] < 10 / 1440:
            continue
        midpoint = (times[tracklet[0]] + t_end) / 2
        middle = tracklet[1:][np.argmin(abs(times[tracklet[1:]] - midpoint))]
        single = np.array([tracklet[0], middle, last])

        evaluation = {}
        for horizon, tolerance in HORIZONS:
            target = t_end + horizon
            after = min(np.searchsorted(times, target), len(times) - 1)
            nearest = min((after, after - 1), key=lambda j: abs(times[j] - target))
            if abs(times[nearest] - target) <= tolerance:
                evaluation[horizon] = observations[nearest]
        if len(evaluation) != len(HORIZONS):
            continue

        preceding = np.arange(np.searchsorted(times, t_end - 14), last)
        week = representative_indices(times, preceding, last, 4, 7)
        fortnight = representative_indices(times, preceding, last, 9, 14)
        if week is not None and fortnight is not None:
            train = {name: [observations[j] for j in indices]
                     for name, indices in zip(CONFIGS, (single, week, fortnight))}
            return train, evaluation

    return None


@cache
def load_earth():
    cached = json.loads((ROOT / "earth_vectors.json").read_text(encoding="utf-8"))
    dates = np.array(sorted(map(float, cached)))
    if dates[0] > START_JD or dates[-1] < STOP_JD + TT_MINUS_UTC or not np.all(np.diff(dates) == 1):
        raise ValueError("The daily Earth ephemeris must cover the experiment continuously")
    return CubicSpline(dates, [cached[str(date)] for date in dates], axis=0, extrapolate=False)


@cache
def load_stations():
    return json.loads((ROOT / "mpc_stations.json").read_text(encoding="utf-8"))


def observer_positions(times, codes, earth, stations):
    site = np.array([station_ecl(code, t, stations) for t, code in zip(times, codes)])
    return earth(times + TT_MINUS_UTC) + site


def stumpff(z):
    """Return the two Stumpff functions used in universal-variable propagation."""
    c = 0.5 + z * (-1 / 24 + z * (1 / 720 + z * (-1 / 40320 + z / 3628800)))
    s = 1 / 6 + z * (-1 / 120 + z * (1 / 5040 + z * (-1 / 362880 + z / 39916800)))
    positive = z > 0.1
    if positive.any():
        x = np.sqrt(z[positive])
        c[positive] = (1 - np.cos(x)) / x ** 2
        s[positive] = (x - np.sin(x)) / x ** 3
    negative = z < -0.1
    if negative.any():
        x = np.sqrt(-z[negative])
        c[negative] = (np.cosh(x) - 1) / x ** 2
        s[negative] = (np.sinh(x) - x) / x ** 3
    return c, s


def propagate(position, velocity, elapsed):
    """Exact two-body position from an arbitrary Cartesian state."""
    r = np.linalg.norm(position)
    inv_a = 2 / r - np.dot(velocity, velocity) / GM
    root_mu = np.sqrt(GM)
    radial = np.dot(position, velocity) / root_mu
    target = root_mu * elapsed
    chi = target / r
    for _ in range(25):
        z = inv_a * chi ** 2
        c, s = stumpff(z)
        equation = radial * chi ** 2 * c + (1 - inv_a * r) * chi ** 3 * s + r * chi - target
        derivative = radial * chi * (1 - z * s) + (1 - inv_a * r) * chi ** 2 * c + r
        step = equation / derivative
        chi = chi - step
        if np.max(np.abs(step)) < 1e-11:
            break
    else:
        raise ValueError("Kepler propagation failed to converge")
    c, s = stumpff(inv_a * chi ** 2)
    f = 1 - chi ** 2 * c / r
    g = elapsed - chi ** 3 * s / root_mu
    return f[:, None] * position + g[:, None] * velocity


def predict_direction(orbit, elapsed, observers):
    """Subtract the site at reception from the asteroid at emission."""
    position, velocity, anchor_light_time = orbit
    from_emission_anchor = elapsed + anchor_light_time
    for _ in range(3):
        relative = propagate(position, velocity, from_emission_anchor) - observers
        from_emission_anchor = elapsed + anchor_light_time - np.linalg.norm(relative, axis=1) / C_LD
    return normalized(relative)


def orbit_geometry(position, velocity):
    r = np.linalg.norm(position)
    angular_momentum = np.cross(position, velocity)
    inv_a = 2 / r - np.dot(velocity, velocity) / GM
    e = np.linalg.norm(np.cross(velocity, angular_momentum) / GM - position / r)
    inc = np.arctan2(np.linalg.norm(angular_momentum[:2]), angular_momentum[2])
    return np.array([inv_a, e, inc])


def fit_orbit(times, observed, observers, observer_velocity):
    """Fit in local sky coordinates plus range and range rate at the last observation."""
    east, north = tangent_basis(observed)
    direction = observed[-1]
    axes = np.stack([east[-1], north[-1]])
    projected = (observed @ axes.T) / (observed @ direction)[:, None]
    elapsed = times - times[-1]
    span = max(1.0, -elapsed[0])
    degree = 2 if len(times) >= 5 else 1
    rate = np.polynomial.polynomial.polyfit(elapsed, projected, degree)[1]
    lower = [-20., -20., -5000., -5000., 0.25, -3.0]
    upper = [20., 20., 5000., 5000., 4.0, 3.0]
    geometry_lower = np.array([1 / 3.6, 0.0, 0.0])
    geometry_upper = np.array([1 / 1.8, 0.5, np.radians(35)])
    prior_weight = 0.35 if len(times) == 3 else 0.02

    def state(x):
        rho, scaled_rho_rate = x[4:]
        rho_rate = scaled_rho_rate * 0.01
        sightline = normalized(direction + x[:2] @ axes / AS)
        tangent_rate = (rate + x[2:4] / (AS * span)) @ axes
        tangent_rate -= sightline * np.dot(tangent_rate, sightline)
        position = observers[-1] + rho * sightline
        velocity = (observer_velocity + rho * tangent_rate + rho_rate * sightline) / (1 - rho_rate / C_LD)
        return position, velocity, rho / C_LD

    def residual(x):
        orbit = state(x)
        geometry = orbit_geometry(*orbit[:2])
        try:
            pred = predict_direction(orbit, elapsed, observers)
        except ValueError:
            return np.full(2 * len(times) + 5, 1e5)
        cosine = np.sum(pred * observed, axis=1)
        sky = np.column_stack([
            np.arctan2(np.sum(pred * tangent, axis=1), cosine) for tangent in (east, north)
        ]).ravel() * AS
        violation = geometry - np.clip(geometry, geometry_lower, geometry_upper)
        prior = prior_weight * (geometry[:2] - [1 / 2.65, 0.15]) / [0.08, 0.15]
        return np.concatenate((sky, 2e4 * violation, prior))

    starts = []
    for rho in (0.65, 1.1, 1.55, 2.0, 2.5, 3.1):
        candidates = [np.array([0., 0., 0., 0., rho, radial])
                      for radial in (-0.9, -0.45, 0., 0.45, 0.9)]
        starts.append(min(candidates, key=lambda x: np.linalg.norm(residual(x))))
    starts.sort(key=lambda x: np.linalg.norm(residual(x)))

    converged = []
    for x in starts[:3]:
        sol = least_squares(residual, x, bounds=(lower, upper), x_scale=[1., 1., 30., 30., 0.5, 0.5],
                            max_nfev=120)
        if sol.success and np.all(np.isfinite(sol.fun)):
            orbit = state(sol.x)
            geometry = orbit_geometry(*orbit[:2])
            if np.max(abs(geometry - np.clip(geometry, geometry_lower, geometry_upper))) <= 1e-3:
                train_rms = float(np.linalg.norm(sol.fun[:2 * len(times)]) / np.sqrt(len(times)))
                converged.append((float(sol.cost), train_rms, orbit))
    if not converged:
        return None, "not_converged", None
    _, train_rms, orbit = min(converged, key=lambda result: result[0])
    if train_rms > MAX_TRAIN_RMS:
        return None, "high_training_rms", train_rms
    return orbit, "ok", train_rms


def angular_velocity_prediction(train_t, train_u, eval_t):
    direction = train_u[-1]
    east, north = tangent_basis(direction)
    axes = np.stack([east, north])
    projected = (train_u @ axes.T) / (train_u @ direction)[:, None]
    fit = np.polynomial.polynomial.polyfit(train_t - train_t[-1], projected, 1)
    return normalized(direction + (fit[0] + (eval_t - train_t[-1])[:, None] * fit[1]) @ axes)


def evaluate_target(num, train, evaluation, earth, stations):
    eval_observations = list(evaluation.values())
    eval_t = np.array([o["t"] for o in eval_observations])
    eval_u = np.array([o["u"] for o in eval_observations])
    eval_codes = [o["code"] for o in eval_observations]
    eval_observers = observer_positions(eval_t, eval_codes, earth, stations)

    rows = []
    for config, observations in train.items():
        train_t = np.array([o["t"] for o in observations])
        train_u = np.array([o["u"] for o in observations])
        train_codes = [o["code"] for o in observations]
        train_observers = observer_positions(train_t, train_codes, earth, stations)
        dt = 1e-3
        nearby = observer_positions(train_t[-1] + np.array([-dt, dt]),
                                    [train_codes[-1]] * 2, earth, stations)
        velocity = (nearby[1] - nearby[0]) / (2 * dt)
        orbit, status, train_rms = fit_orbit(train_t, train_u, train_observers, velocity)
        motions = {
            "constant_angular_velocity": angular_velocity_prediction(train_t, train_u, eval_t)
        }
        if orbit is not None:
            motions["two_body"] = predict_direction(orbit, eval_t - train_t[-1], eval_observers)
        for j, horizon in enumerate(evaluation):
            forecasts = {name: {"radec_deg": radec(pred[j]),
                                "error_arcsec": float(sky_error(pred[j], eval_u[j]))}
                         for name, pred in motions.items()}
            rows.append({
                "target": num, "config": config, "fit_status": status, "train_rms_arcsec": train_rms,
                "n_train": len(train_t), "train_span_days": float(np.ptp(train_t)),
                "train_jd_utc": train_t.tolist(), "train_stations": train_codes,
                "training_radec_deg": [radec(u) for u in train_u],
                "horizon_days": horizon, "lead_days": float(eval_t[j] - train_t[-1]),
                "eval_jd_utc": float(eval_t[j]), "eval_station": eval_codes[j],
                "observed_radec_deg": radec(eval_u[j]), "forecasts": forecasts,
            })
    return rows


def run_job(job):
    num, train, evaluation = job
    return evaluate_target(num, train, evaluation, load_earth(), load_stations())


def metrics(values):
    if not values:
        return {"n": 0}
    p50, p90 = np.percentile(values, [50, 90])
    return {"n": len(values), "median_arcsec": float(p50), "p90_arcsec": float(p90),
            "within_100_arcsec": int(np.count_nonzero(np.asarray(values) <= 100))}


def summarize(rows):
    summary = []
    for config in CONFIGS:
        for horizon, _ in HORIZONS:
            group = [row for row in rows if row["config"] == config and row["horizon_days"] == horizon]
            good = [row for row in group if row["fit_status"] == "ok"]
            summary.append({
                "config": config, "horizon_days": horizon, "n_targets": len(group),
                "median_span_days": float(np.median([r["train_span_days"] for r in group])),
                "median_lead_days": float(np.median([r["lead_days"] for r in group])),
                "two_body": metrics([r["forecasts"]["two_body"]["error_arcsec"] for r in good]),
                "constant_angular_velocity_paired": metrics(
                    [r["forecasts"]["constant_angular_velocity"]["error_arcsec"] for r in good]),
                "constant_angular_velocity_all": metrics(
                    [r["forecasts"]["constant_angular_velocity"]["error_arcsec"] for r in group]),
                "fit_status": {status: sum(r["fit_status"] == status for r in group)
                               for status in sorted({r["fit_status"] for r in group})},
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "short_arc_pilot_results.json")
    args = parser.parse_args()
    if args.targets < 1 or args.workers < 1:
        parser.error("--targets and --workers must be positive")
    stations = load_stations()
    catalogue = json.loads((ROOT / "cloud/parts_dl/batch_targets_v3.json").read_text(encoding="utf-8"))
    candidates = sorted(c["num"] for c in catalogue if c["a"] * (1 - c["e"]) >= 1.3)
    random.Random(args.seed).shuffle(candidates)
    jobs = []
    start = time.perf_counter()
    for inspected, num in enumerate(candidates, 1):
        path = ROOT / "cloud/obs_cache" / f"{num}.json"
        if not path.exists():
            continue
        observations = parse_obs80(json.loads(path.read_text(encoding="utf-8")))
        # Use sites with available fixed observer coordinates. Duplicate timestamps
        # carry no extra time information and are kept only once.
        unique = {}
        for observation in observations:
            if START_JD <= observation["t"] <= STOP_JD and observation["code"] in stations:
                if observation["method"] == "C":
                    unique.setdefault(observation["t"], observation)
        window = choose_window(list(unique.values()))
        if window is None:
            continue

        jobs.append((num, *window))
        if len(jobs) >= args.targets:
            break
    if len(jobs) < args.targets:
        raise RuntimeError(f"Only {len(jobs)} eligible windows for {args.targets} requested targets")
    print(f"Selected {len(jobs)} paired windows from {inspected} inspected targets.", flush=True)
    target_ids = [job[0] for job in jobs]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, predictions in enumerate(pool.map(run_job, jobs), 1):
            rows.extend(predictions)
            print(f"{i:2}/{len(jobs)}  asteroid {predictions[0]['target']:6}  "
                  f"{time.perf_counter() - start:.1f} s", flush=True)
    summary = summarize(rows)
    result = {
        "seed": args.seed, "population": "catalogue main-belt candidates with q >= 1.3 AU",
        "target_ids": target_ids, "targets_inspected": inspected,
        "runtime_s": time.perf_counter() - start, "horizon_and_tolerance_days": HORIZONS,
        "training_rms_acceptance_arcsec": MAX_TRAIN_RMS,
        "model": "two-body fit in local sky angles, angular rates, range and range rate",
        "main_belt_prior": "soft limits in reciprocal a, e and i, plus weak regularization of reciprocal a and e",
        "summary": summary, "predictions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for group in summary:
        print(json.dumps(group))


if __name__ == "__main__":
    main()

