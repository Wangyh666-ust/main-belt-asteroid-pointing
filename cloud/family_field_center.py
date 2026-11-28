"""Replay a seven-day, five-arcminute member-centred search field on frozen MPC tracklets."""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import fit_window as fit
import numpy as np
import scipy
from scipy.spatial import cKDTree

import position_samples as data
import ranging
from g05_paired_v2 import exact_obs, representative_index
from short_arc_pilot import radec, sky_error

HERE = data.HERE
PLAN = HERE.parent / "KIMI_FIELD_CENTER_TASK.md"
SIZES = {"independent": 96, "ml_test": 745}
RADIUS = 300.0
CHORD = 2 * np.sin(np.deg2rad(5 / 60) / 2)
PRIMARY = "60x40"
DENSE = "90x60"
FORECASTS = HERE / "position_correction_cpu.json"
EXPECTED_FORECAST_HASH = "1d25d2cc039c93a2be45381bdc81c6478abe29a3a636c343f845090aa390be7d"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(path, content):
    """Expose only a complete file; a byte-identical recomputation is safe."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
        output.write(content.encode("utf-8"))
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            check(tmp.read_bytes() == path.read_bytes(), f"Conflicting existing file: {path}")
    finally:
        tmp.unlink()


def json_text(value):
    return json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def provenance():
    paths = [Path(__file__), PLAN, HERE/"fit_window.py", HERE/"ranging.py", HERE/"configs.py",
             HERE/"pipeline_core.py", HERE/"g05_paired_v2.py", HERE/"earth_vectors.json",
             HERE/"mpc_stations.json", HERE/"position_report.py", HERE/"referee_diagnostics.py",
             HERE/"verified_controls.py", FORECASTS]
    hashes = {p.name: digest(p) for p in paths}
    check(hashes[FORECASTS.name] == EXPECTED_FORECAST_HASH, "Changed frozen ML artifact")
    for name, expected_hash in json.loads(FORECASTS.read_bytes())["sha256"].items():
        hashes[name] = digest(HERE/name)
        check(hashes[name] == expected_hash, f"Version mismatch: {name}")
    return hashes


def make_jobs():
    split = data.groups()
    freeze = json.loads(data.SPLIT.read_bytes())
    labels = {n: g for g, numbers in split.items() for n in numbers}
    jobs = []
    for line in data.SAMPLES.read_bytes().splitlines():
        rec = json.loads(line)
        n, g = rec["num"], rec["group"]
        check(labels[n] == g, f"Group mismatch: {n}")
        if g not in SIZES:
            continue
        week = [r for r in rec["rows"] if r["h"] == 7 and "features" in r]
        if not week:
            continue
        check(len(week) == 1, f"Duplicate seven-day row: {n}")
        r, train = week[0], rec["train"]
        check(len(train) == 3 and len({v[1] for v in train}) == 1
              and train[0][0] < train[1][0] < train[2][0] < r["epoch"]
              and 5 <= r["lead"] <= 9 and abs(r["epoch"]-train[-1][0]-r["lead"]) < 1e-8,
              f"Invalid tracklet or follow-up: {n}")
        if g == "independent":
            spec = freeze[g][str(n)]
            check(train == spec["train"]["tracklet_3"] and
                  [r["epoch"], r["site"]] == spec["evaluation"]["7"][:2] and
                  rec["cache_sha256"] == spec["cache_sha256"], f"Independent key mismatch: {n}")
        jobs.append(dict(group=g, num=n, train=train, epoch=r["epoch"], site=r["site"],
                         cache_sha256=rec["cache_sha256"]))
    jobs.sort(key=lambda j: (j["group"], j["num"]))
    check(len(jobs) == len({j["num"] for j in jobs}), "Duplicate frozen jobs")
    for g, size in SIZES.items():
        group = [j for j in jobs if j["group"] == g]
        check(len(group) == size, f"Unexpected denominator: {g}")
        for i, j in enumerate(group):
            j["audit"] = i < 4
    return jobs


def select_center(v, rho, rate, ids):
    """Member-centred caps. All arrays use one row per accepted grid member."""
    tree = cKDTree(v)
    counts = tree.query_ball_point(v, CHORD, return_length=True)
    tied = np.flatnonzero(counts == counts.max())
    spreads = []
    for i in tied:
        near = tree.query_ball_point(v[i], CHORD)
        spreads.append(np.sum((v[near] - v[i]) ** 2) / len(near))
    final = tied[np.asarray(spreads) <= min(spreads) + 1e-15]
    winner = min(final, key=lambda i: (rho[i], rate[i], ids[i]))
    return int(winner), counts, len(tied)


def check_geometry(v, rho, rate, ids, chosen, counts):
    """Independent all-pairs great-circle count; reverse rows to assess order stability."""
    brute_counts, moments = [], []
    for u in v:
        angle = np.arctan2(np.linalg.norm(np.cross(v, u), axis=1), v @ u)
        inside = angle <= np.deg2rad(5 / 60)
        brute_counts.append(int(inside.sum()))
        moments.append(np.mean((2*np.sin(angle[inside]/2))**2))
    check(np.array_equal(counts, brute_counts), "Chord/angle membership mismatch")
    tied = np.flatnonzero(np.array(brute_counts) == max(brute_counts))
    m = np.asarray(moments)
    final = tied[m[tied] <= min(m[tied]) + 1e-15]
    expected = min(final, key=lambda i: (rho[i], rate[i], ids[i]))
    rev, _, _ = select_center(v[::-1], rho[::-1], rate[::-1], ids[::-1])
    check(expected == chosen == len(v)-1-rev, "Centre or tie breaks depend on row order")


def field(fam, t0, epoch, observer, audit):
    cf = fam["cf"]
    keep = fit.apply_prior(cf, "mainbelt")
    result = dict(mode=fam["mode"], n_grid=int(cf["n_grid"]) if cf is not None else 0,
                  n_before_filter=int(cf["keep"].sum()) if cf is not None else 0,
                  n_members=int(keep.sum()) if keep is not None else 0)
    if not result["n_members"]:
        reason = "empty_family" if not result["n_before_filter"] else "empty_mainbelt"
        return dict(result, status=reason)
    ids = np.flatnonzero(keep)
    directions, _ = ranging.predict_dirs(cf["r0"][ids], cf["v0"][ids], t0, epoch, observer)
    v = directions[:, 0]
    norms = np.linalg.norm(v, axis=1)
    check(np.isfinite(v).all() and np.max(abs(norms-1)) < 1e-10, "Invalid propagated direction")
    v = v / norms[:, None]
    rho, rate = cf["rho"][ids], cf["rhodot"][ids]
    i, counts, ties = select_center(v, rho, rate, ids)
    if audit:
        check_geometry(v, rho, rate, ids, i, counts)
    old = representative_index(cf, keep)
    return dict(result, status="ok", center=radec(v[i]), member=int(ids[i]),
                max_votes=int(counts[i]), tied_candidates=ties,
                representative=radec(v[np.searchsorted(ids, old)]), brute_checked=audit)


def predict_one(job):
    n = job["num"]
    try:
        raw = (HERE/"obs_cache"/f"{n}.json").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == job["cache_sha256"], f"Changed cache: {n}")
        obs = fit.parse_obs80(json.loads(raw))
        all_dates = np.array([o["t"] for o in obs])
        train = [obs[exact_obs(obs, all_dates, *key)] for key in job["train"]]
        t = np.array([o["t"] for o in train])
        u = np.array([o["u"] for o in train])
        epoch = np.array([job["epoch"]])
        observer = fit.obs_positions(epoch, [job["site"]])
        attr, fam, (obs0, vel0), obs_t, t0 = fit.build_family(t, u, [o["code"] for o in train])
        rows = {PRIMARY: field(fam, t0, epoch, observer, job["audit"])}
        if job["group"] == "independent":
            dense = ranging.family(attr, obs0, vel0, t, u, obs_t, n_rho_b=90, n_rdot_b=60,
                                   n_iter=2, rms_max=fit.RMS_MAX_AS, rms_floor=fit.RMS_FLOOR_AS)
            rows[DENSE] = field(dense, t0, epoch, observer, job["audit"])
        return dict(job, grids=rows)
    except Exception as exc:
        raise RuntimeError(f"Failed to generate pointing for {job['group']}/{n}") from exc


def synthetic_checks():
    scale = 1/3600
    cases = [[(13, 89.99)], [(359.99, 0), (0.01, 0), (180, 0)],
             [(15, 89.99), (195, 89.99), (60, 75)],
             [(0, 0), (299.999*scale, 0), (300.001*scale, 0)],
             [(0, 0), (1, 0), (2, 0)]]
    for pos in cases:
        v = np.array([data.unit(q) for q in pos])
        ids = np.arange(len(v))
        chosen, counts, _ = select_center(v, ids, ids, ids)
        check_geometry(v, ids, ids, ids, chosen, counts)
    check(abs(sky_error(data.unit([0,0]), data.unit([1,0])) - 3600) < 1e-9, "Angular units")
    check(sky_error(data.unit([0,0]), data.unit([0,0])) == 0, "Zero angular error")


def predict(args):
    hashes = provenance()
    synthetic_checks()
    jobs = make_jobs()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        centers = list(pool.map(predict_one, jobs, chunksize=3))
    versions = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__)
    publish(args.out/"centers.json", json_text(dict(sha256=hashes, versions=versions, rows=centers)))
    print(f"Published {len(centers)} blind pointings")


def arcsec(a, b):
    angle = float(sky_error(data.unit(a), data.unit(b)))
    ra, dec = np.radians(a)
    rb, db = np.radians(b)
    hav = np.sin((db-dec)/2)**2 + np.cos(dec)*np.cos(db)*np.sin((rb-ra)/2)**2
    independent = np.rad2deg(2*np.arcsin(np.sqrt(np.clip(hav, 0, 1)))) * 3600
    check(abs(angle-independent) < 1e-5, "Independent angular score mismatch")
    return angle


def summarize(rows):
    from referee_diagnostics import coverage
    from position_report import comparison

    ml = np.array([r["ml_error_arcsec"] for r in rows])
    family = np.array([r["family_error_arcsec"] if r["status"] == "ok" else np.inf for r in rows])
    usable = np.isfinite(family)
    got, ml_got = family <= RADIUS, ml <= RADIUS
    full = coverage(family, ml, RADIUS)
    full.update(both_in=int(sum(got & ml_got)), both_out=int(sum(~got & ~ml_got)))
    check(full["both_in"] + full["both_out"] + full["gained"] + full["lost"] == len(rows)
          and full["gained"]-full["lost"] == full["corrected"]-full["base"], "Pair totals")
    paired = None
    if usable.any():
        a, b = family[usable], ml[usable]
        paired = dict(field=coverage(a, b, RADIUS), family_median_arcmin=float(np.median(a)/60),
                      ml_median_arcmin=float(np.median(b)/60), family_minus_ml_arcsec=comparison(a,b))
    return dict(n=len(rows), n_paired=int(usable.sum()),
                status_counts={s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})},
                full=full, paired=paired)


def score(out):
    from position_report import verify

    centers_path = out/"centers.json"
    centers = json.loads(centers_path.read_bytes())
    check(centers["sha256"] == provenance(), "Prediction and scoring versions differ")
    saved = json.loads(FORECASTS.read_bytes())
    verification = verify(saved)
    ml_rows = [r for r in saved["predictions"] if r["group"] in SIZES and r["h"] == 7 and "ml" in r]
    by_num = {r["num"]:r for r in ml_rows}
    jobs = make_jobs()
    pred = centers["rows"]
    check([{k:r[k] for k in j} for j, r in zip(jobs, pred)] == jobs and len(jobs) == len(pred),
          "Frozen prediction manifest mismatch")
    check(len(pred) == len(ml_rows) == len(by_num) and set(by_num)=={r["num"] for r in pred},
          "Unpaired ML forecasts")
    old = json.loads((HERE/"point_results_v5c.json").read_bytes())["predictions"]
    anchors = {r["target"]:r for r in old if r["cohort"]=="independent" and
               r["horizon_days"]==7 and r["config"]=="tracklet_3"}
    truth = {}
    for line in data.SAMPLES.read_bytes().splitlines():
        rec = json.loads(line)
        if rec["num"] in by_num:
            week = next(r for r in rec["rows"] if r["h"]==7)
            truth[rec["num"]] = [week["epoch"], week["site"], week["actual"]]
    scores, shifts, status_flips, checked, largest = [], [], 0, 0, 0.0
    for p in pred:
        n, g = p["num"], p["group"]
        ref = by_num[n]
        check(ref["group"]==g and [p["epoch"], p["site"], ref["actual"]] == truth[n]
              and [ref["epoch"],ref["site"],ref["actual"]] == truth[n], f"Scoring join: {n}")
        ml_err = arcsec(ref["ml"], ref["actual"])
        check(abs(ml_err - ref["errors"]["ml"]) < 1e-5, f"Frozen ML scoring: {n}")
        if g == "independent":
            archive = anchors[n]
            check([archive["eval_jd_utc"],archive["eval_station"],archive["observed_radec_deg"]] == truth[n],
                  f"Wrong reference epoch: {n}")
            member = archive["forecasts"].get("ar_mainbelt")
            primary = p["grids"][PRIMARY]
            check((member is not None)==(primary["status"]=="ok"), f"Representative availability: {n}")
            if member:
                separation = arcsec(primary["representative"], member["radec_deg"])
                check(separation < 1e-4, f"Propagation did not reproduce archived member: {n}")
                largest = max(largest,separation)
                checked += 1
        grid_hits = {}
        for grid, result in p["grids"].items():
            err = arcsec(result["center"],ref["actual"]) if result["status"]=="ok" else None
            hit = err is not None and err <= RADIUS
            grid_hits[grid] = hit
            scores.append(dict(num=n,group=g,grid=grid,status=result["status"],epoch=p["epoch"],site=p["site"],
                               actual=ref["actual"],ml=ref["ml"],family_error_arcsec=err,ml_error_arcsec=ml_err,
                               family_inside=hit,ml_inside=ml_err<=RADIUS))
        if DENSE in grid_hits:
            status_flips += int(grid_hits[DENSE] != grid_hits[PRIMARY])
            a,b = p["grids"][PRIMARY],p["grids"][DENSE]
            if a["status"]==b["status"]=="ok":
                shifts.append(arcsec(a["center"], b["center"])/60)
    groups = {g:summarize([r for r in scores if r["group"]==g and r["grid"]==PRIMARY]) for g in SIZES}
    for g, expected in (("independent",79),("ml_test",597)):
        check(groups[g]["full"]["corrected"]==expected, "Published ML hit count mismatch")
    dense = summarize([r for r in scores if r["grid"]==DENSE])
    qa = dict(model_replay=verification, archived_members_checked=checked,
              largest_representative_shift_arcsec=largest,
              brute_force_fields=sum(x.get("brute_checked",False) for p in pred for x in p["grids"].values()))
    sensitivity = dict(summary=dense, coverage_status_flips=status_flips, both_centers=len(shifts),
                       median_shift_arcmin=float(np.median(shifts)) if shifts else None)
    result = dict(centers_sha256=digest(centers_path), qa=qa, primary=groups,
                  dense_independent=sensitivity, rows=scores)
    publish(out/"scores.json",json_text(result))
    publish(out/"report.md",make_report(result))
    print(f"Scored {len(pred)} targets, archived propagation checks: {checked}")


def make_report(result):
    lines = ["# Single-field pointing from single-night main-belt tracklets", "",
             "Each target received one seven-day pointing at its archived follow-up station and epoch. "
             "The classical centre maximized the number of retained grid members within a 5 arcmin radius. "
             "The ML model and evaluation cohorts were frozen. The aperture had been used in the preceding analysis.",
             "", "| Sample | Eligible | With centre | Classical inside | ML inside | Both inside | Entered | Left | Both outside | Net gain, pp (95% CI) | Exact paired p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, s in result["primary"].items():
        f = s["full"]
        lo,hi = np.array(f["ci95"])*100
        lines.append(f"| {group} | {s['n']} | {s['n_paired']} | {f['base']} | {f['corrected']} | "
                     f"{f['both_in']} | {f['gained']} | {f['lost']} | {f['both_out']} | "
                     f"{f['difference']*100:.1f} ({lo:.1f}, {hi:.1f}) | {f['p']:.3g} |")
    lines.extend(["","The following angular comparisons use objects for which both methods issued a pointing.",""])
    for g,s in result["primary"].items():
        p = s["paired"]
        if p:
            stat=p["family_minus_ml_arcsec"]
            lo,hi=np.array(stat["ci95"])/60
            lines.append(f"- {g} ({s['n_paired']} paired). Median errors were {p['family_median_arcmin']:.2f} arcmin "
                         f"for the family centre and {p['ml_median_arcmin']:.2f} arcmin for ML. "
                         f"The median objectwise gain was {stat['median_gain']/60:.2f} arcmin (95% CI {lo:.2f} to {hi:.2f}).")
        lines.append(f"- {g} family status counts: {s['status_counts']}.")
    d=result["dense_independent"]
    shift=d["median_shift_arcmin"]
    shift_text="unavailable" if shift is None else f"{shift:.2f} arcmin"
    lines.extend(["", "## Grid sensitivity and verification", "",
                  f"With the finer grid, the classical field covered {d['summary']['full']['base']}/{d['summary']['n']} independent targets. "
                  f"Coverage status changed for {d['coverage_status_flips']}. The median centre displacement was "
                  f"{shift_text} across {d['both_centers']} objects with two centres.",
                  "",f"The archived representative-direction replay checked {result['qa']['archived_members_checked']} asteroids. "
                  f"The largest discrepancy was {result['qa']['largest_representative_shift_arcsec']:.3g} arcsec. "
                  f"An all-pairs angular enumeration and reversed-order test checked {result['qa']['brute_force_fields']} real fields.",
                  "", "These are retrospective geometric-coverage results for this grid, centre rule and cohort. "
                  "Counts of grid members depend on the sampling measure. Actual detection yield would require records of all attempted observations.",
                  "", "Figure option: add a row to panel 3(c) for the independent sample, labelled “vs. orbit-family field centre”. "
                  "Use the entered and left counts in the primary table."])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","score"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if Path.cwd().resolve()!=HERE:
        parser.error("Run from the cloud directory so the original station loader uses its frozen file")
    if args.stage=="predict":
        predict(args)
    else:
        score(args.out)
