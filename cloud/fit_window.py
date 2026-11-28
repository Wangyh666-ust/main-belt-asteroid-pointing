# -*- coding: utf-8 -*-
"""fit_window.py -- window-based short-arc experiment with systematic ranging.

For every target, every arc length W, every sub-sampling n and every prior we
build one admissible family of orbits (ranging.family) and score the family on
the observations that lie after the training window, horizon by horizon.  The
attributable-only (constant angular velocity) extrapolation is scored on exactly
the same held-out observations, so the two are directly comparable.

Usage:
  python fit_window.py --targets parts_dl/batch_targets_v3.json --limit 3000 \
                       --out window_results.jsonl --processes 24
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from contextlib import contextmanager
from multiprocessing import Pool

# pin BLAS to one thread BEFORE numpy is imported (Windows spawn re-imports this
# module in every worker, so this runs in each child too)
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_core import parse_obs80, load_stations, EarthInterp, station_ecl, AS  # noqa
import ranging as Rg
from short_arc_pilot import angular_velocity_prediction                                                            # noqa
from configs import (WS, N_BY_W, HORIZONS, MIN_EVAL_OBS, MAX_EVAL_OBS, PRIORS,
                     MAINBELT_BOX, RMS_MAX_AS, RMS_FLOOR_AS)                    # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_VERSION = 'v5c-spherical-linear1-indices'
_ST = None
_EARTH = None


def init_worker():
    """Load the station table and the 1-day Earth ephemeris once per process.

    OpenBLAS is pinned to 1 thread: the batched solves are small (NxK, K<=6)
    and multi-threaded BLAS across 22 worker processes exhausts the page file.
    """
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    global _ST, _EARTH
    if _ST is None:
        _ST = load_stations()
    if _EARTH is None:
        raw = json.load(open(os.path.join(HERE, 'earth_vectors.json')))
        _EARTH = EarthInterp({float(k): np.array(v) for k, v in raw.items()})


# ------------------------------------------------------------------ geometry
def obs_positions(t, codes):
    """Earth centre + MPC station offset, both at the reception time."""
    init_worker()
    st = np.array([station_ecl(c, tt, _ST) for tt, c in zip(t, codes)])
    return _EARTH(np.asarray(t, float)) + st


def site_velocity(t, code, h=0.5):
    """Topocentric observer velocity by central difference over +-0.5 d.

    The 1-day ephemeris is linearly interpolated; with h = 0.5 d both samples
    stay inside adjacent cells, so the secant slope equals the slope of the
    interpolant.  Residual error is O(h^2) in the Earth's third derivative,
    ~1e-6 AU/day, which is 1e-3 AU over 365 d, i.e. far below the 3" floor.
    """
    a = obs_positions(np.array([t - h]), [code])[0]
    b = obs_positions(np.array([t + h]), [code])[0]
    return (b - a) / (2.0 * h)


# ------------------------------------------------------------ window choice
def densest_windows(ts, W, k=4):
    """Top-k W-day windows ranked by observation count (two pointer, O(n))."""
    n = len(ts)
    cands = []
    j = 0
    for i in range(n):
        j = max(j, i)
        while j < n and ts[j] < ts[i] + W:
            j += 1
        cands.append((j - i, i, j))
    cands.sort(key=lambda c: (-c[0], c[1]))
    picked = []
    for cnt, i0, i1 in cands:
        if cnt < 3:
            continue
        if any(abs(i0 - p[1]) < max(2, cnt // 2) for p in picked):
            continue
        picked.append((cnt, i0, i1))
        if len(picked) >= k:
            break
    return picked


def pick_even(ts, i0, i1, n):
    """n distinct indices in [i0,i1) as evenly spaced in time as possible."""
    m = i1 - i0
    if m <= n:
        return np.arange(i0, i1)
    tg = np.linspace(ts[i0], ts[i1 - 1], n)
    out, lo = [], i0
    for k, g in enumerate(tg):
        hi = max(lo + 1, i1 - (n - k - 1))
        j = int(np.argmin(np.abs(ts[lo:hi] - g))) + lo
        out.append(j)
        lo = j + 1
    return np.array(out, dtype=int)


def choose_window(ts, W, horizon_cap):
    """Densest W-window that leaves enough follow-up for the FIRST horizons.

    The 7-day horizon is what the paper's headline table uses, so we require
    >= MIN_EVAL_OBS follow-up within 7 days; the longer horizons may fall back
    to whatever the target has.  If no densest window satisfies this, try the
    next ones; if none does, fall back to any window with follow-up at all.
    """
    fallback = None
    for cnt, i0, i1 in densest_windows(ts, W, k=4):
        tend = ts[i1 - 1]
        ne7 = int(np.sum((ts > tend) & (ts <= tend + 7)))
        ne = int(np.sum((ts > tend) & (ts <= tend + horizon_cap)))
        if fallback is None and ne >= MIN_EVAL_OBS:
            fallback = (cnt, i0, i1)
        if ne7 >= MIN_EVAL_OBS:
            return cnt, i0, i1
    return fallback


def eval_index(ts, tend, h):
    """Indices in (tend, tend+h], capped at MAX_EVAL_OBS."""
    j0 = int(np.searchsorted(ts, tend, side='right'))
    j1 = int(np.searchsorted(ts, tend + h, side='right'))
    ie = np.arange(j0, j1)
    if len(ie) > MAX_EVAL_OBS:
        ie = ie[np.unique(np.linspace(0, len(ie) - 1, MAX_EVAL_OBS).astype(int))]
    return ie if len(ie) >= MIN_EVAL_OBS else None


# ---------------------------------------------------------------- one family
def build_family(tt, uu, cw, prior=None, n_iter=2):
    """Admissible family of one cell.

    Short arcs (W <= ~14 d): systematic ranging over the admissible region
    (ranging.family) with the polynomial attributable.
    Long arcs (W >= 30 d): the polynomial attributable cannot hold the arc
    (measured attributable rms 500-5000" on Ceres at 30-90 d), so those cells
    use the 8-parameter least-squares family (ranging.ls_family) with a local
    (rho, rho-dot) scan.

    The prior is applied as a post-hoc filter on the same family (a in
    [1.8, 3.6] AU), so the two prior columns remain a paired comparison; the
    family itself is built once per (W, n) cell and shared between priors.
    """
    init_worker()
    tbar = float(np.mean(tt))
    cb = cw[int(np.argmin(np.abs(tt - tbar)))]
    O_bar = obs_positions(np.array([tbar]), [cb])[0]
    v_bar = site_velocity(tbar, cb)
    attr = Rg.fit_attributable(tt, uu)
    ob = obs_positions(tt, cw)
    arc = float(tt[-1] - tt[0])
    if arc >= 20.0:
        fam = Rg.ls_family(attr, O_bar, v_bar, tt, uu, ob, rms_max=RMS_MAX_AS)
        if fam['mode'] == 'ls_fail' or (fam.get('cf') is not None
                                        and not fam['cf']['keep'].any()):
            fam = Rg.family(attr, O_bar, v_bar, tt, uu, ob, n_iter=n_iter,
                            rms_max=RMS_MAX_AS, rms_floor=RMS_FLOOR_AS)
        return attr, fam, (O_bar, v_bar), ob, tbar
    fam = Rg.family(attr, O_bar, v_bar, tt, uu, ob, n_iter=n_iter,
                    rms_max=RMS_MAX_AS, rms_floor=RMS_FLOOR_AS)
    return attr, fam, (O_bar, v_bar), ob, tbar


def apply_prior(cf, prior):
    """Post-hoc prior filter on the accepted family (paired comparison)."""
    if cf is None:
        return None
    keep = cf['keep'].copy()
    if prior == 'mainbelt':
        keep &= (cf['a'] >= MAINBELT_BOX[0]) & (cf['a'] <= MAINBELT_BOX[1])
    return keep


def family_stats(cf, keep):
    """Element spread and range statistics of the (possibly filtered) family."""
    if cf is None or keep is None or not keep.any():
        return None
    a, e, i = cf['a'][keep], cf['e'][keep], cf['i'][keep]
    f = Rg.mov_labels(a, e, i, np.zeros(len(a)))
    return dict(n=int(keep.sum()), a_med=f['a_med'], a_spread=f['a_spread'],
                a_p16=f['a_p16'], a_p84=f['a_p84'],
                a_min=float(a.min()), a_max=float(a.max()),
                e_med=f['e_med'], e_spread=f['e_spread'],
                i_med=f['i_med'], i_spread=f['i_spread'],
                rho_med=float(np.median(cf['rho'][keep])),
                rhodot_med=float(np.median(cf['rhodot'][keep])),
                rms_fit_med=float(np.median(cf['rms'][keep])),
                rms_fit_min=float(np.min(cf['rms'][keep])),
                cond_fit_med=float(np.nanmedian(cf['cond'][keep])))


# --------------------------------------------------------------- one target
def run_target(job):
    try:
        return _run_target(job)
    except Exception as ex:
        import traceback
        return dict(num=job[0], error='%s: %s' % (type(ex).__name__, ex),
                    trace=traceback.format_exc()[-1200:])


def _run_target(job):
    num, a_hint, e_hint, i_hint, Hh = job
    init_worker()
    path = os.path.join(HERE, 'obs_cache', '%d.json' % num)
    if not os.path.exists(path):
        return dict(num=num, error='no cache')
    obs = parse_obs80(json.load(open(path)))
    obs = [o for o in obs if o['code'] in _ST]
    if len(obs) < 20:
        return dict(num=num, error='too few usable obs (%d)' % len(obs))
    ts = np.array([o['t'] for o in obs])
    uu = np.array([o['u'] for o in obs])
    codes = np.array([o['code'] for o in obs])

    res = dict(num=num, scoring_version=RESULT_VERSION, a_ref=a_hint, e_ref=e_hint, i_ref=i_hint, H=Hh,
               n_obs_total=int(len(obs)), arc_total=float(ts[-1] - ts[0]),
               cells=[])
    t_start = time.time()
    for W in WS:
        win = choose_window(ts, W, max(HORIZONS))
        if win is None:
            res['cells'].append(dict(W=W, skipped='no_window_with_followup'))
            continue
        cnt, i0, i1 = win
        tend = float(ts[i1 - 1])
        idx_eval = {h: eval_index(ts, tend, h) for h in HORIZONS}
        ev_pos = {h: (None if ie is None else obs_positions(ts[ie], codes[ie]))
                  for h, ie in idx_eval.items()}
        for n in N_BY_W[W]:
            idx = pick_even(ts, i0, i1, n)
            if len(idx) < 3:
                continue
            tt, uuw, cw = ts[idx], uu[idx], list(codes[idx])
            try:
                attr, fam, (Ob, vb), ob, tbar = build_family(tt, uuw, cw)
            except Exception as ex:
                res['cells'].append(dict(W=W, n=n, error='%s: %s'
                                         % (type(ex).__name__, ex)))
                continue
            cf = fam['cf']
            cell_base = dict(W=W, n=n,
                             arc_days_actual=float(tt[-1] - tt[0]),
                             n_obs_used=int(len(tt)),
                             tbar=tbar, mode=fam['mode'],
                             train_idx=[int(i) for i in idx],   # exact obs used for the fit
                             attr_deg=int(attr['deg']),
                             attr_cond=float(attr['cond']),
                             attr_rank=int(attr['rank']),
                             attr_rms=float(attr['rms_attr']),
                             ang_rate_degday=float(attr['ang_rate_degday']),
                             rho_span=None if fam.get('rho_span') is None
                             else [float(x) for x in fam['rho_span']],
                             floor_used=fam.get('floor_used'))
            for prior in PRIORS:
                keep = apply_prior(cf, prior)
                cell = dict(cell_base)
                cell['prior'] = prior
                st = family_stats(cf, keep)
                cell['fam'] = st
                cell['n_grid'] = 0 if cf is None else int(cf['n_grid'])
                cell['n_kept'] = 0 if st is None else st['n']
                cell['ar_nonempty'] = bool(st is not None and st['n'])
                cell['labels'] = _labels(cf, keep, attr, fam, tt, uuw, ts, uu,
                                         idx_eval, ev_pos)
                res['cells'].append(cell)
    res['t_target_s'] = time.time() - t_start
    return res


def _labels(cf, keep, attr, fam, tt, uutrain, ts, uu_all, idx_eval, ev_pos):
    """Per-horizon labels of one (cell, prior) pair."""
    tbar = float(attr['tbar'])
    labels = {}
    for h in HORIZONS:
        ie = idx_eval.get(h)
        if ie is None:
            labels[str(h)] = dict(n=0, n_eval=0, lin_rms=np.nan)
            continue
        et, eu = ts[ie], uu_all[ie]
        # attributable-only baseline (linear model, gnomonic extrapolation)
        # constant-angular-velocity baseline: pilot-verified implementation
        # (degree-1 fit on training observations; shared with G0.5)
        up = angular_velocity_prediction(tt, uutrain, et)
        ang = Rg.angular_sep(up, eu)
        lin = float(np.sqrt(np.mean(ang ** 2)))
        if cf is None or keep is None or not keep.any():
            labels[str(h)] = dict(n=0, n_eval=int(len(ie)), lin_rms=lin)
            continue
        er, _r = Rg.eval_rms(cf['r0'][keep], cf['v0'][keep], tbar, et, eu,
                             ev_pos[h])
        lab = Rg.mov_labels(cf['a'][keep], cf['e'][keep], cf['i'][keep], er)
        lab['n_eval'] = int(len(ie))
        lab['lin_rms'] = lin
        lab['lead_med_days'] = float(np.median(et) - tbar)
        labels[str(h)] = lab
    return labels


@contextmanager
def single_writer(path):
    """The OS releases this lock even if the parent process is interrupted."""
    with open(str(path) + '.lock', 'a+b') as lock:
        if not lock.tell():
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def completed_targets(path):
    """Keep successful, version-matched results; retry legacy error-only rows."""
    done = set()
    if not path.exists():
        return done
    rewrite = False
    with path.open('rb') as source:
        for line in source:
            if not line.endswith(b'\n'):
                rewrite = True
                break
            row = json.loads(line)
            if 'error' in row or any('error' in c for c in row.get('cells', [])):
                rewrite = True
                continue
            if row.get('scoring_version') != RESULT_VERSION or not row.get('cells'):
                raise ValueError(f'Unverified result for {row.get("num")}; use a new output file')
            if row['num'] in done:
                raise ValueError(f'Duplicate successful target {row["num"]}')
            done.add(row['num'])
    if rewrite:
        pending = path.with_suffix('.resume.tmp')
        with path.open('rb') as source, pending.open('wb') as dest:
            for line in source:
                if not line.endswith(b'\n'):
                    break
                row = json.loads(line)
                if 'error' not in row and not any('error' in c for c in row.get('cells', [])):
                    dest.write(line)
        os.replace(pending, path)
    return done


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='parts_dl/batch_targets_v3.json')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--out', default='window_results_v5c.jsonl')
    ap.add_argument('--processes', type=int, default=0)
    args = ap.parse_args()

    tg = json.load(open(os.path.join(HERE, args.targets)))
    tg = tg[args.start:]
    if args.limit > 0:
        tg = tg[:args.limit]
    with single_writer(args.out):
        run_batch(tg, args)


def run_batch(tg, args):
    done = completed_targets(Path(args.out))
    todo = [t for t in tg if t['num'] not in done]
    print('targets %d, done %d, to go %d' % (len(tg), len(done), len(todo)), flush=True)
    if not todo:
        return
    jobs = [(t['num'], t['a'], t['e'], t['i'], t.get('H')) for t in todo]
    nproc = args.processes or os.cpu_count()
    t0 = time.time()
    n_ok = n_err = 0
    with open(args.out, 'a', encoding='utf-8') as fout, Pool(nproc) as pool:
        for k, res in enumerate(pool.imap_unordered(run_target, jobs, chunksize=1)):
            cell_errors = [c for c in res.get('cells', []) if 'error' in c]
            if 'error' in res or cell_errors:
                n_err += 1
                with open(args.out + '.errors', 'a', encoding='utf-8') as errors:
                    errors.write(json.dumps(dict(num=res['num'], error=res.get('error'),
                                                 trace=res.get('trace'), cells=cell_errors)) + '\n')
                if n_ok == 0 and n_err >= 5:
                    raise RuntimeError('First five targets failed; see ' + args.out + '.errors')
            else:
                n_ok += 1
                fout.write(json.dumps(res) + '\n')
                fout.flush()
            if (k + 1) % 25 == 0:
                el = (time.time() - t0) / 60
                eta = el / (k + 1) * (len(jobs) - k - 1)
                print('%d/%d ok=%d err=%d %.1f min ETA %.0f min' % (
                    k + 1, len(jobs), n_ok, n_err, el, eta), flush=True)
    print('[done] ok=%d err=%d in %.1f min' % (n_ok, n_err, (time.time() - t0) / 60),
          flush=True)
    if n_err:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
