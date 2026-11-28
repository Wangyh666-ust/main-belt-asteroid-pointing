"""G0.5 rerun with fixed scoring (angular_sep) and family-median aggregation.
48 pilot targets, tracklet_3/week_8/fortnight_8, both priors, horizons 7/30.
Uses the pilot's own window selection and eval observation (single epoch)
so the result is directly comparable with ../short_arc_pilot_results.json.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_core import parse_obs80, load_stations
import ranging as Rg
import fit_window as Fw
from short_arc_pilot import radec

Fw.init_worker()
ST = load_stations()
HORIZONS = (7, 30)


def load_pilot_targets():
    """The 48 pilot targets + their exact train epochs and eval obs."""
    d = json.load(open('../short_arc_pilot_results.json'))
    preds = d['predictions']
    per = {}
    for p in preds:
        per.setdefault(p['target'], []).append(p)
    out = {}
    for num, plist in per.items():
        cache = f'obs_cache/{num}.json'
        if not os.path.exists(cache):
            continue
        bycfg = {}
        for p in plist:
            bycfg.setdefault(p['config'], []).append(p)
        for cfg, recs in bycfg.items():
            p0 = recs[0]
            out[(num, cfg)] = dict(
                train_jd=p0['train_jd_utc'],
                train_st=p0['train_stations'],
                train_coords=p0['training_radec_deg'],
                cfg=cfg,
                evals={p['horizon_days']: p['eval_jd_utc'] for p in recs},
                eval_st={p['horizon_days']: p['eval_station'] for p in recs},
                eval_coords={p['horizon_days']: p['observed_radec_deg'] for p in recs},
            )
    return out


def exact_obs(observations, times, epoch, station, coords):
    for i in np.flatnonzero(np.abs(times - epoch) < 1e-8):
        ob = observations[i]
        if ob['code'] == station and np.allclose(radec(ob['u']), coords, rtol=0, atol=1e-8):
            return int(i)
    raise ValueError(f'No matching observation at {epoch} from {station}')


def representative_index(cf, keep):
    # median orbit: pick the family member whose (a,e) are closest to the
    # family medians -- deterministic and stated in the methods.
    a = cf['a'][keep]; e = cf['e'][keep]
    a_med, e_med = np.median(a), np.median(e)
    j = int(np.argmin(np.hypot((a - a_med) / max(a_med, 1e-9),
                               (e - e_med) / max(e_med, 1e-9))))
    idx_keep = np.where(keep)[0]
    return int(idx_keep[j])


def family_median_pred(cf, keep, tbar, teval, ueval, epos):
    """Choose the pointing before evaluating it against the held-out direction."""
    if cf is None or keep is None or not keep.any():
        return None, 0
    k = representative_index(cf, keep)
    er, _rg = Rg.eval_rms(cf['r0'][[k]], cf['v0'][[k]], tbar,
                          np.array([teval]), ueval.reshape(1, 3),
                          epos.reshape(1, 3))
    return float(er[0]), int(keep.sum())


def main():
    targets = load_pilot_targets()
    print(f'pilot targets available: {len(targets)}')
    acc = {c: {h: {'none': [], 'mainbelt': []} for h in HORIZONS}
           for c in ('tracklet_3', 'week_8', 'fortnight_8')}
    t0 = time.time()
    n_cell = 0
    for (num, _cfgkey), info in sorted(targets.items()):
        cache = f'obs_cache/{num}.json'
        obs_all = parse_obs80(json.load(open(cache)))
        if len(obs_all) < 10:
            continue
        ts = np.array([o['t'] for o in obs_all])
        # map pilot train epochs to actual observations
        idx = [exact_obs(obs_all, ts, t, st, coords) for t, st, coords in
               zip(info['train_jd'], info['train_st'], info['train_coords'])]
        idx = sorted(set(idx))
        if len(idx) < 3:
            continue
        tt = ts[idx]
        uu = np.array([obs_all[i]['u'] for i in idx])
        cw = [obs_all[i]['code'] for i in idx]
        try:
            attr, fam, _ob, _obb, tbar = Fw.build_family(tt, uu, cw)
        except Exception as ex:
            print(f'{num}: build_family failed {type(ex).__name__}')
            continue
        cf = fam['cf']
        n_cell += 1
        cfg = info.get('cfg') or 'tracklet_3'
        if cfg not in acc:
            cfg = 'tracklet_3'
        for h in HORIZONS:
            je = info['evals'].get(h) or info['evals'].get(str(h))
            if je is None:
                continue
            ie = exact_obs(obs_all, ts, je, info['eval_st'][h], info['eval_coords'][h])
            uev = obs_all[ie]['u'].reshape(1, 3)
            epos = Fw.obs_positions(np.array([ts[ie]]), [obs_all[ie]['code']])
            epos = epos.reshape(1, 3)
            teval = ts[ie]
            for prior in (None, 'mainbelt'):
                keep = Fw.apply_prior(cf, prior)
                er, nk = family_median_pred(cf, keep, tbar, teval, uev, epos)
                if er is None:
                    continue
                tag = 'none' if prior is None else prior
                acc[cfg][h][tag].append((num, er, nk))

    print(f'\ncells built: {n_cell}  elapsed {(time.time()-t0)/60:.1f} min\n')
    out = []
    for cfg in ('tracklet_3', 'week_8', 'fortnight_8'):
        for h in HORIZONS:
            a = acc[cfg][h]
            if not a['none'] or not a['mainbelt']:
                print(f'{cfg} h={h}: insufficient pairs')
                continue
            dn = {x[0]: x[1] for x in a['none']}
            dm = {x[0]: x[1] for x in a['mainbelt']}
            common = sorted(set(dn) & set(dm))
            if len(common) < 5:
                print(f'{cfg} h={h}: only {len(common)} pairs')
                continue
            en = np.array([dn[t] for t in common])
            em = np.array([dm[t] for t in common])
            ties = int(np.sum(en == em))
            win = int(np.sum(em < en))
            loss = int(np.sum(em > en))
            n = win + loss            # ties excluded (GPT review)
            from scipy.stats import binomtest
            p = float(binomtest(win, n, 0.5).pvalue) if n else 1.0
            rat = em / np.maximum(en, 1e-9)
            rec = dict(config=cfg, horizon=h, n_paired=int(len(common)),
                       n_ties=ties, n_win=win, n_loss=loss,
                       med_none=float(np.median(en)), med_mb=float(np.median(em)),
                       frac_improved=float(np.mean(em < en)),
                       median_per_obj_ratio=float(np.median(rat)),
                       sign_k=win, sign_p=float(p))
            out.append(rec)
            print(f"{cfg} h={h:3d}: pairs={len(common)}  win/loss/tie="
                  f"{win}/{loss}/{ties}  p={p:.2e}  "
                  f"median none={np.median(en):8.0f}\" mb={np.median(em):8.0f}\" "
                  f"per-obj ratio med={np.median(rat):.3f}")
    json.dump(out, open('g05_paired_v2.json', 'w'), indent=1)
    print('\nwritten g05_paired_v2.json')


if __name__ == '__main__':
    main()

