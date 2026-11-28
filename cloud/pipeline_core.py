# PHYS1002 cloud shared core: exact copy of pipeline_v2.py physics.
# Kept as a module so fit_batch_v3.py imports it without running the batch main.
# Source of truth: pipeline_v2.py (v2 experiment, results_v2.json).
import json, os, re, time, math, requests, numpy as np
from scipy.optimize import least_squares

GM = 2.959122082855911e-4
OBL = np.radians(23.4392911)
AS = 206264.80624709636
C_LD = 173.1446326846693
BASE = 'https://ssd.jpl.nasa.gov/api/horizons.api'


def _isnum(tok):
    try: float(tok); return True
    except ValueError: return False


def http_json(fn, *a, **k):
    for attempt in range(5):
        try: return fn(*a, **k)
        except Exception as e:
            print(f'  http retry {attempt+1}: {type(e).__name__}', flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError('http failed')


def jd(y, m, d):
    if m <= 2: y -= 1; m += 12
    A = y // 100; B = 2 - A + A // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + B - 1524.5


def rot_ecl(v):
    x, y, z = v
    return np.array([x, y*np.cos(OBL) + z*np.sin(OBL), -y*np.sin(OBL) + z*np.cos(OBL)])


DATE = re.compile(r'(\d{4})\s+(\d{2})\s+(\d{2})\.(\d{1,5})')
COORD = re.compile(r'(\d{2})\s+(\d{2})\s+(\d{2}\.\d{1,2})\s+([+\-\s])(\d{2})\s+(\d{2})\s+(\d{2}\.\d{1,2})')


def parse_obs80(lines):
    obs = []
    for ln in lines:
        m = DATE.search(ln)
        if not m: continue
        i = m.start() - 1
        method = ln[i] if i >= 0 else '?'
        if method not in 'CB': continue
        y, mo, dy, dfrac = m.groups()
        t = jd(int(y), int(mo), float(dy + '.' + dfrac))
        tail = ln[m.end(): m.end() + 45]
        c = COORD.search(tail)
        if not c: continue
        ra = (int(c[1]) + int(c[2])/60 + float(c[3])/3600) * 15
        sgn = -1 if c[4] == '-' else 1
        dec = sgn * (int(c[5]) + int(c[6])/60 + float(c[7])/3600)
        ra_r, dec_r = np.radians(ra), np.radians(dec)
        code = ln[77:80].strip() if len(ln) >= 80 else ''
        obs.append(dict(t=t,
                        u=rot_ecl(np.array([np.cos(dec_r)*np.cos(ra_r),
                                            np.cos(dec_r)*np.sin(ra_r), np.sin(dec_r)])),
                        code=code, method=method))
    obs.sort(key=lambda o: o['t'])
    return obs


_STATIONS = None
def load_stations():
    global _STATIONS
    if _STATIONS is None:
        _STATIONS = json.load(open('mpc_stations.json'))
    return _STATIONS


def gmst_rad(jd_ut):
    T = (jd_ut - 2451545.0) / 36525.0
    g = 280.46061837 + 360.98564736629 * (jd_ut - 2451545.0) + 0.000387933*T*T - T*T*T/38710000.0
    return np.radians(g % 360.0)


R_EARTH = 4.25875e-5


def station_ecl(code, t, stations):
    st = stations.get(code)
    if st is None or (st['cos_phi'] == 0.0 and st['sin_phi'] == 0.0):
        return np.zeros(3)
    xg = R_EARTH * st['cos_phi'] * np.cos(gmst_rad(t) + np.radians(st['lon_deg']))
    yg = R_EARTH * st['cos_phi'] * np.sin(gmst_rad(t) + np.radians(st['lon_deg']))
    zg = R_EARTH * st['sin_phi']
    return rot_ecl(np.array([xg, yg, zg]))


def get_earth_vectors(epochs, cache='earth_vectors.json'):
    earth = {}
    if os.path.exists(cache):
        raw = json.load(open(cache))
        earth = {float(k): np.array(v) for k, v in raw.items()}
    lo = int(min(epochs)) - 2; hi = int(max(epochs)) + 2
    need = [e for e in range(lo, hi + 1) if e not in earth]
    for i in range(0, len(need), 200):
        chunk = need[i:i+200]
        params = {'format': 'json', 'COMMAND': "'399'", 'EPHEM_TYPE': 'VECTORS',
                  'CENTER': "'500@10'", 'OBJ_DATA': 'NO', 'MAKE_EPHEM': 'YES',
                  'OUT_UNITS': 'AU-D', 'VEC_TABLE': '2', 'REF_SYSTEM': 'ICRF',
                  'REF_PLANE': 'ECLIPTIC', 'TLIST': ' '.join(str(e) for e in chunk)}
        r2 = http_json(requests.get, BASE, params=params, timeout=180)
        r2.raise_for_status()
        ls = r2.json()['result'].splitlines()
        invec = False; cur_t = None
        for ln in ls:
            s = ln.strip()
            if s == '$$SOE': invec = True; cur_t = None; continue
            if s == '$$EOE': invec = False
            if invec and '=' in s:
                head = s.split('=')[0].strip()
                if head.replace('.', '', 1).isdigit():
                    cur_t = float(head); continue
                if s.startswith('X'):
                    xs = s.replace('=', ' ').split()
                    earth[cur_t] = [float(v) for v in xs if _isnum(v)]
        json.dump({str(k): list(v) for k, v in earth.items()}, open(cache, 'w'))
    return earth


class EarthInterp:
    def __init__(self, earth):
        ts = sorted(earth)
        self.t = np.array(ts)
        self.v = np.array([earth[k] for k in ts])
    def __call__(self, t):
        return np.column_stack([np.interp(t, self.t, self.v[:, j]) for j in range(3)])


def state_batch(x, t0, t):
    a, e, inc, Om, w, M0 = x
    n = np.sqrt(GM / a**3)
    M = M0 + n * (t - t0)
    E = np.clip(M % (2*np.pi), 0, 2*np.pi)
    for _ in range(80):
        f = E - e*np.sin(E) - M
        E = E - f/(1 - e*np.cos(E))
    xa = a*(np.cos(E) - e); ya = a*np.sqrt(max(1-e**2, 1e-12))*np.sin(E)
    co, so = np.cos(Om), np.sin(Om); ci, si = np.cos(inc), np.sin(inc); cw, sw = np.cos(w), np.sin(w)
    R = np.array([[cw*co - sw*so*ci, -sw*co - cw*so*ci],
                  [cw*so + sw*co*ci, -sw*so + cw*co*ci],
                  [sw*si,            cw*si]])
    return np.column_stack([R[0,0]*xa + R[0,1]*ya, R[1,0]*xa + R[1,1]*ya, R[2,0]*xa + R[2,1]*ya])


def sky_resid(x, t0, obs_list, earth_fn, stations, with_station=True, weights=None):
    tt = np.array([o['t'] for o in obs_list])
    uobs = np.array([o['u'] for o in obs_list])
    p = state_batch(x, t0, tt)
    if with_station:
        r_st = np.array([station_ecl(o['code'], o['t'], stations) for o in obs_list])
    else:
        r_st = np.zeros((len(tt), 3))
    d = p - earth_fn(tt) - r_st
    for _ in range(2):
        tau = np.sqrt(np.einsum('ij,ij->i', d, d)) / C_LD
        d = p - earth_fn(tt - tau) - r_st
    u = d / np.sqrt(np.einsum('ij,ij->i', d, d))[:, None]
    dot = np.clip(np.einsum('ij,ij->i', u, uobs), -1, 1)
    r = np.arccos(dot) * AS
    if weights is not None:
        return r * weights
    return r


def obs_weight(o):
    return 1.5 if o['t'] < 2451545.0 else 1.0


def fit_robust(obs_list, t0, earth_fn, stations, guess, max_clip_rounds=2):
    obs_cur = list(obs_list)
    sol = None
    for rnd in range(max_clip_rounds + 1):
        w = np.array([obs_weight(o) for o in obs_cur])
        sol = least_squares(sky_resid, np.array(guess), args=(t0, obs_cur, earth_fn, stations, True, w),
                            x_scale=[1, 0.1, 0.3, 0.3, 0.3, 1.0], max_nfev=120)
        r = sky_resid(sol.x, t0, obs_cur, earth_fn, stations, True) / w
        med = np.median(r)
        sig = 1.4826 * np.median(np.abs(r - med)) + 1e-9
        keep = np.abs(r - med) < 3 * sig
        if keep.all() or rnd == max_clip_rounds:
            break
        obs_cur = [o for o, k in zip(obs_cur, keep) if k]
        guess = sol.x
    return sol, obs_cur


def rms(a): return float(np.sqrt(np.mean(np.asarray(a)**2)))
