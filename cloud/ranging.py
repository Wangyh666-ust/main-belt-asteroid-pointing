# -*- coding: utf-8 -*-
"""ranging.py -- systematic ranging (admissible region + doubly constrained
differential correction) for the PHYS1002 short-arc study.

Physics identical to pipeline_core.py (never modified):
  * observer = Earth centre (1-day ephemeris, interpolated) + MPC station offset,
    both at the reception time;
  * object propagated with exact two-body motion in universal variables, so
    elliptic / parabolic / hyperbolic share one code path;
  * light time: object at the emission epoch, observer at reception;
  * residuals are the two tangential components of the direction (not a single
    great-circle angle), so n = 3 gives 6 residuals for a 4-parameter
    attributable (2 degrees of freedom).

Attributable polynomial
-----------------------
Milani & Knezevic (2005) and Spoto et al. (2018) fit the two angular coordinates
as polynomials in time.  We work in the tangent plane at the mean direction
(gnomonic coordinates p, q), where a great circle is exactly a straight line, so
degree 1 is the great-circle (constant-rate) attributable and degree 2 adds the
sky curvature.  Measured on Ceres over 8 real windows:
    arc   1 d -> linear rms 0.5", quadratic 0.4"
    arc   3 d -> linear rms 5.6", quadratic 0.2"
    arc   7 d -> linear rms 25" , quadratic 0.4"
    arc  10 d -> linear rms 112", quadratic 0.6"
so degree 2 is used whenever the arc exceeds 2 days and there are >=5 points.

Manifold of variations
----------------------
Family = {(rho, rho-dot) : the doubly constrained correction in the attributable
parameters reaches rms <= rms_max, and the orbit is bound with a <= a_max}.  It
is sampled on a 2-D grid: a log-rho scan brackets the distance range the
observations allow, then a finer (n_rho x n_rdot) grid inside it.  For short arcs
the passing set is genuinely 2-D (the distance is unconstrained); that width is
the physical content of the measurement, not a numerical artefact.

Two labels are produced from each family:
  keep       rms <= rms_max and a <= a_max    (the full admissible family)
  keep_dchi2 chi2 <= min(chi2) + 9            (3-sigma confidence region at
                                               fixed distance, 1 dof)

Validation against JPL Horizons lives in g0_validate.py.
"""
from __future__ import annotations

import numpy as np

from pipeline_core import GM, C_LD, AS

GM_E = GM * 3.0035e-6     # Earth GM, AU^3/day^2
R_SI = 0.010044           # Earth sphere of influence, AU
SQGM = np.sqrt(GM)
H_MAX = 34.5              # non-meteoroid limit (never triggered by this sample)
SIGMA_AS = 1.0            # assumed astrometric sigma [arcsec] -> chi2 units
RHO_MIN = 1e-4            # AU, lower edge of any scan
RHO_MAX = 40.0            # AU, upper edge of any scan
A_MAX = 100.0             # AU, bound cut (Milani et al. 2004 convention)
DCHI2 = 9.0               # confidence-region cut
# The geometric sub-satellite regime: below the station-parallax resolution
# distance the trajectory would sit inside the topocentric observer error, which
# the attributable cannot constrain (it only sees angles).  For the 1-2 day
# windows in this study the smallest meaningful rho is set by the parallax
# factor rho_par = R_earth / |parallax factor| ~ 5e-4 AU; below that the range
# is unidentifiable.  We use 0.05 AU, well above that and below any main-belt
# distance, so that spurious Earth-grazing solutions do not enter the family.
RHO_FLOOR = 0.05          # AU, minimum range of the accepted family


# ------------------------------------------------------------------ utilities
def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def tangent_basis(u0):
    """East/north orthonormal basis of the tangent plane at u0 (ecliptic frame)."""
    u0 = np.asarray(u0, float)
    e1 = np.cross(np.array([0., 0., 1.]), u0)
    n = np.linalg.norm(e1)
    e1 = np.array([1., 0., 0.]) if n < 1e-8 else e1 / n
    return e1, np.cross(u0, e1)


def obs_basis(uobs):
    """Per-observation tangent basis.  Returns e1[M,3], e2[M,3]."""
    uobs = np.asarray(uobs, float)
    e1 = np.cross(np.array([0., 0., 1.])[None, :], uobs)
    n = np.linalg.norm(e1, axis=1, keepdims=True)
    bad = n[:, 0] < 1e-8
    if bad.any():
        e1[bad] = np.array([1., 0., 0.])
        n[bad] = 1.0
    e1 = e1 / n
    return e1, np.cross(uobs, e1)


def choose_deg(n, arc_days):
    """Polynomial degree of the attributable: 1 (great circle) or 2 (curvature)."""
    return 2 if (n >= 5 and arc_days >= 2.0) else 1


# ------------------------------------------------------------- 1. attributable
def fit_attributable(t, u, deg=None, sigma=SIGMA_AS):
    """Weighted polynomial fit of the gnomonic sky coordinates.

    Parameters are ordered [x0, y0, x1, y1, (x2, y2)] where x_k multiplies
    dt^k and dt = t - tbar.  Returns the parameter vector, its covariance, the
    condition number of the normal matrix (after column scaling) and the rms.
    Degree: 2 when there are >= 5 points over >= 2 days (the curvature is then
    measurable: on Ceres 8" over 5 days), 1 otherwise.
    """
    t = np.asarray(t, float)
    u = np.asarray(u, float)
    n = len(t)
    tbar = float(t.mean())
    arc = float(t[-1] - t[0])
    if deg is None:
        deg = choose_deg(n, arc)
    deg = int(min(deg, max(1, n - 1)))
    u0 = unit(u.sum(axis=0))
    e1, e2 = tangent_basis(u0)
    den = u @ u0
    p = (u @ e1) / den
    q = (u @ e2) / den
    dt = t - tbar
    nb = deg + 1
    A = np.column_stack([dt ** k for k in range(nb)])
    # column scaling for a meaningful condition number [time in days]
    sc = np.array([1.0, max(arc, 1e-6)] + ([max(arc, 1e-6) ** 2] if deg >= 2 else []))
    As = A / sc
    N2 = (As.T @ As) / sigma ** 2
    cov2 = np.linalg.pinv(N2) * sigma ** 2
    sp = np.linalg.lstsq(As, p, rcond=None)[0] / sc
    sq = np.linalg.lstsq(As, q, rcond=None)[0] / sc
    params = np.empty(2 * nb)
    params[0::2] = sp
    params[1::2] = sq
    cov = np.zeros((2 * nb, 2 * nb))
    for k in range(nb):
        for l in range(nb):
            cov[2 * k, 2 * l] = cov2[k, l]
            cov[2 * k + 1, 2 * l + 1] = cov2[k, l]
    model_p = A @ sp
    model_q = A @ sq
    rms = float(np.sqrt(np.mean(((p - model_p) * AS) ** 2 + ((q - model_q) * AS) ** 2)))
    # instantaneous rate at tbar from the analytic derivative
    xd = sp[1] if nb > 1 else 0.0
    yd = sq[1] if nb > 1 else 0.0
    # reduced chi-square of the attributable itself
    resid = np.concatenate([(p - model_p) * AS, (q - model_q) * AS])
    dof = max(2 * n - 2 * nb, 1)
    return dict(tbar=tbar, u0=u0, e1=e1, e2=e2, params=params, cov=cov, deg=deg,
                cond=float(np.linalg.cond(N2)), rank=int(np.linalg.matrix_rank(N2)),
                rms_attr=rms, chi2_attr=float(resid @ resid / sigma ** 2 / dof),
                n=int(n), dof_attr=dof, arc_days=arc,
                ang_rate_degday=float(np.degrees(np.hypot(xd, yd))),
                ang_rate_asph=float(np.hypot(xd, yd) * AS / 24.0))


def attrib_pq(params, attr, dt):
    """Gnomonic coordinates of the polynomial attributable; params [N,K]."""
    params = np.atleast_2d(np.asarray(params, float))
    N = params.shape[0]
    dt = np.asarray(dt, float)
    if dt.ndim == 0:
        dt = np.full((N, 1), float(dt))
    elif dt.ndim == 1:
        dt = np.broadcast_to(dt[None, :], (N, dt.size))
    elif dt.shape[0] != N:
        dt = np.broadcast_to(dt, (N, dt.shape[-1]))
    x = np.zeros_like(dt)
    y = np.zeros_like(dt)
    for k in range(attr['deg'] + 1):
        x = x + params[:, 2 * k][:, None] * dt ** k
        y = y + params[:, 2 * k + 1][:, None] * dt ** k
    return x, y


def attrib_dir(params, attr, dt):
    """Model unit direction; params [N,K], dt scalar or [N,M]."""
    x, y = attrib_pq(params, attr, dt)
    u0, e1, e2 = attr['u0'], attr['e1'], attr['e2']
    return unit(u0[None, None, :] + x[..., None] * e1[None, None, :]
                + y[..., None] * e2[None, None, :])


def attrib_du(params, attr, h=1e-3):
    """d(u_hat)/dt at dt = 0, analytic derivative of the polynomial model.

    u_model = u0 + x(dt) e1 + y(dt) e2, so
        du/dt = ( w - (w . u_hat) u_hat ) / |u_model|,   w = dx/dt e1 + dy/dt e2.
    For the deg-2 model, dx/dt = x1 + 2 x2 dt = x1 at tbar.  (A finite difference
    would carry an O(h * x2) bias; on a 5-day arc with x2 ~ 1e-5 that is 2e-8
    rad/day, small but systematic, so the closed form is used.)
    """
    params = np.atleast_2d(np.asarray(params, float))
    N = params.shape[0]
    nb = attr['deg'] + 1
    x = params[:, 0]
    y = params[:, 1]
    dx = params[:, 2] if nb > 1 else np.zeros(N)
    dy = params[:, 3] if nb > 1 else np.zeros(N)
    u0, e1, e2 = attr['u0'], attr['e1'], attr['e2']
    um = u0[None, :] + x[:, None] * e1[None, :] + y[:, None] * e2[None, :]
    nrm = np.linalg.norm(um, axis=1, keepdims=True)
    w = dx[:, None] * e1[None, :] + dy[:, None] * e2[None, :]
    du = (w - np.einsum('nj,nj->n', w, um)[:, None] * um / nrm ** 2) / nrm
    return du


def attr_start(attr):
    return attr['params']


# ------------------------------------------------------- 2. two-body propagation
def _stumpff(z):
    z = np.asarray(z, float)
    c = 0.5 + z * (-1.0 / 24 + z * (1.0 / 720 + z * (-1.0 / 40320 + z / 3628800.0)))
    s = 1.0 / 6 + z * (-1.0 / 120 + z * (1.0 / 5040 + z * (-1.0 / 362880 + z / 39916800.0)))
    pos = z > 0.1
    if pos.any():
        x = np.sqrt(z[pos])
        c[pos] = (1.0 - np.cos(x)) / x ** 2
        s[pos] = (x - np.sin(x)) / x ** 3
    neg = z < -0.1
    if neg.any():
        x = np.sqrt(-z[neg])
        c[neg] = (np.cosh(x) - 1.0) / x ** 2
        s[neg] = (np.sinh(x) - x) / x ** 3
    return c, s


def kepler_pos(r0, v0, dt, n_iter=40, tol=1e-11):
    """Exact two-body positions; r0, v0 [N,3], dt [N,M] -> pos [N,M,3]."""
    rn = np.linalg.norm(r0, axis=1)
    rdotv = np.einsum('ij,ij->i', r0, v0)
    inv_a = 2.0 / rn - np.einsum('ij,ij->i', v0, v0) / GM
    target = SQGM * dt
    chi = target / rn[:, None]
    rn_c, ia_c, rv_c = rn[:, None], inv_a[:, None], (rdotv / SQGM)[:, None]
    for _ in range(n_iter):
        z = ia_c * chi ** 2
        c, s = _stumpff(z)
        f = rv_c * chi ** 2 * c + (1.0 - ia_c * rn_c) * chi ** 3 * s + rn_c * chi - target
        df = rv_c * chi * (1.0 - z * s) + (1.0 - ia_c * rn_c) * chi ** 2 * c + rn_c
        step = f / df
        lim = 0.5 * np.abs(chi) + 1e-8
        chi = chi - np.clip(step, -lim, lim)
        if np.max(np.abs(step)) < tol:
            break
    c, s = _stumpff(ia_c * chi ** 2)
    ff = 1.0 - chi ** 2 * c / rn_c
    gg = dt - chi ** 3 * s / SQGM
    return ff[..., None] * r0[:, None, :] + gg[..., None] * v0[:, None, :]


def light_time(r0, v0, t0, tobs, obspos):
    """First light-time iterate per candidate, [N,M]."""
    pos = kepler_pos(r0, v0, np.asarray(tobs, float)[None, :] - t0)
    return np.linalg.norm(pos - obspos[None, :, :], axis=2) / C_LD


def predict_dirs(r0, v0, t0, tobs, obspos, tau=None):
    """Apparent unit directions (object at emission, observer at reception)."""
    tobs = np.asarray(tobs, float)
    if tau is None:
        tau = light_time(r0, v0, t0, tobs, obspos)
    pos = kepler_pos(r0, v0, tobs[None, :] - t0 - tau)
    d = pos - obspos[None, :, :]
    return unit(d), np.linalg.norm(d, axis=2)


def elements_from_state(r, v):
    rn = np.linalg.norm(r, axis=1)
    a = 1.0 / (2.0 / rn - np.einsum('ij,ij->i', v, v) / GM)
    h = np.cross(r, v)
    hn = np.linalg.norm(h, axis=1)
    e_vec = np.cross(v, h) / GM - r / rn[:, None]
    e = np.linalg.norm(e_vec, axis=1)
    inc = np.arccos(np.clip(h[:, 2] / np.maximum(hn, 1e-300), -1, 1))
    return a, e, inc


# ------------------------------------------- 3. admissible region boundaries
def rdot_interval(rho, u0, du, r_obs, v_obs, a_max=A_MAX):
    """rho-dot interval for a bound orbit with a <= a_max.

    v_h = (v_obs + rhodot*u0 + rho*du)/(1 - rhodot/c); clearing that factor the
    condition |v_h|^2/2 - GM/r_h <= -GM/(2 a_max) is a convex quadratic in rhodot:
        |A + rhodot u0|^2 <= 2GM/|r_h| - GM/a_max,    A = v_obs + rho*du.
    a_max = 100 AU is the Milani et al. (2004) convention; it keeps the region
    finite and removes the near-parabolic tail where a diverges.  The
    non-meteoroid test (H <= 34.5) is not reachable for this sample (H < 18) but
    is applied in fit_window for completeness.
    """
    A = v_obs[None, :] + rho[:, None] * du[None, :]
    A2 = np.einsum('ij,ij->i', A, A)
    b = A @ u0
    rh = np.linalg.norm(r_obs[None, :] + rho[:, None] * u0[None, :], axis=1)
    disc = b ** 2 - (A2 - (2.0 * GM / rh - GM / a_max))
    s = np.sqrt(np.maximum(disc, 0.0))
    return -b - s, -b + s, disc


def geo_escape(rho, u0, du):
    """Non-satellite condition for rho < R_SI: geocentric energy >= 0.

    |rhodot u0 + rho du|^2/2 - GM_E/rho >= 0 -> rhodot outside the two roots.
    """
    bg = rho * (du @ u0)
    c = rho ** 2 * float(np.dot(du, du)) - 2.0 * GM_E / rho
    disc = bg ** 2 - c
    s = np.sqrt(np.maximum(disc, 0.0))
    return -bg - s, -bg + s, (disc >= 0) & (rho < R_SI)


def admissible_region(attr, r_obs, v_obs, rho_lo=RHO_MIN, rho_hi=RHO_MAX, n=400):
    """Bracket the rho extent of the region (log scan + bisection on both edges)."""
    du = attrib_du(attr_start(attr)[None, :], attr)[0]
    scan = np.geomspace(1e-5, min(rho_hi, 60.0), n)
    _, _, disc = rdot_interval(scan, attr['u0'], du, r_obs, v_obs)
    ok = np.flatnonzero(disc >= 0)
    if len(ok) == 0:
        return None
    lo, hi = float(scan[ok[0]]), float(scan[ok[-1]])
    for edge_is_lo in (True, False):
        if edge_is_lo and ok[0] == 0:
            continue
        if (not edge_is_lo) and ok[-1] == n - 1:
            continue
        a_, b_ = ((scan[ok[0] - 1], scan[ok[0]]) if edge_is_lo
                  else (scan[ok[-1]], scan[ok[-1] + 1]))
        for _ in range(40):
            m = 0.5 * (a_ + b_)
            good = rdot_interval(np.array([m]), attr['u0'], du, r_obs, v_obs)[2][0] >= 0
            if good == edge_is_lo:
                b_ = m
            else:
                a_ = m
        lo, hi = (b_, hi) if edge_is_lo else (lo, a_)
    return max(lo, rho_lo), min(hi, rho_hi)


def points_at_rho(rho, n_rdot, attr, r_obs, v_obs):
    """2-D sample: n_rdot values across the allowed rho-dot interval at each rho."""
    du = attrib_du(attr_start(attr)[None, :], attr)[0]
    lo, hi, disc = rdot_interval(rho, attr['u0'], du, r_obs, v_obs)
    glo, ghi, gact = geo_escape(rho, attr['u0'], du)
    out = []
    for j in range(len(rho)):
        if disc[j] < 0:
            continue
        segs = [(lo[j], hi[j])]
        if gact[j]:
            segs = []
            if lo[j] < glo[j]:
                segs.append((lo[j], min(hi[j], glo[j])))
            if hi[j] > ghi[j]:
                segs.append((max(lo[j], ghi[j]), hi[j]))
        for s0, s1 in segs:
            if not (s1 > s0):
                continue
            rr = np.linspace(s0, s1, n_rdot) if n_rdot > 1 else np.array([0.5 * (s0 + s1)])
            out.append(np.column_stack([np.full(len(rr), rho[j]), rr]))
    return np.vstack(out) if out else np.zeros((0, 2))


# ------------------------------------------- 4. doubly constrained correction
def state_from_params(params, attr, rho, rhodot, r_obs, v_obs):
    """(attributable, rho, rho-dot) -> heliocentric state at the attributable epoch.

        D = rho*u,   dD/dt = rhodot*u + rho*du,
        v(t_emit)(1 - rhodot/c) - v_obs = rhodot*u + rho*du
    =>  v = (v_obs + rhodot*u + rho*du)/(1 - rhodot/c).

    The plan's form omits the (1 - rhodot/c)^-1 factor; with rhodot/c ~ 3e-4 the
    difference in a is ~1e-3 AU, below our resolution, but the exact factor is
    free so it is kept.
    """
    u = attrib_dir(params, attr, np.zeros((len(params), 1)))[:, 0, :]
    du = attrib_du(params, attr)
    v = ((v_obs[None, :] + rhodot[:, None] * u + rho[:, None] * du)
         / (1.0 - rhodot / C_LD)[:, None])
    r = r_obs[None, :] + rho[:, None] * u
    return r, v


def _resid(params, attr, rho, rhodot, r_obs, v_obs, tbar, tobs, obspos,
           e1b, e2b, tau):
    r0, v0 = state_from_params(params, attr, rho, rhodot, r_obs, v_obs)
    u, _ = predict_dirs(r0, v0, tbar, tobs, obspos, tau)
    r1 = np.einsum('nmj,mj->nm', u, e1b) * AS
    r2 = np.einsum('nmj,mj->nm', u, e2b) * AS
    return np.stack([r1, r2], axis=2)                      # [N,M,2] arcsec


def constrained_fit(attr, r_obs, v_obs, pts, tobs, uobs, obspos, start=None,
                    n_iter=2, fd=1e-6, rms_max=3.0, prior_box=None,
                    dx_lim=0.02, a_max=A_MAX, e_max=1.0, rms_max_hard=None):
    """Batched Gauss-Newton in the attributable parameters, (rho, rho-dot) frozen.

    Two tangential residual components per observation.  `start` is [K]
    (broadcast) or [N,K]; default the polynomial-fit attributable.

    Acceptance = finite + a>0 + 0<=e<e_max + rms<=rms_max + a<=a_max (+ prior box).
    The default e_max = 1 means the *whole* accepted family is elliptic; the
    a <= a_max cut removes the near-parabolic tail of the e < 1 set.  Both cuts
    are needed because the 4-parameter correction changes the direction (hence
    the velocity) away from the value the AR was built with, so a point inside
    the AR can still end up on an unbound or near-parabolic orbit; the number
    removed is reported as `n_a_cut`.

    `rms_max_hard` is an absolute cap on the rms that no adaptive threshold may
    exceed (guards against the floor mechanism accepting bad fits).
    """
    N = len(pts)
    if N == 0:
        return None
    K = len(attr['params'])
    rho = pts[:, 0].astype(float)
    rhodot = pts[:, 1].astype(float)
    if start is None:
        params = np.repeat(attr_start(attr)[None, :], N, axis=0)
    else:
        s = np.asarray(start, float)
        params = np.repeat(s[None, :], N, axis=0) if s.ndim == 1 else s.copy()
    tbar = attr['tbar']
    tobs = np.asarray(tobs, float)
    uobs = np.asarray(uobs, float)
    e1b, e2b = obs_basis(uobs)
    M = len(tobs)
    dof = max(2 * M - K, 1)
    r0a, v0a = state_from_params(params, attr, rho, rhodot, r_obs, v_obs)
    tau = light_time(r0a, v0a, tbar, tobs, obspos)
    args = (attr, rho, rhodot, r_obs, v_obs, tbar, tobs, obspos, e1b, e2b, tau)
    lam = 1e-9 * np.eye(K)
    H = np.tile(np.eye(K), (N, 1, 1))
    for _ in range(n_iter + 1):
        res = _resid(params, *args).transpose(0, 2, 1).reshape(N, 2 * M)
        J = np.empty((N, 2 * M, K))
        for k in range(K):
            pp = params.copy()
            pp[:, k] += fd
            rp = _resid(pp, *args).transpose(0, 2, 1).reshape(N, 2 * M)
            J[:, :, k] = (rp - res) / fd
        H = np.einsum('nki,nkj->nij', J, J) + lam
        b = np.einsum('nki,nk->ni', J, res)
        try:
            dx = -np.linalg.solve(H, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            dx = -np.einsum('nij,nj->ni', np.linalg.pinv(H), b)
        params = params + np.clip(np.nan_to_num(dx), -dx_lim, dx_lim)
    res3 = _resid(params, *args)
    per_obs = np.einsum('nmk,nmk->nm', res3, res3)
    rms = np.sqrt(per_obs.mean(axis=1))
    chi2 = per_obs.sum(axis=1) / SIGMA_AS ** 2
    r0, v0 = state_from_params(params, attr, rho, rhodot, r_obs, v_obs)
    a, e, inc = elements_from_state(r0, v0)
    with np.errstate(divide='ignore', invalid='ignore'):
        cond = np.linalg.cond(H)
    thr = rms_max
    if rms_max_hard is not None:
        thr = min(thr, rms_max_hard)
    ok = (np.isfinite(rms) & np.isfinite(a) & np.isfinite(e) & np.isfinite(cond)
          & (a > 0) & (e >= 0) & (e < e_max) & (rms <= thr)
          & (rho > RHO_FLOOR))
    a_cut = ok & (a > a_max)
    keep = ok & (a <= a_max)
    if prior_box is not None:
        keep &= (a >= prior_box[0]) & (a <= prior_box[1])
    return dict(rho=rho, rhodot=rhodot, params=params, r0=r0, v0=v0, a=a, e=e,
                i=np.degrees(inc), rms=rms, chi2=chi2, chi2_dof=chi2 / dof,
                cond=cond, cond_attr=cond, keep=keep, dof=dof, n_grid=int(N),
                n_kept=int(keep.sum()), n_a_cut=int(a_cut.sum()), K=K)


# --------------------------------------------- 5. family scan over the AR (MOV)
def ls_full_fit(attr, r_obs, v_obs, tobs, uobs, obspos, rho_tries=(0.5, 1.0,
                1.5, 2.0, 2.5, 3.0, 4.0), rdot_tries=(-0.02, -0.01, 0.0),
                rms_max=3.0):
    """8-parameter least-squares fit for arcs the polynomial attributable cannot
    hold (W >= ~20 d: the measured attributable rms is 500-5000" there, while
    the deg-2 polynomial still describes the *direction* -- it is the
    constrained form, rho/rho-dot frozen, that fails).

    Fits [x0, y0, x1, y1, x2, y2, rho, rho-dot] with scipy least_squares from a
    small grid of (rho, rho-dot) starts, returns the best solution and the
    elements.  Used by fit_window for the long-arc cells.
    """
    from scipy.optimize import least_squares
    tbar = attr['tbar']
    u0, e1, e2 = attr['u0'], attr['e1'], attr['e2']
    at = dict(tbar=tbar, u0=u0, e1=e1, e2=e2, deg=attr['deg'])
    e1b, e2b = obs_basis(np.asarray(uobs, float))
    tobs = np.asarray(tobs, float)

    def resid(p):
        r0, v0 = state_from_params(p[None, :6], at, np.array([p[6]]),
                                   np.array([p[7]]), r_obs, v_obs)
        u, _ = predict_dirs(r0, v0, tbar, tobs, obspos)
        r1 = np.einsum('nmj,mj->nm', u, e1b) * AS
        r2 = np.einsum('nmj,mj->nm', u, e2b) * AS
        return np.concatenate([r1.ravel(), r2.ravel()])

    p0 = np.concatenate([attr_start(attr)[:6], [2.0, 0.0]])
    best = None
    for rho0 in rho_tries:
        for rd0 in rdot_tries:
            pp = p0.copy()
            pp[6] = rho0
            pp[7] = rd0
            try:
                sol = least_squares(resid, pp,
                                    x_scale=[1e-3, 1e-3, 1e-4, 1e-4, 1e-6,
                                             1e-6, 1.0, 0.01],
                                    max_nfev=400)
            except Exception:
                continue
            rms = float(np.sqrt(np.mean(sol.fun ** 2)))
            if best is None or rms < best[0]:
                best = (rms, sol.x.copy())
    if best is None:
        return None
    rms, p = best
    r0, v0 = state_from_params(p[None, :6], at, np.array([p[6]]),
                               np.array([p[7]]), r_obs, v_obs)
    a, e, inc = elements_from_state(r0, v0)
    ok = bool(np.isfinite(rms) and rms <= rms_max and 0 < a[0] < A_MAX and e[0] < 1.0)
    return dict(rms=rms, params=p[:6], rho=float(p[6]), rhodot=float(p[7]),
                r0=r0[0], v0=v0[0], a=float(a[0]), e=float(e[0]),
                i=float(np.degrees(inc[0])), ok=ok)


def ls_family(attr, r_obs, v_obs, tobs, uobs, obspos, rel=0.30,
              n_rho=12, n_rdot=12, n_iter=3, rms_max=3.0, prior_box=None,
              start_mode='ls', n_mc=40, seed=0):
    """Family around the 8-parameter LS solution via its covariance.

    The constrained (rho, rho-dot)-frozen correction cannot scan rho on long
    arcs: the direction model is independent of rho, so the polynomial part
    re-converges to the same direction for every rho and the rms rises steeply
    away from the LS solution (the a-uncertainty is instead carried by the
    LS covariance).  We therefore:
      1. fit the 8-parameter LS solution (ranging.ls_full_fit),
      2. compute its covariance (pinv of J^T J),
      3. draw n_mc samples of (rho, rho-dot) from the covariance's
         (rho, rho-dot) block, re-correct the polynomial part at each, and
         collect the resulting orbits as the family.
    This is the classical covariance family expressed in the same labels as the
    AR family, which is exactly what the paper's three-way comparison needs.
    """
    from scipy.optimize import least_squares
    sol = ls_full_fit(attr, r_obs, v_obs, tobs, uobs, obspos, rms_max=1e9)
    if sol is None or not np.isfinite(sol['rho']):
        return dict(mode='ls_fail', cf=None, rng=None)
    tbar = attr['tbar']
    at = dict(tbar=tbar, u0=attr['u0'], e1=attr['e1'], e2=attr['e2'],
              deg=attr['deg'])
    e1b, e2b = obs_basis(np.asarray(uobs, float))
    tobs_a = np.asarray(tobs, float)

    def resid(p):
        r0, v0 = state_from_params(p[None, :6], at, np.array([p[6]]),
                                   np.array([p[7]]), r_obs, v_obs)
        u, _ = predict_dirs(r0, v0, tbar, tobs_a, obspos)
        r1 = np.einsum('nmj,mj->nm', u, e1b) * AS
        r2 = np.einsum('nmj,mj->nm', u, e2b) * AS
        return np.concatenate([r1.ravel(), r2.ravel()])

    pp = np.concatenate([np.asarray(sol['params'], float)[:6],
                         [sol['rho'], sol['rhodot']]])
    s = least_squares(resid, pp,
                      x_scale=[1e-3, 1e-3, 1e-4, 1e-4, 1e-6, 1e-6, 1.0, 0.01],
                      max_nfev=400)
    cov = np.linalg.pinv(s.jac.T @ s.jac)
    sig_rho = float(np.sqrt(abs(cov[6, 6])))
    sig_rd = float(np.sqrt(abs(cov[7, 7])))
    rng = np.random.default_rng(seed)
    pts = np.array([[sol['rho'] + rng.normal(0, sig_rho),
                     sol['rhodot'] + rng.normal(0, sig_rd)]
                    for _ in range(n_mc)])
    start = np.asarray(sol['params'], float)[:len(attr['params'])]
    # the LS solution's own rms can exceed rms_max (the polynomial attributable
    # cannot represent the arc that well); accept the nominal solution
    # unconditionally and set the family threshold relative to it.
    cf0 = constrained_fit(attr, r_obs, v_obs, np.array([[sol['rho'], sol['rhodot']]]),
                          tobs, uobs, obspos, start=start, n_iter=n_iter,
                          rms_max=1e9, e_max=1.0)
    thr = max(rms_max, float(cf0['rms'][0]) * 1.5 + 0.5)
    cf = constrained_fit(attr, r_obs, v_obs, pts, tobs, uobs, obspos,
                         start=start, n_iter=n_iter, rms_max=thr,
                         prior_box=prior_box, e_max=1.0)
    return dict(mode='ls_cov', cf=cf, center=(sol['rho'], sol['rhodot']),
                ls_sol=dict(rms=float(np.sqrt(np.mean(s.fun ** 2))),
                            sig_rho=sig_rho, sig_rdot=sig_rd),
                rng=(sol['rho'] - 3 * sig_rho, sol['rho'] + 3 * sig_rho))


def local_grid_points(rc, dc, rel=0.30, n_rho=12, n_rdot=12,
                      rho_lo=RHO_FLOOR, rho_hi=RHO_MAX):
    dr = rel * max(abs(rc), 1e-6)
    dd = rel * max(abs(dc), 0.01)
    rho = np.linspace(max(rc - dr, rho_lo), min(rc + dr, rho_hi), n_rho)
    rd = np.linspace(dc - dd, dc + dd, n_rdot)
    rr, dg = np.meshgrid(rho, rd, indexing='ij')
    return np.column_stack([rr.ravel(), dg.ravel()])


def family(attr, r_obs, v_obs, tobs, uobs, obspos, start=None,
           n_rho_a=40, n_rdot_a=8, n_rho_b=60, n_rdot_b=40,
           n_iter=2, rms_max=3.0, rng=None, pad=0.45, log_rho=True,
           rms_floor=None, rho_floor=RHO_FLOOR):
    """Sample the manifold of variations on a 2-D grid.

    Stage A  uniform rho probe over the whole admissible region; per rho the
             minimum rms over the allowed rho-dot interval decides whether that
             distance can reproduce the observations at all.
    Stage B  the passing band padded by `pad` of its width, clipped to the AR,
             sampled on the production (n_rho_b x n_rdot_b) grid.  All points
             with rms <= rms_max, e < 1 and a <= a_max are family members.

    `rms_floor`: arc-dependent floor on the attainable rms.  When the best
    achievable rms exceeds `rms_max` (the polynomial attributable cannot
    represent the arc that well, e.g. curvature noise on longer arcs), the
    acceptance threshold becomes rms_min + rms_max so the family stays non-empty;
    `floor_used` in the result records this.

    `rho_floor` [AU]: minimum range of accepted family members.  Ranges well
    below the station-parallax resolution are geometrically meaningless for a
    short arc, and letting them into the family makes the a-median and the
    prediction-error quantiles unstable (the object would sit a few thousand km
    from the observer).  Default 0.05 AU, far above the parallax limit and far
    below any main-belt distance.
    """
    if rng is None:
        rng = admissible_region(attr, r_obs, v_obs)
        if rng is None:
            return dict(mode='no_ar', cf=None, rng=None)
    lo_a, hi_a = rng
    lo_a = max(lo_a, rho_floor)
    if not (hi_a > lo_a * 1.0001):
        return dict(mode='no_ar', cf=None, rng=rng)
    # Stage A: uniform rho probe over the whole AR; per rho the minimum rms over
    # the allowed rho-dot interval decides whether that distance can reproduce
    # the observations.  The rms is nearly flat in rho (the distance is the
    # unobservable direction), so the bound cut pins the edges.
    rhos_a = np.linspace(max(lo_a, RHO_MIN), hi_a, n_rho_a)
    ptsA = points_at_rho(rhos_a, n_rdot_a, attr, r_obs, v_obs)
    if len(ptsA) == 0:
        return dict(mode='no_ar', cf=None, rng=rng)
    cfA = constrained_fit(attr, r_obs, v_obs, ptsA, tobs, uobs, obspos,
                          start=start, n_iter=1, rms_max=rms_max,
                          a_max=A_MAX, e_max=1.0)
    rmin = np.full(len(rhos_a), np.inf)
    for j, r in enumerate(rhos_a):
        m = cfA['rho'] == r
        if m.any():
            rmin[j] = np.nanmin(cfA['rms'][m])
    floor_used = None
    thr = rms_max
    if rms_floor is not None and np.isfinite(rmin).any():
        gmin = float(np.nanmin(rmin))
        if gmin > rms_max:
            thr = float(min(gmin + rms_max, rms_floor + rms_max))
            floor_used = thr
    ok = np.isfinite(rmin) & (rmin <= thr)
    if not ok.any():
        return dict(mode='empty', cf=None, rng=rng, rho_probe=(rhos_a, rmin),
                    floor_used=floor_used)    # Stage B: production grid.  When the probe's passing band fills most of the
    # AR (short arcs: the rms is flat in rho and the a <= a_max cut pins the
    # edges), the family spans the whole AR; otherwise it spans the passing band
    # extended outward while points keep passing.
    jpass = np.flatnonzero(ok)
    frac_pass = len(jpass) / len(rhos_a)
    if frac_pass > 0.55:
        r_lo, r_hi = max(lo_a, RHO_FLOOR), hi_a
    else:
        j0 = jpass[0]
        j1 = jpass[-1]
        r_lo = float(rhos_a[max(j0 - 1, 0)]) if j0 > 0 else lo_a
        r_hi = float(rhos_a[min(j1 + 1, len(rhos_a) - 1)]) if j1 + 1 < len(rhos_a) else hi_a
        for _ext in range(4):
            lo_z = max(r_lo - max(r_hi - r_lo, 0.2) * 0.8, max(lo_a, RHO_FLOOR))
            ptsZ = points_at_rho(np.array([lo_z]), n_rdot_a + 4, attr, r_obs, v_obs)
            if len(ptsZ) == 0:
                break
            cfZ = constrained_fit(attr, r_obs, v_obs, ptsZ, tobs, uobs, obspos,
                                  start=start, n_iter=2, rms_max=thr,
                                  a_max=A_MAX, e_max=1.0)
            if not cfZ['keep'].any():
                break
            r_lo = lo_z
        for _ext in range(4):
            hi_z = min(r_hi + max(r_hi - r_lo, 0.2) * 0.8, hi_a)
            ptsZ = points_at_rho(np.array([hi_z]), n_rdot_a + 4, attr, r_obs, v_obs)
            if len(ptsZ) == 0:
                break
            cfZ = constrained_fit(attr, r_obs, v_obs, ptsZ, tobs, uobs, obspos,
                                  start=start, n_iter=2, rms_max=thr,
                                  a_max=A_MAX, e_max=1.0)
            if not cfZ['keep'].any():
                break
            r_hi = hi_z
    w = max(r_hi - r_lo, 1e-4)
    r_lo = max(r_lo - pad * w, max(lo_a, RHO_FLOOR))
    r_hi = min(r_hi + pad * w, hi_a)
    if not (r_hi > r_lo):
        return dict(mode='empty_range', cf=None, rng=rng, rho_probe=(rhos_a, rmin))
    # Uniform in rho once the interval is narrow enough (this is where the family
    # lives, and uniform spacing keeps quantiles grid independent); log spacing
    # only for very wide intervals, which occur only when the arc carries no
    # distance information at all.
    if r_hi / max(r_lo, 1e-9) <= 6.0 or not log_rho:
        rhos_b = np.linspace(r_lo, r_hi, n_rho_b)
    else:
        rhos_b = np.geomspace(r_lo, r_hi, n_rho_b)
    ptsB = points_at_rho(rhos_b, n_rdot_b, attr, r_obs, v_obs)
    if len(ptsB) == 0:
        return dict(mode='empty_b', cf=None, rng=rng, rho_probe=(rhos_a, rmin))
    cf = constrained_fit(attr, r_obs, v_obs, ptsB, tobs, uobs, obspos,
                         start=start, n_iter=n_iter, rms_max=thr,
                         a_max=A_MAX, e_max=1.0)
    if cf is not None and len(cf['rms']):
        c_ok = cf['keep']
        if c_ok.any():
            best = float(np.min(cf['chi2'][c_ok]))
            cf['keep_dchi2'] = c_ok & (cf['chi2'] <= best + DCHI2)
            cf['rms_min'] = float(np.sqrt(np.min(cf['chi2'][c_ok]) / (2 * len(tobs))))
            # nominal member: the rms-minimal member inside the confidence region
            # (the rms valley has a genuine minimum even though it is shallow)
            j = np.flatnonzero(cf['keep_dchi2'])
            cf['j_best'] = int(j[np.argmin(cf['rms'][j])])
        else:
            cf['keep_dchi2'] = np.zeros(len(cf['rms']), bool)
            cf['rms_min'] = np.nan
            cf['j_best'] = -1
    return dict(mode='ar', cf=cf, rng=rng, rho_span=(r_lo, r_hi),
                rho_probe=(rhos_a, rmin), n_rho_probe=int(ok.sum()),
                probe_pass_frac=frac_pass, floor_used=floor_used, thr=thr)


# ------------------------------------------------------------------ 6. labels
def eval_rms(r0, v0, tbar, tobs, uobs, obspos, tau=None):
    """Per-orbit sky rms [arcsec] at the given epochs."""
    if len(r0) == 0:
        return np.zeros(0), np.zeros(0)
    u, rng = predict_dirs(r0, v0, tbar, np.asarray(tobs, float), obspos, tau)
    # exact spherical separation between predicted and observed directions
    # (FIX 2026-11-28: was tangent-plane projection, diverges at large errors)
    dot = np.einsum('nmj,mj->nm', u, np.asarray(uobs, float))
    ang = np.arccos(np.clip(dot, -1.0, 1.0)) * AS
    return np.sqrt((ang ** 2).mean(axis=1)), rng.mean(axis=1)


def angular_sep(u, v):
    """Angle between unit vectors [arcsec], vectorised over leading axes."""
    return np.arccos(np.clip(np.einsum('...j,...j->...', u, v), -1, 1)) * AS  # FIX: radians*AS (was degrees*AS = 57.3x)


def mov_labels(a, e, i, er=None, useful=100.0):
    """Uncertainty labels of an accepted family."""
    if len(a) == 0:
        return dict(n=0, a_med=np.nan, a_spread=np.nan, a_p16=np.nan, a_p84=np.nan,
                    e_med=np.nan, e_spread=np.nan, i_med=np.nan, i_spread=np.nan,
                    rms_med=np.nan, rms_p16=np.nan, rms_p84=np.nan, frac_useful=np.nan)
    pa = np.percentile(a, [16, 50, 84])
    pe = np.percentile(e, [16, 50, 84])
    pi = np.percentile(i, [16, 50, 84])
    out = dict(n=int(len(a)), a_med=float(pa[1]), a_spread=float(pa[2] - pa[0]),
               a_p16=float(pa[0]), a_p84=float(pa[2]),
               e_med=float(pe[1]), e_spread=float(pe[2] - pe[0]),
               i_med=float(pi[1]), i_spread=float(pi[2] - pi[0]),
               rms_med=np.nan, rms_p16=np.nan, rms_p84=np.nan, frac_useful=np.nan)
    if er is not None and len(er):
        pr = np.percentile(er, [16, 50, 84])
        out.update(rms_med=float(pr[1]), rms_p16=float(pr[0]), rms_p84=float(pr[2]),
                   frac_useful=float(np.mean(np.asarray(er) < useful)))
    return out
