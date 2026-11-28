"""xtreg, mle: random-effects linear model by maximum likelihood (as Stata's xtreg_ml)."""
import math

import numpy as np
from scipy import stats as sps

from .design import coef_table
from .errors import StataError
from .fmt import g_fmt, comma_int


def _ll(theta, X, yy, gid, Ti, G):
    k = X.shape[1]
    b = theta[:k]
    su2 = math.exp(2 * theta[k])
    se2 = math.exp(2 * theta[k + 1])
    e = yy - X @ b
    S1 = np.bincount(gid, e, G)
    S2 = np.bincount(gid, e * e, G)
    return float(-0.5 * np.sum((S2 - su2 / (se2 + Ti * su2) * S1 ** 2) / se2
                               + np.log(Ti * su2 / se2 + 1) + Ti * math.log(2 * math.pi * se2)))


def _grad(f, x, h=1e-6):
    g = np.zeros(len(x))
    for i in range(len(x)):
        dx = np.zeros(len(x))
        dx[i] = h * max(1.0, abs(x[i]))
        g[i] = (f(x + dx) - f(x - dx)) / (2 * dx[i])
    return g


def _hess(f, x, h=1e-4):
    k = len(x)
    H = np.zeros((k, k))
    hs = [h * max(1.0, abs(v)) for v in x]
    f0 = f(x)
    for i in range(k):
        for j in range(i, k):
            if i == j:
                dx = np.zeros(k)
                dx[i] = hs[i]
                H[i, i] = (f(x + dx) - 2 * f0 + f(x - dx)) / hs[i] ** 2
            else:
                di = np.zeros(k)
                dj = np.zeros(k)
                di[i] = hs[i]
                dj[j] = hs[j]
                H[i, j] = H[j, i] = (f(x + di + dj) - f(x + di - dj) - f(x - di + dj) + f(x - di - dj)) / (4 * hs[i] * hs[j])
    return H


def _maximize(f, x0, maxit=100):
    from scipy.optimize import minimize
    x = np.array(x0, dtype=float)
    lls = [f(x)]
    r = minimize(lambda t: -f(t), x, method='BFGS', options={'gtol': 1e-6, 'maxiter': 500})
    if np.isfinite(r.fun) and -r.fun > lls[0]:
        x = r.x
        lls.append(f(x))
    for _ in range(maxit):
        g = _grad(f, x)
        H = _hess(f, x)
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = g * 0.1
        if not np.all(np.isfinite(step)) or g @ step < 0:
            step = g * 1e-3
        t = 1.0
        f0 = lls[-1]
        while t > 1e-8:
            xn = x + t * step
            fn = f(xn)
            if np.isfinite(fn) and fn >= f0 - 1e-12:
                break
            t /= 2
        x = xn
        lls.append(fn)
        if abs(fn - f0) < 1e-10 * (1 + abs(f0)) and np.max(np.abs(t * step)) < 1e-6:
            break
    return x, lls


def xtreg_mle(ip, p, d, y, yv, cols, mask, ivar):
    from .estim import assemble, detect_omitted, full_bV, _group_index
    Xall, names, info = assemble(cols, mask, cons=True)
    active = detect_omitted(Xall, info, cons=True)
    X = Xall[:, active]
    yy = y[mask]
    gid = _group_index(d, ivar, mask)
    G = int(gid.max()) + 1
    Ti = np.bincount(gid, minlength=G).astype(float)
    n = len(yy)
    k = X.shape[1]
    # starting values: OLS coefficients, variance split from within/between residuals
    b0 = np.linalg.lstsq(X, yy, rcond=None)[0]
    e0 = yy - X @ b0
    gm = np.bincount(gid, e0, G) / Ti
    ew = e0 - gm[gid]
    s_e = math.sqrt(max(float(ew @ ew) / max(n - G, 1), 1e-8))
    s_u = math.sqrt(max(float(np.var(gm)) - s_e ** 2 / Ti.mean(), s_e ** 2 * 0.05))
    # constant-only model
    X0 = np.ones((n, 1))
    f0 = lambda th: _ll(th, X0, yy, gid, Ti, G)  # noqa: E731
    th0, lls0 = _maximize(f0, [yy.mean(), math.log(s_u), math.log(s_e)])
    ll0 = lls0[-1]
    f = lambda th: _ll(th, X, yy, gid, Ti, G)  # noqa: E731
    th, lls = _maximize(f, list(b0) + [math.log(s_u), math.log(s_e)])
    ll = lls[-1]
    H = _hess(f, th)
    Vall = np.linalg.inv(-H)
    b_act, V_act = th[:k], Vall[:k, :k]
    b, V = full_bV(len(names), active, b_act, V_act)
    names = [c.name for c in info]
    slopes = [j for j in active if info[j].kind != 'cons']
    df_m = len(slopes)
    chi2 = 2 * (ll - ll0)
    pchi = sps.chi2.sf(chi2, df_m) if df_m else np.nan
    lsu, lse = th[k], th[k + 1]
    vsu, vse, cse = Vall[k, k], Vall[k + 1, k + 1], Vall[k, k + 1]
    su, sg = math.exp(lsu), math.exp(lse)
    rho = su ** 2 / (su ** 2 + sg ** 2)
    z = sps.norm.ppf(0.975)
    gr = np.array([2 * rho * (1 - rho), -2 * rho * (1 - rho)])
    Vl = np.array([[vsu, cse], [cse, vse]])
    se_rho = math.sqrt(max(float(gr @ Vl @ gr), 0))
    # rho CI on the probit scale, as _diparm ..., ci(probit) in xtreg_ml.ado
    q = sps.norm.ppf(rho)
    sq = se_rho / sps.norm.pdf(q)
    rlo, rhi = sps.norm.cdf(q - z * sq), sps.norm.cdf(q + z * sq)
    # LR test of sigma_u = 0 against pooled OLS (normal likelihood)
    bo = np.linalg.lstsq(X, yy, rcond=None)[0]
    eo = yy - X @ bo
    ll_ols = -0.5 * n * (math.log(2 * math.pi * float(eo @ eo) / n) + 1)
    chibar = max(2 * (ll - ll_ols), 0.0)
    p_chibar = 0.5 * sps.chi2.sf(chibar, 1) if chibar > 0 else 1.0
    aux = [[('/sigma_u', su, su * math.sqrt(max(vsu, 0)), False,
             math.exp(lsu - z * math.sqrt(max(vsu, 0))), math.exp(lsu + z * math.sqrt(max(vsu, 0)))),
            ('/sigma_e', sg, sg * math.sqrt(max(vse, 0)), False,
             math.exp(lse - z * math.sqrt(max(vse, 0))), math.exp(lse + z * math.sqrt(max(vse, 0)))),
            ('rho', rho, se_rho, False, rlo, rhi)]]
    est = {'names': names, 'b': b, 'V': V, 'colinfo': info, 'df_r': None, 'depvar': yv, 'sample': mask,
           'cmd': 'xtreg', 'stat': 'z', 'vce': 'ols', 'model': 'ml',
           'scalars': {'N': n, 'N_g': G, 'g_min': Ti.min(), 'g_avg': Ti.mean(), 'g_max': Ti.max(),
                       'll': ll, 'll_0': ll0, 'chi2': chi2, 'p': pchi, 'df_m': df_m, 'sigma_u': su,
                       'sigma_e': sg, 'rho': rho, 'chi2_c': chibar, 'll_c': ll_ols},
           'macros': {'cmd': 'xtreg', 'model': 'ml', 'depvar': yv, 'ivar': ivar,
                      'title': 'Random-effects ML regression'}}

    def replay(ip_, show=False):
        if show and not (p.opts.has('nolog') or ip_.quiet):
            for title, ls in (('Fitting constant-only model:', lls0), ('Fitting full model:', lls)):
                ip_.txt(f'\n{title}\n')
                for i, v in enumerate(ls):
                    ip_.txt(f'Iteration {i}:  Log likelihood = ')
                    ip_.res(f'{g_fmt(v, 10):>10}\n')
        avg = f'{Ti.mean():.1f}'
        vals = [comma_int(n), comma_int(G), comma_int(int(Ti.min())), avg, comma_int(int(Ti.max())),
                f'{chi2:.2f}', f'{pchi:.4f}']
        W = max(len(v) for v in vals)
        lw = 78 - 19 - W

        def row(left, key, val, right=False):
            kk = f'{key:>16}' if right else f'{key:<16}'
            ip_.txt(f'{left:<{lw}}{kk} = ')
            ip_.res(f'{val:>{W}}\n')
        ip_.txt('\n')
        row('Random-effects ML regression', 'Number of obs', vals[0])
        row(f'Group variable: {ivar}', 'Number of groups', vals[1])
        ip_.txt('\n')
        ip_.txt(f'{"Random effects u_i ~ Gaussian":<{lw}}Obs per group:\n')
        row('', 'min', vals[2], True)
        row('', 'avg', vals[3], True)
        row('', 'max', vals[4], True)
        ip_.txt('\n')
        row('', f'LR chi2({df_m})', vals[5])
        row(f'Log likelihood = {g_fmt(ll, 10)}', 'Prob > chi2', vals[6])
        ip_.txt('\n')
        coef_table(ip_, est, 'z', aux=aux)
        left = f'LR test of sigma_u=0: chibar2(01) = {chibar:.2f}'
        ip_.txt(f'{left:<55}Prob >= chibar2 = {p_chibar:.3f}\n')
    est['replay'] = lambda ip_: replay(ip_, False)
    est['show_replay'] = lambda ip_: replay(ip_, True)
    return est
