"""Time-series regression tools: estat dwatson/bgodfrey/durbinalt/archlm, newey, prais, rolling.

Layouts and formulas follow Stata 19 (regress postestimation time series, newey.ado, prais.ado)."""
import math

import numpy as np
from scipy import stats as sps

from .design import coef_table, right_lines
from .errors import StataError
from .fmt import g_fmt, comma_int, abbrev
from .interp import command, alias
from .syntax import parse_command, split_top, parse_numlist, Options


# ================================================================ helpers
def _need_ts(d):
    if not d.ts or not d.ts.get('time'):
        raise StataError('time variable not set, use tsset varname ...', 111)
    return d.ts['time']


def _time_lag(ip, d, x, k):
    """k-th lag of a full-length array x by the time variable (gaps give missing)."""
    out = np.asarray(x, dtype=float)
    for _ in range(k):
        out = ip._lag(d, out, 1)
    return out


def _resid_full(ip, est):
    """Residuals of the last regress on all observations (missing outside e(sample))."""
    d = ip.data
    f = est.get('fit')
    if f is None or est.get('cmd') not in ('regress',):
        raise StataError(f'estat {""} not valid after {est.get("cmd")}', 321)
    e = np.full(d.n, np.nan)
    e[np.flatnonzero(f.mask)] = f.e
    return e, f


def _lag_list(opts, default=(1,)):
    v = opts.get('lags')
    if v is None or v == '':
        return list(default)
    return [int(x) for x in parse_numlist(v)]


def _table(ip, title, rows, stat, footer):
    """Stata's lags(p) | chi2 df Prob table."""
    ip.txt(title + '\n')
    ip.txt('-' * 75 + '\n')
    if stat == 'chi2':
        ip.txt('    lags(p)  |          chi2               df                 Prob > chi2\n')
    else:
        ip.txt('    lags(p)  |          F                  df                 Prob > F\n')
    ip.txt('-------------+-------------------------------------------------------------\n')
    for p, s, df, pv in rows:
        ip.txt(f'{p:>8}     |')
        if stat == 'chi2':
            ip.res(f'{s:15.3f}{df:16d}{pv:25.4f}\n')
        else:
            ip.res(f'{s:13.3f}           (  {df[0]}, {df[1]:4d} ){pv:20.4f}\n')
    ip.txt('-' * 75 + '\n')
    ip.txt(footer + '\n')


def _ols(Y, Z):
    b = np.linalg.lstsq(Z, Y, rcond=None)[0]
    r = Y - Z @ b
    return b, r


# ================================================================ estat subcommands (called from cmd_estat)
def estat_dwatson(ip, est):
    d = ip.data
    _need_ts(d)
    e, f = _resid_full(ip, est)
    le = _time_lag(ip, d, e, 1)
    ok = ~np.isnan(e) & ~np.isnan(le)
    dw = float(np.sum((e[ok] - le[ok]) ** 2) / np.nansum(e ** 2))
    k = len(f.active)
    ip.txt(f'\nDurbin–Watson d-statistic({k:3d}, {f.N:5d}) = ')
    ip.res(f'{g_fmt(dw, 9):>9}\n')
    ip.set_r(scalars={'N': f.N, 'k': k, 'dw': dw})


def _aux_lagtest(ip, est, opts, kind):
    """bgodfrey (N R^2) and durbinalt (Wald) on e = X b + sum rho_j L.e."""
    d = ip.data
    _need_ts(d)
    e, f = _resid_full(ip, est)
    lags = _lag_list(opts)
    smp = np.asarray(f.mask, dtype=bool)
    Xs = f.Xfull[:, f.active]
    robust = opts.has('robust')
    small = opts.has('small') or robust
    nomiss0 = opts.has('nomiss0')
    rows, chis, dfs, ps = [], [], [], []
    for p in lags:
        L = np.column_stack([_time_lag(ip, d, e, j) for j in range(1, p + 1)])[smp]
        Y = e[smp]
        Z = np.column_stack([Xs, L])
        if nomiss0:
            ok = ~np.isnan(L).any(axis=1)
            Z, Y = Z[ok], Y[ok]
        else:
            Z = np.nan_to_num(Z)
        N, k = Z.shape
        b, r = _ols(Y, Z)
        if kind == 'bg':
            if small:
                b0, r0 = _ols(Y, Z[:, :-p])
                F = ((r0 @ r0 - r @ r) / p) / (r @ r / (N - k))
                rows.append((p, F, (p, N - k), sps.f.sf(F, p, N - k)))
                chis.append(F)
            else:
                lm = N * (1 - (r @ r) / (Y @ Y))
                rows.append((p, lm, p, sps.chi2.sf(lm, p)))
                chis.append(lm)
        else:
            ZtZi = np.linalg.pinv(Z.T @ Z)
            if robust:
                V = ZtZi @ ((Z * r[:, None] ** 2).T @ Z) @ ZtZi * N / (N - k)
            else:
                V = (r @ r) / (N - k) * ZtZi
            idx = list(range(k - p, k))
            bb = b[idx]
            W = float(bb @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ bb)
            if small:
                F = W / p
                rows.append((p, F, (p, N - k), sps.f.sf(F, p, N - k)))
                chis.append(F)
            else:
                rows.append((p, W, p, sps.chi2.sf(W, p)))
                chis.append(W)
        dfs.append(p)
        ps.append(rows[-1][3])
    title = ('Breusch–Godfrey LM test for autocorrelation' if kind == 'bg'
             else "Durbin's alternative test for autocorrelation")
    ip.txt('\n')
    _table(ip, title, rows, 'F' if small else 'chi2', ' ' * 24 + 'H0: no serial correlation')
    ip.set_r(matrices={}, macros={'lags': ' '.join(map(str, lags))},
             scalars={'N': float(f.N), 'k': float(len(f.active))})
    from . import expr as E
    key = 'F' if small else 'chi2'
    ip.r.matrices[key] = E.Matrix(np.array([chis]))
    ip.r.matrices['df'] = E.Matrix(np.array([dfs], dtype=float))
    ip.r.matrices['p'] = E.Matrix(np.array([ps]))


def estat_bgodfrey(ip, est, opts):
    _aux_lagtest(ip, est, opts, 'bg')


def estat_durbinalt(ip, est, opts):
    _aux_lagtest(ip, est, opts, 'da')


def estat_archlm(ip, est, opts):
    d = ip.data
    _need_ts(d)
    e, f = _resid_full(ip, est)
    e2 = e ** 2
    lags = _lag_list(opts)
    rows = []
    for p in lags:
        L = np.column_stack([_time_lag(ip, d, e2, j) for j in range(1, p + 1)])
        ok = ~np.isnan(e2) & ~np.isnan(L).any(axis=1)
        Y = e2[ok]
        Z = np.column_stack([L[ok], np.ones(int(ok.sum()))])
        N = len(Y)
        b, r = _ols(Y, Z)
        r2 = 1 - (r @ r) / np.sum((Y - Y.mean()) ** 2)
        lm = N * r2
        rows.append((p, lm, p, sps.chi2.sf(lm, p)))
    _table(ip, 'LM test for autoregressive conditional heteroskedasticity (ARCH)', rows, 'chi2',
           '         H0: no ARCH effects      vs.  H1: ARCH(p) disturbance')
    from . import expr as E
    ip.set_r(scalars={'N': float(f.N), 'k': float(len(f.active))})
    ip.r.matrices['arch'] = E.Matrix(np.array([[r_[1] for r_ in rows]]))
    ip.r.matrices['df'] = E.Matrix(np.array([[float(r_[2]) for r_ in rows]]))
    ip.r.matrices['p'] = E.Matrix(np.array([[r_[3] for r_ in rows]]))


# ================================================================ newey
@command('newey')
def cmd_newey(ip, cmd, rest, by):
    from .estim import prepare_linear, ols_core, make_ols_est, _store_rhs, wald_test, full_bV
    p = parse_command(rest)
    d = ip.data
    tvar = _need_ts(d)
    lagopt = p.opts.get('lag')
    if lagopt is None:
        raise StataError('option lag() required', 198)
    m = int(float(lagopt))
    toks = split_top(p.body)
    nocons = p.opts.has('noconstant', 4)
    yv, y, cols, mask, w, wtype = prepare_linear(ip, p, d, toks[1:], toks[0])
    fit = ols_core(ip, d, y, cols, mask, w, wtype, 'ols', None, nocons)
    fit.depvar = yv
    X = fit.Xfull[:, fit.active]
    e = fit.e
    n, k = X.shape
    t = d.cols[tvar][mask].astype(float)
    delta = (d.ts or {}).get('delta', 1) or 1
    pv = d.ts.get('panel')
    g = d.cols[pv][mask] if pv else np.zeros(n)
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    # pairs (s, t) with t - s = l periods, in the same panel
    pos = {}
    for i in range(n):
        pos[(g[i], t[i])] = i
    for lag in range(1, m + 1):
        wl = 1 - lag / (m + 1)
        G = np.zeros((k, k))
        for i in range(n):
            j = pos.get((g[i], t[i] - lag * delta))
            if j is not None:
                G += np.outer(Xe[i], Xe[j])
        S += wl * (G + G.T)
    XtXi = np.linalg.pinv(X.T @ X)
    V_act = XtXi @ S @ XtXi * n / (n - k)
    b, V = full_bV(len(fit.names), fit.active, fit.b[fit.active], V_act)
    est = make_ols_est(ip, fit, 'newey', p)
    est['V'] = V
    slopes = [j for j in fit.active if fit.info[j].kind != 'cons']
    F, q, pF = wald_test(b, V, slopes, n - k)
    est['vce'] = 'newey'
    est['scalars'].update({'F': F, 'lag': m, 'df_m': q})
    est['macros'].update({'cmd': 'newey', 'vcetype': 'Newey–West', 'title': 'Regression with Newey–West standard errors'})
    _store_rhs(est, toks[1:], cols, d)

    def replay(ip_):
        ip_.txt('\n')
        ip_.txt(f'{"Regression with Newey–West standard errors":<48}{"Number of obs":<17} = ')
        ip_.res(f'{comma_int(n):>10}\n')
        lab = f'F({q:3d}, {n - k:9d})'
        ip_.txt(f'{"Maximum lag = " + str(m):<48}{lab:<17} = ')
        ip_.res(f'{F:10.2f}\n')
        ip_.txt(f'{"":<48}{"Prob > F":<17} = ')
        ip_.res(f'{pF:10.4f}\n\n')
        coef_table(ip_, est, 't', robust='Newey–West')
    est['replay'] = replay
    ip.set_estimation(est)
    replay(ip)


# ================================================================ prais
@command('prais')
def cmd_prais(ip, cmd, rest, by):
    from .estim import prepare_linear, ols_core, full_bV, wald_test, _store_rhs, _anova_header, _predict_linear
    p = parse_command(rest)
    d = ip.data
    tvar = _need_ts(d)
    toks = split_top(p.body)
    nocons = p.opts.has('noconstant', 4)
    corc = p.opts.has('corc')
    twostep = p.opts.has('twostep', 3)
    rhot = (p.opts.get('rhotype') or 'regress').lower()
    robust = (p.opts.get('vce') or '').lower().startswith('r') or p.opts.has('robust', 1)
    yv, y, cols, mask, w, wtype = prepare_linear(ip, p, d, toks[1:], toks[0])
    fit0 = ols_core(ip, d, y, cols, mask, None, None, 'ols', None, nocons)
    X = fit0.Xfull[:, fit0.active]
    names_act = [fit0.names[j] for j in fit0.active]
    yy = fit0.y
    n, k = X.shape
    t = d.cols[tvar][mask].astype(float)
    order = np.argsort(t, kind='stable')
    X, yy, t = X[order], yy[order], t[order]
    delta = (d.ts or {}).get('delta', 1) or 1
    cont = np.r_[False, np.diff(t) == delta]   # previous observation is the previous period

    def rho_of(e):
        e1, e0 = e[1:][cont[1:]], e[:-1][cont[1:]]
        if rhot.startswith('tsc'):
            return float(e1 @ e0 / (e @ e))
        if rhot.startswith('dw'):
            dw = float(np.sum((e1 - e0) ** 2) / (e @ e))
            return 1 - dw / 2
        return float(e1 @ e0 / (e0 @ e0))

    def transform(rho):
        Xt = X.copy()
        yt = yy.copy()
        Xt[1:] = X[1:] - rho * X[:-1]
        yt[1:] = yy[1:] - rho * yy[:-1]
        # a gap starts a new spell: treat it like the first observation
        first = ~cont
        if corc:
            keep = ~first
            return Xt[keep], yt[keep]
        s = math.sqrt(max(1 - rho ** 2, 0))
        Xt[first] = X[first] * s
        yt[first] = yy[first] * s
        return Xt, yt

    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    e = yy - X @ b
    rho = 0.0
    hist = [0.0]
    for it in range(1, 101):
        rho_new = rho_of(e)
        hist.append(rho_new)
        Xt, yt = transform(rho_new)
        b = np.linalg.lstsq(Xt, yt, rcond=None)[0]
        e = yy - X @ b
        conv = abs(rho_new - rho) < 1e-6
        rho = rho_new
        if twostep or conv:
            break
    Xt, yt = transform(rho)
    N = len(yt)
    b = np.linalg.lstsq(Xt, yt, rcond=None)[0]
    u = yt - Xt @ b
    rss = float(u @ u)
    df_r = N - k
    s2 = rss / df_r
    XtXi = np.linalg.pinv(Xt.T @ Xt)
    if robust:
        V_act = XtXi @ ((Xt * u[:, None] ** 2).T @ Xt) @ XtXi * N / df_r
    else:
        V_act = s2 * XtXi
    tss = float(np.sum((yt - yt.mean()) ** 2)) if not nocons else float(yt @ yt)
    mss = tss - rss
    r2 = mss / tss if tss > 0 else np.nan
    r2a = 1 - (1 - r2) * (N - 1) / df_r
    b_full, V_full = full_bV(len(fit0.names), fit0.active, b, V_act)
    slopes = [j for j in fit0.active if fit0.info[j].kind != 'cons']
    if robust:
        F, q, pF = wald_test(b_full, V_full, slopes, df_r)
    else:
        q = len(slopes)
        F = (mss / q) / (rss / df_r) if q else np.nan
        pF = sps.f.sf(F, q, df_r) if q else np.nan
    eo = yy - X @ np.linalg.lstsq(X, yy, rcond=None)[0]
    dw0 = float(np.sum((eo[1:][cont[1:]] - eo[:-1][cont[1:]]) ** 2) / (eo @ eo))
    if corc:
        dw1 = float(np.sum(np.diff(u) ** 2) / (u @ u))
    else:
        dw1 = float(np.sum((u[1:][cont[1:]] - u[:-1][cont[1:]]) ** 2) / (u @ u))

    class _F:
        pass
    ff = _F()
    ff.N, ff.df_m, ff.df_r, ff.mss, ff.rss, ff.tss, ff.nocons = N, q, df_r, mss, rss, tss, nocons
    method = 'Cochrane–Orcutt' if corc else 'Prais–Winsten'
    kind = 'twostep' if twostep else 'iterated'
    est = {'names': fit0.names, 'b': b_full, 'V': V_full, 'colinfo': fit0.info, 'df_r': df_r, 'depvar': yv,
           'sample': mask, 'cmd': 'prais', 'stat': 't', 'vce': 'robust' if robust else 'ols',
           'scalars': {'N': N, 'df_m': q, 'df_r': df_r, 'F': F, 'r2': r2, 'r2_a': r2a, 'rmse': math.sqrt(s2),
                       'rss': rss, 'mss': mss, 'rho': rho, 'dw': dw1, 'dw_0': dw0},
           'macros': {'cmd': 'prais', 'depvar': yv, 'method': 'corc' if corc else 'prais',
                      'title': f'{method} AR(1) regression with {kind} estimates'}}

    def replay(ip_, show=False):
        if show and not p.opts.has('nolog'):
            ip_.txt('\n')
            for i, r_ in enumerate(hist):
                lab = f'Iteration {i}:'
                ip_.txt(f'{lab:<14}rho = ')
                ip_.res(f'{r_:.4f}\n')
        ip_.txt(f'\n{method} AR(1) regression with {kind} estimates\n\n')
        if robust:
            right_lines(ip_, ['Linear regression'], [('Number of obs', comma_int(N)), (f'F({q}, {df_r})', f'{F:.2f}'),
                                                       ('Prob > F', f'{pF:.4f}'), ('R-squared', f'{r2:.4f}'),
                                                       ('Root MSE', g_fmt(math.sqrt(s2), 7))])
            ip_.txt('\n')
        else:
            _anova_header(ip_, ff, F, pF, r2, r2a, math.sqrt(s2))
        coef_table(ip_, est, 't', robust='Semirobust' if robust else None,
                   extra_rows=[('rho', rho, '')])
        ip_.txt(f'Durbin–Watson statistic (original)    = {dw0:.6f}\n')
        ip_.txt(f'Durbin–Watson statistic (transformed) = {dw1:.6f}\n')
    est['replay'] = lambda ip_: replay(ip_, False)
    est['predict'] = lambda ip_, kind_, m_: _predict_linear(ip_, est, kind_)
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    replay(ip, True)


# ================================================================ rolling
@command('rolling')
def cmd_rolling(ip, cmd, rest, by, inner=None):
    from .cmds_prog import (_norm_explist, _expand_explist, _eval_list, _run_quiet, _subset, _dots, _mark,
                            _eclass_run)
    if inner is None:
        raise StataError('rolling requires a command after the colon', 198)
    p = parse_command(rest)
    d0 = ip.data
    tvar = _need_ts(d0)
    win = p.opts.get('window', 1)
    if not win:
        raise StataError('option window() required', 198)
    win = int(float(win))
    step = int(float(p.opts.get('stepsize') or 1))
    recursive = p.opts.has('recursive', 3)
    rrecursive = p.opts.has('rrecursive', 3)
    tv = d0.cols[tvar].astype(float)
    delta = (d0.ts or {}).get('delta', 1) or 1
    tmin, tmax = np.nanmin(tv), np.nanmax(tv)
    items = _norm_explist(p.body)
    eclass = _eclass_run(ip, inner)
    ip.txt(f'(running {inner.split()[0]} on estimation sample)\n')
    if not items:
        if not eclass:
            raise StataError('expression list required', 198)
        items = ['_b']
    pairs = _expand_explist(ip, items, '_stat')
    starts = []
    s = tmin
    while s + (win - 1) * delta <= tmax + 1e-9:
        starts.append(s)
        s += step * delta
    rows, marks, se = [], [], []
    try:
        for i, s in enumerate(starts, 1):
            e_ = s + (win - 1) * delta
            lo = tmin if recursive else s
            hi = tmax if rrecursive else e_
            idx = np.flatnonzero((tv >= lo - 1e-9) & (tv <= hi + 1e-9))
            ip.data = _subset(d0, idx)
            ok = _run_quiet(ip, inner)
            rows.append(_eval_list(ip, pairs) if ok else np.full(len(pairs), np.nan))
            marks.append(_mark(i, ok))
            se.append((lo, hi))
    finally:
        ip.data = d0
    ip.txt('\n')
    if not p.opts.has('nodots', 4):
        ip.txt(_dots(f'Rolling replications ({comma_int(len(starts))})', marks))
    from .data import Data
    nd = Data()
    nd.set_obs(len(starts))
    fmt = d0.formats.get(tvar)
    nd.add_var('start', np.array([a for a, _ in se]), 'float')
    nd.add_var('end', np.array([b_ for _, b_ in se]), 'float')
    if fmt:
        nd.formats['start'] = nd.formats['end'] = fmt
    R = np.array(rows, dtype=np.float32).astype(float) if rows else np.zeros((0, len(pairs)))
    for j, (nm, ex, _) in enumerate(pairs):
        nd.add_var(nm, R[:, j], 'float')
        nd.varlab[nm] = ex
    if p.opts.has('clear') or True:
        ip.data = nd
