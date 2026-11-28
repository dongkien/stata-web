"""Regression diagnostics and nonlinear tests.

predict after regress: stdp, stdf, cooksd, leverage (hat), rstandard, rstudent, dfbeta(var);
dfbeta; avplot, avplots, lvr2plot, rvpplot; testnl; nlcom; lrtest."""
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .design import build_design, coef_table
from .errors import StataError
from .fmt import g_fmt, comma_int, abbrev
from .interp import command, alias, canon_coef
from .syntax import parse_command, split_top, Options

REG_KINDS = {'stdp': 'S.E. of the prediction', 'stdf': 'S.E. of the forecast', 'cooksd': "Cook's D",
             'leverage': 'Leverage', 'hat': 'Leverage', 'rstandard': 'Standardized residuals',
             'rstudent': 'Studentized residuals', 'dfbeta': 'Dfbeta'}


def _xmat(ip, est):
    """Design matrix (all observations) for the active regressors of a regress fit."""
    d = ip.data
    f = est['fit']
    cols, _ = build_design(ip, d, est['rhs_tokens'], np.ones(d.n, dtype=bool), levels_from=est.get('levels'))
    cmap = {canon_coef(c.name): np.asarray(c.values, dtype=float) for c in cols}
    X = []
    for j in f.active:
        nm = est['names'][j]
        if f.info[j].kind == 'cons':
            X.append(np.ones(d.n))
        else:
            key = canon_coef(nm)
            if key not in cmap:
                raise StataError(f'{nm} not found', 111)
            X.append(cmap[key])
    X = np.column_stack(X)
    return X, ~np.isnan(X).any(axis=1)


def regress_predict(ip, est, kind, arg=None):
    from .estim import _predict_linear, depvar_values
    if est.get('cmd') != 'regress' or est.get('fit') is None:
        raise StataError(f'predict option {kind} not supported after {est.get("cmd")}', 198)
    f = est['fit']
    d = ip.data
    X, ok = _xmat(ip, est)
    Xs = f.Xfull[:, f.active]
    XtXi = np.linalg.pinv(Xs.T @ (Xs * f.wn[:, None]))
    xb = _predict_linear(ip, est, 'xb')
    s2 = f.s2
    smp = np.zeros(d.n, dtype=bool)
    smp[np.flatnonzero(est['sample'])] = True
    h = np.einsum('ij,jk,ik->i', np.nan_to_num(X), XtXi, np.nan_to_num(X))
    if f.wtype in ('aweight',) and f.wn is not None:
        wall = np.full(d.n, np.nan)
        wall[np.flatnonzero(f.mask)] = f.wn
        h = h * wall
    h = np.where(ok, h, np.nan)
    if kind == 'stdp':
        V = est['V'][np.ix_(f.active, f.active)]
        v = np.einsum('ij,jk,ik->i', np.nan_to_num(X), V, np.nan_to_num(X))
        return np.where(ok, np.sqrt(np.maximum(v, 0)), np.nan)
    if kind == 'stdf':
        V = est['V'][np.ix_(f.active, f.active)]
        v = np.einsum('ij,jk,ik->i', np.nan_to_num(X), V, np.nan_to_num(X))
        return np.where(ok, np.sqrt(np.maximum(v, 0) + s2), np.nan)
    if kind in ('leverage', 'hat'):
        return h
    _, y = depvar_values(ip, d, est['depvar'])
    e = y - xb
    k = len(f.active)
    df_r = f.df_r
    if kind == 'rstandard':
        return np.where(smp, e / np.sqrt(s2 * (1 - h)), np.nan)
    s_i2 = (f.rss - e ** 2 / (1 - h)) / (df_r - 1)
    if kind == 'rstudent':
        return np.where(smp, e / np.sqrt(s_i2 * (1 - h)), np.nan)
    if kind == 'cooksd':
        return np.where(smp, e ** 2 * h / (k * s2 * (1 - h) ** 2), np.nan)
    if kind == 'dfbeta':
        j = _coef_index(ip, est, arg)
        jj = f.active.index(j)
        A = np.nan_to_num(X) @ XtXi
        db = A[:, jj] * e / (1 - h)
        return np.where(smp, db / (np.sqrt(s_i2) * math.sqrt(XtXi[jj, jj])), np.nan)
    raise StataError(f'predict option {kind} not supported', 198)


def _coef_index(ip, est, name):
    if not name:
        raise StataError('dfbeta() requires a variable name', 198)
    key = ip.match_coef(name.strip(), est)
    if key is None:
        raise StataError(f'{name} not found in list of covariates', 111)
    return est['names'].index(key)


@command('dfbeta')
def cmd_dfbeta(ip, cmd, rest, by):
    est = ip.est
    if est is None or est.get('cmd') != 'regress':
        raise StataError('dfbeta only after regress', 321)
    p = parse_command(rest)
    f = est['fit']
    want = split_top(p.body)
    stub = p.opts.get('stub') or '_dfbeta_'
    idx = [j for j in f.active if f.info[j].kind != 'cons']
    if want:
        idx = [_coef_index(ip, est, w) for w in want]
    d = ip.data
    ip.txt('\nGenerating DFBETA variables ...\n\n')
    k = 0
    for j in idx:
        k += 1
        while d.has(f'{stub}{k}'):
            k += 1
        nm = f'{stub}{k}'
        vals = regress_predict(ip, est, 'dfbeta', est['names'][j])
        d.add_var(nm, vals, 'float')
        lab = canon_coef(est['names'][j])
        d.varlab[nm] = f'DFBETA {lab}'
        ip.txt(f'{nm:>13}: DFBETA {lab}\n')


# ---------------------------------------------------------------- diagnostic plots
def _plot_setup(ip, rest, what):
    est = ip.est
    if est is None or est.get('cmd') != 'regress' or est.get('fit') is None:
        raise StataError(f'{what} only after regress', 321)
    return est, parse_command(rest)


def _avdata(ip, est, j):
    """Added-variable data for coefficient j: residuals of y and x_j on the other regressors."""
    f = est['fit']
    Xs = f.Xfull[:, f.active]
    jj = f.active.index(j)
    others = np.delete(Xs, jj, axis=1)
    xj = Xs[:, jj]
    y = f.y

    def res(v):
        if others.shape[1] == 0:
            return v - v.mean()
        return v - others @ np.linalg.lstsq(others, v, rcond=None)[0]
    return res(xj), res(y)


def _avplot_one(ip, est, j, fig, ax):
    from .graphs import stata_color
    ex, ey = _avdata(ip, est, j)
    b = float(est['b'][j])
    se = math.sqrt(max(est['V'][j, j], 0))
    t = b / se if se > 0 else np.nan
    ax.scatter(ex, ey, s=10, color=stata_color('navy'))
    xs = np.array([ex.min(), ex.max()])
    ax.plot(xs, b * xs, color=stata_color('maroon'), lw=1.2)
    nm = canon_coef(est['names'][j])
    ax.set_xlabel(f'e( {nm} | X )', fontsize=9)
    ax.set_ylabel(f'e( {est["depvar"]} | X )', fontsize=9)
    ax.set_title(f'coef = {g_fmt(b, 9)}, se = {g_fmt(se, 9)}, t = {t:.2f}', fontsize=8.5, loc='left')


@command('avplot')
def cmd_avplot(ip, cmd, rest, by):
    from .graphs import Figure, apply_global_options, finish_graph
    est, p = _plot_setup(ip, rest, 'avplot')
    toks = split_top(p.body)
    if not toks:
        raise StataError('varname required', 100)
    j = _coef_index(ip, est, toks[0])
    fig = Figure(ip)
    _avplot_one(ip, est, j, fig, fig.ax)
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


@command('avplots')
def cmd_avplots(ip, cmd, rest, by):
    from .graphs import Figure, apply_global_options, finish_graph
    est, p = _plot_setup(ip, rest, 'avplots')
    f = est['fit']
    idx = [j for j in f.active if f.info[j].kind != 'cons']
    n = len(idx)
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    fig = Figure(ip, rows, cols, figsize=(10, 7))
    for k, j in enumerate(idx):
        ax = fig.axes[k]
        _avplot_one(ip, est, j, fig, ax)
        ax.title.set_fontsize(7)
    for ax in fig.axes[len(idx):]:
        ax.set_visible(False)
    fig.fig.tight_layout()
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


@command('lvr2plot')
def cmd_lvr2plot(ip, cmd, rest, by):
    from .graphs import Figure, apply_global_options, finish_graph, stata_color
    est, p = _plot_setup(ip, rest, 'lvr2plot')
    f = est['fit']
    h = regress_predict(ip, est, 'leverage')
    smp = np.asarray(est['sample'], dtype=bool)
    h = h[smp]
    e = f.e
    r2 = (e / math.sqrt(f.rss)) ** 2
    fig = Figure(ip)
    fig.ax.scatter(r2, h, s=10, color=stata_color('navy'))
    n, k = f.N, len(f.active)
    fig.ax.axhline(k / n, color='gray', lw=0.8)
    fig.ax.axvline(1 / n, color='gray', lw=0.8)
    fig.set_default_titles(xtitle='Normalized residual squared', ytitle='Leverage')
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


@command('rvpplot')
def cmd_rvpplot(ip, cmd, rest, by):
    from .graphs import Figure, apply_global_options, finish_graph, stata_color
    est, p = _plot_setup(ip, rest, 'rvpplot')
    toks = split_top(p.body)
    if not toks:
        raise StataError('varname required', 100)
    d = ip.data
    v = d.resolve(toks[0])
    f = est['fit']
    smp = np.asarray(est['sample'], dtype=bool)
    x = d.cols[v].astype(float)[smp]
    fig = Figure(ip)
    fig.ax.scatter(x, f.e, s=10, color=stata_color('navy'))
    fig.set_default_titles(xtitle=d.varlab.get(v) or v, ytitle='Residuals')
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


# ---------------------------------------------------------------- nonlinear combinations
def _eval_b(ip, expr, b):
    est = ip.est
    old = est['b']
    est['b'] = b
    try:
        v = ip.eval_scalar(expr)
    finally:
        est['b'] = old
    if isinstance(v, str):
        raise StataError('type mismatch', 109)
    return float(v)


def _gradient(ip, expr):
    est = ip.est
    b0 = np.asarray(est['b'], dtype=float)
    val = _eval_b(ip, expr, b0)
    g = np.zeros(len(b0))
    for j in range(len(b0)):
        if est['V'][j, j] <= 0 and b0[j] == 0:
            continue
        h = 1e-5 * max(abs(b0[j]), 1e-2)
        bp, bm = b0.copy(), b0.copy()
        bp[j] += h
        bm[j] -= h
        g[j] = (_eval_b(ip, expr, bp) - _eval_b(ip, expr, bm)) / (2 * h)
    return val, g


def _split_eqs(body):
    """'(a = b) (c = d)' or 'a = b' -> list of strings."""
    body = body.strip()
    parts = split_top(body)
    if parts and all(p.startswith('(') and p.endswith(')') for p in parts):
        return [p[1:-1].strip() for p in parts]
    return [body]


@command('testnl')
def cmd_testnl(ip, cmd, rest, by):
    est = ip.est
    if est is None:
        raise StataError('last estimates not found', 301)
    k = rest.find(',')
    body = rest if k < 0 or rest.count('(') else rest
    eqs = _split_eqs(body.split(',')[0] if not body.strip().startswith('(') else body)
    vals, G, shown = [], [], []
    for eq in eqs:
        if '=' not in eq:
            lhs, rhs_ = eq, '0'
        else:
            lhs, rhs_ = eq.split('=', 1)
        ex = f'({lhs.strip()}) - ({rhs_.strip()})'
        v, g = _gradient(ip, ex)
        vals.append(v)
        G.append(g)
        shown.append(f'{lhs.strip()} = {rhs_.strip()}')
    R = np.array(vals)
    G = np.array(G)
    V = np.asarray(est['V'], dtype=float)
    M = G @ V @ G.T
    q = len(vals)
    W = float(R @ np.linalg.pinv(M) @ R)
    ip.txt('\n')
    for i, s in enumerate(shown, 1):
        ip.txt(f'  ({i})  {s}\n')
    ip.txt('\n')
    df_r = est.get('df_r')
    stat = est.get('stat', 'z')
    if stat == 't' and df_r and est.get('cmd') not in ('regress',) and False:
        pass
    if stat == 't' and df_r and est.get('cmd') in ('__F__',):
        F = W / q
        pv = sps.f.sf(F, q, df_r)
        ip.txt(f'{"F(" + str(q) + ", " + str(df_r) + ")":>22} = {F:11.2f}\n')
        ip.txt(f'{"Prob > F":>22} = {pv:11.4f}\n')
        ip.set_r(scalars={'F': F, 'df': q, 'df_r': df_r, 'p': pv})
        return
    pv = sps.chi2.sf(W, q)
    ip.txt(f'{"chi2(" + str(q) + ")":>22} = ')
    ip.res(f'{W:11.2f}\n')
    ip.txt(f'{"Prob > chi2":>22} = ')
    ip.res(f'{pv:13.4f}\n')
    ip.set_r(scalars={'p': pv, 'chi2': W, 'df': q},
             matrices={'G': E.Matrix(G), 'R': E.Matrix(R.reshape(-1, 1))})


@command('nlcom')
def cmd_nlcom(ip, cmd, rest, by):
    est = ip.est
    if est is None:
        raise StataError('last estimates not found', 301)
    k_ = rest.find(',')
    opts = Options('')
    body = rest
    # options after a top-level comma
    from .syntax import find_top
    kc = find_top(rest, ',')
    if kc >= 0:
        opts = Options(rest[kc + 1:])
        body = rest[:kc]
    items = []
    parts = split_top(body.strip())
    if parts and all(p.startswith('(') and p.endswith(')') for p in parts):
        raw = [p[1:-1].strip() for p in parts]
    else:
        raw = [body.strip()]
    for i, r in enumerate(raw, 1):
        m = re.match(r'^([A-Za-z_]\w*)\s*:\s*(.+)$', r, re.S)
        if m and not r.startswith('_b['):
            items.append((m.group(1), m.group(2).strip()))
        else:
            items.append((f'_nl_{i}', r))
    vals, G = [], []
    for nm, ex in items:
        v, g = _gradient(ip, ex)
        vals.append(v)
        G.append(g)
    G = np.array(G)
    V = G @ np.asarray(est['V'], dtype=float) @ G.T
    lev = float(opts.get('level') or ip.globals.get('S_level', 95))
    ip.txt('\n')
    for nm, ex in items:
        ip.txt(f'{abbrev(nm, 12):>12}: {ex}\n')
    ip.txt('\n')
    res = {'names': [nm for nm, _ in items], 'b': np.array(vals), 'V': V, 'colinfo': None,
           'df_r': None, 'depvar': est.get('depvar', '')}
    coef_table(ip, res, 'z', level=lev)
    ip.set_r(matrices={'b': E.Matrix(np.array(vals).reshape(1, -1), ['r1'], res['names']),
                       'V': E.Matrix(V, res['names'], res['names'])})
    if opts.has('post'):
        new = dict(res)
        new.update({'cmd': 'nlcom', 'stat': 'z', 'sample': est.get('sample'), 'vce': 'delta',
                    'scalars': {'N': est.get('scalars', {}).get('N', np.nan)}, 'macros': {'cmd': 'nlcom'}})
        new['replay'] = lambda ip_: coef_table(ip_, new, 'z')
        ip.set_estimation(new)


# ---------------------------------------------------------------- lrtest
def _stored_or_current(ip, name):
    if name in ('.', ''):
        if ip.est is None:
            raise StataError('last estimates not found', 301)
        return ip.est, '.'
    if name not in ip.stored:
        raise StataError(f'estimation result {name} not found', 111)
    return ip.stored[name], name


def _ll_k(est):
    sc = est.get('e_scalars') or est.get('scalars') or {}
    ll = sc.get('ll')
    if ll is None or ll != ll:
        raise StataError(f'{est.get("_name", ".")} does not contain a log likelihood', 498)
    V = np.asarray(est['V'], dtype=float)
    k = sc.get('rank')
    if k is None or k != k:
        k = int(np.linalg.matrix_rank(V)) if V.size else 0
        if est.get('cmd') == 'tobit' or est.get('cmd') == 'nbreg':
            pass
    return float(ll), int(k), int(sc.get('N', 0))


@command('lrtest')
def cmd_lrtest(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        raise StataError('lrtest requires at least one model name', 198)
    a = toks[0]
    bname = toks[1] if len(toks) > 1 else '.'
    ea, na = _stored_or_current(ip, a)
    eb, nb = _stored_or_current(ip, bname)
    lla, ka, Na = _ll_k(ea)
    llb, kb, Nb = _ll_k(eb)
    if Na != Nb and not p.opts.has('force'):
        raise StataError('observations differ: ' + f'{Na} vs. {Nb}', 498)
    # the model with more parameters is the unrestricted one
    if kb > ka or (kb == ka and llb > lla):
        (lla, ka, na), (llb, kb, nb) = (llb, kb, nb), (lla, ka, na)
    df = ka - kb
    lr = 2 * (lla - llb)
    pv = sps.chi2.sf(lr, df) if df > 0 else np.nan
    ip.txt('\nLikelihood-ratio test\n')
    ip.txt(f'Assumption: {nb} nested within {na}\n\n')
    ip.txt(f' LR chi2({df}) = ')
    ip.res(f'{lr:6.2f}\n')
    ip.txt('Prob > chi2 = ')
    ip.res(f'{pv:6.4f}\n')
    ip.set_r(scalars={'p': pv, 'chi2': lr, 'df': df})
