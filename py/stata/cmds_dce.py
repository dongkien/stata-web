"""Discrete choice experiments: clogit, cmset, cmclogit, wtp (Hole), genfact/dcreate/blockdes/evaldes (Hole).

clogit follows clogit.ado (Stata 19): starting values are the slopes of `logit y x` (20 iterations),
iteration 0 is the conditional likelihood at those values, groups with all-positive or all-negative
outcomes are dropped, regressors with no within-group variance are omitted, vce(robust) clusters on
the group variable. cmclogit builds alternative-specific constants and case-specific variables
interacted with the alternatives, then fits the same conditional likelihood.
"""
import math

import numpy as np
from scipy import stats as sps

from . import expr as E
from .design import coef_table, right_lines_compact, Col
from .errors import StataError
from .estim import (prepare_linear, assemble, detect_omitted, full_bV, wald_test, parse_vce, cluster_ids,
                    sandwich, _store_rhs)
from .fmt import g_fmt, comma_int, abbrev
from .interp import command, alias
from .syntax import parse_command, split_top
from .models import _newton, _print_log, _robust_label, _eform_head, _finish_predict

alias('clogit', 'clog', 'clogi')


# ================================================================ conditional likelihood
class _Groups:
    """Observations sorted by group; start index of each group (contiguous after sorting)."""

    def __init__(self, gvals):
        self.order = np.argsort(gvals, kind='stable')
        gs = gvals[self.order]
        brk = np.r_[True, gs[1:] != gs[:-1]] if len(gs) else np.zeros(0, bool)
        self.starts = np.flatnonzero(brk)
        self.size = np.diff(np.r_[self.starts, len(gs)])
        self.gidx = np.cumsum(brk) - 1          # group number of each sorted obs
        self.G = len(self.starts)


def _gsum(a, grp):
    return np.add.reduceat(a, grp.starts, axis=0) if len(a) else a


def _cl_fun(X, y, grp):
    """Conditional logit ll, gradient, Hessian. X, y are sorted by group. Groups with one positive
    outcome use the closed form; groups with several use the recursion of Gail, Lubin and Rubinstein."""
    npos = _gsum(y, grp)
    single = npos == 1
    k = X.shape[1]
    obs_single = single[grp.gidx]
    multi = np.flatnonzero(~single)

    def fun(b):
        xb = X @ b
        ll = 0.0
        g = np.zeros(k)
        H = np.zeros((k, k))
        S = np.zeros_like(X)            # per-observation scores (for robust VCE)
        if obs_single.any():
            m = xb.copy()
            gmax = np.maximum.reduceat(m, grp.starts)
            e = np.exp(m - gmax[grp.gidx])
            den = _gsum(e, grp)
            p = e / den[grp.gidx]
            p = np.where(obs_single, p, 0.0)
            ys = np.where(obs_single, y, 0.0)
            ll += float(np.sum(ys * xb) - np.sum((gmax + np.log(den))[single]))
            xbar = _gsum(X * p[:, None], grp)                      # G x k
            r = ys - p
            sc = X * r[:, None]
            S += np.where(obs_single[:, None], sc, 0.0)
            g += sc.sum(axis=0)
            Xw = X * np.sqrt(p)[:, None]
            H -= Xw.T @ Xw - (xbar[single].T @ xbar[single])
        for gi in multi:
            s, n = grp.starts[gi], grp.size[gi]
            Xg, yg, eg = X[s:s + n], y[s:s + n], xb[s:s + n]
            kk = int(round(npos[gi]))
            lg, gg, Hg, sg = _cl_group(Xg, yg, eg, kk)
            ll += lg
            g += gg
            H += Hg
            S[s:s + n] = sg
        return ll, g, H, S
    return fun


def _cl_group(Xg, yg, eg, kk):
    """One group with kk positive outcomes: log of exp(sum x_pos b) / sum over subsets of size kk."""
    n, k = Xg.shape
    c = eg.max()
    w = np.exp(eg - c)
    # B[j] = sum over subsets of size j of prod w; with first and second derivatives
    B = np.zeros(kk + 1)
    dB = np.zeros((kk + 1, k))
    d2B = np.zeros((kk + 1, k, k))
    B[0] = 1.0
    for i in range(n):
        xi = Xg[i]
        for j in range(min(i + 1, kk), 0, -1):
            nb = B[j - 1] * w[i]
            ndb = (dB[j - 1] + B[j - 1] * xi) * w[i]
            nd2 = (d2B[j - 1] + np.outer(dB[j - 1], xi) + np.outer(xi, dB[j - 1])
                   + B[j - 1] * np.outer(xi, xi)) * w[i]
            B[j] += nb
            dB[j] += ndb
            d2B[j] += nd2
    pos = yg > 0
    xs = Xg[pos].sum(axis=0)
    ll = float(eg[pos].sum() - kk * c - math.log(B[kk]))
    m = dB[kk] / B[kk]
    g = xs - m
    H = -(d2B[kk] / B[kk] - np.outer(m, m))
    # score per observation for the robust VCE: x_i (y_i - Pr(i among the positives))
    pr = np.zeros(n)
    for i in range(n):
        # Pr(i chosen) = w_i * B_{-i}[kk-1] / B[kk]
        Bm = np.zeros(kk + 1)
        Bm[0] = 1.0
        for t in range(n):
            if t == i:
                continue
            for j in range(kk, 0, -1):
                Bm[j] += Bm[j - 1] * w[t]
        pr[i] = w[i] * Bm[kk - 1] / B[kk]
    S = Xg * (yg - pr)[:, None]
    return ll, g, H, S


def _logit_start(X, y, iters=20):
    """Slopes of `logit y X` (with a constant), as clogit.ado uses for initial values."""
    n, k = X.shape
    Z = np.column_stack([X, np.ones(n)])
    b = np.zeros(k + 1)
    ybar = y.mean()
    if 0 < ybar < 1:
        b[-1] = math.log(ybar / (1 - ybar))
    ll_old = None
    for _ in range(iters):
        xb = Z @ b
        p = 1 / (1 + np.exp(-xb))
        ll = float(np.sum(y * xb - np.logaddexp(0, xb)))
        g = Z.T @ (y - p)
        H = -(Z * (p * (1 - p))[:, None]).T @ Z
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None
        b = b - step
        if ll_old is not None and abs(ll - ll_old) < 1e-10 * (abs(ll_old) + 1):
            break
        ll_old = ll
    if not np.all(np.isfinite(b)):
        return None
    return b[:k]


def _fit_cl(X, y, grp, b0, maxit=300):
    fun = _cl_fun(X, y, grp)
    th, ll, H, lls = _newton(lambda b: fun(b)[:3], b0, maxit)
    S = fun(th)[3]
    return th, ll, H, lls, S


def _drop_notes(ip, ndrop_g, ndrop_o, word='group', reason='omitted because of all positive or\n      all negative outcomes.'):
    if ndrop_g:
        ip.txt(f'note: {comma_int(ndrop_g)} {word}{"s" if ndrop_g != 1 else ""} ({comma_int(ndrop_o)} obs) '
               f'{reason}\n')


# ================================================================ clogit
@command('clogit')
def cmd_clogit(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        raise StataError('varlist required', 100)
    gv = p.opts.get('group', 2) or p.opts.get('strata', 2)
    if not gv:
        raise StataError('option group() required', 198)
    d = ip.data
    gv = d.resolve(gv.strip())
    yv, y, cols, mask, w, wtype = prepare_linear(ip, p, d, toks[1:], toks[0])
    if w is not None:
        raise StataError('weights not supported in this version of clogit', 101)
    gcol = d.cols[gv]
    mask &= (gcol != '') if d.isstr(gv) else ~np.isnan(np.asarray(gcol, float))
    vce, clv = parse_vce(p.opts)
    if clv:
        cv = d.resolve(clv)
        mask &= (d.cols[cv] != '') if d.isstr(cv) else ~np.isnan(d.cols[cv])
    res = _clogit_core(ip, p, d, yv, y, cols, mask, gv, toks, vce, clv)
    if res is None:
        return


def _codes(d, v, mask):
    col = d.cols[v]
    if d.isstr(v):
        _, inv = np.unique(np.asarray(col)[mask], return_inverse=True)
        return inv.astype(float)
    return np.asarray(col, float)[mask]


def _clogit_core(ip, p, d, yv, y, cols, mask, gv, toks, vce, clv):
    idx_all = np.flatnonzero(mask)
    gvals = _codes(d, gv, mask)
    yy = (y[mask] != 0).astype(float)
    # drop groups with all positive or all negative outcomes
    grp0 = _Groups(gvals)
    npos = _gsum(yy[grp0.order], grp0)
    bad = (npos == 0) | (npos == grp0.size)
    if bad.all():
        raise StataError('outcome does not vary in any group', 2000)
    ndrop_g = int(bad.sum())
    ndrop_o = int(grp0.size[bad].sum())
    keep_sorted = ~bad[grp0.gidx]
    keep = np.zeros(len(yy), bool)
    keep[grp0.order[keep_sorted]] = True
    mask = mask.copy()
    mask[idx_all[~keep]] = False
    _drop_notes(ip, ndrop_g, ndrop_o)
    Xall, names, info = assemble(cols, mask, cons=False)
    yy = yy[keep]
    gvals = gvals[keep]
    grp = _Groups(gvals)
    Xs = Xall[grp.order]
    # no within-group variance -> omitted
    if Xs.shape[1]:
        xm = _gsum(Xs, grp) / grp.size[:, None]
        Xd = Xs - xm[grp.gidx]
    else:
        Xd = Xs
    for j, c in enumerate(info):
        if c.base or c.omitted:
            continue
        if not np.any(np.abs(Xd[:, j]) > 1e-12 * max(1.0, float(np.max(np.abs(Xs[:, j]))) if len(Xs) else 1.0)):
            c.omitted = True
            ip.txt(f'note: {c.name} omitted because of no within-group variance.\n')
            c.name = 'o.' + c.name if c.kind != 'factor' else c.name
    active = detect_omitted(Xall, info, cons=False, Xcheck=Xd[np.argsort(grp.order)] if len(Xd) else Xd)
    names = [c.name for c in info]
    X = Xs[:, active]
    ys = yy[grp.order]
    n, k = X.shape
    p_opts = p.opts
    # starting values
    b0 = None
    fr = p_opts.get('from')
    if fr:
        M = ip.matrices.get(fr.split(',')[0].strip())
        if M is not None:
            b0 = np.asarray(M.a, float).ravel()[:k]
    if b0 is None:
        b0 = _logit_start(X, ys) if k else np.zeros(0)
        if b0 is None:
            b0 = np.zeros(k)
        else:
            fun0 = _cl_fun(X, ys, grp)
            if not np.isfinite(fun0(b0)[0]) or abs(fun0(b0)[0]) > 1e50:
                b0 = np.zeros(k)
    ll0 = float(-np.sum(np.log([math.comb(int(s), int(c)) for s, c in zip(grp.size, _gsum(ys, grp))])))
    if k:
        th, ll, H, lls, S = _fit_cl(X, ys, grp, b0)
        Vinv = np.linalg.inv(-H)
    else:
        th, ll, H, lls, S, Vinv = np.zeros(0), ll0, np.zeros((0, 0)), [ll0], np.zeros((n, 0)), np.zeros((0, 0))
    G = None
    cname = None
    if vce == 'cluster':
        cid, cname = cluster_ids(d, clv, mask)
        cid_s = cid[grp.order]
        G = int(cid_s.max()) + 1
        Vact = sandwich(None, S, Vinv, cid_s) * G / (G - 1)
    elif vce == 'robust':
        Gn = grp.G
        Vact = sandwich(None, S, Vinv, grp.gidx) * Gn / (Gn - 1)
    else:
        Vact = Vinv
    b, V = full_bV(len(names), active, th, Vact)
    kk = len(active)
    if vce == 'ols':
        stat = 2 * (ll - ll0)
        statlab = f'LR chi2({kk})'
        pv = sps.chi2.sf(stat, kk) if kk else np.nan
    else:
        stat, _, pv = wald_test(b, V, active)
        statlab = f'Wald chi2({kk})'
    r2p = 1 - ll / ll0 if ll0 else np.nan
    eqn = 'eq1' if False else None
    est = {'names': names, 'b': b, 'V': V, 'colinfo': info, 'df_r': None, 'depvar': yv, 'sample': mask,
           'cmd': 'clogit', 'stat': 'z', 'vce': vce, 'nomargins': True,
           'scalars': {'N': n, 'll': ll, 'll_0': ll0, 'chi2': stat, 'r2_p': r2p, 'df_m': kk, 'p': pv,
                       'k': len(names), 'rank': kk, 'N_drop': ndrop_o, 'N_group_drop': ndrop_g,
                       'converged': 1, 'k_eq': 1},
           'macros': {'cmd': 'clogit', 'depvar': yv, 'group': gv, 'title': 'Conditional (fixed-effects) logistic regression',
                      'vce': 'oim' if vce == 'ols' else vce, 'chi2type': 'LR' if vce == 'ols' else 'Wald',
                      'predict': 'clogit_p'}}
    if vce == 'robust':
        est['macros']['vcetype'] = 'Robust'
    if G:
        est['scalars']['N_clust'] = G
        est['macros']['clustvar'] = cname
        est['macros']['vcetype'] = 'Robust'
    pseudo = vce != 'ols'
    orr = p_opts.has('or')
    if vce == 'cluster':
        note = f'(Std. err. adjusted for {comma_int(G)} clusters in {cname})'
    elif vce == 'robust':
        note = f'(Std. err. adjusted for clustering on {gv})'
    else:
        note = None
    rob = 'Robust' if vce != 'ols' else None
    title = 'Conditional (fixed-effects) logistic regression'

    def replay(ip_, show_iter=False):
        if show_iter and not (p_opts.has('nolog') or ip_.quiet):
            _print_log(ip_, lls, pseudo=pseudo)
        else:
            ip_.txt('\n')
        word = 'Log pseudolikelihood' if pseudo else 'Log likelihood'
        right_lines_compact(ip_, [title, '', '', f'{word} = {g_fmt(ll, 10)}'],
                            [('Number of obs', comma_int(n)), (statlab, f'{stat:.2f}'),
                             ('Prob > chi2', f'{pv:.4f}'), ('Pseudo R2', f'{r2p:.4f}')])
        ip_.txt('\n')
        if note:
            ip_.txt(f'{note:>78}\n')
        coef_table(ip_, est, 'z', robust=rob, eform=orr,
                   colhead=('Odds ratio' + ('   std. err.' if rob else '   Std. err.')) if orr else None)

    def predict(ip_, kind, m_):
        from .estim import _predict_linear
        xb = _predict_linear(ip_, est, 'xb')
        if kind in ('xb',):
            return xb
        if kind == 'pu0':
            return 1 / (1 + np.exp(-xb))
        if kind == 'stdp':
            return _stdp(ip_, est)
        if kind in (None, '', 'pc1'):
            dd = ip_.data
            gcol = _codes(dd, gv, np.ones(dd.n, bool))
            ok = ~np.isnan(xb) & ~np.isnan(gcol)
            out = np.full(dd.n, np.nan)
            if ok.any():
                gg = _Groups(gcol[ok])
                xs = xb[ok][gg.order]
                gmax = np.maximum.reduceat(xs, gg.starts)
                e = np.exp(xs - gmax[gg.gidx])
                pr = e / _gsum(e, gg)[gg.gidx]
                tmp = np.empty_like(pr)
                tmp[gg.order] = pr
                out[np.flatnonzero(ok)] = tmp
            return out
        raise StataError(f'option {kind} not allowed', 198)
    est['replay'] = lambda ip_: replay(ip_, False)
    est['predict'] = predict
    est['predict_default_note'] = '(option pc1 assumed; probability of success given one success within group)'
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    replay(ip, True)
    return est


# ================================================================ cmset / cmclogit
def _cm_get(d):
    ch = d.chars.get('_dta', {})
    if not ch.get('_cm_caseid'):
        return None
    return ch.get('_cm_caseid'), ch.get('_cm_altvar') or None, ch.get('_cm_panel') or None, ch.get('_cm_time') or None


@command('cmset')
def cmd_cmset(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    body = p.body.strip()
    ch = d.chars.setdefault('_dta', {})
    if body == 'clear' or p.opts.has('clear'):
        for k in ('_cm_caseid', '_cm_altvar', '_cm_panel', '_cm_time'):
            ch.pop(k, None)
        return
    if not body:
        cm = _cm_get(d)
        if not cm:
            raise StataError('data not cmset; use cmset to set your data', 459)
        toks = [x for x in cm[:2] if x]
    else:
        toks = d.expand_varlist(body.split())
    noalt = p.opts.has('noalternatives', 5)
    panel = time = None
    if len(toks) == 3:
        panel, time, alt = toks
        # case = panel x time
        pv = np.asarray(d.cols[panel], float)
        tv = np.asarray(d.cols[time], float)
        cid = '_caseid'
        key = np.round(pv * 1e6 + tv)
        _, inv = np.unique(key, return_inverse=True)
        vals = inv.astype(float) + 1
        vals[np.isnan(pv) | np.isnan(tv)] = np.nan
        d.add_var(cid, vals, 'long') if cid not in d.cols else d.cols.__setitem__(cid, vals)
        case = cid
    elif len(toks) == 2:
        case, alt = toks
    elif len(toks) == 1 and noalt:
        case, alt = toks[0], None
    else:
        raise StataError('too few variables specified' if len(toks) < 2 else 'too many variables specified',
                         102 if len(toks) < 2 else 103)
    if alt and not d.isstr(alt):
        cv = np.asarray(d.cols[case], float)
        av = np.asarray(d.cols[alt], float)
        ok = ~np.isnan(cv) & ~np.isnan(av)
        pairs = np.column_stack([cv[ok], av[ok]])
        if len(np.unique(pairs, axis=0)) < len(pairs):
            raise StataError(f'alternatives variable {alt} has repeated values within case ID {case}', 459)
    ch['_cm_caseid'] = case
    ch['_cm_altvar'] = alt or ''
    ch['_cm_panel'] = panel or ''
    ch['_cm_time'] = time or ''
    ip.txt('\n')
    if panel:
        ip.txt(f'{"Panel data:":>22} Panels {panel} and time {time}\n')
    ip.txt(f'{"Case ID variable:":>22} ')
    ip.res(f'{case}\n')
    ip.txt('Alternatives variable: ')
    ip.res(f'{alt if alt else "<none>"}\n')


def _wrap_note(ip, text, width=77):
    words = text.split(' ')
    line = ''
    first = True
    for w_ in words:
        cand = (line + ' ' + w_) if line else w_
        if len(cand) > width and line:
            ip.txt(line + '\n')
            line = '      ' + w_
            first = False
        else:
            line = cand
    if line:
        ip.txt(line + '\n')


@command('cmclogit', 'asclogit')
def cmd_cmclogit(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    o = p.opts
    toks = split_top(p.body)
    if not toks:
        raise StataError('varlist required', 100)
    if cmd == 'asclogit':
        case = o.get('case', 4)
        alt = o.get('alternatives', 3)
        if not case or not alt:
            raise StataError('options case() and alternatives() required', 198)
        case, alt = d.resolve(case.strip()), d.resolve(alt.strip())
    else:
        cm = _cm_get(d)
        if not cm:
            raise StataError('data not cmset; use cmset to set your data', 459)
        case, alt = cm[0], cm[1]
        if not alt:
            raise StataError('alternatives variable required; cmset your data with an alternatives variable', 459)
    casevars = d.expand_varlist(o.get('casevars', 5).split()) if o.get('casevars', 5) else []
    cons = not o.has('noconstant', 4)
    yv, y, cols, mask, w, wtype = prepare_linear(ip, p, d, toks[1:], toks[0])
    if w is not None:
        raise StataError('weights not supported in this version of cmclogit', 101)
    cv = _codes(d, case, np.ones(d.n, bool))
    av_raw = d.cols[alt]
    astr = d.isstr(alt)
    if astr:
        alts_all, av = np.unique(np.asarray(av_raw), return_inverse=True)
        av = av.astype(float)
    else:
        av = np.asarray(av_raw, float)
    mask &= ~np.isnan(cv) & ~np.isnan(av)
    for v in casevars:
        mask &= ~np.isnan(np.asarray(d.cols[v], float))
    vce, clv = parse_vce(o)
    if clv:
        cvv = d.resolve(clv)
        mask &= (d.cols[cvv] != '') if d.isstr(cvv) else ~np.isnan(d.cols[cvv])
    # casewise deletion: a case with any excluded observation is dropped entirely
    if not o.has('altwise'):
        inc = ~np.isnan(cv)
        bad_cases = np.unique(cv[inc & ~mask & ip.mark(p)]) if False else np.unique(cv[inc & ~mask])
        touse0 = ip.mark(p) & inc
        bad_cases = np.unique(cv[touse0 & ~mask])
        if len(bad_cases):
            mask &= ~np.isin(cv, bad_cases)
    # cases without exactly one positive outcome
    idx = np.flatnonzero(mask)
    grp0 = _Groups(cv[mask])
    yy0 = (y[mask] != 0).astype(float)
    npos = _gsum(yy0[grp0.order], grp0)
    nopos = npos == 0
    multi = npos > 1
    for flag, why in ((nopos, 'no positive outcome per case'), (multi, 'multiple positive outcomes per case')):
        if flag.any():
            nc = int(flag.sum())
            nob = int(grp0.size[flag].sum())
            ip.txt(f'note: {nc} case{"s" if nc != 1 else ""} ({comma_int(nob)} obs) dropped due to {why}.\n')
    badg = nopos | multi
    keep = np.ones(len(idx), bool)
    keep[grp0.order[badg[grp0.gidx]]] = False
    mask[idx[~keep]] = False
    # alternatives present in the estimation sample
    altvals = np.unique(av[mask])
    J = len(altvals)
    if J < 2:
        raise StataError('at least two alternatives are required', 2000)
    if astr:
        altlabs = [str(alts_all[int(a)]) for a in altvals]
    else:
        vl = d.vallab.get(alt) if hasattr(d, 'vallab') else None
        lab = ip.data.labels.get(vl, {}) if (vl and hasattr(ip.data, 'labels')) else {}
        altlabs = [lab.get(a, g_fmt(a)) if lab else g_fmt(a) for a in altvals]
    ai = np.searchsorted(altvals, av[mask])
    ym = (y[mask] != 0)
    freq = np.bincount(ai[ym], minlength=J)
    bo = o.get('basealternative', 4)
    if bo:
        bo = bo.strip()
        base = None
        for j, (a, lb) in enumerate(zip(altvals, altlabs)):
            if lb == bo or g_fmt(a) == bo:
                base = j
        if base is None:
            raise StataError(f'basealternative({bo}) not found', 198)
    else:
        base = int(np.argmax(np.bincount(ai, minlength=J)))   # most frequent alternative in the data
    # within-case variability notes for alternative-specific variables
    Xa, namesa, infoa = assemble(cols, mask, cons=False)
    gm = _Groups(cv[mask])
    for j, c in enumerate(infoa):
        xs = Xa[gm.order, j]
        mx = np.maximum.reduceat(xs, gm.starts)
        mn = np.minimum.reduceat(xs, gm.starts)
        nconst = int(np.sum(mx == mn))
        if 0 < nconst < gm.G:
            _wrap_note(ip, f'note: variable {c.name} has {nconst} case{"s" if nconst != 1 else ""} that '
                       f'{"are" if nconst != 1 else "is"} not alternative-specific; there is no within-case variability.')
        elif nconst == gm.G:
            c.omitted = True
            ip.txt(f'note: variable {c.name} omitted because it has no within-case variability.\n')
    # full design: alternative-specific vars, then for each non-base alternative casevars and _cons
    blocks = [np.compress([not c.omitted for c in infoa], Xa, axis=1)]
    names = [f'{alt}:{c.name}' for c in infoa if not c.omitted]
    eq_items = [(alt, [c.name for c in infoa if not c.omitted])]
    others = [j for j in range(J) if j != base]
    for j in range(J):
        if j == base:
            eq_items.append((altlabs[j], None))
            continue
        dj = (ai == j).astype(float)
        cols_j, nm_j = [], []
        for v in casevars:
            cols_j.append(np.asarray(d.cols[v], float)[mask] * dj)
            nm_j.append(v)
        if cons:
            cols_j.append(dj)
            nm_j.append('_cons')
        if cols_j:
            blocks.append(np.column_stack(cols_j))
            names += [f'{altlabs[j]}:{x}' for x in nm_j]
        eq_items.append((altlabs[j], nm_j))
    X = np.column_stack(blocks)
    n, k = X.shape
    cvm = cv[mask]
    grp = _Groups(cvm)
    Xs = X[grp.order]
    ys = ym.astype(float)[grp.order]
    b0 = _logit_start(Xs, ys)
    fun0 = _cl_fun(Xs, ys, grp)
    if b0 is None or not np.isfinite(fun0(b0)[0]):
        b0 = np.zeros(k)
    th, ll, H, lls, S = _fit_cl(Xs, ys, grp, b0)
    Vinv = np.linalg.inv(-H)
    G = None
    cname = None
    if vce == 'cluster':
        cid, cname = cluster_ids(d, clv, mask)
        cid_s = cid[grp.order]
        G = int(cid_s.max()) + 1
        V = sandwich(None, S, Vinv, cid_s) * G / (G - 1)
    elif vce == 'robust':
        V = sandwich(None, S, Vinv, grp.gidx) * grp.G / (grp.G - 1)
    else:
        V = Vinv
    slopes = [i for i, nm in enumerate(names) if not nm.endswith(':_cons')]
    stat, _, pv = wald_test(th, V, slopes)
    df = len(slopes)
    sizes = grp.size
    info = []
    for nm in names:
        eq, vn = nm.split(':', 1)
        info.append(Col(name=vn, values=None, term=None, group=None, level=None,
                        kind='cons' if vn == '_cons' else 'var', vars=[vn]))
    est = {'names': names, 'b': th.copy(), 'V': V, 'colinfo': info, 'df_r': None, 'depvar': yv, 'sample': mask,
           'cmd': 'cmclogit', 'stat': 'z', 'vce': vce, 'nomargins': True,
           'scalars': {'N': n, 'N_case': grp.G, 'N_ic': grp.G, 'll': ll, 'chi2': stat, 'p': pv, 'df_m': df,
                       'k': k, 'rank': k, 'k_alt': J, 'alt_min': int(sizes.min()), 'alt_avg': float(sizes.mean()),
                       'alt_max': int(sizes.max()), 'i_base': base + 1, 'const': int(cons),
                       'k_indvars': len(eq_items[0][1]), 'k_casevars': len(casevars), 'converged': 1},
           'macros': {'cmd': 'cmclogit', 'depvar': yv, 'caseid': case, 'altvar': alt,
                      'title': 'Conditional logit choice model', 'chi2type': 'Wald',
                      'vce': 'oim' if vce == 'ols' else vce, 'alteqs': ' '.join(altlabs),
                      **{f'alt{j + 1}': altlabs[j] for j in range(J)}},
           'matrices': {'altvals': E.Matrix(altvals.reshape(1, -1).astype(float), ['r1'],
                                            [f'c{j + 1}' for j in range(J)]),
                        'altfreq': E.Matrix(freq.reshape(1, -1).astype(float), ['r1'],
                                            [f'c{j + 1}' for j in range(J)])}}
    if G:
        est['scalars']['N_clust'] = G
        est['macros']['clustvar'] = cname
    if vce != 'ols':
        est['macros']['vcetype'] = 'Robust'
    pseudo = vce != 'ols'
    rob = 'Robust' if vce != 'ols' else None
    orr = o.has('or')
    note = f'(Std. err. adjusted for {comma_int(G)} clusters in {cname})' if G else None
    asc_struct = {'alt': alt, 'altvals': altvals, 'base': base, 'casevars': casevars, 'cons': cons,
                  'alt_names': [c.name for c in infoa if not c.omitted], 'case': case}

    def replay(ip_, show_iter=False):
        if show_iter and not (o.has('nolog') or ip_.quiet):
            _print_log(ip_, lls, pseudo=pseudo)
        else:
            ip_.txt('\n')
        word = 'Log pseudolikelihood' if pseudo else 'Log likelihood'
        ip_.txt(f'{"Conditional logit choice model":<47}Number of obs      = ')
        ip_.res(f'{comma_int(n):>10}\n')
        ip_.txt(f'{"Case ID variable: " + abbrev(case, 12):<47}Number of cases    = ')
        ip_.res(f'{grp.G:>10}\n\n')
        ip_.txt(f'{"Alternatives variable: " + abbrev(alt, 12):<47}Alts per case: min = ')
        ip_.res(f'{int(sizes.min()):>10}\n')
        ip_.txt(f'{"":<62}avg = ')
        ip_.res(f'{sizes.mean():>10.1f}\n')
        ip_.txt(f'{"":<62}max = ')
        ip_.res(f'{int(sizes.max()):>10}\n\n')
        ip_.txt(f'{"":<50}{"Wald chi2(" + str(df) + ")":<16}= ')
        ip_.res(f'{stat:>10.2f}\n')
        ip_.txt(f'{word + " = " + g_fmt(ll, 10):<50}{"Prob > chi2":<16}= ')
        ip_.res(f'{pv:>10.4f}\n\n')
        if note:
            ip_.txt(f'{note:>78}\n')
        ip_.txt('-' * 78 + '\n')
        if rob:
            ip_.txt(f'{"":>12} |{rob:>21}\n')
        lab = ('Odds ratio' + ('   std. err.' if rob else '   Std. err.')) if orr else \
            ('Coefficient  std. err.' if rob else 'Coefficient  Std. err.')
        ip_.txt(f'{abbrev(yv, 12):>12} | {lab}      z    P>|z|     [95% conf. interval]\n')
        pos = 0
        shows = [(nms is None and bool(casevars or cons)) or bool(nms) for _, nms in eq_items]
        last_bi = max(i for i, s_ in enumerate(shows) if s_)
        for bi, (eq, nms) in enumerate(eq_items):
            last = bi == last_bi
            if nms is None:
                if not (casevars or cons):
                    continue
                ip_.txt('-' * 13 + '+' + '-' * 64 + '\n')
                ip_.res(f'{abbrev(eq, 12):<12}')
                ip_.txt(' |  (base alternative)\n')
                if last:
                    ip_.txt('-' * 78 + '\n')
                continue
            if not nms:
                continue
            sl = list(range(pos, pos + len(nms)))
            pos += len(nms)
            sub = {'names': nms, 'b': th[sl], 'V': V[np.ix_(sl, sl)], 'colinfo': [info[i] for i in sl],
                   'df_r': None}
            coef_table(ip_, sub, 'z', robust=rob, header=False, footer=last, eq_title=abbrev(eq, 12), eform=orr)

    def predict_multi(ip_, pp, typ, tk):
        kinds = pp.opts.names()
        kind = kinds[0] if kinds else 'pr'
        dd = ip_.data
        xb = _cm_xb(ip_, est, asc_struct)
        if kind == 'xb':
            return _finish_predict(ip_, pp, typ, tk[:1], xb, 'Linear prediction')
        if kind != 'pr':
            raise StataError(f'option {kind} not allowed', 198)
        cvv = _codes(dd, case, np.ones(dd.n, bool))
        ok = ~np.isnan(xb) & ~np.isnan(cvv)
        out = np.full(dd.n, np.nan)
        if ok.any():
            gg = _Groups(cvv[ok])
            xs = xb[ok][gg.order]
            gmax = np.maximum.reduceat(xs, gg.starts)
            e = np.exp(xs - gmax[gg.gidx])
            pr = e / _gsum(e, gg)[gg.gidx]
            tmp = np.empty_like(pr)
            tmp[gg.order] = pr
            out[np.flatnonzero(ok)] = tmp
        if not kinds:
            ip_.txt('(option pr assumed; Pr(' + yv + '))\n')
        return _finish_predict(ip_, pp, typ, tk[:1], out, f'Pr({yv})')
    est['replay'] = lambda ip_: replay(ip_, False)
    est['predict'] = None
    est['predict_multi'] = predict_multi
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    replay(ip, True)


def _cm_xb(ip, est, s):
    """Linear index for every observation after cmclogit."""
    from .estim import build_design
    d = ip.data
    b = dict(zip(est['names'], est['b']))
    xb = np.zeros(d.n)
    cols, _ = build_design(ip, d, est['rhs_tokens'], np.ones(d.n, bool))
    miss = np.zeros(d.n, bool)
    for c in cols:
        key = f'{s["alt"]}:{c.name}'
        v = np.asarray(c.values, float)
        miss |= np.isnan(v)
        if key in b:
            xb += np.nan_to_num(v) * b[key]
    av = _codes(d, s['alt'], np.ones(d.n, bool))
    altlabs = est['macros']['alteqs'].split()
    for j, a in enumerate(s['altvals']):
        if j == s['base']:
            continue
        dj = (av == a)
        for v in s['casevars']:
            x = np.asarray(d.cols[v], float)
            miss |= np.isnan(x) & dj
            xb += np.where(dj, np.nan_to_num(x) * b.get(f'{altlabs[j]}:{v}', 0.0), 0.0)
        if s['cons']:
            xb += np.where(dj, b.get(f'{altlabs[j]}:_cons', 0.0), 0.0)
    xb[miss | np.isnan(av)] = np.nan
    return xb


# ================================================================ wtp (Hole 2007)
@command('wtp')
def cmd_wtp(ip, cmd, rest, by):
    """wtp costvar attr1 attr2 ... [, delta fieller krinsky reps(#) seed(#) level(#) equation(name)]"""
    from .cmds_core import _list_matrix
    p = parse_command(rest)
    o = p.opts
    est = ip.est
    if est is None:
        raise StataError('last estimates not found', 301)
    nm = p.body.split()
    if len(nm) < 2:
        raise StataError('too few names specified', 102)
    level = float(o.get('level', 1) or 95)
    eq = (o.get('equation', 2) or '').strip()
    names = list(est['names'])
    b = np.asarray(est['b'], float)
    V = np.asarray(est['V'], float)

    def pos(v):
        cands = []
        for i, n_ in enumerate(names):
            e_, _, vn = n_.rpartition(':')
            if vn != v:
                continue
            if eq and e_ != eq:
                continue
            cands.append(i)
        if not cands:
            raise StataError(f'{v} not found', 111 if not eq else 303)
        return cands[0]
    num, att = nm[0], nm[1:]
    iN = pos(num)
    ia = [pos(v) for v in att]
    zq = (level + (100 - level) / 2) / 100
    k = len(att)
    W = np.zeros((3, k))
    if not o.has('krinsky', 2):
        z = sps.norm.ppf(zq)
        bn, vn = b[iN], V[iN, iN]
        fieller = o.has('fieller', 2)
        for i, j in enumerate(ia):
            bv, vv, cov = b[j], V[j, j], V[iN, j]
            W[0, i] = -bv / bn
            if not fieller:
                lim = (-1 / bn) ** 2 * vv + (bv / bn ** 2) ** 2 * vn + 2 * (-1 / bn) * (bv / bn ** 2) * cov
                W[1, i] = W[0, i] - z * math.sqrt(lim)
                W[2, i] = W[0, i] + z * math.sqrt(lim)
            else:
                den = -bn + z ** 2 * vn / bn
                mid = (bv - z ** 2 * cov / bn) / den
                lim = (bv - z ** 2 * cov / bn) ** 2 - (1 / bn) ** 2 * (bv ** 2 - z ** 2 * vv) * (bn ** 2 - z ** 2 * vn)
                if lim < 0:
                    ip.err(f'Fieller confidence limits for variable {att[i]} are imaginary\n')
                    W[1, i] = W[2, i] = np.nan
                    continue
                lim = math.sqrt(lim) / den
                if bn < 0:
                    W[1, i], W[2, i] = mid - lim, mid + lim
                else:
                    W[1, i], W[2, i] = mid + lim, mid - lim
    else:
        reps = int(o.get('reps', 4) or 1000)
        seed = int(o.get('seed', 4) or 5426)
        from .interp import COMMANDS
        COMMANDS['set'](ip, 'set', f' seed {seed}', None)
        cl = int(round((1 - zq) * reps)) + 1
        cu = int(round(zq * reps))
        idx = [iN] + ia
        bm = b[idx]
        Vm = V[np.ix_(idx, idx)]
        L = np.linalg.cholesky(Vm)
        # Mata: invnormal(uniform(cols(b), reps)) with Stata's mt64 stream after `set seed`
        Z = sps.norm.ppf(_stata_uniform(seed, len(idx) * reps).reshape(len(idx), reps))
        FI = (bm[:, None] + L @ Z).T
        FI = -FI[:, 1:] / FI[:, [0]]
        W[0] = -bm[1:] / bm[0]
        for i in range(k):
            s_ = np.sort(FI[:, i])
            W[1, i] = s_[cl - 1]
            W[2, i] = s_[cu - 1]
    M = E.Matrix(W, ['wtp', 'll', 'ul'], att)
    _list_matrix(ip, 'wtp', M, 'noheader')
    ip.set_r(matrices={'wtp': M})
    if o.has('fieller', 2) and not o.has('krinsky', 2):
        z = sps.norm.ppf(zq)
        if b[iN] ** 2 / V[iN, iN] < z ** 2:
            ip.err('The numerator coefficient is not significant -\n')
            ip.err('The confidence intervals are the union of (-inf,ul) and (ll,+inf)\n')


# ================================================================ design of choice experiments (Hole)
_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
           101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199]


def halton(n, dim, start=1):
    """Mata halton(n, dim, start): n x dim Halton points, the first prime bases, from index start."""
    out = np.zeros((n, dim))
    idx = np.arange(start, start + n)
    for j in range(dim):
        base = _PRIMES[j]
        f = 1.0
        r = np.zeros(n)
        i = idx.copy()
        while np.any(i > 0):
            f /= base
            r += f * (i % base)
            i //= base
        out[:, j] = r
    return out


def _deff_batch(XB, B, nalt, K):
    """D-efficiency of a batch of designs XB (m x nobs x K) as deffi() in dcreate.ado.
    B is 1 x K (fixed priors) or K x R (Bayesian draws)."""
    m, nobs, _ = XB.shape
    nset = nobs // nalt
    X4 = XB.reshape(m, nset, nalt, K)
    Bm = np.atleast_2d(B)
    draws = [Bm[0]] if Bm.shape[0] == 1 else [Bm[:, r] for r in range(Bm.shape[1])]
    acc = np.zeros(m)
    for bvec in draws:
        U = X4 @ bvec
        U = U - U.max(axis=2, keepdims=True)
        P = np.exp(U)
        P /= P.sum(axis=2, keepdims=True)
        xbar = np.einsum('msa,msak->msk', P, X4)
        Dv = X4 - xbar[:, :, None, :]
        Info = np.einsum('msak,msa,msal->mkl', Dv, P, Dv)
        det = np.linalg.det(Info)
        if len(draws) == 1:
            with np.errstate(all='ignore'):
                return np.where(det > 0, np.abs(det) ** (1.0 / K) * np.sign(det), np.where(det == 0, 0.0, np.nan))
        with np.errstate(all='ignore'):
            acc += np.where(det > 0, det ** (-1.0 / K), np.inf)
    with np.errstate(all='ignore'):
        return 1.0 / (acc / len(draws))


def _design_cols(ip, d, varlist):
    from .design import build_design
    cols, _ = build_design(ip, d, split_top(varlist), np.ones(d.n, bool))
    keep = [c for c in cols if not c.base]
    return np.column_stack([np.asarray(c.values, float) for c in keep]) if keep else np.zeros((d.n, 0)), keep


def _bmat(ip, name):
    M = ip.matrices.get(name)
    if M is None:
        raise StataError(f'matrix {name} not found', 111)
    return np.asarray(M.a, float)


def _bayes_draws(ip, o, B):
    vm = (o.get('vmat', 1) or '').strip()
    if not vm:
        return B
    Vm = _bmat(ip, vm)
    nrep = int(o.get('nrep', 4) or 50)
    burn = int(o.get('burn', 4) or 15)
    K = B.shape[1]
    H = halton(nrep, K, 1 + burn)
    return B.reshape(-1, 1) + np.linalg.cholesky(Vm) @ sps.norm.ppf(H).T     # K x nrep


@command('genfact')
def cmd_genfact(ip, cmd, rest, by):
    p = parse_command(rest)
    lv = (p.opts.get('levels', 3) or '').strip()
    if not lv:
        raise StataError('option levels() required', 198)
    d = ip.data
    if d.n != 0 or d.vars:
        ip.err('You need to start with an empty dataset\n')
        raise StataError('', 498)
    L = _bmat(ip, lv)
    if L.shape[0] > 1:
        ip.err(f'{lv} is not a row matrix\n')
        raise StataError('', 498)
    lev = L.ravel()
    if np.any(lev <= 1) or np.any(np.round(lev) != lev):
        ip.err(f'Some elements in {lv} are not integers greater than one\n')
        raise StataError('', 498)
    lev = lev.astype(int)
    nobs = int(np.prod(lev))
    d.set_obs(nobs)
    nrepl = nobs
    for k, L_ in enumerate(lev):
        nrepl //= L_
        col = np.tile(np.repeat(np.arange(1, L_ + 1, dtype=float), nrepl), nobs // (nrepl * L_))
        d.add_var(f'x{k + 1}', col, 'double')
    ip.set_r(scalars={})


@command('dcreate')
def cmd_dcreate(ip, cmd, rest, by):
    p = parse_command(rest)
    o = p.opts
    d = ip.data
    nalt = int(o.get('nalt', 4) or 0)
    nset = int(o.get('nset', 4) or 0)
    bname = (o.get('bmat', 1) or '').strip()
    if not nalt or not nset or not bname:
        raise StataError('options nalt(), nset() and bmat() required', 198)
    maxiter = int(o.get('maxiter', 3) or 10)
    crit = float(o.get('criterion', 3) or 1e-5)
    seed = int(o.get('seed', 4) or 435)
    fixname = (o.get('fixedalt', 3) or '').strip()
    asc = [int(float(x)) for x in (o.get('asc', 3) or '').replace(',', ' ').split()]
    CAND, keepcols = _design_cols(ip, d, p.body)
    if fixname:
        nalt += 1
    ntot = d.n
    nobs = nset * nalt
    from .interp import COMMANDS
    COMMANDS['set'](ip, 'set', f' seed {seed}', None)
    for a in asc:
        if a < 1 or a > nalt:
            ip.err('The elements in the list of alternative-specific constants must be integers greater than zero\n')
            ip.err('and not higher than the number of alternatives\n')
            raise StataError('', 498)
    if len(asc) >= nalt:
        ip.err('At most nalt-1 alternative-specific constants can be specified\n')
        raise StataError('', 498)
    ASC = np.zeros((nobs, len(asc)))
    for j, a in enumerate(asc):
        ASC[np.arange(nobs) % nalt == a - 1, j] = 1.0
    B = _bmat(ip, bname)
    ncoef = B.shape[1]
    if ncoef != CAND.shape[1] + len(asc):
        ip.err(f'There are {CAND.shape[1] + len(asc)} effects in the design and {ncoef} coefficients in {bname}\n')
        raise StataError('', 498)
    if nset < ncoef / (nalt - 1):
        ip.err('There are too few choice sets in the design relative to the number of effects to be estimated\n')
        raise StataError('', 498)
    ORIG = {v: d.cols[v].copy() for v in d.vars}
    FIX = None
    if fixname:
        Fm = _bmat(ip, fixname).ravel()
        if len(Fm) != len(d.vars):
            ip.err(f'There are {len(d.vars)} attributes in the design and {len(Fm)} attribute levels in {fixname}\n')
            raise StataError('', 498)
        # expand the fixed alternative with the same coding as the candidate set
        sav = {v: d.cols[v] for v in d.vars}
        n0 = d.n
        try:
            for v, val in zip(d.vars, Fm):
                d.cols[v] = np.r_[d.cols[v], val]
            d.n = n0 + 1
            Xf, _ = _design_cols(ip, d, p.body)
            FIX = Xf[-1]
        finally:
            for v in sav:
                d.cols[v] = sav[v]
            d.n = n0
    Bd = _bayes_draws(ip, o, B)
    nfree = nobs - nset if fixname else nobs

    def full(D):
        """D: (m, nfree, K) -> (m, nobs, ncoef) with fixed alternative and ASCs."""
        m = D.shape[0]
        if fixname:
            D4 = D.reshape(m, nset, nalt - 1, -1)
            F = np.broadcast_to(FIX, (m, nset, 1, len(FIX)))
            D = np.concatenate([D4, F], axis=2).reshape(m, nobs, -1)
        if asc:
            D = np.concatenate([D, np.broadcast_to(ASC, (m, nobs, len(asc)))], axis=2)
        return D
    rnd = np.floor(ntot * _stata_uniform(seed, nfree)).astype(int)
    DES = CAND[rnd].copy()
    rows = rnd.copy()
    deff = float(_deff_batch(full(DES[None]), Bd, nalt, ncoef)[0])
    if not (deff > 0) or not np.isfinite(deff):
        ip.err('The random starting design does not identify all of the effects to be estimated.\n'
               'Possible options include:\n- Simplify the model\n'
               '- Increase the number of choice sets in the design\n'
               '- Run dcreate again specifying a different random number seed\n')
        raise StataError('', 498)
    ip.txt('\n')
    ip.txt('The D-efficiency of the random starting design is: ')
    ip.res(f'{deff:13.10f}\n')
    k = 1
    while k <= maxiter:
        dmax = deff
        for j in range(nfree):
            batch = np.repeat(DES[None], ntot, axis=0)
            batch[:, j, :] = CAND
            dv = _deff_batch(full(batch), Bd, nalt, ncoef)
            dv = np.where(np.isfinite(dv), dv, -np.inf)
            mx = dv.max()
            if mx >= dmax:
                maxrow = int(np.flatnonzero(dv == mx)[-1])
                dmax = mx
            else:
                maxrow = 0
            DES[j] = CAND[maxrow]
            rows[j] = maxrow
        dnew = float(_deff_batch(full(DES[None]), Bd, nalt, ncoef)[0])
        dif = dnew - deff
        deff = dnew
        ip.txt(f'\n{"D-efficiency after iteration " + str(k) + ":":<34}')
        ip.res(f'{deff:13.10f}\n')
        ip.txt(f'{"Difference:":<34}')
        ip.res(f'{dif:13.10f}\n')
        if dif < crit:
            ip.txt('\nThe algorithm has converged.\n')
            k = maxiter
        k += 1
        if k > maxiter and dif >= crit:
            ip.err('\nThe algorithm did not converge. Try increasing the maximum number of iterations.\n')
    # the design replaces the candidate set in memory
    vars0 = list(d.vars)
    if fixname:
        Fm = _bmat(ip, fixname).ravel()
        idx = rows.reshape(nset, nalt - 1)
        for v_i, v in enumerate(vars0):
            vals = ORIG[v][idx]
            vals = np.concatenate([vals, np.full((nset, 1), Fm[v_i])], axis=1).ravel()
            d.cols[v] = vals
    else:
        for v in vars0:
            d.cols[v] = ORIG[v][rows]
    d.n = nobs
    d.sortedby = []
    d.add_var('choice_set', np.repeat(np.arange(1, nset + 1, dtype=float), nalt), 'float')
    d.add_var('alt', np.tile(np.arange(1, nalt + 1, dtype=float), nset), 'float')
    d.sortedby = ['choice_set']
    ip.set_r(scalars={'d_eff': deff})


@command('evaldes')
def cmd_evaldes(ip, cmd, rest, by):
    p = parse_command(rest)
    o = p.opts
    d = ip.data
    if 'choice_set' not in d.cols or 'alt' not in d.cols:
        raise StataError('variable choice_set not found', 111)
    order = np.lexsort((d.cols['alt'], d.cols['choice_set']))
    X, _ = _design_cols(ip, d, p.body)
    X = X[order]
    bname = (o.get('bmat', 1) or '').strip()
    B = _bmat(ip, bname)
    ncoef = B.shape[1]
    nobs = d.n
    nalt = int(np.nanmax(d.cols['alt']))
    nset = nobs / nalt
    if ncoef != X.shape[1]:
        ip.err(f'There are {X.shape[1]} effects in the design and {ncoef} coefficients in {bname}\n')
        raise StataError('', 498)
    if nset < ncoef / (nalt - 1):
        ip.err('The design does not identify all of the effects to be estimated\n')
        raise StataError('', 498)
    Bd = _bayes_draws(ip, o, B)
    deff = float(_deff_batch(X[None], Bd, nalt, ncoef)[0])
    if not (deff > 0) or not np.isfinite(deff):
        ip.err('The design does not identify all of the effects to be estimated\n')
        raise StataError('', 498)
    ip.txt(f'\n{"The D-efficiency of the design is: ":<39}')
    ip.res(f'{deff:13.10f}\n')
    ip.set_r(scalars={'d_eff': deff})


@command('blockdes')
def cmd_blockdes(ip, cmd, rest, by):
    p = parse_command(rest)
    o = p.opts
    d = ip.data
    newv = p.body.strip()
    if not newv:
        raise StataError('varlist required', 100)
    if newv in d.cols:
        raise StataError(f'variable {newv} already defined', 110)
    nblock = int(o.get('nblock', 6) or 0)
    neval = int(o.get('neval', 5) or 10)
    seed = int(o.get('seed', 4) or 435)
    if nblock < 2:
        ip.err('The number of blocks must be an integer greater than one\n')
        raise StataError('', 498)
    if neval < 1:
        ip.err('The number of evaluations must be an integer greater than zero\n')
        raise StataError('', 498)
    cs = np.asarray(d.cols['choice_set'], float)
    sets = np.unique(cs[~np.isnan(cs)])
    nset = len(sets)
    if nset % nblock:
        ip.err('The number of blocks must be a divisor of the number of choice sets\n')
        raise StataError('', 498)
    from .interp import COMMANDS
    COMMANDS['set'](ip, 'set', f' seed {seed}', None)
    desvars = [v for v in d.vars if v not in (newv, 'choice_set', 'alt')]
    si = np.searchsorted(sets, cs)
    best = np.zeros(d.n)
    maxpsum = 0.0
    # bysort choice_set (alt): replace rnd = sum((_n==1)*runiform()); one draw per observation in
    # sorted order, the first of each set kept, stored in a float variable
    from .cmds_lclogit import _MT64
    mt = _MT64(seed)
    srt = np.lexsort((np.asarray(d.cols['alt'], float), cs))
    first = np.r_[True, cs[srt][1:] != cs[srt][:-1]]
    for _ in range(neval):
        ua = mt.runiform(d.n)
        u = ua[first].astype(np.float32)
        rank = np.argsort(np.argsort(u))            # 0..nset-1
        blk_set = (rank * nblock) // nset + 1
        blk = blk_set[si].astype(float)
        psum = 0.0
        for v in desvars:
            x = np.asarray(d.cols[v])
            if d.isstr(v):
                continue
            x = np.asarray(x, float)
            ok = ~np.isnan(x)
            lv = np.unique(x[ok])
            if len(lv) < 2:
                psum = np.nan
                continue
            tab = np.zeros((nblock, len(lv)))
            np.add.at(tab, (blk[ok].astype(int) - 1, np.searchsorted(lv, x[ok])), 1)
            ex = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
            chi2 = float(np.sum((tab - ex) ** 2 / ex))
            psum += float(sps.chi2.sf(chi2, (nblock - 1) * (len(lv) - 1)))
        if np.isnan(psum) or psum > maxpsum:
            best = blk
            maxpsum = psum
    d.add_var(newv, best, 'float')
    ip.set_r(scalars={'psum': maxpsum})


def _stata_uniform(seed, n):
    """First n runiform() draws after `set seed seed` (Stata's mt64 generator)."""
    from .cmds_lclogit import _MT64
    return _MT64(seed).runiform(n)


def _stdp(ip, est):
    """sqrt(x V x') for every observation, from unit-vector linear predictions."""
    from .estim import _predict_linear
    b0 = np.asarray(est['b'], float)
    k = len(b0)
    cols = []
    try:
        for j in range(k):
            e = np.zeros(k)
            e[j] = 1.0
            est['b'] = e
            cols.append(_predict_linear(ip, est, 'xb'))
    finally:
        est['b'] = b0
    Xn = np.column_stack(cols) if cols else np.zeros((ip.data.n, 0))
    V = np.asarray(est['V'], float)
    Xz = np.nan_to_num(Xn)
    out = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', Xz, V, Xz), 0))
    out[np.isnan(Xn).any(axis=1)] = np.nan
    return out
