"""Descriptive statistics commands."""
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .cmds_data import _stata_pctile, _valtxt
from .errors import StataError
from .fmt import fmt_num, comma_int, abbrev, g_fmt, num_to_macro
from .interp import command, alias
from .syntax import parse_command, split_top, unquote

alias('tabulate', 'ta', 'tab', 'tabu', 'tabul', 'tabula', 'tabulat')
alias('correlate', 'cor', 'corr', 'corre', 'correl', 'correla', 'correlat')


def by_loop(ip, by, fn):
    """Run fn(extra_mask) once per by-group, printing Stata's separators."""
    if not by:
        return fn(np.ones(ip.data.n, dtype=bool))
    d = ip.data
    gid = ip.by_groups(by)[0]
    ng = int(gid.max()) + 1 if len(gid) else 0
    for g in range(ng):
        sel = gid == g
        first = np.flatnonzero(sel)[0]
        hdr = ', '.join(f'{v} = {_valtxt(d, v, d.cols[v][first])}' for v in by)
        ip.txt('\n' + '-' * (ip.linesize or 80) + f'\n-> {hdr}\n')
        fn(sel)


def _weights(ip, p, d):
    if not p.weight:
        return None
    w = np.asarray(E.eval_expr(p.weight[1], E.Ctx(ip, d)), dtype=float) * np.ones(d.n)
    return w


# ------------------------------------------------------------------ summarize
@command('summarize')
def cmd_summarize(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body)) if p.body.strip() else list(d.vars)
    detail = p.opts.has('detail', 1)
    meanonly = p.opts.has('meanonly', 4)
    sep = p.opts.get('separator', 3)
    sep = int(sep) if sep not in (None, '') else 5
    w = _weights(ip, p, d)

    def run(extra):
        base = ip.mark(p) & extra
        first = True
        for k, v in enumerate(vars_):
            if d.isstr(v):
                x = None
            else:
                x = d.cols[v]
            if x is None:
                ok = np.zeros(0)
                ww = None
            else:
                sel = base & ~np.isnan(x)
                if w is not None:
                    sel &= ~np.isnan(w) & (w != 0)
                ok = x[sel]
                ww = w[sel] if w is not None else None
            res = _sumstats(ok, ww, p.weight[0] if p.weight else None, detail)
            ip.set_r(scalars=res)
            if meanonly:
                continue
            if detail:
                _print_detail(ip, d, v, ok, res)
            else:
                if first:
                    ip.txt('\n    Variable |        Obs        Mean    Std. dev.       Min        Max\n')
                    ip.txt('-------------+---------------------------------------------------------\n')
                    first = False
                elif sep and k % sep == 0:
                    ip.txt('-------------+---------------------------------------------------------\n')
                ip.txt(f'{abbrev(v):>12} |')
                if res['N'] == 0:
                    ip.res(f'{0:>11}\n')
                    continue
                ip.res(f'{comma_int(res["N"]):>11}{g_fmt(res["mean"], 9):>12}{g_fmt(res["sd"], 9):>12}'
                       f'{g_fmt(res["min"], 9):>11}{g_fmt(res["max"], 9):>11}\n')
    by_loop(ip, by, run)


def _sumstats(x, w, wt, detail):
    n = x.size
    if n == 0:
        return {'N': 0, 'sum_w': 0, 'sum': 0}
    if w is None:
        mean = x.mean()
        sd = x.std(ddof=1) if n > 1 else np.nan
        sw = float(n)
        var = sd ** 2 if n > 1 else np.nan
        sm = x.sum()
    else:
        sw = w.sum()
        mean = np.sum(w * x) / sw
        var = np.sum(w * (x - mean) ** 2) / sw * n / (n - 1) if n > 1 else np.nan
        sd = math.sqrt(var) if n > 1 else np.nan
        sm = np.sum(w * x)
    r = {'N': float(n), 'sum_w': float(sw), 'mean': float(mean), 'Var': float(var) if var == var else np.nan,
         'sd': float(sd), 'min': float(x.min()), 'max': float(x.max()), 'sum': float(sm)}
    if detail:
        for q in (1, 5, 10, 25, 50, 75, 90, 95, 99):
            r[f'p{q}'] = float(_stata_pctile(x, q))
        if n > 2 and sd > 0:
            m2 = np.mean((x - x.mean()) ** 2)
            r['skewness'] = float(np.mean((x - x.mean()) ** 3) / m2 ** 1.5)
            r['kurtosis'] = float(np.mean((x - x.mean()) ** 4) / m2 ** 2)
        else:
            r['skewness'] = np.nan
            r['kurtosis'] = np.nan
    return r


def _print_detail(ip, d, v, x, r):
    lab = d.varlab.get(v, v)
    ip.txt('\n' + (' ' * max(0, (61 - len(lab)) // 2) + lab).rstrip() + '\n')
    ip.txt('-' * 61 + '\n')
    srt = np.sort(x)
    sm = list(srt[:4]) + [np.nan] * 4
    lg = list(srt[::-1][:4]) + [np.nan] * 4
    G = lambda z: g_fmt(z, 9)
    ip.txt('      Percentiles      Smallest\n')
    ip.res(f' 1%  {G(r.get("p1")):>11}  {G(sm[0]):>13}\n')
    ip.res(f' 5%  {G(r.get("p5")):>11}  {G(sm[1]):>13}\n')
    ip.res(f'10%  {G(r.get("p10")):>11}  {G(sm[2]):>13}')
    ip.txt(f'       Obs        ')
    ip.res(f'{comma_int(r["N"]):>12}\n')
    ip.res(f'25%  {G(r.get("p25")):>11}  {G(sm[3]):>13}')
    ip.txt(f'       Sum of wgt.')
    ip.res(f'{comma_int(r["sum_w"]):>12}\n\n')
    ip.res(f'50%  {G(r.get("p50")):>11}  {"":>13}')
    ip.txt('       Mean       ')
    ip.res(f'{G(r["mean"]):>12}\n')
    ip.txt(f'{"Largest":>31}       Std. dev.  ')
    ip.res(f'{G(r["sd"]):>12}\n')
    ip.res(f'75%  {G(r.get("p75")):>11}  {G(lg[3]):>13}\n')
    ip.res(f'90%  {G(r.get("p90")):>11}  {G(lg[2]):>13}')
    ip.txt('       Variance   ')
    ip.res(f'{G(r["Var"]):>12}\n')
    ip.res(f'95%  {G(r.get("p95")):>11}  {G(lg[1]):>13}')
    ip.txt('       Skewness   ')
    ip.res(f'{G(r["skewness"]):>12}\n')
    ip.res(f'99%  {G(r.get("p99")):>11}  {G(lg[0]):>13}')
    ip.txt('       Kurtosis   ')
    ip.res(f'{G(r["kurtosis"]):>12}\n')


# ------------------------------------------------------------------ tabulate
@command('tabulate', 'tab1', 'tab2')
def cmd_tabulate(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))

    def run(extra):
        base = ip.mark(p) & extra
        if p.opts.has('summarize', 2):
            sv = d.resolve(p.opts.get('summarize', 2))
            _tab_summ(ip, d, vars_, sv, base, p)
            return
        if len(vars_) == 1 or cmd == 'tab1':
            for v in vars_:
                _tab1(ip, d, v, base, p)
        else:
            _tab2(ip, d, vars_[0], vars_[1], base, p)
    by_loop(ip, by, run)


def _levels(d, v, x, miss):
    if d.isstr(v):
        vals = sorted(set(x) - ({''} if not miss else set()))
        return vals
    ok = x[~np.isnan(x)]
    lv = sorted(np.unique(ok).tolist())
    if miss and np.isnan(x).any():
        lv.append(np.nan)
    return lv


def _lab(d, v, val, nolabel=False):
    if d.isstr(v):
        return str(val)
    if isinstance(val, float) and np.isnan(val):
        return '.'
    t = None if nolabel else d.value_text(v, val)
    return t if t is not None else g_fmt(val)


def _blen(t):
    """Length in bytes (UTF-8): Stata measures label widths in bytes."""
    return len(t.encode('utf-8'))


def _tab_wrap(text, width):
    """Wrap a variable label the way tabulate does: greedy by words measured in bytes, long words cut."""
    width = max(1, width)
    lines, cur = [], ''
    for w in text.split():
        while True:
            if not cur:
                if _blen(w) <= width:
                    cur = w
                    break
                k = len(w)
                while k > 1 and _blen(w[:k]) > width:
                    k -= 1
                lines.append(w[:k])
                w = w[k:]
                continue
            if _blen(cur) + 1 + _blen(w) <= width:
                cur += ' ' + w
                break
            lines.append(cur)
            cur = ''
    if cur or not lines:
        lines.append(cur)
    return lines


def _tab_weights(ip, p, d):
    w = _weights(ip, p, d)
    return np.ones(d.n) if w is None else np.where(np.isnan(w), 0.0, w)


def _numtxt(d, v, val):
    """A numeric value as tabulate shows it: in the variable's display format (headroom 2.0)."""
    f = d.formats.get(v, '%9.0g')
    if re.search(r'gc?$', f) or 's' in f:
        return g_fmt(val, 9)
    try:
        t = fmt_num(val, f).strip()
    except Exception:  # noqa: BLE001
        t = ''
    return t or g_fmt(val, 9)


def _row_text(d, v, val, nolab, width, strcut):
    """Text of a row value in a stub of `width' (strings longer than strcut get '..')."""
    if d.isstr(v):
        s = str(val)
        return s if len(s) <= strcut else s[:strcut - 2] + '..'
    if isinstance(val, float) and np.isnan(val):
        return '.'
    t = None if nolab else d.value_text(v, val)
    if t is not None:
        return t[:width]
    return _numtxt(d, v, val)


def _col_text(d, v, val, nolab):
    if d.isstr(v):
        s = str(val)
        return s if len(s) <= 9 else s[:7] + '..'
    if isinstance(val, float) and np.isnan(val):
        return '.'
    t = None if nolab else d.value_text(v, val)
    if t is not None:
        return t[:9]
    return _numtxt(d, v, val)


def _stub_width(d, v, levels, nolab, lo, hi, plus, nbytes=False):
    """Width of the row-label column: strings use their storage width, labels their length."""
    if d.isstr(v):
        t = d.types[v]
        try:
            w = int(t[3:])
        except ValueError:
            w = max([len(str(x)) for x in levels] + [1])
        return min(hi, max(lo, w))
    if nolab or not d.vallab.get(v):
        return lo
    m = 0
    for x in levels:
        if isinstance(x, float) and np.isnan(x):
            m = max(m, 1)
            continue
        t = d.value_text(v, x)
        t = t if t is not None else _numtxt(d, v, x)
        m = max(m, _blen(t) if nbytes else len(t))
    return min(hi, max(lo, m + plus))


def _tab1(ip, d, v, base, p):
    allx = d.cols[v]
    wt = _tab_weights(ip, p, d)
    miss = p.opts.has('missing', 1)
    nol = p.opts.has('nolabel', 3)
    sel = base.copy()
    if not miss:
        sel &= (allx != '') if d.isstr(v) else ~np.isnan(np.asarray(allx, dtype=float))
    x = allx[sel]
    w = wt[sel]
    lv = _levels(d, v, x, miss)
    counts = []
    for l in lv:
        if isinstance(l, float) and np.isnan(l):
            counts.append(float(w[np.isnan(x)].sum()))
        else:
            counts.append(float(w[x == l].sum()))
    tot = float(sum(counts))
    if tot == 0:
        ip.txt('no observations\n')
        ip.set_r(scalars={'N': 0, 'r': 0})
        return
    labw = _stub_width(d, v, lv, nol, 11, 39, 0)
    head = _tab_wrap(d.varlab.get(v) or v, labw)
    ip.txt('\n')
    for h in head[:-1]:
        ip.txt(f'{h:>{labw}} |\n')
    ip.txt(f'{head[-1]:>{labw}} |      Freq.     Percent        Cum.\n')
    ip.txt('-' * (labw + 1) + '+-----------------------------------\n')
    cum = 0
    for l, c in zip(lv, counts):
        cum += c
        ip.txt(f'{_row_text(d, v, l, nol, labw, labw):>{labw}} |')
        ip.res(f'{comma_int(c):>11}{100 * c / tot:>12.2f}{100 * cum / tot:>12.2f}\n')
    ip.txt('-' * (labw + 1) + '+-----------------------------------\n')
    ip.txt(f'{"Total":>{labw}} |')
    ip.res(f'{comma_int(tot):>11}{100.0:>12.2f}\n')
    ip.set_r(scalars={'N': tot, 'r': len(lv)})
    mc = p.opts.get('matcell', 5)
    if mc:
        ip.matrices[mc.strip()] = E.Matrix(np.array(counts).reshape(-1, 1), None, None)
    mr = p.opts.get('matrow', 5)
    if mr:
        if d.isstr(v):
            raise StataError('matrow() not allowed with string variables', 109)
        ip.matrices[mr.strip()] = E.Matrix(np.array(lv, dtype=float).reshape(-1, 1), None, None)
    if p.opts.has('generate', 3):
        stub = p.opts.get('generate', 3)
        for k, l in enumerate(lv, 1):
            if isinstance(l, float) and np.isnan(l):
                ind = np.isnan(allx).astype(float)
            else:
                ind = np.where(np.isnan(allx) if not d.isstr(v) else allx == '', np.nan,
                               (allx == l).astype(float))
            if isinstance(l, float) and np.isnan(l):
                lt = '.'
            elif d.isstr(v):
                lt = str(l)
            else:
                lt = d.value_text(v, l) if not nol else None
                lt = lt if lt is not None else num_to_macro(l)
            d.add_var(f'{stub}{k}', ind, 'byte', label=f'{v}=={lt}')


_TAB_KEY = {'freq': 'frequency', 'expected': 'expected frequency', 'cchi2': 'chi2 contribution',
            'clrchi2': 'LR chi2 contribution', 'row': 'row percentage', 'col': 'column percentage',
            'cell': 'cell percentage'}


def _fisher_rxc(T):
    """Two-sided exact p for an r x c table (sum of probabilities <= the observed one)."""
    T = np.asarray(T, dtype=int)
    rs = T.sum(axis=1)
    cs = T.sum(axis=0)
    n = int(T.sum())
    lf = [math.lgamma(k + 1) for k in range(n + 1)]
    const = sum(lf[r] for r in rs) + sum(lf[c] for c in cs) - lf[n]

    def lp(tab):
        return const - sum(lf[x] for x in tab)
    pobs = lp(T.ravel().tolist())
    R, C = T.shape
    total = [0.0]
    count = [0]

    def rec(i, colrem, cur):
        if i == R - 1:
            row = list(colrem)
            if sum(row) != rs[i]:
                return
            count[0] += 1
            if count[0] > 2000000:
                raise StataError('exact computation too large for Stata Web', 910)
            v = lp(cur + row)
            if v <= pobs + 1e-7 * abs(pobs) + 1e-12:
                total[0] += math.exp(v)
            return

        def fill(j, left, row):
            if j == C - 1:
                if left <= colrem[j]:
                    rr = row + [left]
                    rec(i + 1, [colrem[k] - rr[k] for k in range(C)], cur + rr)
                return
            rest_cap = sum(colrem[j + 1:])
            for x in range(max(0, left - rest_cap), min(left, colrem[j]) + 1):
                fill(j + 1, left - x, row + [x])
        fill(0, int(rs[i]), [])
    rec(0, [int(c) for c in cs], [])
    return min(1.0, total[0])


def _tab2(ip, d, v1, v2, base, p):
    o = p.opts
    x1, x2 = d.cols[v1], d.cols[v2]
    wt = _tab_weights(ip, p, d)
    miss = o.has('missing', 1)
    nol = o.has('nolabel', 3)
    sel = base.copy()
    if not miss:
        for v, x in ((v1, x1), (v2, x2)):
            sel &= (x != '') if d.isstr(v) else ~np.isnan(np.asarray(x, dtype=float))
    a, b, w = x1[sel], x2[sel], wt[sel]
    l1 = _levels(d, v1, a, miss)
    l2 = _levels(d, v2, b, miss)

    def eq(arr, val):
        if isinstance(val, float) and np.isnan(val):
            return np.isnan(arr)
        return arr == val
    T = np.zeros((len(l1), len(l2)))
    for i, u in enumerate(l1):
        mi = eq(a, u)
        for j, z in enumerate(l2):
            T[i, j] = w[mi & eq(b, z)].sum()
    N = T.sum()
    if N == 0:
        ip.txt('no observations\n')
        ip.set_r(scalars={'N': 0, 'r': 0, 'c': 0})
        return
    rs, cs = T.sum(axis=1), T.sum(axis=0)
    Ex = np.outer(rs, cs) / N
    with np.errstate(all='ignore'):
        cchi = np.where(Ex > 0, (T - Ex) ** 2 / Ex, 0.0)
        clr = np.where(T > 0, 2 * T * np.log(T / Ex), 0.0)
    want = [k for k, nm, ml in (('freq', 'nofreq', 3), ('expected', 'expected', 3), ('cchi2', 'cchi2', 3),
                                ('clrchi2', 'clrchi2', 3), ('row', 'row', 3), ('col', 'column', 3),
                                ('cell', 'cell', 4)) if (k == 'freq') != o.has(nm, ml)]
    # cell values, row totals (last column), column totals (last row), grand total
    stat = {
        'freq': (T, rs, cs, N),
        'expected': (Ex, rs, cs, N),
        'cchi2': (cchi, cchi.sum(axis=1), cchi.sum(axis=0), cchi.sum()),
        'clrchi2': (clr, clr.sum(axis=1), clr.sum(axis=0), clr.sum()),
        'row': (100 * T / rs[:, None], np.full(len(l1), 100.0), 100 * cs / N, 100.0),
        'col': (100 * T / cs[None, :], 100 * rs / N, np.full(len(l2), 100.0), 100.0),
        'cell': (100 * T / N, 100 * rs / N, 100 * cs / N, 100.0),
    }

    def f(k, x):
        if k == 'freq':
            return comma_int(x)
        if k in ('expected', 'cchi2', 'clrchi2'):
            return f'{x:.1f}'
        return f'{x:.2f}'
    if len(want) > 1 and not o.has('nokey', 4):
        labs = [_TAB_KEY[k] for k in want]
        iw = max(len(t) for t in labs + ['Key']) + 2
        ip.txt('\n+' + '-' * iw + '+\n|' + ' Key'.ljust(iw) + '|\n|' + '-' * iw + '|\n')
        for t in labs:
            lead = (iw - len(t)) // 2
            ip.txt('|' + ' ' * lead + t + ' ' * (iw - lead - len(t)) + '|\n')
        ip.txt('+' + '-' * iw + '+\n')
    SW = _stub_width(d, v1, l1, nol, 10, 21, 0, nbytes=True)   # two-way: label bytes
    rtxt = [_row_text(d, v1, u, nol, SW, SW) for u in l1]
    ctxt = [_col_text(d, v2, z, nol) for z in l2]
    kmax = max(1, (79 - SW - 13) // 11)
    panels = [list(range(s, min(len(l2), s + kmax))) for s in range(0, len(l2), kmax)]
    rlab = d.varlab.get(v1) or v1
    clab = d.varlab.get(v2) or v2
    for pi, cols in enumerate(panels):
        W = 11 * len(cols)
        rl = _tab_wrap(rlab, SW)
        cl = _tab_wrap(clab, W - 1)
        nl = max(len(rl), len(cl) + 1)
        rl = [''] * (nl - len(rl)) + rl
        cl = [''] * (nl - 1 - len(cl)) + cl
        ip.txt('\n')
        for i in range(nl - 1):
            line = f'{rl[i]:>{SW}} |'
            if cl[i]:
                line += ' ' * ((W - len(cl[i]) + 1) // 2) + cl[i]
            ip.txt(line + '\n')
        ip.txt(f'{rl[-1]:>{SW}} |' + ''.join((' ' if k else '') + f'{ctxt[j]:>10}' for k, j in enumerate(cols))
               + ' |' + f'{"Total":>10}\n')
        sep = '-' * (SW + 1) + '+' + '-' * W + '+' + '-' * 10 + '\n'
        ip.txt(sep)
        for i in range(len(l1)):
            for s, k in enumerate(want):
                cell, rt, _, _ = stat[k]
                ip.txt(f'{(rtxt[i] if s == 0 else ""):>{SW}} |')
                ip.res(''.join((' ' if q else '') + f'{f(k, cell[i, j]):>10}' for q, j in enumerate(cols)))
                ip.txt(' |')
                ip.res(f'{f(k, rt[i]):>10} \n')
            if len(want) > 1 and i < len(l1) - 1:
                ip.txt(sep)
        ip.txt(sep)
        for s, k in enumerate(want):
            _, _, ct, gt = stat[k]
            ip.txt(f'{("Total" if s == 0 else ""):>{SW}} |')
            ip.res(''.join((' ' if q else '') + f'{f(k, ct[j]):>10}' for q, j in enumerate(cols)))
            ip.txt(' |')
            ip.res(f'{f(k, gt):>10} \n')
        if pi < len(panels) - 1:
            ip.txt('\n')
    R, C = len(l1), len(l2)
    res = {'N': N, 'r': R, 'c': C}
    allst = o.has('all')
    do_chi = o.has('chi2', 2) or allst
    do_lr = o.has('lrchi2', 2) or allst
    do_v = o.has('V') or allst
    do_g = o.has('gamma', 2) or allst
    do_tb = o.has('taub', 2) or allst
    do_ex = o.has('exact', 2)
    lines = []
    if R > 1 and C > 1 and (do_chi or do_lr or do_v or do_g or do_tb or do_ex):
        df = (R - 1) * (C - 1)
        chi2 = float(cchi.sum())
        if do_chi:
            res['chi2'] = chi2
            res['p'] = float(sps.chi2.sf(chi2, df))
            lines.append(f'{"Pearson chi2(%d)" % df:>25} = ' + f'{chi2:8.4f}   Pr = {res["p"]:5.3f}')
        if do_lr:
            lr = float(clr.sum())
            res['chi2_lr'] = lr
            res['p_lr'] = float(sps.chi2.sf(lr, df))
            lines.append(f'{"Likelihood-ratio chi2(%d)" % df:>25} = ' + f'{lr:8.4f}   Pr = {res["p_lr"]:5.3f}')
        if do_v:
            if R == 2 and C == 2:
                V = (T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0]) / math.sqrt(rs[0] * rs[1] * cs[0] * cs[1])
            else:
                V = math.sqrt(chi2 / (N * min(R - 1, C - 1)))
            res['CramersV'] = float(V)
            lines.append(f'{"Cramér" + chr(39) + "s V":>25} = ' + f'{V:8.4f}')
        if do_g or do_tb:
            A = np.zeros_like(T)
            D = np.zeros_like(T)
            for i in range(R):
                for j in range(C):
                    A[i, j] = T[i + 1:, j + 1:].sum() + T[:i, :j].sum()
                    D[i, j] = T[i + 1:, :j].sum() + T[:i, j + 1:].sum()
            P, Q = float((T * A).sum()), float((T * D).sum())
            if do_g:
                g = (P - Q) / (P + Q) if P + Q else math.nan
                ase = 4 / (P + Q) ** 2 * math.sqrt(float((T * (Q * A - P * D) ** 2).sum())) if P + Q else math.nan
                res['gamma'] = g
                res['ase_gam'] = ase
                lines.append(f'{"gamma":>25} = ' + f'{g:8.4f}  ASE = {ase:5.3f}')
            if do_tb:
                wr = N * N - float((rs ** 2).sum())
                wc = N * N - float((cs ** 2).sum())
                tb = (P - Q) / math.sqrt(wr * wc)
                dd = A - D
                vv = np.outer(rs, np.ones(C)) * wc + np.outer(np.ones(R), cs) * wr
                ase = math.sqrt(max(0.0, float((T * (2 * math.sqrt(wr * wc) * dd + tb * vv) ** 2).sum())
                                    - N ** 3 * tb ** 2 * (wr + wc) ** 2)) / (wr * wc)
                res['taub'] = tb
                res['ase_taub'] = ase
                lines.append(f'{"Kendall" + chr(39) + "s tau-b":>25} = ' + f'{tb:8.4f}  ASE = {ase:5.3f}')
        if do_ex:
            if R == 2 and C == 2:
                Ti = T.astype(int)
                pe = float(sps.fisher_exact(Ti)[1])
                p1 = float(min(sps.fisher_exact(Ti, 'less')[1], sps.fisher_exact(Ti, 'greater')[1]))
                res['p_exact'] = pe
                res['p1_exact'] = p1
                lines.append(f'{"Fisher" + chr(39) + "s exact":>25} =' + ' ' * 17 + f'{pe:5.3f}')
                lines.append(f'{"1-sided Fisher" + chr(39) + "s exact":>25} =' + ' ' * 17 + f'{p1:5.3f}')
            else:
                pe = _fisher_rxc(T)
                res['p_exact'] = pe
                lines.append(f'{"Fisher" + chr(39) + "s exact":>25} =' + ' ' * 17 + f'{pe:5.3f}')
    if lines:
        ip.txt('\n')
        for ln in lines:
            ip.txt(ln + '\n')
    ip.set_r(scalars=res)
    mc = o.get('matcell', 5)
    if mc:
        ip.matrices[mc.strip()] = E.Matrix(T, None, None)
    mr = o.get('matrow', 5)
    if mr:
        ip.matrices[mr.strip()] = E.Matrix(np.array(l1, dtype=float).reshape(-1, 1), None, None)
    mcol = o.get('matcol', 5)
    if mcol:
        ip.matrices[mcol.strip()] = E.Matrix(np.array(l2, dtype=float).reshape(1, -1), None, None)


def _tab_summ(ip, d, vars_, sv, base, p):
    y = d.cols[sv]
    if len(vars_) == 1:
        v = vars_[0]
        x = d.cols[v]
        sel = base & ~np.isnan(x) if not d.isstr(v) else base
        lv = _levels(d, v, x[sel], False)
        labw = max(12, max([len(_lab(d, v, l)) for l in lv] + [len(v)]) + 1)
        ip.txt(f'\n{"":>{labw}} |{"Summary of " + (d.varlab.get(sv) or sv):^37}\n')
        ip.txt(f'{abbrev(v, labw):>{labw}} |        Mean   Std. dev.       Freq.\n')
        ip.txt('-' * (labw + 1) + '+------------------------------------\n')
        for l in lv + ['__total__']:
            s = sel & (x == l) if l != '__total__' else sel
            yy = y[s]
            yy = yy[~np.isnan(yy)]
            if l == '__total__':
                ip.txt('-' * (labw + 1) + '+------------------------------------\n')
                ip.txt(f'{"Total":>{labw}} |')
            else:
                ip.txt(f'{_lab(d, v, l)[:labw]:>{labw}} |')
            ip.res(f'{g_fmt(yy.mean() if yy.size else np.nan, 9):>12}{g_fmt(yy.std(ddof=1) if yy.size > 1 else np.nan, 9):>12}{comma_int(yy.size):>12}\n')
        return
    v1, v2 = vars_[0], vars_[1]
    x1, x2 = d.cols[v1], d.cols[v2]
    sel = base & ~np.isnan(x1) & ~np.isnan(x2)
    l1 = _levels(d, v1, x1[sel], False)
    l2 = _levels(d, v2, x2[sel], False)
    ip.txt(f'\n{"Means, Standard Deviations and Frequencies of " + (d.varlab.get(sv) or sv):^60}\n\n')
    ip.txt(f'{"":>10} |{abbrev(v2, 22):^{11 * len(l2)}}|\n')
    ip.txt(f'{abbrev(v1, 10):>10} |' + ''.join(f'{_lab(d, v2, l)[:10]:>11}' for l in l2) + f' |{"Total":>11}\n')
    ip.txt('-' * 11 + '+' + '-' * (11 * len(l2)) + '-+' + '-' * 11 + '\n')
    for u in l1 + ['__t']:
        cells = []
        for w in l2 + ['__t']:
            s = sel.copy()
            if u != '__t':
                s &= x1 == u
            if w != '__t':
                s &= x2 == w
            yy = y[s]
            yy = yy[~np.isnan(yy)]
            cells.append(yy)
        if u == '__t':
            ip.txt('-' * 11 + '+' + '-' * (11 * len(l2)) + '-+' + '-' * 11 + '\n')
        lab = 'Total' if u == '__t' else _lab(d, v1, u)[:10]
        ip.txt(f'{lab:>10} |')
        ip.res(''.join(f'{g_fmt(c.mean() if c.size else np.nan, 9):>11}' for c in cells[:-1]) + f' |{g_fmt(cells[-1].mean() if cells[-1].size else np.nan, 9):>11}\n')
        ip.txt(f'{"":>10} |')
        ip.res(''.join(f'{g_fmt(c.std(ddof=1) if c.size > 1 else np.nan, 9):>11}' for c in cells[:-1]) + f' |{g_fmt(cells[-1].std(ddof=1) if cells[-1].size > 1 else np.nan, 9):>11}\n')
        ip.txt(f'{"":>10} |')
        ip.res(''.join(f'{comma_int(c.size):>11}' for c in cells[:-1]) + f' |{comma_int(cells[-1].size):>11}\n')


# ------------------------------------------------------------------ tabstat
@command('tabstat')
def cmd_tabstat(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))
    stats = (p.opts.get('statistics', 2) or p.opts.get('stats') or 'mean').split()
    byv = d.resolve(p.opts.get('by')) if p.opts.has('by') else None
    base = ip.mark(p)

    def calc(x, st):
        x = x[~np.isnan(x)]
        if st in ('n', 'count', 'N'):
            return float(x.size)
        if not x.size:
            return np.nan
        return {'mean': x.mean(), 'sd': x.std(ddof=1) if x.size > 1 else np.nan, 'min': x.min(),
                'max': x.max(), 'sum': x.sum(), 'median': _stata_pctile(x, 50), 'p50': _stata_pctile(x, 50),
                'p25': _stata_pctile(x, 25), 'p75': _stata_pctile(x, 75), 'range': x.max() - x.min(),
                'var': x.var(ddof=1) if x.size > 1 else np.nan, 'iqr': _stata_pctile(x, 75) - _stata_pctile(x, 25),
                'cv': x.std(ddof=1) / x.mean() if x.size > 1 else np.nan,
                'semean': x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan}.get(st, np.nan)
    if byv:
        bx = d.cols[byv]
        lv = _levels(d, byv, bx[base], False)
        v = vars_[0]
        ip.txt(f'\nSummary for variables: {" ".join(vars_)}\nGroup variable: {byv} {("(" + d.varlab[byv] + ")") if byv in d.varlab else ""}\n\n')
        ip.txt(f'{abbrev(byv, 8):>8} |' + ''.join(f'{s:>10}' for s in stats) + '\n')
        ip.txt('-' * 9 + '+' + '-' * (10 * len(stats)) + '\n')
        for l in lv:
            s = base & (bx == l)
            ip.txt(f'{_lab(d, byv, l)[:8]:>8} |')
            ip.res(''.join(f'{g_fmt(calc(d.cols[v][s], st), 9):>10}' for st in stats) + '\n')
        ip.txt('-' * 9 + '+' + '-' * (10 * len(stats)) + '\n')
        ip.txt(f'{"Total":>8} |')
        ip.res(''.join(f'{g_fmt(calc(d.cols[v][base], st), 9):>10}' for st in stats) + '\n')
        ip.txt('-' * 9 + '-' * (10 * len(stats) + 1) + '\n')
        return
    ip.txt(f'\n{"Variable":>12} |' + ''.join(f'{s:>10}' for s in stats) + '\n')
    ip.txt('-' * 13 + '+' + '-' * (10 * len(stats)) + '\n')
    for v in vars_:
        ip.txt(f'{abbrev(v):>12} |')
        ip.res(''.join(f'{g_fmt(calc(d.cols[v][base], st), 9):>10}' for st in stats) + '\n')
    ip.txt('-' * 13 + '-' * (10 * len(stats) + 1) + '\n')


# ------------------------------------------------------------------ ttest
@command('ttest')
def cmd_ttest(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    base = ip.mark(p)
    body = p.body.strip()
    m = re.match(r'^(\S+)\s*==\s*(\S+)$', body)
    if m and not p.opts.has('by'):
        v = d.resolve(m.group(1))
        x = d.cols[v][base]
        x = x[~np.isnan(x)]
        try:
            mu0 = float(m.group(2))
            _ttest_one(ip, v, x, mu0)
        except ValueError:
            v2 = d.resolve(m.group(2))
            sel = base & ~np.isnan(d.cols[v]) & ~np.isnan(d.cols[v2])
            diff = d.cols[v][sel] - d.cols[v2][sel]
            _ttest_one(ip, 'diff', diff, 0.0)
        return
    v = d.resolve(body)
    g = d.resolve(p.opts.get('by'))
    x = d.cols[v]
    gv = d.cols[g]
    sel = base & ~np.isnan(x) & ~np.isnan(gv)
    lv = sorted(np.unique(gv[sel]))
    if len(lv) != 2:
        raise StataError('more than 2 groups found, only 2 allowed', 420)
    unequal = p.opts.has('unequal', 3)
    a = x[sel & (gv == lv[0])]
    b = x[sel & (gv == lv[1])]
    n1, n2 = a.size, b.size
    m1, m2 = a.mean(), b.mean()
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    if unequal:
        se = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
        df = (s1 ** 2 / n1 + s2 ** 2 / n2) ** 2 / ((s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1))
    else:
        sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
        se = sp * math.sqrt(1 / n1 + 1 / n2)
        df = n1 + n2 - 2
    t = (m1 - m2) / se
    lab1 = _lab(d, g, lv[0])[:8]
    lab2 = _lab(d, g, lv[1])[:8]
    ip.txt(f'\nTwo-sample t test with {"unequal" if unequal else "equal"} variances\n')
    ip.txt('-' * 78 + '\n')
    ip.txt('   Group |     Obs        Mean    Std. err.   Std. dev.   [95% conf. interval]\n')
    ip.txt('---------+' + '-' * 68 + '\n')
    allx = np.concatenate([a, b])
    for lab, xx in ((lab1, a), (lab2, b)):
        _trow(ip, lab, xx)
    ip.txt('---------+' + '-' * 68 + '\n')
    _trow(ip, 'Combined', allx)
    ip.txt('---------+' + '-' * 68 + '\n')
    crit = sps.t.ppf(0.975, df)
    ip.txt(f'{"diff":>8} |')
    ip.res(f'{"":>8}{g_fmt(m1 - m2, 9):>12}{g_fmt(se, 9):>12}{"":>12}{g_fmt(m1 - m2 - crit * se, 9):>12}{g_fmt(m1 - m2 + crit * se, 9):>12}\n')
    ip.txt('-' * 78 + '\n')
    ip.txt(f'    diff = mean({lab1}) - mean({lab2})'.ljust(66) + 't = ')
    ip.res(f'{t:8.4f}\n')
    ip.txt('H0: diff = 0' + ' ' * (40 if not unequal else 28) + ("Satterthwaite's " if unequal else '') + 'degrees of freedom = ')
    ip.res(f'{g_fmt(df, 8):>8}\n\n')
    pl = sps.t.cdf(t, df)
    pu = sps.t.sf(t, df)
    p2 = 2 * sps.t.sf(abs(t), df)
    ip.txt('    Ha: diff < 0                 Ha: diff != 0                 Ha: diff > 0\n')
    ip.txt(' Pr(T < t) = ')
    ip.res(f'{pl:6.4f}')
    ip.txt('         Pr(|T| > |t|) = ')
    ip.res(f'{p2:6.4f}')
    ip.txt('          Pr(T > t) = ')
    ip.res(f'{pu:6.4f}\n')
    ip.set_r(scalars={'N_1': n1, 'N_2': n2, 'mu_1': m1, 'mu_2': m2, 'sd_1': s1, 'sd_2': s2, 'se': se,
                      't': t, 'df_t': df, 'p': p2, 'p_l': pl, 'p_u': pu, 'sd': allx.std(ddof=1), 'level': 95})


def _trow(ip, lab, xx):
    n = xx.size
    m = xx.mean()
    sd = xx.std(ddof=1)
    se = sd / math.sqrt(n)
    crit = sps.t.ppf(0.975, n - 1)
    ip.txt(f'{lab:>8} |')
    ip.res(f'{comma_int(n):>8}{g_fmt(m, 9):>12}{g_fmt(se, 9):>12}{g_fmt(sd, 9):>12}{g_fmt(m - crit * se, 9):>12}{g_fmt(m + crit * se, 9):>12}\n')


def _ttest_one(ip, v, x, mu0):
    n = x.size
    m = x.mean()
    sd = x.std(ddof=1)
    se = sd / math.sqrt(n)
    t = (m - mu0) / se
    df = n - 1
    ip.txt('\nOne-sample t test\n' + '-' * 78 + '\n')
    ip.txt('Variable |     Obs        Mean    Std. err.   Std. dev.   [95% conf. interval]\n')
    ip.txt('---------+' + '-' * 68 + '\n')
    _trow(ip, abbrev(v, 8), x)
    ip.txt('-' * 78 + '\n')
    ip.txt(f'    mean = mean({v})'.ljust(66) + 't = ')
    ip.res(f'{t:8.4f}\n')
    ip.txt(f'H0: mean = {g_fmt(mu0)}'.ljust(52) + 'Degrees of freedom = ')
    ip.res(f'{df:>8}\n')
    ip.set_r(scalars={'N_1': n, 'mu_1': m, 'sd_1': sd, 'se': se, 't': t, 'df_t': df,
                      'p': 2 * sps.t.sf(abs(t), df)})


# ------------------------------------------------------------------ mean
@command('mean')
def cmd_mean(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))
    base = ip.mark(p)
    for v in vars_:
        base &= ~np.isnan(d.cols[v])
    over = d.resolve(p.opts.get('over')) if p.opts.has('over') else None
    cells = []
    if over:
        base &= ~np.isnan(d.cols[over])
        lv = sorted(np.unique(d.cols[over][base]))
        for v in vars_:
            for l in lv:
                cells.append((v, l, base & (d.cols[over] == l)))
    else:
        for v in vars_:
            cells.append((v, None, base))
    N = int(base.sum())
    b, se, names = [], [], []
    for v, l, s in cells:
        x = d.cols[v][s]
        b.append(x.mean())
        se.append(x.std(ddof=1) / math.sqrt(x.size) if x.size > 1 else np.nan)
        names.append(f'c.{v}@{g_fmt(l)}.{over}' if over else v)
    df = N - 1
    crit = sps.t.ppf(0.975, df)
    ip.txt(f'\nMean estimation{"Number of obs = ":>41}')
    ip.res(f'{comma_int(N)}\n\n')
    ip.txt('-' * 63 + '\n')
    ip.txt('              |       Mean   Std. err.     [95% conf. interval]\n')
    ip.txt('--------------+' + '-' * 48 + '\n')
    prev = None
    for (v, l, s), bb, ss in zip(cells, b, se):
        if over:
            if v != prev:
                ip.txt(f'{("c." + v + "@" + over)[:13]:<13} |\n')
                prev = v
            lab = _lab(d, over, l)[:12]
            ip.txt(f'{lab:>13} |')
        else:
            ip.txt(f'{abbrev(v, 13):>13} |')
        ip.res(f'{g_fmt(bb, 9):>11}{g_fmt(ss, 9):>12}{g_fmt(bb - crit * ss, 9):>14}{g_fmt(bb + crit * ss, 9):>12}\n')
    ip.txt('-' * 63 + '\n')
    b = np.array(b)
    se = np.array(se)
    tab = np.vstack([b, se, b / se, 2 * sps.t.sf(np.abs(b / se), df), b - crit * se, b + crit * se,
                     np.full_like(b, df), np.full_like(b, crit), np.zeros_like(b)])
    T = E.Matrix(tab, ['b', 'se', 't', 'pvalue', 'll', 'ul', 'df', 'crit', 'eform'], names)
    ip.set_r(matrices={'table': T})
    ip.set_estimation({'names': names, 'b': b, 'V': np.diag(se ** 2), 'sample': base,
                       'scalars': {'N': N, 'df_r': df}, 'macros': {'cmd': 'mean'}})
    ip.r.matrices['table'] = T


# ------------------------------------------------------------------ correlate / pwcorr
@command('correlate', 'pwcorr')
def cmd_correlate(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))
    base = ip.mark(p)
    k = len(vars_)
    X = np.column_stack([d.cols[v] for v in vars_])
    if cmd == 'correlate':
        sel = base & ~np.isnan(X).any(axis=1)
        C = np.corrcoef(X[sel].T)
        ip.txt(f'(obs={comma_int(int(sel.sum()))})\n\n')
        _corr_table(ip, vars_, C, None, None)
        ip.txt('\n')
        ip.set_r(scalars={'N': int(sel.sum()), 'rho': C[0, 1] if k > 1 else 1.0},
                 matrices={'C': E.Matrix(C, vars_, vars_)})
        return
    C = np.eye(k)
    P = np.zeros((k, k))
    Nn = np.zeros((k, k))
    for i in range(k):
        for j in range(i):
            s = base & ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
            r = np.corrcoef(X[s, i], X[s, j])[0, 1]
            n = s.sum()
            t = r * math.sqrt((n - 2) / (1 - r * r)) if abs(r) < 1 else np.inf
            C[i, j] = C[j, i] = r
            P[i, j] = P[j, i] = 2 * sps.t.sf(abs(t), n - 2)
            Nn[i, j] = n
    star = float(p.opts.get('star')) if p.opts.has('star') else None
    ip.txt('\n')
    _corr_table(ip, vars_, C, P if (star or p.opts.has('sig')) else None, star, sig=p.opts.has('sig'), pw=True)
    ip.set_r(matrices={'C': E.Matrix(C, vars_, vars_)})


def _corr_table(ip, vars_, C, P, star, sig=False, pw=False):
    """correlate / pwcorr matrix as Stata 19: blocks of 7 columns, cells 9 wide; pwcorr keeps a star column
    and, with sig, a row of p-values and an empty row under each variable."""
    k = len(vars_)
    for j0 in range(0, k, 7):
        if j0:
            ip.txt('\n')
        js = list(range(j0, min(k, j0 + 7)))
        ip.txt(f'{"":>13}|' + ''.join(f'{abbrev(vars_[j], 8):>9}' for j in js) + '\n')
        ip.txt('-' * 13 + '+' + '-' * (9 * len(js)) + '\n')
        for i in range(j0, k):
            ip.txt(f'{abbrev(vars_[i]):>12} |')
            cells = ' ' if pw else ''
            for j in js:
                if j > i:
                    break
                v = '1.0000' if i == j else f'{C[i, j]:.4f}'
                st = '*' if (star and P is not None and i != j and P[i, j] < star) else ' '
                cells += (f'{v:>8}' + st) if pw else f'{v:>9}'
            ip.res((cells if pw else cells.rstrip()) + '\n')
            if sig and P is not None:
                pv = ' ' + ''.join(f'{P[i, j]:>8.4f} ' for j in js if j < i)
                ip.txt(f'{"":>12} |')
                ip.res(pv.rstrip() + '\n')
                ip.txt(f'{"":>12} |\n')


