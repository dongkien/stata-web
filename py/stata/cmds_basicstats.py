"""Basic statistics, distribution displays, graphs and post-estimation commands.

total, ratio, tabi, bitest, bitesti, esize, esizei, sfrancia, stem, lv, cumul,
ladder, gladder, boxcox, lowess, graph pie, dotplot, graph dot, predictnl,
contrast, pwcompare, cnsreg, mvreg.

Layouts and formulas follow the Stata 19 ado sources (tabi.ado, bitesti.ado,
_esize_calculations.ado, sfrancia.ado, stem.ado, lv.ado, cumul.ado, ladder.ado,
sktest.ado, gladder.ado, boxcox.ado, lowess.ado, predictnl.ado, cnsreg.ado,
mvreg.ado); built-in commands (total, ratio, contrast, pwcompare, _LOWESS) were
matched against Stata MP 19 output.
"""
import math
import re

import numpy as np
from scipy import stats as sps
from scipy import optimize as sopt

from . import expr as E
from .cmds_stats import by_loop
from .design import coef_table, build_design, Col
from .errors import StataError
from .fmt import g_fmt, fmt_num, comma_int, abbrev, num_to_macro
from .interp import command, alias, canon_coef
from .syntax import parse_command, split_top, unquote, find_top, Options, parse_numlist

alias('esize', 'esiz')
alias('sfrancia', 'sfran', 'sfranc', 'sfranci')
alias('ladder', 'ladde')
alias('lowess', 'lowes')
alias('predictnl', 'predictn')
alias('contrast', 'contr', 'contra', 'contras')
alias('pwcompare', 'pwcomp', 'pwcompa', 'pwcompar')
alias('dotplot', 'dotp', 'dotpl', 'dotplo')


# ====================================================================== helpers
def _G(x, w=9):
    return f'{g_fmt(x, w):>{w}}'


def _isnan(x):
    try:
        return x is None or math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def _level(ip, p):
    lv = p.opts.get('level', 1)
    if lv in (None, ''):
        return float(ip.globals.get('S_level', '95') or 95)
    v = float(lv)
    if v < 10 or v > 99.99:
        raise StataError('level() must be between 10 and 99.99 inclusive', 198)
    return v


def _lab(d, v, val):
    if d.isstr(v):
        return str(val)
    t = d.value_text(v, val)
    return t if t is not None else g_fmt(val)


def _gc_fmt(x, w=9):
    """Stata %w.0gc: %w.0g with thousands separators (the commas take room from the digits)."""
    if _isnan(x):
        return '.'
    ax = abs(float(x))
    intd = len(str(int(ax))) if ax >= 1 else 1
    nc = (intd - 1) // 3
    s = g_fmt(x, w - nc)
    if 'e' in s:
        return g_fmt(x, w)
    neg = s.startswith('-')
    body = s[1:] if neg else s
    ip_, _, dp = body.partition('.')
    if ip_.isdigit() and len(ip_) > 3:
        ip_ = f'{int(ip_):,}'
    body = ip_ + ('.' + dp if dp else '')
    return ('-' + body) if neg else body


def _var_fmt(d, v):
    """%9.0g-type display format used by lv/stem for variable v (Stata keeps f/g, fc/gc, sets width 9)."""
    f = d.formats.get(v, '%9.0g') or '%9.0g'
    m = re.match(r'^%-?(\d+)([.,]\d+)([fg])(c?)$', f)
    if m:
        return '%9' + m.group(2) + m.group(3) + m.group(4)
    return '%9.0g'


def _fmt(x, f):
    """Apply a %9.dg/f[c] format (right-aligned in 9)."""
    m = re.match(r'^%(\d+)[.,](\d+)([fg])(c?)$', f)
    if not m:
        return _G(x)
    w, dd, t, c = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
    if _isnan(x):
        return f'{".":>{w}}'
    if t == 'g' and dd == 0:
        s = _gc_fmt(x, w) if c else g_fmt(x, w)
    elif t == 'f':
        s = f'{x:,.{dd}f}' if c else f'{x:.{dd}f}'
        if re.fullmatch(r'-0\.?0*', s):
            s = s[1:]
    else:
        s = fmt_num(x, f'%{w}.{dd}g').strip()
    return f'{s:>{w}}'


def _sample_vars(ip, p, d, vars_):
    base = ip.mark(p)
    for v in vars_:
        x = d.cols[v]
        base &= (x != '') if d.isstr(v) else ~np.isnan(x)
    return base


def _over_cells(ip, d, over, base):
    """over(varlist): list of (label_text, name_prefix, mask) for each observed combination."""
    ovs = d.expand_varlist(split_top(over))
    for o in ovs:
        x = d.cols[o]
        base &= (x != '') if d.isstr(o) else ~np.isnan(x)
    keys = sorted(set(tuple(d.cols[o][i] for o in ovs) for i in np.flatnonzero(base)))
    cells = []
    for k in keys:
        m = base.copy()
        for o, val in zip(ovs, k):
            m &= d.cols[o] == val
        lab = ', '.join(_lab(d, o, val) for o, val in zip(ovs, k)) if len(ovs) > 1 else _lab(d, ovs[0], k[0])
        nm = '#'.join(f'{num_to_macro(val) if not isinstance(val, str) else val}.{o}' for o, val in zip(ovs, k))
        cells.append((lab, nm, m, k))
    return ovs, cells, base


def _est_table(ip, title, N, heads, rows, level, colname, extra_head=None, legend=None):
    """Mean/total/ratio style table.  rows: list of (head_index, label, b, se, lo, hi)."""
    labs = [r[1] for r in rows]
    lw = max([12] + [len(t) + (1 if h is not None else 0) for t, h in zip(labs, [heads[r[0]] for r in rows])] + [len(h) for h in heads if h is not None])
    lw = min(lw, 32)
    width = lw + 2 + 48
    right = 'Number of obs = ' + comma_int(N)
    ip.txt('\n' + title + ' ' * max(1, width - len(title) - len(right)))
    ip.txt(right[:16])
    ip.res(right[16:] + '\n')
    if legend:
        ip.txt('\n')
        for nm, txt in legend:
            ip.txt(f'{nm:>{lw + 1}}: {txt}\n')
    ip.txt('\n' + '-' * width + '\n')
    if extra_head:
        ip.txt(' ' * (lw + 1) + '|' + extra_head + '\n')
    ls = num_to_macro(level)
    se_lab = 'std. err.' if extra_head else 'Std. err.'
    ip.txt(' ' * (lw + 1) + f'| {colname:>10}   {se_lab}     [{ls}% conf. interval]\n')
    ip.txt('-' * (lw + 1) + '+' + '-' * 48 + '\n')
    prev = None
    for hi_, lab, b, se, lo, hi in rows:
        if heads[hi_] is not None:
            if hi_ != prev:
                if prev is not None:
                    ip.txt(' ' * (lw + 1) + '|\n')
                ip.txt(f'{abbrev(heads[hi_], lw):>{lw}} |\n')
            ip.txt(f'{lab[:lw - 1]:>{lw - 1}}  |')
        else:
            ip.txt(f'{abbrev(lab, lw):>{lw}} |')
        prev = hi_
        ip.res(f'  {_G(b)}  {_G(se)}     {_G(lo)}   {_G(hi)}\n')
    ip.txt('-' * width + '\n')


def _table_matrix(b, se, df, crit, lo, hi, names):
    with np.errstate(all='ignore'):
        t = b / se
        pv = 2 * sps.t.sf(np.abs(t), df)
    tab = np.vstack([b, se, t, pv, lo, hi, np.full_like(b, df), np.full_like(b, crit), np.zeros_like(b)])
    return E.Matrix(tab, ['b', 'se', 't', 'pvalue', 'll', 'ul', 'df', 'crit', 'eform'], names)


# ====================================================================== total
@command('total')
def cmd_total(ip, cmd, rest, by):
    if by:
        raise StataError('total may not be combined with by', 190)
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'total':
            ip.est['replay'](ip)
            return
        raise StataError('varlist required', 100)
    vars_ = d.expand_varlist(toks)
    for v in vars_:
        if d.isstr(v):
            raise StataError(f'string variables not allowed in varlist; {v} is a string variable', 109)
    level = _level(ip, p)
    base = _sample_vars(ip, p, d, vars_)
    w = None
    if p.weight:
        w = np.asarray(E.eval_expr(p.weight[1], E.Ctx(ip, d)), float) * np.ones(d.n)
        base &= ~np.isnan(w)
    over = p.opts.get('over') if p.opts.has('over') else None
    if over:
        ovs, cells, base = _over_cells(ip, d, over, base)
    N = int(base.sum()) if (w is None or p.weight[0] != 'fweight') else int(np.sum(w[base]))
    if N == 0:
        raise StataError('no observations', 2000)
    idx = np.flatnonzero(base)
    ww = np.ones(idx.size) if w is None else w[idx]
    fw = w is not None and p.weight[0] == 'fweight'
    items = []     # (var, cell) ; z vector over sample
    for v in vars_:
        x = d.cols[v][idx].astype(float)
        if over:
            for lab, nm, m, k in cells:
                items.append((v, lab, nm, x * m[idx], int(m[idx].sum()), m[idx]))
        else:
            items.append((v, None, None, x, idx.size, None))
    Z = np.column_stack([(it[3] if fw else it[3] * ww) for it in items])
    b = (Z * (ww[:, None] if fw else 1)).sum(axis=0)
    gmasks = [m[idx] for _, _, m, _ in cells] if over else [np.ones(idx.size, dtype=bool)]
    V = np.zeros((len(items), len(items)))
    for gm in gmasks:
        # over(): each group is treated separately (no covariance across groups)
        cols_ = [k for k, it in enumerate(items) if not over or np.array_equal(gm, it[5])]
        Zg = Z[np.ix_(gm, cols_)]
        wg = ww[gm]
        if fw:
            ng = float(wg.sum())
            D = Zg - (Zg * wg[:, None]).sum(axis=0) / ng
            Vg = (D * wg[:, None]).T @ D * ng / (ng - 1) if ng > 1 else np.full((len(cols_),) * 2, np.nan)
        else:
            ng = Zg.shape[0]
            D = Zg - Zg.mean(axis=0)
            Vg = ng / (ng - 1) * D.T @ D if ng > 1 else np.full((len(cols_),) * 2, np.nan)
        V[np.ix_(cols_, cols_)] = Vg
    se = np.sqrt(np.diag(V))
    df = N - 1
    crit = sps.t.ppf((1 + level / 100) / 2, df)
    lo, hi = b - crit * se, b + crit * se
    if over:
        names = [f'c.{it[0]}@{it[2]}' for it in items]
        heads = [f'c.{v}@{"#".join(ovs)}' for v in vars_]
        rows = [(vars_.index(it[0]), it[1], b[k], se[k], lo[k], hi[k]) for k, it in enumerate(items)]
    else:
        names = list(vars_)
        heads = [None] * len(vars_)
        rows = [(k, v, b[k], se[k], lo[k], hi[k]) for k, v in enumerate(vars_)]
    title = 'Total estimation'

    def replay(ip_):
        _est_table(ip_, title, N, heads, rows, level, 'Total')
    K = len(items)
    est = {'names': names, 'b': b, 'V': V, 'sample': base.copy(), 'cmd': 'total', 'df_r': df, 'stat': 't',
           'scalars': {'df_r': df, 'N_over': len(cells) if over else 1, 'N': N, 'k_eq': 1,
                       'rank': int(np.linalg.matrix_rank(V)) if K else 0},
           'macros': {'cmdline': ('total ' + rest.strip()).strip(), 'cmd': 'total', 'vce': 'analytic',
                      'title': title, 'estat_cmd': 'estat_vce_only', 'varlist': ' '.join(vars_),
                      'marginsnotok': '_ALL', 'properties': 'b V'},
           'matrices': {'_N': E.Matrix(np.array([[it[4] for it in items]], float), ['y1'], names),
                        'error': E.Matrix(np.zeros((1, K)), ['y1'], names)}}
    if over:
        est['macros']['over'] = ' '.join(ovs)
        est['macros']['over_namelist'] = ' '.join(c[1].split('.')[0] if len(ovs) == 1 else c[1] for c in cells)
        est['macros']['over_labels'] = ' '.join((f'"{c[0]}"' if ' ' in c[0] else c[0]) for c in cells)
    if p.weight:
        est['macros']['wtype'] = p.weight[0]
        est['macros']['wexp'] = '= ' + p.weight[1]
    est['replay'] = replay
    ip.set_estimation(est)
    replay(ip)
    ip.set_r(matrices={'table': _table_matrix(b, se, df, crit, lo, hi, names)})


# ====================================================================== ratio
def _ratio_specs(body):
    specs = []
    toks = split_top(body)
    k = 0
    for t in toks:
        t = t.strip()
        if t.startswith('(') and t.endswith(')'):
            t = t[1:-1].strip()
        m = re.match(r'^(?:([A-Za-z_]\w*)\s*:\s*)?(.+?)\s*/\s*(.+)$', t)
        if not m:
            raise StataError('invalid ratio specification', 198)
        k += 1
        specs.append((m.group(1) or f'_ratio_{k}', m.group(2).strip(), m.group(3).strip()))
    return specs


@command('ratio')
def cmd_ratio(ip, cmd, rest, by):
    if by:
        raise StataError('ratio may not be combined with by', 190)
    p = parse_command(rest)
    d = ip.data
    if not p.body.strip():
        if ip.est and ip.est.get('cmd') == 'ratio':
            ip.est['replay'](ip)
            return
        raise StataError('varlist required', 100)
    # "ratio a/b" may be split by the tokenizer around '/', join first
    body = re.sub(r'\s*/\s*', '/', p.body.strip())
    specs = _ratio_specs(body)
    specs = [(nm, d.resolve(a), d.resolve(b_)) for nm, a, b_ in specs]
    level = _level(ip, p)
    allv = []
    for _, a, b_ in specs:
        for v in (a, b_):
            if v not in allv:
                allv.append(v)
    base = _sample_vars(ip, p, d, allv)
    over = p.opts.get('over') if p.opts.has('over') else None
    if over:
        ovs, cells, base = _over_cells(ip, d, over, base)
    idx = np.flatnonzero(base)
    n = idx.size
    if n == 0:
        raise StataError('no observations', 2000)
    items, Zs = [], []
    for nm, a, b_ in specs:
        y = d.cols[a][idx].astype(float)
        x = d.cols[b_][idx].astype(float)
        cl = cells if over else [(None, None, base, None)]
        for lab, cn, m, k in cl:
            g = m[idx].astype(float)
            X = float(np.sum(g * x))
            R = float(np.sum(g * y)) / X if X != 0 else np.nan
            Zs.append(g * (y - R * x) / X if X != 0 else np.full(n, np.nan))
            items.append((nm, lab, cn, R, int(g.sum())))
    Z = np.column_stack(Zs)
    V = np.zeros((len(items), len(items)))
    gl = [m[idx] for _, _, m, _ in cells] if over else [np.ones(n, dtype=bool)]
    for gi, gm in enumerate(gl):
        cols_ = [k for k in range(len(items)) if not over or k % len(cells) == gi]
        Zg = Z[np.ix_(gm, cols_)]
        ng = Zg.shape[0]
        D = Zg - Zg.mean(axis=0)
        V[np.ix_(cols_, cols_)] = ng / (ng - 1) * D.T @ D if ng > 1 else np.nan
    b = np.array([it[3] for it in items])
    se = np.sqrt(np.diag(V))
    df = n - 1
    crit = sps.t.ppf((1 + level / 100) / 2, df)
    lo, hi = b - crit * se, b + crit * se
    snames = [s[0] for s in specs]
    if over:
        names = [f'c.{it[0]}@{it[2]}' for it in items]
        heads = [f'c.{s}@{"#".join(ovs)}' for s in snames]
        rows = [(snames.index(it[0]), it[1], b[k], se[k], lo[k], hi[k]) for k, it in enumerate(items)]
    else:
        names = snames
        heads = [None] * len(snames)
        rows = [(k, s, b[k], se[k], lo[k], hi[k]) for k, s in enumerate(snames)]
    title = 'Ratio estimation'
    legend = [(s[0], f'{s[1]}/{s[2]}') for s in specs]

    def replay(ip_):
        _est_table(ip_, title, n, heads, rows, level, 'Ratio', extra_head=' ' * 13 + 'Linearized', legend=legend)
    K = len(items)
    est = {'names': names, 'b': b, 'V': V, 'sample': base.copy(), 'cmd': 'ratio', 'df_r': df, 'stat': 't',
           'scalars': {'df_r': df, 'N_over': len(cells) if over else 1, 'N': n, 'k_eq': 1,
                       'rank': int(np.linalg.matrix_rank(V)) if K else 0},
           'macros': {'cmdline': ('ratio ' + rest.strip()).strip(), 'cmd': 'ratio', 'vce': 'linearized',
                      'vcetype': 'Linearized', 'title': title, 'namelist': ' '.join(snames),
                      'estat_cmd': 'estat_vce_only', 'varlist': ' '.join(allv), 'marginsnotok': '_ALL',
                      'properties': 'b V'},
           'matrices': {'_N': E.Matrix(np.array([[it[4] for it in items]], float), ['y1'], names),
                        'error': E.Matrix(np.zeros((1, K)), ['y1'], names)}}
    if over:
        est['macros']['over'] = ' '.join(ovs)
    est['replay'] = replay
    ip.set_estimation(est)
    replay(ip)
    ip.set_r(matrices={'table': _table_matrix(b, se, df, crit, lo, hi, names)})


# ====================================================================== tabi
def _fisher_tables(T):
    """Exact test for an r x c table with fixed margins: (P(observed), two-sided p, list of probs)."""
    T = np.asarray(T, dtype=int)
    rs, cs = T.sum(axis=1), T.sum(axis=0)
    N = int(T.sum())
    lf = [0.0] * (N + 1)
    for i in range(2, N + 1):
        lf[i] = lf[i - 1] + math.log(i)
    const = sum(lf[r] for r in rs) + sum(lf[c] for c in cs) - lf[N]
    probs = []
    r_, c_ = T.shape
    count = [0]

    def rec(col, rem_rows, acc):
        if col == c_ - 1:
            probs.append(math.exp(const - acc - sum(lf[x] for x in rem_rows)))
            return
        need = cs[col]

        def fill(i, left, rr, a):
            if i == r_ - 1:
                if left <= rr[i]:
                    nr = list(rr)
                    nr[i] -= left
                    count[0] += 1
                    if count[0] > 2_000_000:
                        raise StataError('table too large for exact test', 910)
                    rec(col + 1, nr, a + lf[left])
                return
            later = sum(rr[i + 1:])
            for x in range(max(0, left - later), min(left, rr[i]) + 1):
                nr = list(rr)
                nr[i] -= x
                fill(i + 1, left - x, nr, a + lf[x])
        fill(0, need, list(rem_rows), acc)
    rec(0, list(rs), 0.0)
    pobs = math.exp(const - sum(lf[x] for x in T.ravel()))
    p2 = sum(q for q in probs if q <= pobs * (1 + 1e-7))
    return pobs, min(1.0, p2)


def _tab2_counts(ip, T, rlabs, clabs, rname, cname, opts):
    row = opts.has('row', 1)
    col = opts.has('column', 3)
    cell = opts.has('cell', 2)
    exp_ = opts.has('expected', 3)
    nofreq = opts.has('nofreq', 5)
    rs, cs = T.sum(axis=1), T.sum(axis=0)
    tot = T.sum()
    Ex = np.outer(rs, cs) / tot if tot else T * 0.0
    keys = []
    if not nofreq:
        keys.append('frequency')
    if exp_:
        keys.append('expected frequency')
    if row:
        keys.append('row percentage')
    if col:
        keys.append('column percentage')
    if cell:
        keys.append('cell percentage')
    ip.txt('\n')
    if len(keys) > 1:
        kw = max([19] + [len(k) + 2 for k in keys])
        ip.txt('+' + '-' * kw + '+\n|' + ' Key'.ljust(kw) + '|\n|' + '-' * kw + '|\n')
        for k in keys:
            ip.txt('|' + k.center(kw) + '|\n')
        ip.txt('+' + '-' * kw + '+\n\n')
    nc = len(clabs)
    W = 11 * nc
    head = abbrev(cname, W)
    pad = (W - len(head) + 1) // 2
    ip.txt(f'{"":>10} |' + ' ' * pad + head + '\n')
    ip.txt(f'{abbrev(rname, 10):>10} |' + ''.join(f'{l[:10]:>10} ' for l in clabs) + '|     Total\n')
    sep = '-' * 11 + '+' + '-' * W + '+' + '-' * 10 + '\n'
    ip.txt(sep)
    multi = len(keys) > 1

    def lines(vals_c, tot_c):
        out = []
        if not nofreq:
            out.append(([comma_int(v) for v in vals_c], comma_int(tot_c)))
        return out

    def block(lab, freq, ftot, rowi):
        first = True

        def emit(cells, total):
            nonlocal first
            ip.txt(f'{(lab if first else "")[:10]:>10} |')
            ip.res(''.join(f'{c:>10} ' for c in cells))
            ip.txt('|')
            ip.res(f'{total:>10} \n')
            first = False
        if not nofreq:
            emit([comma_int(v) for v in freq], comma_int(ftot))
        if exp_:
            ex = Ex[rowi] if rowi is not None else cs
            emit([f'{v:.1f}' for v in ex], f'{(rs[rowi] if rowi is not None else tot):.1f}')
        if row:
            emit([f'{100 * v / ftot:.2f}' if ftot else '.' for v in freq], '100.00')
        if col:
            emit([f'{100 * v / c:.2f}' if c else '.' for v, c in zip(freq, cs)],
                 f'{100 * ftot / tot:.2f}' if tot else '.')
        if cell:
            emit([f'{100 * v / tot:.2f}' for v in freq], f'{100 * ftot / tot:.2f}')
    for i, l in enumerate(rlabs):
        block(l, T[i], rs[i], i)
        if multi and i < len(rlabs) - 1:
            ip.txt(sep)
    ip.txt(sep)
    block('Total', cs, tot, None)
    return rs, cs, tot, Ex


def _tab2_stats(ip, T, rs, cs, tot, Ex, opts, res):
    r_, c_ = T.shape
    df = (r_ - 1) * (c_ - 1)
    did = False

    def line(lab, s):
        nonlocal did
        if not did:
            ip.txt('\n')
            did = True
        ip.txt(f'{lab:>25} = ')
        ip.res(s + '\n')
    if opts.has('chi2', 2):
        with np.errstate(all='ignore'):
            chi2 = float(np.nansum((T - Ex) ** 2 / Ex))
        pv = sps.chi2.sf(chi2, df) if df > 0 else np.nan
        res['chi2'] = chi2
        res['p'] = pv
        if not did:
            ip.txt('\n')
            did = True
        ip.txt(f'{"Pearson chi2(" + str(df) + ")":>25} = ')
        ip.res(f'{chi2:8.4f}')
        ip.txt('   Pr = ')
        ip.res(f'{pv:5.3f}\n')
    if opts.has('lrchi2', 3):
        with np.errstate(all='ignore'):
            g2 = float(2 * np.nansum(np.where(T > 0, T * np.log(T / Ex), 0.0)))
        pv = sps.chi2.sf(g2, df) if df > 0 else np.nan
        res['chi2_lr'] = g2
        res['p_lr'] = pv
        if not did:
            ip.txt('\n')
            did = True
        ip.txt(f'{"Likelihood-ratio chi2(" + str(df) + ")":>25} = ')
        ip.res(f'{g2:8.4f}')
        ip.txt('   Pr = ')
        ip.res(f'{pv:5.3f}\n')
    if opts.has('V'):
        with np.errstate(all='ignore'):
            chi2 = float(np.nansum((T - Ex) ** 2 / Ex))
        if r_ == 2 and c_ == 2:
            V = (T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0]) / math.sqrt(rs[0] * rs[1] * cs[0] * cs[1])
        else:
            V = math.sqrt(chi2 / tot / (min(r_, c_) - 1))
        res['CramersV'] = V
        line("Cramér's V", f'{V:8.4f}')
    if opts.has('exact', 1):
        pobs, p2 = _fisher_tables(T)
        res['p_exact'] = p2
        if not did:
            ip.txt('\n')
            did = True
        ip.txt(f'{"Fisher" + chr(39) + "s exact":>25} = ')
        ip.res(f'{p2:>21.3f}\n')
        if r_ == 2 and c_ == 2:
            a = int(T[0, 0])
            hg = sps.hypergeom(int(tot), int(cs[0]), int(rs[0]))
            ea = rs[0] * cs[0] / tot
            p1 = float(hg.cdf(a)) if a <= ea else float(hg.sf(a - 1))
            p1 = min(p1, 1.0)
            res['p1_exact'] = p1
            ip.txt(f'{"1-sided Fisher" + chr(39) + "s exact":>25} = ')
            ip.res(f'{p1:>21.3f}\n')


@command('tabi')
def cmd_tabi(ip, cmd, rest, by):
    k = find_top(rest, ',')
    main = rest if k < 0 else rest[:k]
    opts = Options(rest[k + 1:] if k >= 0 else '')
    rows = [r.split() for r in main.split('\\')]
    if not rows or not rows[0]:
        raise StataError('invalid syntax', 198)
    ncol = len(rows[0])
    if len(rows) > 1 and ncol < 2:
        raise StataError('too few columns', 198)
    T = []
    for r in rows:
        if len(r) != ncol:
            raise StataError('invalid syntax', 198)
        vals = []
        for t in r:
            try:
                v = float(t)
            except ValueError:
                raise StataError(f"'{t}' found where integer expected", 7)
            if v != int(v):
                raise StataError(f"'{t}' found where integer expected", 7)
            if v < 0:
                raise StataError('may not use noninteger frequency weights', 411)
            vals.append(int(v))
        T.append(vals)
    T = np.array(T, dtype=float)
    known = [n for n in opts.names() if n.lower() != 'replace']
    if not known:
        opts = Options('exact' if T.shape == (2, 2) else 'chi2')
    if T.shape[0] == 1:
        # one-way: like tabulate col [fw=pop]
        tot = T.sum()
        ip.txt(f'\n{"col":>10} |      Freq.     Percent        Cum.\n')
        ip.txt('-' * 11 + '+-----------------------------------\n')
        cum = 0
        for j, c in enumerate(T[0], 1):
            if c == 0:
                continue
            cum += c
            ip.txt(f'{j:>10} |')
            ip.res(f'{comma_int(c):>11}{100 * c / tot:>12.2f}{100 * cum / tot:>12.2f}\n')
        ip.txt('-' * 11 + '+-----------------------------------\n')
        ip.txt(f'{"Total":>10} |')
        ip.res(f'{comma_int(tot):>11}{100.0:>12.2f}\n')
        ip.set_r(scalars={'N': tot, 'r': int((T[0] > 0).sum())})
        return
    # rows/columns with zero totals are dropped, as with tabulate [fw=pop]
    keep_r = T.sum(axis=1) > 0
    keep_c = T.sum(axis=0) > 0
    rl = [str(i + 1) for i in range(T.shape[0]) if keep_r[i]]
    cl = [str(j + 1) for j in range(T.shape[1]) if keep_c[j]]
    T = T[keep_r][:, keep_c]
    rs, cs, tot, Ex = _tab2_counts(ip, T, rl, cl, 'row', 'col', opts)
    res = {}
    _tab2_stats(ip, T, rs, cs, tot, Ex, opts, res)
    out = {}
    for kk in ('p1_exact', 'p_exact', 'CramersV', 'p_lr', 'chi2_lr', 'p', 'chi2'):
        if kk in res:
            out[kk] = res[kk]
    out.update({'c': len(cl), 'r': len(rl), 'N': tot})
    ip.set_r(scalars=out)


# ====================================================================== bitest / bitesti
def _binom_ge(n, k, p):
    """Stata Binomial(n,k,p) = Pr(X >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sps.binom.sf(k - 1, n, p))


def _lnbidens(n, k, p):
    if k < 0 or k > n:
        return math.inf
    return -(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
             + k * math.log(p) + (n - k) * math.log1p(-p))


def _oppo_tail(n, kobs, pin):
    if abs(pin - 0.5) < 1e-7:
        return n - kobs
    pobs = _lnbidens(n, kobs, pin)
    peps = pobs * 1e-7
    if kobs > n * pin:
        p, k = 1 - pin, n - kobs
    else:
        p, k = pin, kobs
    lo = int(n * p + 1e-7)
    if k == lo:
        if _lnbidens(n, k + 1, p) >= pobs - peps:
            return n - k - 1 if kobs > n * pin else k + 1
        lo = k + 1
    kopp = None
    for j in range(lo, n + 2):
        if _lnbidens(n, j, p) >= pobs - peps and _lnbidens(n, j - 1, p) < pobs:
            kopp = j
            break
    if kopp is None:
        kopp = n + 1
    if kobs > n * pin:
        kopp = n - kopp
    return kopp


def _bitesti(ip, n, k, p, xname=None, detail=False):
    if n < 1:
        raise StataError('invalid number of trials', 2001)
    if k < 0 or k > n:
        raise StataError('invalid number of successes', 450)
    if p <= 0 or p >= 1:
        raise StataError('invalid success probability', 450)
    kopp = _oppo_tail(n, k, p)
    ip.txt('\nBinomial probability test\n\n')
    if xname:
        ip.txt('    Variable |' + ' ' * 12 + 'N   Observed k   Expected k   Assumed p   Observed p\n')
        ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
        ip.txt(f'{abbrev(xname, 12):>12} |')
    else:
        ip.txt(' ' * 12 + 'N   Observed k   Expected k   Assumed p   Observed p\n')
        ip.txt('-' * 64 + '\n')
    expk = n * p
    ip.res(f'{comma_int(n):>13} {comma_int(k):>12} {_gc_fmt(expk, 12):>12} {p:11.5f} {k / n:12.5f}\n')
    p_u = _binom_ge(n, k, p)
    p_l = _binom_ge(n, n - k, 1 - p)
    r = {'p_u': p_u, 'p_l': p_l, 'N': n, 'P_p': p, 'k': k}
    kc = f'{k:,}'
    col = 3

    def dione(kk, pv, coleq, sign, note):
        s = ' ' * (col - 1) + f'Pr(k {sign}= '
        ip.txt(s)
        ip.res(kk)
        ip.txt(')')
        ip.txt(' ' * max(0, coleq - 1 - len(s) - len(kk) - 1) + '= ')
        ip.res(f'{pv:8.6f}')
        ip.txt(f'  ({note})\n' if note else '\n')
    if kopp == -1 or kopp == n + 1:
        coleq = col + len(kc) + 10
        ip.txt('\n')
        dione(kc, p_u, coleq, '>', 'one-sided test')
        dione(kc, p_l, coleq, '<', 'one-sided test')
        r['k_opp'] = np.nan
        if k > n * p:
            r['p'] = p_u
            dione(kc, p_u, coleq, '>', 'two-sided test')
            ip.txt('\n' + ' ' * (col - 1) + 'note: lower tail of two-sided p-value is empty\n')
        else:
            r['p'] = p_l
            dione(kc, p_l, coleq, '<', 'two-sided test')
            ip.txt('\n' + ' ' * (col - 1) + 'note: upper tail of two-sided p-value is empty\n')
    else:
        k1, k2 = min(k, kopp), max(k, kopp)
        k1c, k2c = f'{k1:,}', f'{k2:,}'
        r['p'] = min(1.0, _binom_ge(n, k2, p) + _binom_ge(n, n - k1, 1 - p))
        r['k_opp'] = kopp
        coleq = col + len(k1c + k2c) + 19
        ip.txt('\n')
        dione(kc, p_u, coleq, '>', 'one-sided test')
        dione(kc, p_l, coleq, '<', 'one-sided test')
        s = ' ' * (col - 1) + 'Pr(k <= '
        ip.txt(s)
        ip.res(k1c)
        ip.txt(' or k >= ')
        ip.res(k2c)
        ip.txt(')')
        used = len(s) + len(k1c) + 9 + len(k2c) + 1
        ip.txt(' ' * max(0, coleq - 1 - used) + '= ')
        ip.res(f'{r["p"]:8.6f}')
        ip.txt('  (two-sided test)\n')
    if detail:
        def dens(kk):
            if kk < 0 or kk > n:
                return 0.0
            return float(sps.binom.pmf(kk, n, p))
        r['P_k'] = dens(k)
        ip.txt('\n')
        coleq = col + len(kc) + 10 if (kopp == -1 or kopp == n + 1) else col + len(f'{min(k, kopp):,}{max(k, kopp):,}') + 19
        dione(kc, r['P_k'], coleq, '=', 'observed')
        if not _isnan(r['k_opp']):
            k1 = r['k_opp'] - int(np.sign(r['k_opp'] - k))
            if k1 != k and k1 != r['k_opp']:
                r['k_nopp'] = k1
        else:
            r['k_nopp'] = 0 if kopp == -1 else n
        if 'k_nopp' in r:
            r['P_noppk'] = dens(r['k_nopp'])
            dione(f'{int(r["k_nopp"]):,}', r['P_noppk'], coleq, '=', None)
        if not _isnan(r['k_opp']):
            r['P_oppk'] = dens(r['k_opp'])
            dione(f'{int(r["k_opp"]):,}', r['P_oppk'], coleq, '=', 'opposite extreme')
    order = ['k_opp', 'p', 'k', 'P_p', 'N', 'p_l', 'p_u']
    if detail:
        order = ['P_oppk', 'P_noppk', 'k_nopp', 'P_k'] + order
    ip.set_r(scalars={kk: r[kk] for kk in order if kk in r})
    ip.globals['S_1'] = num_to_macro(p_u)
    ip.globals['S_2'] = num_to_macro(p_l)
    ip.globals['S_3'] = num_to_macro(r['p'])


@command('bitesti')
def cmd_bitesti(ip, cmd, rest, by):
    k = find_top(rest, ',')
    main = rest if k < 0 else rest[:k]
    opts = Options(rest[k + 1:] if k >= 0 else '')
    toks = main.split()
    if len(toks) != 3:
        raise StataError('you must specify number of trials, number of successes, and success probability; '
                         'syntax is bitesti #N #succ #p', 198)
    n = float(toks[0])
    if n != int(n):
        raise StataError('invalid number of trials', 7)
    n = int(n)
    kk = float(toks[1])
    if kk != int(kk):
        kk = round(kk * n)
    p = float(ip.eval_scalar(toks[2]))
    _bitesti(ip, n, int(kk), p, xname=opts.get('xname', 2) or None, detail=opts.has('detail', 1))


@command('bitest')
def cmd_bitest(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    m = re.match(r'^\s*(\S+)\s*==?\s*(.+?)\s*$', p.body)
    if not m:
        raise StataError('invalid syntax', 198)
    v = d.resolve(m.group(1))
    pr = float(ip.eval_scalar(m.group(2)))
    w = None
    if p.weight:
        w = np.asarray(E.eval_expr(p.weight[1], E.Ctx(ip, d)), float) * np.ones(d.n)

    def run(extra):
        s = ip.mark(p) & extra & ~np.isnan(d.cols[v])
        if w is not None:
            s &= ~np.isnan(w)
        if not s.any():
            raise StataError('no observations', 2000)
        x = d.cols[v][s]
        if np.any((x != 0) & (x != 1)):
            raise StataError(f'{v} is not a 0/1 variable', 450)
        ww = w[s] if w is not None else np.ones(x.size)
        _bitesti(ip, int(round(ww.sum())), int(round((ww * x).sum())), pr, xname=v, detail=p.opts.has('detail', 1))
    by_loop(ip, by, run)


# ====================================================================== esize / esizei
def _npnt(df, t, prob):
    """Noncentrality parameter ncp with nt(df, ncp) cdf at t equal to prob (Stata npnt())."""
    def f(nc):
        v = float(sps.nct.cdf(t, df, nc))
        if math.isnan(v):
            v = 0.0 if nc > t else 1.0
        return v - prob
    lo, hi = t - 10, t + 10
    while f(lo) < 0:
        lo -= 10
    while f(hi) > 0:
        hi += 10
    return sopt.brentq(f, lo, hi, xtol=1e-13, rtol=1e-15, maxiter=500)


def _esize_calc(ip, n1, m1, s1, n2, m2, s2, unequal, welch, level, opts, head_lines):
    se1, se2 = s1 ** 2 / n1, s2 ** 2 / n2
    if unequal or welch:
        se = math.sqrt(se1 + se2)
        if welch:
            df = -2 + (se1 + se2) ** 2 / (se1 ** 2 / (n1 + 1) + se2 ** 2 / (n2 + 1))
        else:
            df = (se1 + se2) ** 2 / (se1 ** 2 / (n1 - 1) + se2 ** 2 / (n2 - 1))
    else:
        sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
        se = sp * math.sqrt(1 / n1 + 1 / n2)
        df = n1 + n2 - 2
    t = (m1 - m2) / se
    alpha = 1 - level / 100
    aL, aU = alpha / 2, 1 - alpha / 2
    ns = math.sqrt(n1 * n2 / (n1 + n2))
    sc = math.sqrt((n1 + n2) / (n1 * n2))
    sdw = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    D = (m1 - m2) / sdw
    DL, DU = _npnt(df, D * ns, aU) * sc, _npnt(df, D * ns, aL) * sc
    mm = n1 + n2 - 2
    bcf = math.exp(math.lgamma(mm / 2) - 0.5 * math.log(mm / 2) - math.lgamma((mm - 1) / 2))
    G, GL, GU = D * bcf, DL * bcf, DU * bcf
    g1 = (m1 - m2) / s1
    g1L, g1U = _npnt(n1 - 1, g1 * ns, aU) * sc, _npnt(n1 - 1, g1 * ns, aL) * sc
    g2 = (m1 - m2) / s2
    g2L, g2U = _npnt(n2 - 1, g2 * ns, aU) * sc, _npnt(n2 - 1, g2 * ns, aL) * sc
    rpb = t / math.sqrt(t ** 2 + df)
    lL = _npnt(df, t, aU)
    lU = _npnt(df, t, aL)
    rL, rU = lL / math.sqrt(lL ** 2 + df), lU / math.sqrt(lU ** 2 + df)
    allo = opts.has('all')
    coh = opts.has('cohensd', 3) or allo
    hed = opts.has('hedgesg', 3) or allo
    gla = opts.has('glassdelta', 3) or allo
    pbc = opts.has('pbcorr', 3) or allo
    if not (coh or hed or gla or pbc):
        coh = hed = True
    ip.txt('\nEffect size based on mean comparison' + (', unequal variances' if (unequal or welch) else '') + '\n')
    if head_lines:
        ip.txt('\n' + f'{"Obs per group:":>45}\n')
    else:
        ip.txt('\n' + f'{"Number of obs = ":>47}')
        ip.res(f'{comma_int(n1 + n2):>10}\n')
    for lab, n in head_lines:
        ip.txt(f'{lab + " = ":>47}')
        ip.res(f'{comma_int(n):>10}\n')
    ls = num_to_macro(level)
    ip.txt('-' * 57 + '\n')
    ip.txt(f'{"Effect size":>19} |   Estimate     {"[" + ls + "% conf. interval]":<24}'.rstrip() + '\n')
    ip.txt('-' * 20 + '+' + '-' * 36 + '\n')

    def row(lab, v, lo, hi):
        ip.txt(f'{lab:>19} |')
        ip.res(f'  {_G(v)}    {_G(lo)}   {_G(hi)}\n')
    if coh:
        row("Cohen's d", D, DL, DU)
    if hed:
        row("Hedges's g", G, GL, GU)
    if gla:
        row("Glass's Delta 1", g1, g1L, g1U)
        row("Glass's Delta 2", g2, g2L, g2U)
    if pbc:
        row('Point-biserial r', rpb, rL, rU)
    ip.txt('-' * 57 + '\n')
    if welch:
        ip.txt(f'{"Welch" + chr(39) + "s degrees of freedom =":>48}  ')
        ip.res(f'{df:7.4f}\n')
    elif unequal:
        ip.txt(f'{"Satterthwaite" + chr(39) + "s degrees of freedom =":>48}  ')
        ip.res(f'{df:7.4f}\n')
    r = {}
    if coh:
        r.update({'d': D, 'lb_d': DL, 'ub_d': DU})
    if hed:
        r.update({'g': G, 'lb_g': GL, 'ub_g': GU})
    if gla:
        r.update({'delta1': g1, 'lb_delta1': g1L, 'ub_delta1': g1U, 'delta2': g2, 'lb_delta2': g2L,
                  'ub_delta2': g2U})
    if pbc:
        r.update({'r_pb': rpb, 'lb_r_pb': rL, 'ub_r_pb': rU})
    if unequal or welch:
        r['df_t'] = df
    r.update({'N_1': n1, 'N_2': n2, 'level': level})
    ip.set_r(scalars=r)


@command('esize')
def cmd_esize(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = p.body.split(None, 1)
    if not toks:
        raise StataError('invalid syntax', 198)
    sub = toks[0]
    body = toks[1] if len(toks) > 1 else ''
    level = _level(ip, p)
    unequal = p.opts.has('unequal', 3)
    welch = p.opts.has('welch', 1)
    rev = p.opts.has('reverse', 3)
    if 'twosample'.startswith(sub) and len(sub) >= 3:
        v = d.resolve(body.strip())
        if not p.opts.has('by'):
            raise StataError('option by() required', 198)
        g = d.resolve(p.opts.get('by'))

        def run(extra):
            s = ip.mark(p) & extra & ~np.isnan(d.cols[v])
            gv = d.cols[g]
            s &= (gv != '') if d.isstr(g) else ~np.isnan(gv)
            lv = sorted(set(gv[s].tolist()))
            if len(lv) != 2:
                raise StataError('more than 2 groups found, only 2 allowed' if len(lv) > 2 else
                                 '1 group found, 2 required', 420)
            if rev:
                lv = lv[::-1]
            a = d.cols[v][s & (gv == lv[0])].astype(float)
            b = d.cols[v][s & (gv == lv[1])].astype(float)
            labs = []
            for l in lv:
                t = d.value_text(g, l) if not d.isstr(g) else str(l)
                if t is None:
                    t = f'{g}=={num_to_macro(l)}'
                labs.append(t)
            _esize_calc(ip, a.size, a.mean(), a.std(ddof=1), b.size, b.mean(), b.std(ddof=1), unequal, welch,
                        level, p.opts, [(labs[0], a.size), (labs[1], b.size)])
        by_loop(ip, by, run)
        return
    if 'unpaired'.startswith(sub) and len(sub) >= 3:
        m = re.match(r'^\s*(\S+)\s*==\s*(\S+)\s*$', body)
        if not m:
            raise StataError('varname1 == varname2 required', 198)
        v1, v2 = d.resolve(m.group(1)), d.resolve(m.group(2))
        s = ip.mark(p)
        a = d.cols[v1][s]
        b = d.cols[v2][s]
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]
        if rev:
            a, b = b, a
        _esize_calc(ip, a.size, a.mean(), a.std(ddof=1), b.size, b.mean(), b.std(ddof=1), unequal, welch,
                    level, p.opts, [])
        return
    raise StataError(f'unknown subcommand of esize: {sub}', 198)


@command('esizei')
def cmd_esizei(ip, cmd, rest, by):
    k = find_top(rest, ',')
    main = rest if k < 0 else rest[:k]
    opts = Options(rest[k + 1:] if k >= 0 else '')
    toks = main.split()
    lv = opts.get('level', 1)
    level = float(lv) if lv not in (None, '') else float(ip.globals.get('S_level', '95') or 95)
    if len(toks) == 6:
        n1, m1, s1, n2, m2, s2 = (float(t) for t in toks)
        if n1 <= 0 or n2 <= 0:
            raise StataError('observations must be positive', 2001)
        if s1 <= 0 or s2 <= 0:
            raise StataError('standard deviations must be positive', 411)
        _esize_calc(ip, int(n1), m1, s1, int(n2), m2, s2, opts.has('unequal', 3), opts.has('welch', 1), level,
                    opts, [('Group 1', int(n1)), ('Group 2', int(n2))])
        return
    if len(toks) == 3:
        df1, df2, F = (float(t) for t in toks)
        _esize_F(ip, df1, df2, F, level)
        return
    raise StataError('esizei accepts 3 or 6 arguments', 121)


def _esize_F(ip, df1, df2, F, level):
    """esizei #df1 #df2 #F: eta-squared with noncentral-F interval, epsilon- and omega-squared."""
    eta2 = F * df1 / (F * df1 + df2)
    alpha = 1 - level / 100

    def ncp_for(target):
        f = lambda nc: sps.ncf.cdf(F, df1, df2, nc) - target if nc > 0 else sps.f.cdf(F, df1, df2) - target
        if f(0) < 0:
            return 0.0
        hi = 10.0
        while f(hi) > 0:
            hi *= 2
        return sopt.brentq(f, 1e-12, hi, xtol=1e-12)
    lamL = ncp_for(1 - alpha / 2)
    lamU = ncp_for(alpha / 2)
    N = df1 + df2 + 1
    lo = lamL / (lamL + N)
    hi = lamU / (lamU + N)
    eps2 = (F - 1) * df1 / (F * df1 + df2)
    om2 = (F - 1) * df1 / (F * df1 + df2 + 1)
    ip.txt('\nEffect sizes for linear models\n\n')
    ls = num_to_macro(level)
    ip.txt('-' * 57 + '\n')
    ip.txt(f'{"Effect size":>19} |   Estimate     [{ls}% conf. interval]\n')
    ip.txt('-' * 20 + '+' + '-' * 36 + '\n')
    for lab, v, a, b in (('Eta-squared', eta2, lo, hi), ('Epsilon-squared', eps2, None, None),
                         ('Omega-squared', om2, None, None)):
        ip.txt(f'{lab:>19} |')
        ip.res(f'  {_G(v)}' + (f'    {_G(a)}   {_G(b)}' if a is not None else '') + '\n')
    ip.txt('-' * 57 + '\n')
    ip.set_r(scalars={'eta2': eta2, 'lb_eta2': lo, 'ub_eta2': hi, 'epsilon2': eps2, 'omega2': om2, 'level': level})


# ====================================================================== sfrancia
@command('sfrancia')
def cmd_sfrancia(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))
    boxcox = p.opts.has('boxcox', 3)
    noties = p.opts.has('noties', 5)

    def run(extra):
        touse = ip.mark(p) & extra
        nmin, nmax, trlab = (5, 1000, 'Box-Cox') if boxcox else (10, 5000, 'log')
        ip.txt('\n' + ' ' * 18 + "Shapiro–Francia W' test for normal data\n\n")
        ip.txt("    Variable |       Obs       W'          V'        z       Prob>z\n")
        ip.txt('-' * 13 + '+' + '-' * 53 + '\n')
        r = {}
        G = 0
        for v in vars_:
            x = d.cols[v][touse].astype(float)
            x = x[~np.isnan(x)]
            G = x.size
            if G < nmin:
                R = w = Z = sig = pv = np.nan
            else:
                if noties:
                    rk = np.empty(G)
                    rk[np.argsort(x, kind='stable')] = np.arange(1, G + 1)
                else:
                    rk = sps.rankdata(x)
                q = sps.norm.ppf((rk - 0.375) / (G + 0.25)).astype(np.float32).astype(float)
                rho = np.corrcoef(x, q)[0, 1]
                R = rho ** 2
                if boxcox:
                    X = math.log(G) - 5
                    L = -0.0480157 + X * (0.01971964 - 0.0119065 * X * X)
                    M = -math.exp(1.6930674 + X * (0.1441647 + X * (-0.01849276 + X * (0.031074485 + X * 0.0055717663))))
                    S = math.exp(-0.510725 + X * (-0.1160364 + X * (-0.006702098 + X * (0.054465944 + X * 0.0087397329))))
                    Y = ((1 - rho ** 2) ** L - 1) / L
                    Z = (Y - M) / S
                    w = (1 - R) / ((L * M + 1) ** (1 / L))
                else:
                    U = math.log(G)
                    Vv = math.log(U)
                    M = -1.2725 + 1.0521 * (Vv - U)
                    S = 1.0308 - 0.26758 * (Vv + 2 / U)
                    Y = math.log1p(-R)
                    Z = (Y - M) / S
                    w = (1 - R) * math.exp(-M)
                pv = float(sps.norm.cdf(-Z))
                sig = max(pv, 0.00001)
            ip.txt(f'{abbrev(v, 12):>12} |')
            ip.res(f'{comma_int(G):>10}   {_f(R, 8, 5)}   {_f(w, 8, 3)}  {_f(Z, 8, 3)}    {_f(sig, 7, 5)}\n')
            r = {'N': G, 'W': R, 'V': w, 'z': Z, 'p': pv}
        if G < nmin or G > nmax:
            ip.txt(f'\nNote: The normal approximation to the sampling distribution of W\' is valid for '
                   f'{nmin}<=n<={nmax} under the {trlab} transformation.\n')
        ip.set_r(scalars={k: r[k] for k in ('z', 'V', 'W', 'N', 'p') if k in r})
    by_loop(ip, by, run)


def _f(x, w, dec):
    if _isnan(x):
        return f'{".":>{w}}'
    s = f'{x:.{dec}f}'
    if re.fullmatch(r'-0\.?0*', s):
        s = s[1:]
    return f'{s:>{w}}'


# ====================================================================== stem
def _stem_round(x):
    """rd_stem: rounding unit (None when x is integer)."""
    if np.all(x == np.round(x)):
        return None
    rng = x.max() - x.min()
    if rng == 0:
        rng = x.max()
    lg = math.log10(rng)
    if lg > 2:
        lg = 0
    elif lg > 1:
        lg = -1
    elif lg > 0:
        lg = -2
    else:
        lg = int(lg) - 3
    r = 10.0 ** lg

    def rnd(v, u):
        return np.floor(v / u + 0.5) * u
    while lg < 0:
        if not np.all(np.abs(rnd(x, r) - rnd(x, 10 * r)) < 0.5 * r):
            break
        lg += 1
        r = 10.0 ** lg
    return r


def _stem_width(y, d):
    tend = round(10 ** d)
    rng = y.max() - y.min()
    n = y.size
    if rng == 0:
        return 1, 10
    width = int(1 + rng / math.sqrt(2 * n * d))
    if width > tend:
        if d > 1:
            return d, tend
        while width > round(10 ** d):
            d += 1
            width = int(1 + rng / math.sqrt(2 * n * d))
    td1 = round(10 ** (d - 1))
    if abs(width - 2 * td1) < abs(width - 5 * td1):
        if abs(width - td1) < abs(width - 2 * td1):
            width = td1
            if d > 1:
                d -= 1
        else:
            width = 2 * td1
    else:
        width = 5 * td1 if abs(width - 5 * td1) < abs(width - 10 * td1) else 10 * td1
    if width == 1 and d == 1 and n <= rng * min(rng, 10):
        width = 2
    return d, width


def _stem_plot(ip, y, width, d, prune):
    tend = round(10 ** d)
    ay = np.abs(y)
    stem = y - np.sign(y) * np.mod(ay, width)
    if width > 1:
        stem = np.where((stem == 0) & (y < 0), -1, stem)
    fmtv = int(max(abs(stem.min()), abs(stem.max())) / tend)
    fw = len(str(fmtv)) + 2
    skip = fw - 2
    order = np.lexsort((y, stem))
    stem, y = stem[order], y[order]
    ust, cnt = np.unique(stem, return_counts=True)
    nstr = int(cnt.max())
    comma = ''
    if d > 1:
        nstr = (d + 1) * nstr
        comma = ','
    trunc = False
    if fw + d + 3 + nstr > 79:
        nstr = 76 - fw - d
        trunc = True
    leaves = {}
    for s_, c_ in zip(ust, cnt):
        vals = y[stem == s_]
        parts = [str(int(tend + np.mod(abs(v), tend)))[1:] for v in vals]
        txt = comma.join(parts)[:nstr]
        if trunc:
            dd = d + 1 if d > 1 else 1
            if dd * c_ > nstr:
                L = nstr - 7 - len(str(c_))
                L = L - int(np.sign(L)) * (abs(L) % dd)
                txt = txt[:L] + f' ... ({c_})'
        leaves[s_] = txt
    special = d == 1 and width in (2, 5)
    if special:
        hold = ['*', 't', 'f', 's', '.'] if width == 2 else ['*', '.']
    place = '*' * d
    nxt = ust[0]
    i = 0
    n = len(ust)
    while i < n:
        if ust[i] == nxt or prune:
            nxt = ust[i]
            lv = leaves[ust[i]]
            i += 1
        else:
            lv = ''
        if special:
            place = hold[int(np.mod(abs(nxt), 10) / width)]
        q = int(nxt / tend)
        if q == 0 and nxt < 0:
            ip.res(' ' * skip + '-0' + place)
        else:
            ip.res(f'{q:>{fw}}{place}')
        ip.txt(' | ')
        ip.res(lv + '\n')
        if nxt >= 0 or nxt < -width or width == 1:
            nxt = nxt + width
        elif nxt == -1:
            nxt = 0
        elif nxt == -width:
            nxt = -1


@command('stem')
def cmd_stem(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))
    if len(vars_) != 1:
        raise StataError('too many variables specified', 103)
    v = vars_[0]
    o = p.opts
    digits = int(o.get('digits', 1) or 1) if o.has('digits', 1) else 1
    if digits <= 0:
        raise StataError('digits() must be greater than zero', 198)
    tend = round(10 ** digits)
    wopt = o.get('width', 1) if o.has('width', 1) else None
    lopt = o.get('lines', 1) if o.has('lines', 1) else None
    if wopt and lopt:
        raise StataError('only one of width() or lines() may be specified', 198)
    width = None
    for nm, val in (('lines', lopt), ('width', wopt)):
        if val is None:
            continue
        try:
            iv = float(val)
        except ValueError:
            raise StataError(f'{nm} must be an integer', 198)
        if iv != int(iv):
            raise StataError(f'{nm} must be an integer', 198)
        iv = int(iv)
        if iv <= 0:
            raise StataError(f'{nm} must be greater than zero', 198)
        if iv > tend:
            raise StataError(f'{nm} must be less than or equal to {tend}', 198)
        if tend % iv:
            raise StataError(f'{nm} must divide {tend}', 198)
        width = tend // iv if nm == 'lines' else iv
    rnd = o.get('round', 1) if o.has('round', 1) else None
    trn = o.get('truncate', 2) if o.has('truncate', 2) else None
    if rnd and trn:
        raise StataError('only one of round() or truncate() may be specified', 198)
    prune = o.has('prune', 1) or o.has('short', 2)

    def run(extra):
        m = ip.mark(p) & extra & ~np.isnan(d.cols[v])
        if not m.any():
            raise StataError('no observations', 2000)
        x = d.cols[v][m].astype(float)
        meth = 'round'
        unit = None
        if rnd is None and trn is None:
            unit = _stem_round(x)
            y = x if unit is None else np.floor(x / unit + 0.5)
        elif rnd is not None:
            unit = float(rnd)
            y = np.floor(x / unit + 0.5)
        else:
            unit = float(trn)
            meth = 'truncat'
            y = np.trunc(x / unit)
        dd, ww = digits, width
        if ww is None:
            dd, ww = _stem_width(y, digits)
        ip.txt(f'\nStem-and-leaf plot for {v}')
        lab = d.varlab.get(v, '')
        if lab:
            if len(lab) > 49:
                ip.txt(f'\n({lab})\n\n')
            else:
                ip.txt(f' ({lab})\n\n')
        else:
            ip.txt('\n\n')
        if unit is not None:
            us = num_to_macro(unit)
            if unit == 1:
                if d.types.get(v) not in ('byte', 'int', 'long'):
                    ip.txt(f'{v} {meth}ed to integers\n\n')
            else:
                ip.txt(f'{v} {meth}ed to nearest multiple of ')
                ip.res(us)
                ip.txt('\nplot in units of ')
                ip.res(us)
                ip.txt('\n\n')
        _stem_plot(ip, y, ww, dd, prune)
        mac = {}
        if unit is not None and meth == 'round':
            mac['round'] = num_to_macro(unit)
        elif meth == 'truncat':
            mac['truncate'] = num_to_macro(unit)
        ip.set_r(scalars={'width': ww, 'digits': dd}, macros=mac)
    by_loop(ip, by, run)


# ====================================================================== lv
_LV_LETTERS = ['F', 'E', 'D', 'C', 'B', 'A', 'Z', 'Y', 'X']


@command('lv')
def cmd_lv(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body)) if p.body.strip() else [v for v in d.vars if not d.isstr(v)]
    tail = int(p.opts.get('tail', 1) or 1024) if p.opts.has('tail', 1) else 1024

    def run(extra):
        touse = ip.mark(p) & extra
        res = {}
        for v in vars_:
            if d.isstr(v):
                continue
            x = np.sort(d.cols[v][touse & ~np.isnan(d.cols[v])].astype(float))
            N = x.size
            if N == 0:
                continue
            fm = _var_fmt(d, v)
            lbl = d.varlab.get(v, '') or v
            lbl = lbl[:32]
            skip = int((33 - len(lbl)) / 2 + .5)
            ip.txt('\n # ')
            ip.res(f'{N:6d}')
            ip.txt('    ' + ' ' * skip + lbl + '\n' + ' ' * 13 + '-' * 33 + '\n')

            def at(k):          # 1-based depth, possibly .5
                if k == int(k):
                    return x[int(k) - 1], x[N - int(k)]
                k0 = int(k)
                return (x[k0 - 1] + x[k0]) / 2, (x[N - k0] + x[N - k0 - 1]) / 2
            n = (N + 1) / 2
            med = at(n)[0]
            res['N'] = N
            res['median'] = med
            if n == int(n):
                ip.txt(f' M{int(n):7d}   | ')
            else:
                ip.txt(f' M{n:9.1f} | ')
            ip.txt(' ' * 11)
            ip.res(_fmt(med, fm))
            ip.txt(' ' * 12 + '|    spread  pseudosigma\n')

            def lvdi(ltr, k):
                lo, hi = at(k)
                if k == int(k):
                    ip.txt(f' {ltr}{int(k):7d}   | ')
                else:
                    ip.txt(f' {ltr}{k:9.1f} | ')
                gs = -2 * sps.norm.ppf(.695 / (N + .390) if k == 1 else (k - 1 / 3) / (N + 1 / 3))
                ip.res(f'{_fmt(lo, fm)}  {_fmt((lo + hi) / 2, fm)}  {_fmt(hi, fm)}')
                ip.txt(' | ')
                ip.res(f'{_fmt(hi - lo, fm)}   {_fmt((hi - lo) / gs, fm)}\n')
                return lo, hi
            lines = []
            k = n
            lims = [8, 16, 32, 64, 128, 256, 512, 1024]
            for j, ltr in enumerate(_LV_LETTERS):
                k = (int(k) + 1) / 2
                if j > 0 and (k <= 1 or tail < lims[j - 1]):
                    break
                lines.append((ltr, lvdi(ltr, k)))
            lo1, hi1 = lvdi(' ', 1)
            ip.txt(' ' * 12 + '|' + ' ' * 33 + '|\n')
            ip.txt(' ' * 12 + '|' + ' ' * 33 + '|   # below     # above\n')
            lF, uF = lines[0][1]
            for nm, mult in (('inner fence', 1.5), ('outer fence', 3)):
                ll, ul = lF - mult * (uF - lF), uF + mult * (uF - lF)
                ip.txt(nm + ' | ')
                ip.res(_fmt(ll, fm))
                ip.txt(' ' * 13)
                ip.res(_fmt(ul, fm))
                ip.txt(' | ')
                ip.res(f'{_G(float(np.sum(x <= ll)))}   {_G(float(np.sum(x >= ul)))}\n')
            res2 = {}
            for ltr, (lo, hi) in reversed(lines[1:]):
                res2[f'u_{ltr}'] = hi
                res2[f'l_{ltr}'] = lo
            res2['max'] = hi1
            res2['min'] = lo1
            res2['u_F'] = uF
            res2['l_F'] = lF
            res2['median'] = med
            res2['N'] = N
            res = res2
        ip.set_r(scalars=res)
    by_loop(ip, by, run)


# ====================================================================== cumul
@command('cumul')
def cmd_cumul(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    v = d.resolve(split_top(p.body)[0])
    gen = p.opts.get('generate', 3)
    if not gen:
        raise StataError('option generate() required', 198)
    gen = gen.strip()
    if gen in d.cols:
        raise StataError(f'variable {gen} already defined', 110)
    byv = d.expand_varlist(split_top(p.opts.get('by'))) if p.opts.has('by') else []
    if by:
        if byv:
            raise StataError('by prefix and by() option may not be combined', 198)
        byv = list(by)
    if byv and p.in_range:
        raise StataError('in may not be combined with by()', 190)
    touse = ip.mark(p) & ~np.isnan(d.cols[v])
    for b_ in byv:
        touse &= (d.cols[b_] != '') if d.isstr(b_) else ~np.isnan(d.cols[b_])
    w = np.ones(d.n)
    if p.weight:
        w = np.asarray(E.eval_expr(p.weight[1], E.Ctx(ip, d)), float) * np.ones(d.n)
        touse &= ~np.isnan(w)
    keys = [np.where(np.isnan(d.cols[v]), np.inf, d.cols[v])]
    for b_ in reversed(byv):
        c = d.cols[b_]
        keys.append(np.array([str(t) for t in c], dtype=object) if d.isstr(b_) else np.where(np.isnan(c), np.inf, c))
    try:
        order = np.lexsort(keys)
    except TypeError:
        order = np.array(sorted(range(d.n), key=lambda i: tuple(k[i] for k in reversed(keys))))
    res = np.full(d.n, np.nan)
    gkey = [tuple(d.cols[b_][i] for b_ in byv) for i in order] if byv else [()] * d.n
    xs = d.cols[v][order]
    ts = touse[order]
    ws = w[order]
    out = np.zeros(d.n)
    start = 0
    while start < d.n:
        end = start
        while end + 1 < d.n and gkey[end + 1] == gkey[start]:
            end += 1
        acc = 0.0
        seg = range(start, end + 1)
        for i in seg:
            acc += ws[i] * ts[i]
            out[i] = np.float32(acc)
        if p.opts.has('equal', 2):
            i = start
            while i <= end:
                j = i
                while j + 1 <= end and xs[j + 1] == xs[i]:
                    j += 1
                for t in range(i, j + 1):
                    if ts[t]:
                        out[t] = out[j]
                i = j + 1
        if not p.opts.has('freq', 1):
            last = out[end]
            for i in seg:
                if ts[i]:
                    out[i] = np.float32(out[i] / last)
        start = end + 1
    out[~ts] = np.nan
    res[order] = out
    d.add_var(gen, res, 'float', label=f'ECDF of {v}')


# ====================================================================== sktest (Royston-adjusted, as sktest.ado)
def _sktest(x, adjust=True):
    n = x.size
    if n < 8:
        return np.nan, np.nan, np.nan, np.nan
    m = x.mean()
    dv = x - m
    m2 = np.mean(dv ** 2)
    skew = np.mean(dv ** 3) / m2 ** 1.5
    kurt = np.mean(dv ** 4) / m2 ** 2
    Y = skew * math.sqrt(((n + 1) * (n + 3)) / (6 * (n - 2)))
    Beta2 = (3 * (n * n + 27 * n - 70) * (n + 1) * (n + 3)) / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
    W2 = -1 + math.sqrt(2 * (Beta2 - 1))
    delta = 1 / math.sqrt(math.log(math.sqrt(W2)))
    alpha = math.sqrt(2 / (W2 - 1))
    Z1 = delta * math.log(Y / alpha + math.sqrt((Y / alpha) ** 2 + 1))
    Eb2 = (3 * (n - 1)) / (n + 1)
    Vb2 = (24 * n * (n - 2) * (n - 3)) / ((n + 1) ** 2 * (n + 3) * (n + 5))
    X = (kurt - Eb2) / math.sqrt(Vb2)
    RB = ((6 * (n * n - 5 * n + 2)) / ((n + 7) * (n + 9))) * math.sqrt((6 * (n + 3) * (n + 5)) / (n * (n - 2) * (n - 3)))
    A = 6 + (8 / RB) * (2 / RB + math.sqrt(1 + 4 / (RB * RB)))
    base = (1 - 2 / A) / (1 + X * math.sqrt(2 / (A - 4)))
    Z2 = ((1 - 2 / (9 * A)) - np.cbrt(base)) / math.sqrt(2 / (9 * A))
    K2 = Z1 * Z1 + Z2 * Z2
    if adjust:
        ZC2 = -sps.norm.ppf(math.exp(-0.5 * K2))
        logn = math.log(n)
        cut = .55 * (n ** .2) - .21
        a1 = (-5 + 3.46 * logn) * math.exp(-1.37 * logn)
        b1 = 1 + (.854 - .148 * logn) * math.exp(-.55 * logn)
        b2mb1 = 2.13 / (1 - 2.37 * logn)
        a2 = a1 - b2mb1 * cut
        b2 = b2mb1 + b1
        if ZC2 < -1:
            Z = ZC2
        elif ZC2 < cut:
            Z = a1 + b1 * ZC2
        else:
            Z = a2 + b2 * ZC2
        P = float(sps.norm.cdf(-Z))
        K2 = -2 * float(sps.norm.logcdf(-Z))
    else:
        P = float(sps.chi2.sf(K2, 2))
    return 2 * sps.norm.cdf(-abs(Z1)), 2 * sps.norm.cdf(-abs(Z2)), K2, P


# ====================================================================== ladder / gladder
_LADDER = [('Cubic', '{v}^3', lambda x: x ** 3, 'cube'),
           ('Square', '{v}^2', lambda x: x ** 2, 'square'),
           ('Identity', '{v}', lambda x: x, 'ident'),
           ('Square root', 'sqrt({v})', lambda x: np.sqrt(x), 'sqrt'),
           ('Log', 'log({v})', lambda x: np.log(x), 'log'),
           ('1/(Square root)', '1/sqrt({v})', lambda x: 1 / np.sqrt(x), 'invsqrt'),
           ('Inverse', '1/{v}', lambda x: 1 / x, 'inv'),
           ('1/Square', '1/({v}^2)', lambda x: 1 / x ** 2, 'invsq'),
           ('1/Cubic', '1/({v}^3)', lambda x: 1 / x ** 3, 'invcube')]


@command('ladder')
def cmd_ladder(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    v = d.resolve(split_top(p.body)[0])
    gen = p.opts.get('generate', 3) if p.opts.has('generate', 3) else None
    if gen and by:
        raise StataError('option generate() may not be specified with by', 198)
    if gen and gen.strip() in d.cols:
        raise StataError(f'variable {gen.strip()} already defined', 110)
    adjust = not p.opts.has('noadjust', 5)

    def run(extra):
        m = ip.mark(p) & extra & ~np.isnan(d.cols[v])
        x = d.cols[v][m].astype(float)
        if x.size < 8:
            raise StataError('insufficient observations', 2001)
        ip.txt('\nTransformation         Formula              chi2(2)  Prob > chi2\n' + '-' * 64 + '\n')
        abv = abbrev(v, 8)
        res = {}
        best = (math.inf, None, None)
        for words, f, fn, key in _LADDER:
            lab = f.format(v=abv)
            with np.errstate(all='ignore'):
                tx = np.asarray(fn(x), dtype=np.float32).astype(float)
            if not np.all(np.isfinite(tx)):
                ip.txt(f'{words:<23}{lab}')
                ip.txt(' ' * max(1, 50 - 23 - len(lab)))
                ip.res('.' + ' ' * 12 + '.\n')
                continue
            ps, pk, chi2, pc = _sktest(tx, adjust)
            ip.txt(f'{words:<23}{lab}')
            ip.txt(' ' * max(1, 42 - 23 - len(lab)))
            ip.res(f'{chi2:9.2f}' + ' ' * 8 + f'{pc:5.3f}\n')
            res[key] = (chi2, pc)
            if chi2 < best[0]:
                best = (chi2, key, (tx, lab))
        out = {'N': x.size}
        for _, _, _, key in reversed(_LADDER):
            if key in res:
                out[key] = res[key][0]
                out['P_' + key] = res[key][1]
        ip.set_r(scalars=out)
        if gen and best[1] is not None:
            vals = np.full(d.n, np.nan)
            vals[m] = best[2][0]
            d.add_var(gen.strip(), vals, 'float', label=best[2][1].replace(abv, v))
            ip.txt(f'\n({gen.strip()} = {best[2][1]} generated)\n')
    by_loop(ip, by, run)


def _hist_panel(ax, x, nbin, subtitle, ytype, normal, color):
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi == lo:
        hi = lo + 1
    edges = np.linspace(lo, hi, nbin + 1)
    cnt, _ = np.histogram(x, bins=edges)
    wbin = edges[1] - edges[0]
    N = x.size
    if ytype == 'frequency':
        h = cnt.astype(float)
    elif ytype == 'fraction':
        h = cnt / N
    elif ytype == 'percent':
        h = 100 * cnt / N
    else:
        h = cnt / (N * wbin)
    ax.bar(edges[:-1], h, width=wbin, align='edge', color=color, edgecolor='white', linewidth=0.6)
    if normal:
        g = np.linspace(lo, hi, 200)
        sd = x.std(ddof=1)
        dens = sps.norm.pdf(g, x.mean(), sd) if sd > 0 else np.zeros_like(g)
        scale = {'frequency': N * wbin, 'fraction': wbin, 'percent': 100 * wbin}.get(ytype, 1.0)
        ax.plot(g, dens * scale, color='black', lw=0.9)
    ax.set_title(subtitle, fontsize=9, fontweight='normal')
    ax.tick_params(labelsize=7)


@command('gladder')
def cmd_gladder(ip, cmd, rest, by):
    from .graphs import Figure, stata_color, finish_graph, apply_global_options, PALETTE
    p = parse_command(rest)
    d = ip.data
    v = d.resolve(split_top(p.body)[0])
    m = ip.mark(p) & ~np.isnan(d.cols[v])
    x = d.cols[v][m].astype(float)
    if x.size < 3:
        raise StataError('insufficient observations', 2001)
    yt = [k for k in ('density', 'fraction', 'frequency', 'percent') if p.opts.has(k, 3 if k != 'percent' else 7)]
    if len(yt) > 1:
        raise StataError(f'options {" ".join(yt)} may not be combined', 198)
    ytype = yt[0] if yt else 'density'
    normal = not p.opts.has('nonormal', 5)
    nb = p.opts.get('bin', 1) if p.opts.has('bin', 1) else None
    N = d.n
    nbin = int(nb) if nb not in (None, '') and int(nb) > 0 else max(int(min(math.sqrt(N), 10 * math.log10(N)) + .5), 2)
    r1, r2 = int(np.sum(x < 0)), int(np.sum(x == 0))
    typ = 3
    if r1 > 0 and r2 == 0:
        typ = 2
    if r1 == 0 and r2 > 0:
        typ = 1
    if r1 == 0 and r2 == 0:
        typ = 0
    panels = [('Cubic', x ** 3), ('Square', x ** 2), ('Identity', x)]
    with np.errstate(all='ignore'):
        if typ in (0, 1):
            panels.append(('Square root', np.sqrt(x)))
        if typ == 0:
            panels += [('Log', np.log(x)), ('1/Square root', -1 / np.sqrt(x))]
        if typ in (0, 2):
            panels += [('Inverse', -1 / x), ('1/Square', -1 / x ** 2), ('1/Cubic', -1 / x ** 3)]
    nc = 3
    nr = int(math.ceil(len(panels) / nc))
    fig = Figure(ip, nrows=nr, ncols=nc, figsize=(9, 2.3 * nr + 0.9))
    col = stata_color(PALETTE[0])
    for k, ax in enumerate(fig.axes):
        if k >= len(panels):
            ax.set_visible(False)
            continue
        nm, tx = panels[k]
        _hist_panel(ax, np.asarray(tx, dtype=np.float32).astype(float), nbin, nm, ytype, normal, col)
    xt = d.varlab.get(v, '') or v
    fig.fig.supylabel(ytype[0].upper() + ytype[1:], fontsize=9)
    fig.fig.supxlabel(xt, fontsize=9)
    fig.titles.setdefault('note', ('Histograms by transformation', Options('')))
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


# ====================================================================== lowess
def _lowess(y, x, bw, mean=False, noweight=False):
    """Stata lowess (no robustness iterations).  x, y sorted by x."""
    N = x.size
    k = int(math.floor((N * bw - 0.5) / 2))
    out = np.empty(N)
    for i in range(N):
        lo, hi = max(0, i - k), min(N - 1, i + k)
        xs, ys = x[lo:hi + 1], y[lo:hi + 1]
        if noweight:
            w = np.ones(xs.size)
        else:
            delta = 1.0001 * max(x[hi] - x[i], x[i] - x[lo])
            u = np.abs(xs - x[i]) / delta if delta > 0 else np.zeros(xs.size)
            w = np.where(u < 1, (1 - u ** 3) ** 3, 0.0)
        sw = w.sum()
        if mean:
            out[i] = np.sum(w * ys) / sw
            continue
        mx = np.sum(w * xs) / sw
        my = np.sum(w * ys) / sw
        sxx = np.sum(w * (xs - mx) ** 2)
        if sxx <= 0:
            out[i] = my
        else:
            bb = np.sum(w * (xs - mx) * (ys - my)) / sxx
            out[i] = my + bb * (x[i] - mx)
    return out


@command('lowess')
def cmd_lowess(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if len(toks) != 2:
        raise StataError('too few variables specified' if len(toks) < 2 else 'too many variables specified',
                         102 if len(toks) < 2 else 103)
    yv, xv = d.resolve(toks[0]), d.resolve(toks[1])
    gen = p.opts.get('generate', 3) if p.opts.has('generate', 3) else None
    if gen and gen.strip() in d.cols:
        raise StataError(f'variable {gen.strip()} already defined', 110)
    bw = float(p.opts.get('bwidth', 2) or 0) if p.opts.has('bwidth', 2) else 0.0
    if bw <= 0 or bw >= 1:
        bw = 0.8
    mean = p.opts.has('mean', 1)
    noweight = p.opts.has('noweight', 3)
    touse = ip.mark(p) & ~np.isnan(d.cols[yv]) & ~np.isnan(d.cols[xv])
    sm = np.full(d.n, np.nan)
    byv = [d.resolve(t) for t in split_top(p.opts.get('by'))] if p.opts.has('by') else []
    groups = [touse]
    if byv:
        keys = sorted(set(tuple(d.cols[b_][i] for b_ in byv) for i in np.flatnonzero(touse)))
        groups = []
        for k in keys:
            g = touse.copy()
            for b_, val in zip(byv, k):
                g &= d.cols[b_] == val
            groups.append(g)
    for g in groups:
        idx = np.flatnonzero(g)
        xx = d.cols[xv][idx].astype(float)
        if idx.size < 3 or xx.max() - xx.min() < 1e-30:
            continue
        o = np.argsort(xx, kind='stable')
        ys = _lowess(d.cols[yv][idx][o].astype(float), xx[o], bw, mean, noweight)
        if p.opts.has('adjust', 1):
            ys = ys * np.mean(d.cols[yv][idx]) / np.mean(ys)
        if p.opts.has('logit', 2):
            yy = np.clip(ys, 1e-6, 1 - 1e-6)
            ys = np.log(yy / (1 - yy))
        sm[idx[o]] = ys
    if not p.opts.has('nograph', 3):
        _lowess_graph(ip, d, yv, xv, touse, sm, bw, mean, noweight, p)
    if gen:
        d.add_var(gen.strip(), sm, 'double', label=f'lowess: {d.varlab.get(yv, "") or yv}')


def _lowess_graph(ip, d, yv, xv, touse, sm, bw, mean, noweight, p):
    from .graphs import Figure, stata_color, finish_graph, apply_global_options, PALETTE
    fig = Figure(ip)
    ax = fig.ax
    x = d.cols[xv][touse].astype(float)
    y = d.cols[yv][touse].astype(float)
    s = sm[touse]
    ax.scatter(x, y, s=12, color=stata_color(PALETTE[0]), alpha=0.85, linewidths=0)
    o = np.argsort(x, kind='stable')
    ax.plot(x[o], s[o], color=stata_color(PALETTE[1]), lw=1.6)
    title = 'Running mean smoother' if mean else ('Running line smoother' if noweight else 'Lowess smoother')
    fig.set_default_titles(title=(title, Options('')), xtitle=d.varlab.get(xv, '') or xv,
                           ytitle=d.varlab.get(yv, '') or yv)
    fig.titles.setdefault('note', (f'bandwidth = {num_to_macro(float(g_fmt(bw, 9)))}', Options('')))
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


# ====================================================================== boxcox
def _bc(x, t):
    lx = np.log(x)
    if abs(t) < 1e-12:
        return lx
    return np.expm1(t * lx) / t


def _bcs(x, t):
    """Box-Cox transform up to an additive constant (x^t/t), exact when a constant is in the model."""
    lx = np.log(x)
    if abs(t) < 1e-12:
        return lx
    return np.exp(t * lx) / t


def _num_dh(f, x, f0=None):
    """Gradient and Hessian by central differences with Richardson extrapolation."""
    x = np.asarray(x, float)
    k = x.size

    def gh(h):
        g = np.zeros(k)
        H = np.zeros((k, k))
        fx = f(x) if f0 is None else f0
        for i in range(k):
            e = np.zeros(k)
            e[i] = h[i]
            fp, fm = f(x + e), f(x - e)
            g[i] = (fp - fm) / (2 * h[i])
            H[i, i] = (fp - 2 * fx + fm) / h[i] ** 2
            for j in range(i):
                e2 = np.zeros(k)
                e2[j] = h[j]
                H[i, j] = H[j, i] = (f(x + e + e2) - f(x + e - e2) - f(x - e + e2) + f(x - e - e2)) / (4 * h[i] * h[j])
        return g, H
    h = 1e-2 * np.maximum(1.0, np.abs(x))
    g1, H1 = gh(h)
    g2, H2 = gh(h / 2)
    return (4 * g2 - g1) / 3, (4 * H2 - H1) / 3


def _ml_newton(ip, f, x0, show=True, maxit=100):
    """Newton-Raphson with Stata-like iteration log and convergence rules.  Returns (x, ll, H, iters)."""
    x = np.asarray(x0, float)
    ll = f(x)
    it = 0
    prev_x, prev_ll = None, None
    while True:
        g, H = _num_dh(f, x, ll)
        try:
            ev = np.linalg.eigvalsh(H)
            concave = bool(np.all(ev < 0))
        except np.linalg.LinAlgError:
            concave = False
        if show:
            ip.txt(f'Iteration {it}:  Log likelihood = ')
            ip.res(f'{g_fmt(ll, 10):>10}')
            ip.txt('  (not concave)\n' if not concave else '  \n')
        if prev_x is not None:
            reltol = np.max(np.abs(x - prev_x) / (np.abs(prev_x) + 1))
            lreltol = abs(ll - prev_ll) / (abs(prev_ll) + 1)
            try:
                nr = float(g @ np.linalg.solve(-H, g)) if concave else math.inf
            except np.linalg.LinAlgError:
                nr = math.inf
            if (reltol < 1e-6 or lreltol < 1e-7) and nr < 1e-5:
                break
        if it >= maxit:
            break
        if concave:
            step = np.linalg.solve(-H, g)
        else:
            # modified Newton: flip the non-negative curvature directions
            w_, U_ = np.linalg.eigh(H)
            step = g / max(float(np.max(np.abs(w_))), 1e-12)
        s = 1.0
        newx = x + step
        newll = f(newx)
        tries = 0
        while (not np.isfinite(newll) or newll < ll) and tries < 50:
            s /= 2
            newx = x + s * step
            newll = f(newx)
            tries += 1
        prev_x, prev_ll = x, ll
        x, ll = newx, newll
        it += 1
    g, H = _num_dh(f, x, ll)
    return x, ll, H, it


def _boxcox_ll(y, Xn, Xt, ty, model, N, slny):
    """Concentrated log likelihood as a function of the transformation parameters."""
    has_cons = False
    Xn_nc = Xn
    if Xn is not None and Xn.shape[1]:
        isc = [j for j in range(Xn.shape[1]) if np.all(Xn[:, j] == Xn[0, j])]
        if isc:
            has_cons = True
            Xn_nc = Xn[:, [j for j in range(Xn.shape[1]) if j not in isc]]

    def f(par):
        par = np.atleast_1d(par)
        if model == 'lhsonly':
            th, la = par[0], None
        elif model == 'rhsonly':
            th, la = None, par[0]
        elif model == 'lambda':
            th = la = par[0]
        else:
            la, th = par[0], par[1]
        tr = _bcs if has_cons else _bc
        yy = tr(y, th) if th is not None else y
        cols = []
        if Xt is not None and Xt.shape[1]:
            cols.append(tr(Xt, la))
        if Xn_nc is not None and Xn_nc.shape[1]:
            cols.append(Xn_nc)
        X = np.column_stack(cols) if cols else np.zeros((y.size, 0))
        if has_cons:
            yy = yy - yy.mean()
            X = X - X.mean(axis=0) if X.shape[1] else X
        if X.shape[1]:
            sc_ = np.sqrt(np.sum(X ** 2, axis=0))
            sc_[sc_ == 0] = 1.0
            sy = math.sqrt(float(yy @ yy)) or 1.0
            Q, R = np.linalg.qr(X / sc_)
            yq = yy / sy
            e = (yq - Q @ (Q.T @ yq)) * sy
        else:
            e = yy
        s2 = float(e @ e) / N
        if not np.isfinite(s2) or s2 <= 0:
            return -math.inf
        ll = -0.5 * N * (math.log(2 * math.pi) + 1 + math.log(s2))
        if th is not None:
            ll += (th - 1) * slny
        return ll
    return f


@command('boxcox')
def cmd_boxcox(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'boxcox':
            ip.est['replay'](ip)
            return
        raise StataError('varlist required', 100)
    if p.weight:
        raise StataError('weights not supported by this boxcox implementation', 101)
    vars_ = d.expand_varlist(toks)
    dep = vars_[0]
    rhs = vars_[1:]
    mopt = (p.opts.get('model', 3) or 'lhsonly').strip() if p.opts.has('model', 3) else 'lhsonly'
    model = None
    for full, mn in (('lhsonly', 3), ('rhsonly', 3), ('lambda', 3), ('theta', 3)):
        if full.startswith(mopt) and len(mopt) >= mn:
            model = full
    if model is None:
        raise StataError(f'model({mopt}) invalid', 198)
    nocons = p.opts.has('noconstant', 4)
    notr = d.expand_varlist(split_top(p.opts.get('notrans', 4))) if p.opts.has('notrans', 4) else []
    level = _level(ip, p)
    if model == 'lhsonly':
        notr = list(rhs) + [v for v in notr if v not in rhs]
        trans = []
    else:
        trans = [v for v in rhs if v not in notr]
        if not trans:
            raise StataError('Model not identified\nNo transformed variables leaves lambda unidentified\n'
                             'Specify lhsonly model or transformed variables', 102)
    allv = [dep] + trans + notr
    m = ip.mark(p)
    for v in allv:
        m &= ~np.isnan(d.cols[v])
    N = int(m.sum())
    if N == 0:
        raise StataError('no observations', 2000)
    y = d.cols[dep][m].astype(float)
    chk = [dep] if model == 'lhsonly' else (trans if model == 'rhsonly' else [dep] + trans)
    for v in chk:
        if np.any(d.cols[v][m] <= 0):
            raise StataError(f'{v} contains observations that are not strictly positive', 411)
    Xt = np.column_stack([d.cols[v][m].astype(float) for v in trans]) if trans else np.zeros((N, 0))
    Xn_cols = [d.cols[v][m].astype(float) for v in notr]
    if not nocons:
        Xn_cols.append(np.ones(N))
    Xn = np.column_stack(Xn_cols) if Xn_cols else np.zeros((N, 0))
    slny = float(np.sum(np.log(y))) if model != 'rhsonly' else 0.0
    npar = 2 if model == 'theta' else 1
    f = _boxcox_ll(y, Xn, Xt, None, model, N, slny)
    show = not (p.opts.has('nolog', 4) or ip.quiet)
    # comparison model
    LL0 = None
    df0 = None
    if not nocons:
        if model == 'rhsonly':
            e = y - y.mean()
            LL0 = -0.5 * N * (1 + math.log(2 * math.pi) + math.log(float(e @ e) / N))
            df0 = 2
        else:
            if show:
                ip.txt('Fitting comparison model\n\n')
            f0 = _boxcox_ll(y, np.ones((N, 1)), None, None, 'lhsonly', N, slny)
            _, LL0, _, _ = _ml_newton(ip, f0, [1.0], show)
            df0 = 3
    if show:
        ip.txt('\nFitting full model\n\n')
    x, llf, H, ic = _ml_newton(ip, f, [1.0] * npar, show)
    try:
        Vp = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        Vp = np.linalg.pinv(-H)
    # scale-variant parameters at the optimum
    if model == 'lhsonly':
        th, la = x[0], None
    elif model == 'rhsonly':
        th, la = None, x[0]
    elif model == 'lambda':
        th = la = x[0]
    else:
        la, th = x[0], x[1]
    yy = _bc(y, th) if th is not None else y
    Xall = np.column_stack(([_bc(Xt, la)] if trans else []) + ([Xn] if Xn.shape[1] else []))
    csc = np.sqrt(np.sum(Xall ** 2, axis=0))
    csc[csc == 0] = 1.0
    bb = np.linalg.lstsq(Xall / csc, yy, rcond=None)[0] / csc
    e = yy - Xall @ bb
    sig = math.sqrt(float(e @ e) / N)
    bt = bb[:len(trans)]
    bn = bb[len(trans):]
    names, eqs, bvals = [], [], []
    for v, val in zip(notr, bn[:len(notr)]):
        names.append(v)
        eqs.append('Notrans')
        bvals.append(val)
    if not nocons:
        names.append('_cons')
        eqs.append('Notrans')
        bvals.append(bn[-1])
    for v, val in zip(trans, bt):
        names.append(v)
        eqs.append('Trans')
        bvals.append(val)
    pnames = {'lhsonly': ['theta'], 'rhsonly': ['lambda'], 'lambda': ['lambda'], 'theta': ['lambda', 'theta']}[model]
    for pn, val in zip(pnames, x):
        names.append('_cons')
        eqs.append(pn)
        bvals.append(val)
    names.append('_cons')
    eqs.append('sigma')
    bvals.append(sig)
    K = len(names)
    V = np.zeros((K, K))
    pos = list(range(K - 1 - npar, K - 1))
    V[np.ix_(pos, pos)] = Vp
    full = [f'{q}:{n}' for q, n in zip(eqs, names)]
    # restricted models
    rest_ll = {}
    for val in (-1.0, 0.0, 1.0):
        rest_ll[val] = f(np.array([val] * npar))
    dfr = 1
    sc = {'N': N, 'df_m': K}
    if LL0 is not None:
        sc['ll0'] = LL0
        sc['df_r'] = df0
        sc['chi2'] = 2 * (llf - LL0)
    sc['ll'] = llf
    for key, val in (('t1', 1.0), ('tm1', -1.0), ('t0', 0.0)):
        c2 = 2 * (llf - rest_ll[val])
        sc[f'chi2_{key}'] = c2
        sc[f'p_{key}'] = float(sps.chi2.sf(c2, dfr))
        sc[f'll_{key}'] = rest_ll[val]
    sc['ic'] = ic
    sc['rc'] = 0
    sc['rank'] = npar
    mac = {'cmd': 'boxcox', 'marginsnotok': '_ALL', 'cmdline': ('boxcox ' + rest.strip()).strip(), 'ntrans': 'yes',
           'model': model, 'predict': 'boxcox_p', 'chi2type': 'LR', 'depvar': dep, 'properties': 'b V'}
    if nocons and not notr:
        mac.pop('ntrans')
    dft = K - (df0 if df0 is not None else K)

    def replay(ip_):
        ip_.txt('\n' + ' ' * 50 + 'Number of obs   = ')
        ip_.res(f'{_gc_fmt(N, 10):>10}\n')
        lab = f'LR chi2({dft})'
        ip_.txt(' ' * 50 + 'LR chi2(')
        ip_.res(str(dft))
        ip_.txt(')' + ' ' * max(0, 16 - len(lab)) + '= ')
        ch = sc.get('chi2', np.nan)
        ip_.res(f'{_f(ch, 10, 2)}\n')
        pv = float(sps.chi2.sf(ch, dft)) if (dft > 0 and not _isnan(ch)) else np.nan
        left = 'Log likelihood = ' + g_fmt(llf, 10).strip()
        ip_.txt('Log likelihood = ')
        ip_.res(g_fmt(llf, 10).strip())
        ip_.txt(' ' * max(1, 50 - len(left)) + 'Prob > chi2     = ')
        ip_.res(f'{_f(pv, 10, 3)}\n')
        ip_.txt(' \n')
        ls = num_to_macro(level)
        ip_.txt('-' * 13 + '+' + '-' * 64 + '\n' if False else '-' * 78 + '\n')
        ip_.txt(f'{abbrev(dep, 12):>12} | Coefficient  Std. err.      z    P>|z|     [{ls}% conf. interval]\n')
        ip_.txt('-' * 13 + '+' + '-' * 64 + '\n')
        crit = sps.norm.ppf((1 + level / 100) / 2)
        for k_, pn in enumerate(pnames):
            bv = x[k_]
            se = math.sqrt(max(Vp[k_, k_], 0))
            z = bv / se if se > 0 else np.nan
            pz = 2 * sps.norm.sf(abs(z)) if se > 0 else np.nan
            ip_.txt(f'{"/" + pn:>12} |')
            ip_.res(f'{g_fmt(bv, 9):>11}{g_fmt(se, 9):>11}{_f(z, 9, 2)}{_f(pz, 8, 3)}'
                    f'{g_fmt(bv - crit * se, 9):>13}{g_fmt(bv + crit * se, 9):>12}\n')
        ip_.txt('-' * 78 + '\n \nEstimates of scale-variant parameters\n' + '-' * 28 + '\n')
        ip_.txt(' ' * 13 + '| Coefficient\n')
        for grp in ('Notrans', 'Trans'):
            idx = [i for i, q in enumerate(eqs) if q == grp]
            if not idx:
                continue
            ip_.txt('-' * 13 + '+' + '-' * 14 + '\n')
            ip_.res(grp)
            ip_.txt(' ' * (13 - len(grp)) + '|\n')
            for i in idx:
                ip_.txt(f'{abbrev(names[i], 12):>12} |  ')
                ip_.res(f'{_G(bvals[i])}\n')
        ip_.txt('-' * 13 + '+' + '-' * 14 + '\n')
        ip_.txt(f'{"/sigma":>12} |  ')
        ip_.res(f'{_G(sig)}\n')
        ip_.txt('-' * 28 + '\n')
        rows = [(-1.0, sc['ll_tm1'], sc['chi2_tm1'], sc['p_tm1']), (0.0, sc['ll_t0'], sc['chi2_t0'], sc['p_t0']),
                (1.0, sc['ll_t1'], sc['chi2_t1'], sc['p_t1'])]
        if model == 'theta':
            ip_.txt(' \n' + '-' * 63 + '\n')
            ip_.txt('   Test' + ' ' * 15 + 'Restricted' + ' ' * 5 + '\n')
            ip_.txt('    H0:' + ' ' * 13 + 'log likelihood       chi2       Prob > chi2\n')
            ip_.txt('-' * 63 + '\n')
            for val, l_, c_, p_ in rows:
                lab = f'theta=lambda = {int(val):>2}'
                ip_.txt(f'{lab:<22}')
                ip_.res(f'{g_fmt(l_, 10):>10}')
                ip_.txt(' ' * 5)
                ip_.res(f'{c_:8.2f}')
                ip_.txt(' ' * 11)
                ip_.res(f'{p_:5.3f}\n')
            ip_.txt('-' * 63 + '\n')
        else:
            ip_.txt(' \n' if model == 'lambda' else '\n')
            ip_.txt('-' * 57 + '\n')
            ip_.txt('   Test         Restricted     LR statistic\n')
            ip_.txt('    H0:       log likelihood       chi2       Prob > chi2\n')
            ip_.txt('-' * 57 + '\n')
            pn = 'theta' if model == 'lhsonly' else 'lambda'
            for val, l_, c_, p_ in rows:
                lab = f'{pn} = {int(val):>2}'
                ip_.txt(f'{lab:<16}')
                ip_.res(f'{g_fmt(l_, 10):>10}')
                ip_.txt(' ' * 5)
                ip_.res(f'{c_:8.2f}')
                ip_.txt(' ' * 11)
                ip_.res(f'{p_:5.3f}\n')
            ip_.txt('-' * 57 + '\n')
    est = {'names': full, 'b': np.array(bvals), 'V': V, 'sample': m.copy(), 'cmd': 'boxcox', 'stat': 'z',
           'df_r': None, 'depvar': dep, 'scalars': sc, 'macros': mac}
    est['replay'] = replay
    ip.set_estimation(est)
    replay(ip)


# ====================================================================== graph pie / graph dot / dotplot
def _graph_pie(ip, body):
    from .graphs import Figure, stata_color, finish_graph, apply_global_options, PALETTE, _over_specs
    p = parse_command(body)
    d = ip.data
    toks = split_top(p.body)
    vars_ = d.expand_varlist(toks) if toks else []
    m = ip.mark(p)
    w = None
    if p.weight:
        w = np.asarray(E.eval_expr(p.weight[1], E.Ctx(ip, d)), float) * np.ones(d.n)
    specs = _over_specs(p.opts)
    vals, labs = [], []
    if specs:
        if len(vars_) > 1:
            raise StataError('only one variable allowed with over()', 103)
        ov = d.resolve(specs[0][0])
        x = d.cols[ov]
        mm = m.copy()
        if not p.opts.has('missing', 1):
            mm &= (x != '') if d.isstr(ov) else ~np.isnan(x)
        if vars_:
            mm &= ~np.isnan(d.cols[vars_[0]])
        lv = sorted(set(x[mm].tolist()), key=lambda t: (isinstance(t, float) and math.isnan(t), t))
        for k, l in enumerate(lv, 1):
            sel = mm & (x == l)
            ww = w[sel] if w is not None else np.ones(int(sel.sum()))
            vals.append(float(np.sum(ww * d.cols[vars_[0]][sel])) if vars_ else float(np.sum(ww)))
            labs.append(specs[0][1].get(k) or _lab(d, ov, l))
    else:
        if not vars_:
            raise StataError('varlist required', 100)
        for v in vars_:
            x = d.cols[v][m]
            ww = w[m] if w is not None else np.ones(x.size)
            ok = ~np.isnan(x)
            vals.append(float(np.sum(ww[ok] * x[ok])))
            labs.append(d.varlab.get(v, '') or v)
    vals = np.array(vals)
    if np.any(vals < 0):
        raise StataError('negative values encountered', 402)
    fig = Figure(ip, figsize=(7.5, 4.6))
    ax = fig.ax
    ax.grid(False)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cols = [stata_color(PALETTE[k % len(PALETTE)]) for k in range(len(vals))]
    angle0 = 90.0
    if p.opts.has('angle0', 6):
        angle0 = float(p.opts.get('angle0', 6))
    wedges, _ = ax.pie(vals, colors=cols, startangle=angle0, counterclock=False, wedgeprops={'linewidth': 0})
    ax.set_aspect('equal')
    pl = p.opts.all('plabel', 2)
    tot = vals.sum()
    for raw in pl:
        tt = split_top(raw)
        if not tt:
            continue
        which = tt[0]
        kind = tt[1] if len(tt) > 1 else 'sum'
        mm_ = re.search(r'format\(([^)]*)\)', raw)
        fm = mm_.group(1) if mm_ else None
        idxs = range(len(vals)) if which == '_all' else [int(which) - 1]
        for k in idxs:
            if k < 0 or k >= len(vals):
                continue
            wdg = wedges[k]
            th = math.radians((wdg.theta1 + wdg.theta2) / 2)
            if kind.startswith('per'):
                s = (fmt_num(100 * vals[k] / tot, fm).strip() if fm else f'{100 * vals[k] / tot:.2f}') + '%'
            elif kind == 'name':
                s = labs[k]
            elif kind.startswith('"') or kind.startswith('`'):
                s = unquote(kind)
            else:
                s = fmt_num(vals[k], fm or '%8.0g').strip()
            ax.text(0.62 * math.cos(th), 0.62 * math.sin(th), s, ha='center', va='center', fontsize=9)
    if not (p.opts.has('legend') and 'off' in (p.opts.get('legend') or '')):
        ax.legend(wedges, labs, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9,
                  handlelength=2.2, handleheight=1.1)
    fig.legend_default = False
    apply_global_options(fig, p.opts)
    fig.legend_opts = None
    finish_graph(ip, fig, p.opts)


def _agg(stat, x):
    x = x[~np.isnan(x)]
    if stat == 'count':
        return float(x.size)
    if not x.size:
        return np.nan
    st = stat.lower()
    if st == 'mean':
        return float(x.mean())
    if st == 'sum':
        return float(x.sum())
    if st == 'median':
        return float(_pct(x, 50))
    if st == 'max':
        return float(x.max())
    if st == 'min':
        return float(x.min())
    if st in ('sd',):
        return float(x.std(ddof=1)) if x.size > 1 else np.nan
    if st == 'iqr':
        return float(_pct(x, 75) - _pct(x, 25))
    m = re.match(r'^p(\d+)$', st)
    if m:
        return float(_pct(x, int(m.group(1))))
    if st == 'first':
        return float(x[0])
    if st == 'last':
        return float(x[-1])
    raise StataError(f'{stat} invalid statistic', 198)


def _pct(x, q):
    from .cmds_data import _stata_pctile
    return _stata_pctile(x, q)


def _graph_dot(ip, body):
    from .graphs import Figure, stata_color, finish_graph, apply_global_options, PALETTE, _over_specs
    p = parse_command(body)
    d = ip.data
    groups = []          # (stat, [vars])
    rest_ = p.body.strip()
    stat = 'mean'
    while rest_:
        mm = re.match(r'^\((\w+)\)\s*', rest_)
        if mm:
            stat = mm.group(1)
            rest_ = rest_[mm.end():]
            continue
        tk = rest_.split(None, 1)
        tok = tk[0]
        rest_ = tk[1] if len(tk) > 1 else ''
        if groups and groups[-1][0] == stat:
            groups[-1][1].append(tok)
        else:
            groups.append((stat, [tok]))
    series = []
    for st, toks in groups:
        for v in d.expand_varlist(toks):
            series.append((st, v))
    if not series:
        raise StataError('varlist required', 100)
    m = ip.mark(p)
    specs = _over_specs(p.opts)
    cats = [((), 'all', m)]
    if specs:
        cats = [((), '', m)]
        for var, rl, oo in specs:
            v = d.resolve(var)
            x = d.cols[v]
            ok = (x != '') if d.isstr(v) else ~np.isnan(x)
            lv = sorted(set(x[m & ok].tolist()))
            new = []
            for key, lab, cm in cats:
                for k, l in enumerate(lv, 1):
                    sel = cm & ok & (x == l)
                    if not sel.any():
                        continue
                    t = rl.get(k) or _lab(d, v, l)
                    new.append((key + (l,), (lab + ' ' + t).strip() if lab else t, sel))
            cats = new
    fig = Figure(ip, figsize=(7.5, 4.6))
    ax = fig.ax
    ax.grid(False)
    ys = np.arange(len(cats))[::-1]
    vals = np.array([[_agg(st, d.cols[v][cm].astype(float)) for st, v in series] for _, _, cm in cats])
    for y in ys:
        ax.axhline(y, color='black', lw=0.9, ls=(0, (1, 3)), zorder=1)
    for j, (st, v) in enumerate(series):
        ax.scatter(vals[:, j], ys, s=22, color=stata_color(PALETTE[j % len(PALETTE)]), zorder=3,
                   label=('p 50' if st == 'median' else ('p ' + st[1:] if re.match(r'^p\d+$', st) else st)) + f' of {v}')
    ax.set_yticks(ys)
    ax.set_yticklabels([c[1] if c[1] != 'all' else '' for c in cats])
    lo = min(0.0, float(np.nanmin(vals)))
    hi = max(0.0, float(np.nanmax(vals)))
    ax.set_xlim(lo, hi + 0.04 * (hi - lo if hi > lo else 1))
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.tick_params(axis='y', length=0)
    if len(series) == 1:
        st, v = series[0]
        sl = 'p 50' if st == 'median' else ('p ' + st[1:] if re.match(r'^p\d+$', st) else st)
        fig.set_default_titles(xtitle=f'{sl} of {v}')
        fig.legend_default = False
    else:
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


def _register_graph_subs():
    from .graphs import GRAPH_SUBS
    GRAPH_SUBS['pie'] = _graph_pie
    GRAPH_SUBS['dot'] = _graph_dot


_register_graph_subs()


@command('dotplot')
def cmd_dotplot(ip, cmd, rest, by):
    from .graphs import Figure, stata_color, finish_graph, apply_global_options, PALETTE
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))
    over = p.opts.get('over') if p.opts.has('over') else (p.opts.get('by') if p.opts.has('by') else None)
    ny = int(p.opts.get('ny') or 35) if p.opts.has('ny') else 35
    centre = p.opts.has('center', 2) or p.opts.has('centre', 2)
    m = ip.mark(p)
    cols = []        # (xpos, label, values)
    if over:
        if len(vars_) > 1:
            raise StataError('only 1 variable may be plotted with by()', 198)
        ov = d.resolve(over)
        x = d.cols[ov]
        ok = m & ((x != '') if d.isstr(ov) else ~np.isnan(x)) & ~np.isnan(d.cols[vars_[0]])
        lv = sorted(set(x[ok].tolist()))
        for k, l in enumerate(lv):
            cols.append((k, _lab(d, ov, l), d.cols[vars_[0]][ok & (x == l)].astype(float)))
        xtitle = d.varlab.get(ov, '') or ov
        ytitle = d.varlab.get(vars_[0], '') or vars_[0]
    else:
        for k, v in enumerate(vars_):
            y = d.cols[v][m].astype(float)
            cols.append((k, d.varlab.get(v, '') or v, y[~np.isnan(y)]))
        xtitle = ''
        ytitle = d.varlab.get(vars_[0], '') or vars_[0] if len(vars_) == 1 else ''
    if not any(c[2].size for c in cols):
        raise StataError('no observations', 2000)
    ally = np.concatenate([c[2] for c in cols])
    ymin, ymax = float(ally.min()), float(ally.max())
    exact = p.opts.has('nogroup', 4)
    nuniq = np.unique(ally).size

    def grp(y):
        if exact or nuniq <= ny or ymax == ymin:
            return y
        wbin = (ymax - ymin) / ny
        k = np.minimum(np.floor((y - ymin) / wbin), ny - 1)
        return ymin + (k + 0.5) * wbin
    maxc = 1
    pts = []
    for xp, lab, y in cols:
        yc = grp(y)
        u, c = np.unique(yc, return_counts=True)
        maxc = max(maxc, int(c.max()) if c.size else 1)
        pts.append((xp, u, c))
    dx = 0.5 / maxc if len(cols) > 1 or centre else 0.5 / maxc
    fig = Figure(ip)
    ax = fig.ax
    ax.grid(False)
    for xp, u, c in pts:
        xs, ys = [], []
        for yy, cc in zip(u, c):
            for j in range(int(cc)):
                off = (j - (cc - 1) / 2) * dx if centre else j * dx
                xs.append(xp + off)
                ys.append(yy)
        ax.scatter(xs, ys, s=16, color=stata_color(PALETTE[0]), zorder=3, linewidths=0)
    ax.set_xticks([c[0] for c in cols])
    ax.set_xticklabels([c[1] for c in cols])
    ax.set_xlim(-0.5 if centre else -0.3, len(cols) - 0.5 + (0 if centre else 0.3))
    fig.set_default_titles(xtitle=xtitle, ytitle=ytitle)
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


# ====================================================================== predictnl
@command('predictnl')
def cmd_predictnl(ip, cmd, rest, by):
    est = ip.est
    if est is None:
        raise StataError('last estimates not found', 301)
    p = parse_command(rest)
    d = ip.data
    body = p.body.strip()
    m = re.match(r'^(?:(byte|int|long|float|double)\s+)?([A-Za-z_]\w*)\s*=\s*(.+)$', body, re.S)
    if not m:
        raise StataError('invalid syntax', 198)
    typ = m.group(1) or 'float'
    newv = m.group(2)
    expr = m.group(3).strip()
    if newv in d.cols:
        raise StataError(f'variable {newv} already defined', 110)
    o = p.opts
    names_opt = {}
    for key, mn in (('se', 2), ('variance', 3), ('wald', 4), ('p', 1), ('g', 1)):
        if o.has(key, mn):
            names_opt[key] = (o.get(key, mn) or '').strip()
    ci = o.get('ci', 2).split() if o.has('ci', 2) else None
    if ci is not None and len(ci) != 2:
        raise StataError('ci() requires two new variable names', 198)
    for nm in list(names_opt.values()) + (ci or []):
        if nm and nm in d.cols and names_opt.get('g') != nm:
            raise StataError(f'variable {nm} already defined', 110)
    level = _level(ip, p)
    dfo = o.get('df', 2) if o.has('df', 2) else None
    # xb() and predict(...) become temporary variables recomputed for each perturbed b
    specs = []

    def repl_xb(mm_):
        nm = ip.tempname('__pnl')
        specs.append((nm, 'xb'))
        return nm

    def repl_pred(mm_):
        nm = ip.tempname('__pnl')
        specs.append((nm, mm_.group(1).strip() or None))
        return nm
    ex = re.sub(r'\bxb\s*\(\s*\)', repl_xb, expr)
    ex = re.sub(r'\bpredict\s*\(([^()]*)\)', repl_pred, ex)
    fn = est.get('predict')
    if specs and fn is None:
        raise StataError('predict not available after ' + str(est.get('cmd', '')), 198)
    for nm, _ in specs:
        d.add_var(nm, np.zeros(d.n), 'double')
    mask = ip.mark(p)
    b0 = np.asarray(est['b'], float).copy()
    V = np.asarray(est['V'], float)

    def evalb(b):
        est['b'] = b
        try:
            for nm, kind in specs:
                d.cols[nm] = np.asarray(fn(ip, kind, None), float) * np.ones(d.n)
            v = E.eval_expr(ex, E.Ctx(ip, d))
        finally:
            est['b'] = b0
        if isinstance(v, str):
            raise StataError('type mismatch', 109)
        return np.asarray(v, float) * np.ones(d.n)
    try:
        f0 = evalb(b0)
        need = bool(names_opt.get('se') or names_opt.get('variance') or names_opt.get('wald') or names_opt.get('p')
                    or ci or names_opt.get('g'))
        G = np.zeros((d.n, b0.size))
        if need:
            for j in range(b0.size):
                if V[j, j] <= 0:
                    continue
                h = 1e-5 * max(abs(b0[j]), 1e-2)
                bp, bm = b0.copy(), b0.copy()
                bp[j] += h
                bm[j] -= h
                G[:, j] = (evalb(bp) - evalb(bm)) / (2 * h)
    finally:
        for nm, _ in specs:
            if nm in d.cols:
                d.drop_vars([nm])
    f0 = np.where(mask, f0, np.nan)
    var = np.einsum('ij,jk,ik->i', G, V, G)
    var = np.where(np.isnan(f0), np.nan, var)
    se = np.sqrt(np.maximum(var, 0))
    notes = []
    if names_opt.get('p') or names_opt.get('wald'):
        notes.append('note: p-values are with respect to the ' +
                     (f'F(1, {dfo}) distribution.' if dfo else 'chi-squared(1) distribution.'))
    if ci:
        notes.append('note: confidence intervals calculated using ' +
                     (f't({dfo}) critical values.' if dfo else 'Z critical values.'))
    d.add_var(newv, f0, typ)
    nm_ = int(np.isnan(f0).sum())
    if nm_:
        ip.txt(f'({comma_int(nm_)} missing value{"s" if nm_ != 1 else ""} generated)\n')
    for t in notes:
        ip.txt(t + '\n')
    okv = f0[~np.isnan(f0)]
    if okv.size > 1 and np.all(okv == okv[0]):
        ip.txt('warning: prediction constant over observations; perhaps you meant to run nlcom.\n')
    if names_opt.get('se'):
        d.add_var(names_opt['se'], se, 'float')
    if names_opt.get('variance'):
        d.add_var(names_opt['variance'], var, 'float')
    with np.errstate(all='ignore'):
        wald = (f0 / se) ** 2
    if names_opt.get('wald'):
        d.add_var(names_opt['wald'], wald, 'float')
    if names_opt.get('p'):
        pv = sps.f.sf(wald, 1, float(dfo)) if dfo else sps.chi2.sf(wald, 1)
        d.add_var(names_opt['p'], np.where(np.isnan(wald), np.nan, pv), 'float')
    if ci:
        crit = sps.t.ppf((1 + level / 100) / 2, float(dfo)) if dfo else sps.norm.ppf((1 + level / 100) / 2)
        d.add_var(ci[0], f0 - crit * se, 'float')
        d.add_var(ci[1], f0 + crit * se, 'float')
    if names_opt.get('g'):
        stub = names_opt['g']
        for j in range(b0.size):
            d.add_var(f'{stub}{j + 1}', np.where(np.isnan(f0), np.nan, G[:, j]), 'float')
    x = d.cols[newv]
    x = x[~np.isnan(x)]
    ip.set_r(scalars={'N': x.size, 'sum_w': x.size, 'sum': float(x.sum()) if x.size else 0.0,
                      'mean': float(x.mean()) if x.size else np.nan, 'min': float(x.min()) if x.size else np.nan,
                      'max': float(x.max()) if x.size else np.nan})


# ====================================================================== contrast / pwcompare
def _fv_parts(name):
    if ':' in name:
        name = name.split(':', 1)[1]
    if name == '_cons':
        return 'cons'
    out = []
    for prt in name.split('#'):
        mm = re.match(r'^(\d+(?:\.\d+)?)[bno]*\.([A-Za-z_]\w*)$', prt)
        if mm:
            out.append(('f', mm.group(2), float(mm.group(1))))
        else:
            out.append(('c', re.sub(r'^(?:co\.|c\.|o\.)', '', prt), None))
    return out


def _est_levels(ip, est):
    lv = dict(est.get('levels') or {})
    for nm in est['names']:
        pr = _fv_parts(nm)
        if pr == 'cons':
            continue
        for kind, var, l in pr:
            if kind == 'f':
                s = set(lv.get(var, []))
                s.add(l)
                lv[var] = sorted(s)
    return lv


def _margin_row(est, cell, levels):
    names = est['names']
    L = np.zeros(len(names))
    for j, nm in enumerate(names):
        pr = _fv_parts(nm)
        if pr == 'cons':
            L[j] = 1.0
            continue
        w = 1.0
        for kind, var, l in pr:
            if kind == 'c':
                w = 0.0
                break
            if var in cell:
                w *= 1.0 if l == cell[var] else 0.0
            else:
                w *= 1.0 / max(len(levels.get(var, [1])), 1)
        L[j] = w
    return L


def _null_space(ip, est):
    """Null space of the (over-parameterised) design on e(sample), for estimability checks."""
    if '_null' in est:
        return est['_null']
    d = ip.data
    smp = est.get('sample')
    toks = est.get('rhs_tokens')
    names = est['names']
    N = None
    try:
        if smp is None or toks is None:
            raise ValueError
        smp = np.asarray(smp, bool)
        cols, _ = build_design(ip, d, toks, smp.copy(), levels_from=est.get('levels'))
        cmap = {canon_coef(c.name): np.nan_to_num(np.asarray(c.values, float)[smp]) for c in cols}
        n = int(smp.sum())
        X = np.column_stack([np.ones(n) if nm == '_cons' else cmap.get(canon_coef(nm), np.zeros(n))
                             for nm in names])
        sc = np.sqrt(np.sum(X ** 2, axis=0))
        sc[sc == 0] = 1.0
        Xs = X / sc
        # null space from the k x k cross-product (cheap even with many observations)
        XtX = Xs.T @ Xs
        ev, U = np.linalg.eigh(XtX)
        order = np.argsort(ev)[::-1]
        ev, U = ev[order], U[:, order]
        S = np.sqrt(np.maximum(ev, 0))
        Vt = U.T
        tol = max(Xs.shape) * np.finfo(float).eps * (S[0] if S.size else 1.0) * 1000
        r = int(np.sum(S > tol))
        Nm = Vt[r:].T / sc[:, None]
        if Nm.size:
            Nm = Nm / np.maximum(np.sqrt(np.sum(Nm ** 2, axis=0)), 1e-300)
        N = Nm
    except Exception:  # noqa: BLE001
        # fall back: coefficients that are omitted with zero variance (and not base) are not identified
        info = est.get('colinfo')
        V = np.asarray(est['V'], float)
        bad = [j for j, nm in enumerate(names) if V[j, j] == 0 and not re.search(r'\d+b\.', nm) and nm != '_cons'
               and (info is None or not info[j].base)]
        N = np.zeros((len(names), len(bad)))
        for c, j in enumerate(bad):
            N[j, c] = 1.0
    est['_null'] = N
    return N


def _estimable(N, L):
    if N is None or N.size == 0:
        return True
    sc = max(1.0, float(np.max(np.abs(L))))
    return float(np.max(np.abs(L @ N))) < 1e-7 * sc


def _term_spec(ip, est, tok):
    """'rep78', 'r.rep78', 'ar.rep78', 'foreign#rep78' -> (op, [vars], label)."""
    mm = re.match(r'^(?:(r|ar|a|g|i)\.)?([A-Za-z_]\w*(?:#(?:i\.)?[A-Za-z_]\w*)*)$', tok)
    if not mm:
        raise StataError(f'{tok}: invalid term', 198)
    op = mm.group(1) if mm.group(1) != 'i' else None
    raw = mm.group(2)
    d = ip.data
    vs = []
    for part in raw.split('#'):
        part = re.sub(r'^(?:i\.|r\.|ar\.|a\.|g\.)', '', part)
        vs.append(d.resolve(part))
    return op, vs, '#'.join(vs)


def _cells(levels, vars_):
    import itertools
    return [dict(zip(vars_, combo)) for combo in itertools.product(*[levels[v] for v in vars_])]


def _cell_lab(d, cell, vars_):
    return '#'.join(_lab(d, v, cell[v]) for v in vars_)


def _est_cmdline(est):
    c = (est.get('macros') or {}).get('cmdline')
    if c:
        return c
    toks = est.get('rhs_tokens')
    cmd_ = (est.get('macros') or {}).get('cmd') or est.get('cmd', '')
    if toks is not None and est.get('depvar'):
        return ' '.join([cmd_, est['depvar']] + list(toks))
    return ''


def _crit_stat(est, level):
    tstat = est.get('stat') == 't' and est.get('df_r') not in (None,) and not _isnan(est.get('df_r'))
    df = float(est['df_r']) if tstat else None
    return tstat, df


@command('contrast')
def cmd_contrast(ip, cmd, rest, by):
    est = ip.est
    if est is None:
        raise StataError('last estimates not found', 301)
    p = parse_command(rest)
    d = ip.data
    level = _level(ip, p)
    toks = split_top(p.body)
    if not toks:
        raise StataError('varlist required', 100)
    levels = _est_levels(ip, est)
    Nn = _null_space(ip, est)
    b = np.asarray(est['b'], float)
    V = np.asarray(est['V'], float)
    tstat, df = _crit_stat(est, level)
    terms = []
    for tok in toks:
        op, vs, tname = _term_spec(ip, est, tok)
        for v in vs:
            if v not in levels:
                raise StataError(f'factor variable {v} not found in the list of covariates', 111)
        rows, labs = [], []
        if len(vs) == 1:
            v = vs[0]
            lv = levels[v]
            M = [_margin_row(est, {v: l}, levels) for l in lv]
            tx = [_lab(d, v, l) for l in lv]
            oo = op or 'r'
            if oo == 'r':
                for i in range(1, len(lv)):
                    rows.append(M[i] - M[0])
                    labs.append(f'({tx[i]} vs {tx[0]})')
            elif oo == 'ar':
                for i in range(1, len(lv)):
                    rows.append(M[i] - M[i - 1])
                    labs.append(f'({tx[i]} vs {tx[i - 1]})')
            elif oo == 'a':
                for i in range(len(lv) - 1):
                    rows.append(M[i] - M[i + 1])
                    labs.append(f'({tx[i]} vs {tx[i + 1]})')
            elif oo == 'g':
                gm = np.mean(M, axis=0)
                for i in range(len(lv)):
                    rows.append(M[i] - gm)
                    labs.append(f'({tx[i]} vs mean)')
            else:
                raise StataError(f'contrast operator {oo}. not supported', 198)
        else:
            if len(vs) != 2:
                raise StataError('only two-way interactions are supported', 198)
            v1, v2 = vs
            l1, l2 = levels[v1], levels[v2]
            for i in range(1, len(l1)):
                for j in range(1, len(l2)):
                    Mr = (_margin_row(est, {v1: l1[i], v2: l2[j]}, levels) - _margin_row(est, {v1: l1[0], v2: l2[j]}, levels)
                          - _margin_row(est, {v1: l1[i], v2: l2[0]}, levels) + _margin_row(est, {v1: l1[0], v2: l2[0]}, levels))
                    rows.append(Mr)
                    labs.append(f'({_lab(d, v1, l1[i])} vs {_lab(d, v1, l1[0])}) '
                                f'({_lab(d, v2, l2[j])} vs {_lab(d, v2, l2[0])})')
        Lm = np.array(rows)
        ok = [_estimable(Nn, r_) for r_ in rows]
        terms.append({'op': op, 'name': tname, 'L': Lm, 'labs': labs, 'ok': ok, 'vars': vs})
    # Wald tests
    lw = max([12] + [len(t['name']) for t in terms] + [len(l_) + 1 for t in terms if t['op'] for l_ in t['labs']])
    lw = min(lw, 32)
    ip.txt('\nContrasts of marginal linear predictions\n\nMargins: asbalanced\n\n')
    width = lw + 2 + 34
    ip.txt('-' * width + '\n')
    ip.txt(' ' * (lw + 1) + '|         df' + (f'{"F":>12}{"P>F":>11}' if tstat else f'{"chi2":>12}{"P>chi2":>11}') + '\n')
    ip.txt('-' * (lw + 1) + '+' + '-' * 34 + '\n')
    rF, rdf, rp = [], [], []

    def wald(L):
        lb = L @ b
        LV = L @ V @ L.T
        w_, U_ = np.linalg.eigh(np.atleast_2d(LV))
        tol = max(1e-12, 1e-10 * float(np.max(np.abs(w_))) if w_.size else 1e-12)
        r_ = int(np.sum(w_ > tol))
        if r_ == 0:
            return np.nan, 0, np.nan
        inv = U_[:, w_ > tol] @ np.diag(1 / w_[w_ > tol]) @ U_[:, w_ > tol].T
        chi = float(lb @ inv @ lb)
        if tstat:
            Fv = chi / r_
            return Fv, r_, float(sps.f.sf(Fv, r_, df))
        return chi, r_, float(sps.chi2.sf(chi, r_))

    def row(lab, val, dfk, pv, sub):
        ip.txt((f'{lab[:lw - 1]:>{lw - 1}}  |' if sub else f'{abbrev(lab, lw):>{lw}} |'))
        ip.res(f'{dfk:>11}{_f(val, 12, 2)}{_f(pv, 11, 4)}\n')
    for k, t in enumerate(terms):
        if k:
            ip.txt(' ' * (lw + 1) + '|\n')
        alltest = all(t['ok'])
        if t['op']:
            ip.txt(f'{abbrev(t["name"], lw):>{lw}} |\n')
            for i, lab in enumerate(t['labs']):
                if t['ok'][i]:
                    Fv, dfk, pv = wald(t['L'][[i]])
                    row(lab, Fv, dfk, pv, True)
                else:
                    ip.txt(f'{lab[:lw - 1]:>{lw - 1}}  |  (not testable)\n')
            if alltest:
                Fv, dfk, pv = wald(t['L'])
                row('Joint', Fv, dfk, pv, True)
            else:
                ip.txt(f'{"Joint":>{lw - 1}}  |  (not testable)\n')
                Fv, dfk, pv = np.nan, 0, np.nan
        else:
            if alltest:
                Fv, dfk, pv = wald(t['L'])
                row(t['name'], Fv, dfk, pv, False)
            else:
                ip.txt(f'{abbrev(t["name"], lw):>{lw}} |  (not testable)\n')
                Fv, dfk, pv = np.nan, 0, np.nan
        rF.append(Fv)
        rdf.append(dfk)
        rp.append(pv)
    if tstat:
        ip.txt(' ' * (lw + 1) + '|\n')
        ip.txt(f'{"Denominator":>{lw}} |')
        ip.res(f'{int(df):>11}\n')
    ip.txt('-' * width + '\n')
    # contrast estimates for terms given with an operator
    Lall, nall, bvals, ses, oks = [], [], [], [], []
    for t in terms:
        for i, lab in enumerate(t['labs']):
            Lall.append(t['L'][i])
            pref = (t['op'] or 'r')
            nall.append(pref + re.sub(r'[()\s]', '', lab).replace('vs', 'vs') + '.' + t['name'])
            bvals.append(float(t['L'][i] @ b) if t['ok'][i] else 0.0)
            ses.append(math.sqrt(max(float(t['L'][i] @ V @ t['L'][i]), 0)) if t['ok'][i] else 0.0)
            oks.append(t['ok'][i])
    crit = sps.t.ppf((1 + level / 100) / 2, df) if tstat else sps.norm.ppf((1 + level / 100) / 2)
    if any(t['op'] for t in terms):
        w2 = lw + 2 + 48
        ip.txt('\n' + '-' * w2 + '\n')
        ip.txt(' ' * (lw + 1) + f'|   Contrast   Std. err.     [{num_to_macro(level)}% conf. interval]\n')
        ip.txt('-' * (lw + 1) + '+' + '-' * 48 + '\n')
        pos = 0
        for k, t in enumerate(terms):
            if not t['op']:
                pos += len(t['labs'])
                continue
            ip.txt(f'{abbrev(t["name"], lw):>{lw}} |\n')
            for i, lab in enumerate(t['labs']):
                ip.txt(f'{lab[:lw - 1]:>{lw - 1}}  |')
                if oks[pos]:
                    bb_, ss_ = bvals[pos], ses[pos]
                    ip.res(f'  {_G(bb_)}  {_G(ss_)}     {_G(bb_ - crit * ss_)}   {_G(bb_ + crit * ss_)}\n')
                else:
                    ip.res(f'{".":>11}')
                    ip.txt('  (not estimable)\n')
                pos += 1
        ip.txt('-' * w2 + '\n')
    bv = np.array(bvals)
    sv = np.array(ses)
    Lm = np.array(Lall) if Lall else np.zeros((0, b.size))
    Vc = Lm @ V @ Lm.T if Lall else np.zeros((0, 0))
    lo, hi = bv - crit * sv, bv + crit * sv
    with np.errstate(all='ignore'):
        tt = bv / sv
        pp = 2 * (sps.t.sf(np.abs(tt), df) if tstat else sps.norm.sf(np.abs(tt)))
    tab = np.vstack([bv, sv, tt, pp, lo, hi, np.full_like(bv, df if tstat else np.nan), np.full_like(bv, crit),
                     np.zeros_like(bv)])
    sc = {'level': level, 'k_terms': len(terms)}
    if tstat:
        sc['df_r'] = df
    mats = {'table': E.Matrix(tab, ['b', 'se', 't' if tstat else 'z', 'pvalue', 'll', 'ul', 'df', 'crit', 'eform'], nall),
            'p': E.Matrix(np.array([rp]), None, None), 'df': E.Matrix(np.array([rdf], float), None, None)}
    if tstat:
        mats['F'] = E.Matrix(np.array([rF]), None, None)
    else:
        mats['chi2'] = E.Matrix(np.array([rF]), None, None)
    mats.update({'L': E.Matrix(Lm, nall, est['names']), 'error': E.Matrix(np.array([[0.0 if o_ else 8.0 for o_ in oks]]), ['r1'], nall),
                 'V': E.Matrix(Vc, nall, nall), 'b': E.Matrix(bv.reshape(1, -1), ['r1'], nall)})
    if tstat:
        mats['df2'] = E.Matrix(np.array([[df] * len(terms)]), None, None)
    mac = {'mcmethod': 'noadjust', 'cmd': 'contrast', 'title': 'Contrasts of marginal linear predictions',
           'margin_method': 'asbalanced', 'est_cmdline': _est_cmdline(est),
           'est_cmd': est.get('macros', {}).get('cmd', est.get('cmd', '')), 'cmdline': ('contrast ' + rest.strip()).strip(),
           'emptycells': 'strict'}
    ip.set_r(scalars=sc, macros=mac, matrices=mats)


_MC = {'noadjust': 'Unadjusted', 'bonferroni': 'Bonferroni', 'sidak': 'Sidak', 'scheffe': 'Scheffe'}


@command('pwcompare')
def cmd_pwcompare(ip, cmd, rest, by):
    est = ip.est
    if est is None:
        raise StataError('last estimates not found', 301)
    p = parse_command(rest)
    d = ip.data
    level = _level(ip, p)
    toks = split_top(p.body)
    if not toks:
        raise StataError('varlist required', 100)
    mc = 'noadjust'
    if p.opts.has('mcompare', 3):
        raw = (p.opts.get('mcompare', 3) or '').strip().lower()
        for full in _MC:
            if full.startswith(raw) and len(raw) >= 3:
                mc = full
        if raw.startswith('noadj'):
            mc = 'noadjust'
        if mc == 'noadjust' and not raw.startswith('noadj'):
            raise StataError(f'mcompare({raw}) not supported (use bonferroni, sidak or scheffe)', 198)
    effects = p.opts.has('effects', 3)
    levels = _est_levels(ip, est)
    Nn = _null_space(ip, est)
    b = np.asarray(est['b'], float)
    V = np.asarray(est['V'], float)
    tstat, df = _crit_stat(est, level)
    alpha = 1 - level / 100
    terms = []
    for tok in toks:
        _, vs, tname = _term_spec(ip, est, tok)
        for v in vs:
            if v not in levels:
                raise StataError(f'factor variable {v} not found in the list of covariates', 111)
        cells = _cells(levels, vs)
        M = [_margin_row(est, c, levels) for c in cells]
        clab = [_cell_lab(d, c, vs) for c in cells]
        if len(vs) > 1:
            sep_ = '#' if effects else ' '
            clab = ['(' + sep_.join(_lab(d, v, c[v]) for v in vs) + ')' for c in cells]
        cname = ['#'.join(f'{num_to_macro(c[v])}.{v}' for v in vs) for c in cells]
        mok = [_estimable(Nn, r_) for r_ in M]
        pairs = []
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                pairs.append((j, i))
        pairs.sort(key=lambda t: (t[1], t[0]))
        rows = [M[j] - M[i] for j, i in pairs]
        labs = [f'{clab[j]} vs {clab[i]}' for j, i in pairs]
        vsn = ['#'.join(f'{num_to_macro(cells[j][v])}vs{num_to_macro(cells[i][v])}.{v}' for v in vs) for j, i in pairs]
        ok = [_estimable(Nn, r_) for r_ in rows]
        terms.append({'name': tname, 'M': M, 'mok': mok, 'cname': cname, 'rows': rows, 'labs': labs, 'ok': ok,
                      'vsn': vsn, 'nlev': len(cells), 'labpairs': [(clab[j], clab[i]) for j, i in pairs]})
    eqline = est.get('cmd') not in ('regress', 'anova') and est.get('depvar')
    title = _MC[mc]
    ip.txt('\nPairwise comparisons of marginal linear predictions\n\nMargins: asbalanced\n\n')
    if effects:
        lw = min(max([12] + [len(t['name']) for t in terms]), 32)
    else:
        lw = max([12] + [len(t['name']) for t in terms] + [len(l_) + 1 for t in terms for l_ in t['labs']])
        lw = min(lw, 32)
    if mc != 'noadjust':
        lwc = min(max([12] + [len(t['name']) for t in terms]), 32)
        ip.txt('-' * (lwc + 15) + '\n')
        ip.txt(' ' * (lwc + 1) + '|    Number of\n' + ' ' * (lwc + 1) + '|  comparisons\n')
        ip.txt('-' * (lwc + 1) + '+' + '-' * 13 + '\n')
        if eqline:
            ip.txt(f'{abbrev(est["depvar"], 12):<{lwc}} |\n')
        for t in terms:
            ip.txt(f'{abbrev(t["name"], lwc):>{lwc}} |')
            ip.res(f'{len(t["rows"]):>13}\n')
        ip.txt('-' * (lwc + 15) + '\n\n')
    ls = num_to_macro(level)
    if effects:
        width = lw + 66
        off = (10 - len(title)) // 2
        ip.txt('-' * width + '\n')
        line = ' ' * (28 + off) + title
        line = line + ' ' * (49 + off - len(line)) + title
        ip.txt(' ' * (lw + 1) + '|' + line + '\n')
        sl = '      t    P>|t|' if tstat else '      z    P>|z|'
        ip.txt(' ' * (lw + 1) + f'|   Contrast   Std. err.{sl}     [{ls}% conf. interval]\n')
        ip.txt('-' * (lw + 1) + '+' + '-' * 64 + '\n')
    else:
        width = lw + 2 + 48
        off = (10 - len(title)) // 2
        ip.txt('-' * width + '\n')
        ip.txt(' ' * (lw + 1) + '|' + ' ' * (33 + off) + title + '\n')
        ip.txt(' ' * (lw + 1) + f'|   Contrast   Std. err.     [{ls}% conf. interval]\n')
        ip.txt('-' * (lw + 1) + '+' + '-' * 48 + '\n')
    if eqline:
        ip.txt(f'{abbrev(est["depvar"], 12):<{lw}} |\n')
    allb, allse, allp, alllo, allhi, allnames, allL, allok, allt = [], [], [], [], [], [], [], [], []
    for t in terms:
        m_ = len(t['rows'])
        q = max(t['nlev'] - 1, 1)
        if tstat:
            base_crit = sps.t.ppf(1 - alpha / 2, df)
        else:
            base_crit = sps.norm.ppf(1 - alpha / 2)
        if mc == 'bonferroni':
            crit = sps.t.ppf(1 - alpha / (2 * m_), df) if tstat else sps.norm.ppf(1 - alpha / (2 * m_))
        elif mc == 'sidak':
            a1 = 1 - (1 - alpha) ** (1 / m_)
            crit = sps.t.ppf(1 - a1 / 2, df) if tstat else sps.norm.ppf(1 - a1 / 2)
        elif mc == 'scheffe':
            crit = math.sqrt(q * sps.f.ppf(1 - alpha, q, df)) if tstat else math.sqrt(sps.chi2.ppf(1 - alpha, q))
        else:
            crit = base_crit
        ip.txt(f'{abbrev(t["name"], lw):>{lw}} |\n')
        for i, lab in enumerate(t['labs']):
            L = t['rows'][i]
            if effects and len(lab) > lw - 1:
                a_, b_ = t['labpairs'][i]
                ip.txt(f'{a_[:lw - 1]:>{lw - 1}}  |\n{"vs":>{lw - 1}}  |\n{b_[:lw - 1]:>{lw - 1}}  |')
            else:
                ip.txt(f'{lab[:lw - 1]:>{lw - 1}}  |')
            if not t['ok'][i]:
                ip.res(f'{".":>11}')
                ip.txt('  (not estimable)\n')
                allb.append(0.0)
                allse.append(0.0)
                allp.append(np.nan)
                allt.append(np.nan)
                alllo.append(np.nan)
                allhi.append(np.nan)
            else:
                bb_ = float(L @ b)
                ss_ = math.sqrt(max(float(L @ V @ L), 0))
                tv = bb_ / ss_ if ss_ > 0 else np.nan
                p0 = 2 * (sps.t.sf(abs(tv), df) if tstat else sps.norm.sf(abs(tv)))
                if mc == 'bonferroni':
                    pv = min(1.0, m_ * p0)
                elif mc == 'sidak':
                    pv = 1 - (1 - p0) ** m_
                elif mc == 'scheffe':
                    pv = float(sps.f.sf(tv * tv / q, q, df)) if tstat else float(sps.chi2.sf(tv * tv, q))
                else:
                    pv = p0
                lo, hi = bb_ - crit * ss_, bb_ + crit * ss_
                if effects:
                    ip.res(f'{g_fmt(bb_, 9):>11}{g_fmt(ss_, 9):>11}{_f(tv, 9, 2)}{_f(pv, 8, 3)}'
                           f'{g_fmt(lo, 9):>13}{g_fmt(hi, 9):>12}\n')
                else:
                    ip.res(f'  {_G(bb_)}  {_G(ss_)}     {_G(lo)}   {_G(hi)}\n')
                allb.append(bb_)
                allse.append(ss_)
                allp.append(pv)
                allt.append(tv)
                alllo.append(lo)
                allhi.append(hi)
            allnames.append(t['vsn'][i])
            allL.append(L)
            allok.append(t['ok'][i])
    ip.txt('-' * width + '\n')
    # r() results
    Lm = np.array(allL)
    bv = np.array(allb)
    Vvs = Lm @ V @ Lm.T
    tab_vs = np.vstack([bv, np.array(allse), np.array(allt), np.array(allp), np.array(alllo), np.array(allhi),
                        np.full_like(bv, df if tstat else np.nan), np.full_like(bv, np.nan), np.zeros_like(bv)])
    Mrows, mnames, mok = [], [], []
    for t in terms:
        Mrows += t['M']
        mnames += t['cname']
        mok += t['mok']
    Mm = np.array(Mrows)
    bm = np.array([float(r_ @ b) if o_ else 0.0 for r_, o_ in zip(Mrows, mok)])
    Vm = Mm @ V @ Mm.T
    sm = np.sqrt(np.maximum(np.diag(Vm), 0))
    c0 = sps.t.ppf(1 - alpha / 2, df) if tstat else sps.norm.ppf(1 - alpha / 2)
    with np.errstate(all='ignore'):
        tm = bm / sm
        pm = 2 * (sps.t.sf(np.abs(tm), df) if tstat else sps.norm.sf(np.abs(tm)))
    tab_m = np.vstack([bm, sm, tm, pm, bm - c0 * sm, bm + c0 * sm, np.full_like(bm, df if tstat else np.nan),
                       np.full_like(bm, c0), np.zeros_like(bm)])
    rn = ['b', 'se', 't' if tstat else 'z', 'pvalue', 'll', 'ul', 'df', 'crit', 'eform']
    mats = {'table_vs': E.Matrix(tab_vs, rn, allnames), 'table': E.Matrix(tab_m, rn, mnames),
            'k_groups': E.Matrix(np.array([[0.0]]), None, None),
            'L': E.Matrix(Lm, allnames, est['names']),
            'error_vs': E.Matrix(np.array([[0.0 if o_ else 8.0 for o_ in allok]]), ['r1'], allnames),
            'V_vs': E.Matrix(Vvs, allnames, allnames), 'b_vs': E.Matrix(bv.reshape(1, -1), ['r1'], allnames),
            'M': E.Matrix(Mm, mnames, est['names']),
            'error': E.Matrix(np.array([[0.0 if o_ else 8.0 for o_ in mok]]), ['r1'], mnames),
            'V': E.Matrix(Vm, mnames, mnames), 'b': E.Matrix(bm.reshape(1, -1), ['r1'], mnames)}
    sc = {'level': level}
    if tstat:
        sc['df_r'] = df
    sc.update({'k_terms': len(terms), 'balanced': 0})
    mac = {'mctitle_vs': title, 'mcmethod_vs': mc, 'cmd': 'pwcompare',
           'title': 'Pairwise comparisons of marginal linear predictions', 'margin_method': 'asbalanced',
           'est_cmdline': _est_cmdline(est),
           'est_cmd': est.get('macros', {}).get('cmd', est.get('cmd', '')),
           'cmdline': ('pwcompare ' + rest.strip()).strip(), 'emptycells': 'strict',
           'vce': est.get('macros', {}).get('vce', est.get('vce', '')) or ''}
    ip.set_r(scalars=sc, macros=mac, matrices=mats)


# ====================================================================== cnsreg
def _cns_rows(ip, nums, names):
    """Parse stored constraints into R b = r over the coefficient names."""
    from .cmds_dsge import _cns_store, _Lin
    st = _cns_store(ip)
    fake = {'names': names}
    rows, rhs = [], []

    def L(nm):
        key = ip.match_coef(nm.strip(), fake)
        if key is None:
            raise StataError(f'{nm.strip()} not found', 111)
        return _Lin({key: 1.0})
    for k in nums:
        if k not in st:
            raise StataError(f'constraint ({k}) not found', 111)
        t = st[k]
        t2 = re.sub(r'_b\s*\[\s*([^\]]+?)\s*\]', lambda m_: f'_L({m_.group(1)!r})', t)
        t2 = re.sub(r'(?<![\w.\'"])((?:\d+[bno]*\.)?[A-Za-z_]\w*(?:#(?:\d+[bno]*\.|c\.)?[A-Za-z_]\w*)*)(?![\w(\'"])',
                    lambda m_: m_.group(1) if m_.group(1) == '_L' else f'_L({m_.group(1)!r})', t2)
        if '=' not in t2:
            raise StataError('constraint must contain an equal sign', 198)
        a, b_ = t2.split('=', 1)
        try:
            lin = eval(f'({a}) - ({b_})', {'_L': L, '__builtins__': {}})
        except StataError:
            raise
        except Exception:  # noqa: BLE001
            raise StataError(f'invalid constraint: {t}', 198)
        lin = _Lin._w(lin)
        rows.append(np.array([lin.c.get(n, 0.0) for n in names]))
        rhs.append(-lin.k)
    R = np.array(rows) if rows else np.zeros((0, len(names)))
    return R, np.array(rhs, float)


def _cns_text(R, r, names):
    out = []
    for i in range(R.shape[0]):
        terms = []
        for j, nm in enumerate(names):
            c = R[i, j]
            if c == 0:
                continue
            nm2 = re.sub(r'^(\d+)[bno]*\.', r'\1.', nm)
            if not terms:
                s = nm2 if c == 1 else ('-' + nm2 if c == -1 else f'{num_to_macro(c)}*{nm2}')
            else:
                s = ('+ ' + nm2 if c == 1 else ('- ' + nm2 if c == -1 else
                                               (f'+ {num_to_macro(c)}*{nm2}' if c > 0 else f'- {num_to_macro(-c)}*{nm2}')))
            terms.append(s)
        out.append(f' ({i + 1:>2})  ' + ' '.join(terms) + f' = {num_to_macro(r[i])}')
    return out


def _capture(ip, fn):
    """Run fn() and return the (style, text) chunks it printed instead of printing them."""
    from .interp import Output
    old = ip.out
    ip.out = Output()
    try:
        fn()
        return ip.out.take()
    finally:
        ip.out = old


@command('cnsreg')
def cmd_cnsreg(ip, cmd, rest, by):
    from .estim import prepare_linear, assemble, detect_omitted, _store_rhs, _predict_linear
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'cnsreg':
            ip.est['replay'](ip)
            return
        raise StataError('varlist required', 100)
    if not p.opts.has('constraints', 1):
        raise StataError('option constraints() required', 198)
    nums = [int(x) for x in parse_numlist(p.opts.get('constraints', 1))]
    nocons = p.opts.has('noconstant', 4)
    level = _level(ip, p)
    yv, y, cols, mask, w, wtype = prepare_linear(ip, p, d, toks[1:], toks[0])
    Xall, names, info = assemble(cols, mask, cons=not nocons)
    yy = y[mask]
    n = yy.size
    if n == 0:
        raise StataError('no observations', 2000)
    wn = np.ones(n)
    if w is not None:
        ws = w[mask]
        wn = ws * n / ws.sum() if wtype in ('aweight', 'pweight') else ws
    active = detect_omitted(Xall * np.sqrt(wn)[:, None], info, cons=not nocons)
    names = [c.name for c in info]
    R_all, r_ = _cns_rows(ip, nums, names)
    X = Xall[:, active]
    R = R_all[:, active]
    k = len(active)
    XtX = X.T @ (X * wn[:, None])
    XtXi = np.linalg.pinv(XtX)
    bu = XtXi @ (X.T @ (wn * yy))
    A = R @ XtXi @ R.T
    Ai = np.linalg.pinv(A)
    q = int(np.linalg.matrix_rank(A)) if R.shape[0] else 0
    bc = bu - XtXi @ R.T @ Ai @ (R @ bu - r_) if R.shape[0] else bu
    e = yy - X @ bc
    N = int(wn.sum()) if wtype == 'fweight' else n
    df_r = N - k + q
    rss = float(np.sum(wn * e ** 2))
    s2 = rss / df_r
    Vc = s2 * (XtXi - XtXi @ R.T @ Ai @ R @ XtXi) if R.shape[0] else s2 * XtXi
    Vc = (Vc + Vc.T) / 2
    if R.shape[0]:
        thr = 1e-12 * max(float(np.max(np.abs(np.diag(Vc)))), 1e-300)
        Vc[np.abs(Vc) < thr] = 0.0
    K = len(names)
    b = np.zeros(K)
    V = np.zeros((K, K))
    b[active] = bc
    V[np.ix_(active, active)] = Vc
    rmse = math.sqrt(s2)
    ll = -0.5 * N * (math.log(2 * math.pi) + math.log(rss / N) + 1)
    # model F: all slopes zero, given the constraints
    slopes = [j for j, a in enumerate(active) if info[a].kind != 'cons']
    F = pF = df_m = np.nan
    consistent = True
    for i in range(R.shape[0]):
        cons_j = [j for j, a in enumerate(active) if info[a].kind == 'cons']
        if r_[i] != 0 or any(R[i, j] != 0 for j in cons_j):
            consistent = False
    if consistent and slopes:
        bs = bc[slopes]
        Vs = Vc[np.ix_(slopes, slopes)]
        wv, U = np.linalg.eigh(Vs)
        tol = 1e-10 * max(1e-300, float(np.max(np.abs(wv))))
        rk = int(np.sum(wv > tol))
        if rk:
            inv = U[:, wv > tol] @ np.diag(1 / wv[wv > tol]) @ U[:, wv > tol].T
            F = float(bs @ inv @ bs) / rk
            df_m = rk
            pF = float(sps.f.sf(F, rk, df_r))
    info2 = []
    constrained = set()
    for j, c in enumerate(info):
        cc = Col(name=c.name, values=None, term=c.term, group=c.group, level=c.level, kind=c.kind, vars=c.vars)
        cc.base, cc.omitted, cc.compact = c.base, c.omitted, c.compact
        if j in active and V[j, j] == 0 and not c.base:
            cc.omitted = True
            constrained.add(j)
        info2.append(cc)
    est = {'names': names, 'b': b, 'V': V, 'colinfo': info, 'df_r': df_r, 'depvar': yv, 'sample': mask.copy(),
           'cmd': 'cnsreg', 'stat': 't', 'vce': 'ols',
           'scalars': {'df_m': df_m, 'F': F, 'p': pF, 'N': N, 'df_r': df_r, 'rmse': rmse, 'll': ll, 'rank': k - q},
           'macros': {'cmdline': ('cnsreg ' + rest.strip()).strip(), 'cmd': 'cnsreg',
                      'title': 'Constrained linear regression', 'predict': 'tobit_p', 'depvar': yv,
                      'marginsok': 'default XB', 'vce': 'ols', 'properties': 'b V'},
           'matrices': {'Cns': E.Matrix(np.column_stack([R_all, r_]) if R_all.size else np.zeros((0, K + 1)),
                                        [f'r{i + 1}' for i in range(R_all.shape[0])], names + ['_r'])}}
    _store_rhs(est, toks[1:], cols, d)
    ctext = _cns_text(R_all, r_, names)

    def replay(ip_):
        ip_.txt('\n')
        right = [('Number of obs', comma_int(N))]
        if not _isnan(F):
            right += [(f'F({int(df_m)}, {df_r})', f'{F:.2f}'), ('Prob > F', f'{pF:.4f}')]
        right.append(('Root MSE', g_fmt(rmse, 10).strip()))
        title = 'Constrained linear regression'
        for i, (kk, vv) in enumerate(right):
            lft = title if i == 0 else ''
            ip_.txt(f'{lft:<53}{kk:<13} = ')
            ip_.res(f'{vv:>9}\n')
        ip_.txt('\n')
        for t in ctext:
            ip_.txt(t + '\n')
        sub = dict(est)
        sub['colinfo'] = info2
        order = [i for i in range(K) if names[i] != '_cons'] + [i for i in range(K) if names[i] == '_cons']
        omit_rows = [i for i in order if (info2[i].omitted or (V[i, i] == 0 and b[i] == 0 and names[i] != '_cons'))
                     and not info2[i].base]
        # coefficient table with "(constrained)" rows: the constrained coefficients are flagged as
        # omitted for coef_table and their "0  (omitted)" rows are rewritten
        res_lines = _capture(ip_, lambda: coef_table(ip_, sub, 't', level=level))
        k_om = 0
        i_ = 0
        while i_ < len(res_lines):
            st_, txt_ = res_lines[i_]
            if (st_ == 'res' and txt_ == f'{"0":>11}' and i_ + 1 < len(res_lines)
                    and res_lines[i_ + 1][1].startswith('  (omitted)')):
                j = omit_rows[k_om] if k_om < len(omit_rows) else None
                k_om += 1
                if j is not None and j in constrained:
                    ip_.res(f'{g_fmt(b[j], 9):>11}')
                    ip_.txt('  (constrained)' + res_lines[i_ + 1][1][len('  (omitted)'):])
                    i_ += 2
                    continue
            (ip_.res if st_ == 'res' else ip_.txt)(txt_)
            i_ += 1
    est['replay'] = replay
    est['predict'] = lambda ip_, kind, m_: _predict_linear(ip_, est, kind)
    ip.set_estimation(est)
    replay(ip)


# ====================================================================== mvreg
@command('mvreg')
def cmd_mvreg(ip, cmd, rest, by):
    from .estim import prepare_linear, assemble, detect_omitted, _store_rhs, _predict_linear
    p = parse_command(rest)
    d = ip.data
    body = p.body
    if '=' not in body:
        if ip.est and ip.est.get('cmd') == 'mvreg' and not body.strip():
            ip.est['replay'](ip)
            return
        raise StataError('equal sign required', 198)
    lhs, rhs = body.split('=', 1)
    deps = d.expand_varlist(split_top(lhs))
    rtoks = split_top(rhs)
    nocons = p.opts.has('noconstant', 4)
    level = _level(ip, p)
    extra = np.ones(d.n, dtype=bool)
    for v in deps:
        extra &= ~np.isnan(d.cols[v])
    yv, y, cols, mask, w, wtype = prepare_linear(ip, p, d, rtoks, deps[0], extra_mask=extra)
    Xall, names, info = assemble(cols, mask, cons=not nocons)
    active = detect_omitted(Xall, info, cons=not nocons)
    X = Xall[:, active]
    n = X.shape[0]
    k = len(active)
    XtXi = np.linalg.inv(X.T @ X)
    Y = np.column_stack([d.cols[v][mask].astype(float) for v in deps])
    B = XtXi @ (X.T @ Y)
    Eres = Y - X @ B
    df_r = n - k
    Sigma = Eres.T @ Eres / df_r
    K0 = len(names)
    full_names = []
    for a, v in enumerate(deps):
        for j, c in enumerate(info):
            full_names.append(f'{v}:{c.name}')
    G = len(deps)
    bvec = np.zeros(G * K0)
    Vfull = np.zeros((G * K0, G * K0))
    pos = [a * K0 + j for a in range(G) for j in active]
    bvec[pos] = B.T.ravel()
    Vfull[np.ix_(pos, pos)] = np.kron(Sigma, XtXi)
    stats_ = []
    for a, v in enumerate(deps):
        yy = Y[:, a]
        rss = float(Eres[:, a] @ Eres[:, a])
        tss = float(np.sum((yy - yy.mean()) ** 2)) if not nocons else float(yy @ yy)
        r2 = 1 - rss / tss if tss > 0 else np.nan
        dfm = k - (0 if nocons else 1)
        Fv = ((tss - rss) / dfm) / (rss / df_r) if dfm > 0 and rss > 0 else np.nan
        pv = float(sps.f.sf(Fv, dfm, df_r)) if Fv == Fv else np.nan
        stats_.append((v, n, k, math.sqrt(rss / df_r), r2, Fv, pv))
    corr = p.opts.has('corr', 4)

    def replay(ip_):
        ip_.txt('\nEquation             Obs   Parms        RMSE    "R-sq"          F      P>F\n')
        ip_.txt('-' * 74 + '\n')
        for v, n_, k_, rm, r2, Fv, pv in stats_:
            ip_.txt(f'{abbrev(v, 12):<12}')
            ip_.res(f'{comma_int(n_):>12}{k_:>8}{g_fmt(rm, 9):>12}{_f(r2, 10, 4)}{g_fmt(Fv, 9):>11}{_f(pv, 9, 4)}\n')
        ip_.txt('\n')
        for a, v in enumerate(deps):
            sl = list(range(a * K0, (a + 1) * K0))
            sub = {'names': names, 'b': bvec[sl], 'V': Vfull[np.ix_(sl, sl)], 'colinfo': info, 'df_r': df_r,
                   'depvar': ''}
            coef_table(ip_, sub, 't', level=level, header=(a == 0), footer=(a == G - 1), eq_title=abbrev(v, 12))
        if corr:
            sd = np.sqrt(np.diag(Sigma))
            Cr = Sigma / np.outer(sd, sd)
            ip_.txt('\nCorrelation matrix of residuals:\n\n')
            lw_ = max(len(v) for v in deps)
            ip_.txt(' ' * lw_ + ''.join(f'{v:>8}' for v in deps) + '\n')
            for i, v in enumerate(deps):
                ip_.txt(f'{v:>{lw_}}')
                ip_.res(''.join(f'{Cr[i, j]:8.4f}' for j in range(i + 1)) + '\n')
            chi = n * sum(Cr[i, j] ** 2 for i in range(G) for j in range(i))
            dfc = G * (G - 1) // 2
            ip_.txt(f'\nBreusch–Pagan test of independence: chi2({dfc}) = ')
            ip_.res(f'{chi:9.3f}')
            ip_.txt(', Pr = ')
            ip_.res(f'{float(sps.chi2.sf(chi, dfc)):6.4f}\n')
    est = {'names': full_names, 'b': bvec, 'V': Vfull, 'colinfo': None, 'df_r': df_r, 'depvar': deps[0],
           'sample': mask.copy(), 'cmd': 'mvreg', 'stat': 't', 'nomargins': True,
           'scalars': {'k': k, 'df_r': df_r, 'k_eq': G, 'N': n, 'rank': len(pos)},
           'macros': {'cmd': 'mvreg', 'cmdline': ('mvreg ' + rest.strip()).strip(), 'estat_cmd': 'mvreg_estat',
                      'marginsdefault': ' '.join(f'predict(xb equation({v}))' for v in deps),
                      'marginsok': 'XB default', 'marginsnotok': 'stdp Residuals stddp', 'predict': 'reg3_p',
                      'depvar': ' '.join(deps), 'eqnames': ' '.join(deps),
                      'F': ''.join(' ' + g_fmt(s[5], 9) for s in stats_),
                      'rmse': ''.join(' ' + g_fmt(s[3], 9) for s in stats_),
                      'p_F': ''.join(f' {s[6]:6.4f}' for s in stats_),
                      'r2': ''.join(f' {s[4]:6.4f}' for s in stats_), 'properties': 'b V'},
           'matrices': {'Sigma': E.Matrix(Sigma, deps, deps)}}
    _store_rhs(est, rtoks, cols, d)

    def predict(ip_, kind, m_):
        eq = (getattr(ip_, '_predict_eq', None) or deps[0])
        a = deps.index(eq) if eq in deps else 0
        sub = dict(est)
        sub['names'] = names
        sub['b'] = est['b'][a * K0:(a + 1) * K0]
        xb = _predict_linear(ip_, sub, 'xb')
        if kind in (None, '', 'xb'):
            return xb
        if kind and kind.startswith('r'):
            return d.cols[deps[a]].astype(float) - xb
        raise StataError(f'predict option {kind} not supported after mvreg', 198)
    est['predict'] = predict
    est['replay'] = replay
    ip.set_estimation(est)
    replay(ip)
