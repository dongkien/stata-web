"""More basic statistics: sdtest, robvar, spearman, ktau, anova, ttesti, prtesti,
sdtesti, centile, proportion, inspect, drawnorm, power onemean/twomeans.

Layouts and formulas follow the Stata 19 ado sources (_ttest.ado, sdtesti.ado,
ttesti.ado, prtesti.ado, centile.ado, robvar.ado, spearman.ado, ktau.ado,
drawnorm.ado); built-in commands (anova, inspect, proportion, power) were
matched against Stata MP 19 output.
"""
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .cmds_data import _stata_pctile
from .cmds_stats import by_loop
from .errors import StataError
from .fmt import g_fmt, fmt_num, comma_int, abbrev, display_num, num_to_macro
from .interp import command, alias
from .syntax import parse_command, split_top, unquote

alias('inspect', 'ins', 'insp', 'inspe', 'inspec')
alias('centile', 'cent', 'centi', 'centil')
alias('proportion', 'prop', 'propo', 'propor', 'proport', 'proporti', 'proportio')
alias('spearman', 'spear', 'spearm', 'spearma')
alias('anova', 'anov')


# ====================================================================== helpers
def _G(x, w=9):
    """Stata %w.0g right-aligned in w columns."""
    return f'{g_fmt(x, w):>{w}}'


def _f(x, w, dec):
    """Stata %w.decf."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return f'{".":>{w}}'
    s = f'{x:.{dec}f}'
    if re.fullmatch(r'-0\.?0*', s):
        s = s[1:]
    return f'{s:>{w}}'


def _num(tok, what='number'):
    try:
        return float(tok)
    except (TypeError, ValueError):
        raise StataError(f"'{tok}' found where {what} expected", 7)


def _level(ip, p):
    lv = p.opts.get('level', 1)
    if lv in (None, ''):
        return float(ip.globals.get('S_level', '95') or 95)
    v = float(lv)
    if v < 10 or v > 99.99:
        raise StataError('level() must be between 10 and 99.99 inclusive', 198)
    return v


def _lvstr(level):
    return num_to_macro(level)


def _isvar(d, name):
    try:
        return d.resolve(name, required=False) is not None
    except StataError:
        return False


def _lab(d, v, val):
    if d.isstr(v):
        return str(val)
    t = d.value_text(v, val)
    return t if t is not None else g_fmt(val)


def _disp(ip, s, center, last):
    n = len(s.replace('@', ''))
    skip = max(int(last != 0), center - n // 2 - 1 - last)
    ip.txt(' ' * skip)
    for k, part in enumerate(s.split('@')):
        if part:
            (ip.res if k % 2 else ip.txt)(part)
    return last + skip + n


def _center2(ip, s1, s2, s3):
    """_ttest center2: three strings centred about columns 11, 40, 70."""
    last = _disp(ip, s1, 11, 0)
    last = _disp(ip, s2, 40, last)
    right = 79 - len(s3) // 2 if len(s3) > 20 else 70
    _disp(ip, s3, right, last)
    ip.txt('\n')


def _tt_header(ip, level, xname, d):
    col1 = ''
    if xname:
        col1 = 'Variable' if _isvar(d, xname) else '   Group'
    ls = _lvstr(level)
    cil = len(ls)
    cilab = 'conf.interval' if cil == 5 else 'conf. interval'
    pos = 61 - cil + (cil == 5)
    head = f'{col1:<9}|     Obs        Mean    Std. err.   Std. dev.'
    head = head.ljust(pos - 1) + f'[{ls}% {cilab}]'
    ip.txt('-' * 9 + '-' + '-' * 68 + '\n')
    ip.txt(head + '\n')
    ip.txt('-' * 9 + '+' + '-' * 68 + '\n')


def _tt_line(ip, ch):
    ip.txt('-' * 9 + ch + '-' * 68 + '\n')


def _tt_table(ip, level, name, n, mean, sd, z=False):
    if not z and (n == 1 or n != n):
        sd = np.nan
    q = sps.norm.ppf((100 + level) / 200) if z else (sps.t.ppf((1 + level / 100) / 2, n - 1) if n > 1 else np.nan)
    se = sd / math.sqrt(n) if n > 0 else np.nan
    lb, ub = mean - q * se, mean + q * se
    ip.txt(f'{abbrev(name, 8):>8} |')
    ip.res(f' {comma_int(n):>7}   {_G(mean)}   {_G(se)}   {_G(sd)}   {_G(lb)}   {_G(ub)}\n')
    return se, lb, ub


def _tt_dtable(ip, level, name, n, mean, se, df):
    if n == 1:
        se = np.nan
    q = sps.t.ppf((1 + level / 100) / 2, df) if df == df and df > 0 else np.nan
    lb, ub = mean - q * se, mean + q * se
    ip.txt(f'{abbrev(name, 8):>8} |')
    ip.res(f'{"":11}{_G(mean)}   {_G(se)}{"":15}{_G(lb)}   {_G(ub)}\n')
    return lb, ub


def _combined(n1, m1, s1, n2, m2, s2):
    n = n1 + n2
    m = (n1 * m1 + n2 * m2) / n
    s1_ = 0.0 if s1 != s1 else s1
    s2_ = 0.0 if s2 != s2 else s2
    s = math.sqrt(((n1 - 1) * s1_ ** 2 + n1 * (m - m1) ** 2 + (n2 - 1) * s2_ ** 2 + n2 * (m - m2) ** 2) / (n - 1))
    return n, m, s


def _summ(x):
    n = x.size
    m = float(x.mean()) if n else np.nan
    s = float(x.std(ddof=1)) if n > 1 else np.nan
    return n, m, s


def _chk_nms(n, m, s, what):
    if n != int(n):
        raise StataError(f"'{num_to_macro(n)}' found where integer expected", 7)
    if n <= 0:
        raise StataError('no observations', 2000)
    if s == s and s < 0:
        raise StataError('standard deviation is negative', 411)


# ====================================================================== sdtest
@command('sdtest')
def cmd_sdtest(ip, cmd, rest, by):
    rest = re.sub(r'^\s*(\S+?)\s*==?\s*', r'\1 == ', rest, count=1) if re.match(r'^\s*\S+?\s*==?', rest) else rest
    p = parse_command(rest)
    d = ip.data
    level = _level(ip, p)
    body = p.body.strip()
    m = re.match(r'^(\S+)\s*==\s*(.+)$', body)

    def run(extra):
        base = ip.mark(p) & extra
        if m:
            if p.opts.has('by'):
                raise StataError('may not combine = and by()', 198)
            v = d.resolve(m.group(1))
            rhs = m.group(2).strip()
            x = d.cols[v][base]
            x = x[~np.isnan(x)]
            try:
                s0 = float(rhs)
                n, mu, s = _summ(x)
                _sd_chi(ip, d, n, mu, s, s0, rhs, level, v)
            except ValueError:
                v2 = d.resolve(rhs)
                y = d.cols[v2][base]
                y = y[~np.isnan(y)]
                n1, m1, s1 = _summ(x)
                n2, m2, s2 = _summ(y)
                _sd_vrt(ip, d, n1, m1, s1, n2, m2, s2, level, v, v2)
            return
        if not p.opts.has('by'):
            raise StataError('by() option required', 100)
        v = d.resolve(body)
        g = d.resolve(p.opts.get('by'))
        (n1, m1, s1, l1), (n2, m2, s2, l2) = _two_groups(ip, d, v, g, base)
        _sd_vrt(ip, d, n1, m1, s1, n2, m2, s2, level, l1, l2)
    by_loop(ip, by, run)


def _two_groups(ip, d, v, g, base):
    x = d.cols[v]
    gv = d.cols[g]
    sel = base & ~np.isnan(x)
    sel &= (gv != '') if d.isstr(g) else ~np.isnan(gv)
    if not sel.any():
        raise StataError('no observations', 2000)
    lv = sorted(set(gv[sel].tolist()))
    if len(lv) == 1:
        raise StataError('1 group found, 2 required', 420)
    if len(lv) > 2:
        raise StataError('more than 2 groups found, only 2 allowed', 420)
    out = []
    for l in lv:
        xx = x[sel & (gv == l)]
        n, m, s = _summ(xx)
        out.append((n, m, s, _lab(d, g, l)[:8]))
    return out


def _sd_chi(ip, d, n, m, s, s0, s0txt, level, xname):
    if n == 1:
        s = np.nan
    df = n - 1
    chi2 = df * s ** 2 / s0 ** 2
    p_u = sps.chi2.sf(chi2, df)
    p_l = 1 - p_u
    if p_l < p_u:
        pv, ptwo = 2 * p_l, 'C < c'
    else:
        pv, ptwo = 2 * p_u, 'C > c'
    ip.txt('\nOne-sample test of variance\n')
    _tt_header(ip, level, xname, d)
    _tt_table(ip, level, xname or 'x', n, m, s)
    _tt_line(ip, '-')
    if len(s0txt) > 6:
        s0txt = g_fmt(s0, 7).strip()
    ip.txt('    sd = sd(')
    ip.res(xname or 'x')
    ip.txt(')'.ljust(59 - 12 - len(xname or 'x')) + 'c = chi2 = ')
    ip.res(f'{_f(chi2, 8, 4)}\n')
    ip.txt('H0: sd = ')
    ip.res(s0txt)
    ip.txt(' ' * max(1, 49 - 9 - len(s0txt)) + 'Degrees of freedom = ')
    ip.res(f'{_f(df, 8, 0)}\n\n')
    _center2(ip, f'Ha: sd < @{s0txt}@', f'Ha: sd != @{s0txt}@', f'Ha: sd > @{s0txt}@')
    _center2(ip, f' Pr(C < c) = @{_f(p_l, 6, 4)}@', f'2*Pr({ptwo}) = @{_f(pv, 6, 4)}@', f' Pr(C > c) = @{_f(p_u, 6, 4)}@')
    ip.set_r(scalars={'p': pv, 'p_l': p_l, 'p_u': p_u, 'sd': s, 'chi2': chi2, 'df': df, 'N': n})


def _sd_vrt(ip, d, n1, m1, s1, n2, m2, s2, level, xname, yname):
    if n1 == 1:
        s1 = np.nan
    if n2 == 1:
        s2 = np.nan
    df1, df2 = n1 - 1, n2 - 1
    F = (s1 / s2) ** 2
    p_u = sps.f.sf(F, df1, df2)
    p_l = 1 - p_u
    if p_l < p_u:
        pv, ptwo = 2 * p_l, 'F < f'
    else:
        pv, ptwo = 2 * p_u, 'F > f'
    ip.txt('\nVariance ratio test\n')
    _tt_header(ip, level, xname, d)
    xn = xname or 'x'
    yn = yname or 'y'
    _tt_table(ip, level, xn, n1, m1, s1)
    _tt_table(ip, level, yn, n2, m2, s2)
    _tt_line(ip, '+')
    n, m, s = _combined(n1, m1, s1, n2, m2, s2)
    _tt_table(ip, level, 'Combined', n, m, s)
    _tt_line(ip, '-')
    a1, a2 = abbrev(xn, 16), abbrev(yn, 16)
    ip.txt('    ratio = sd(')
    ip.res(a1)
    ip.txt(') / sd(')
    ip.res(a2)
    used = 15 + len(a1) + 7 + len(a2) + 1
    ip.txt(')' + ' ' * max(0, 66 - used) + 'f = ')
    ip.res(f'{_f(F, 8, 4)}\n')
    s1d, s2d = str(df1), str(df2)
    l3 = min(len(s1d), 9) + min(len(s2d), 9)
    if l3 < 7:
        ip.txt('H0: ratio = 1' + ' ' * 36 + 'Degrees of freedom = ' + ' ' * max(0, 76 - 70 - l3))
    else:
        ip.txt('H0: ratio = 1'.ljust(55 - l3) + 'Degrees of freedom = ')
    ip.res(f'{s1d}, {s2d}\n\n')
    _center2(ip, 'Ha: ratio < 1', 'Ha: ratio != 1', 'Ha: ratio > 1')
    _center2(ip, f' Pr(F < f) = @{_f(p_l, 6, 4)}@', f'2*Pr({ptwo}) = @{_f(pv, 6, 4)}@', f'   Pr(F > f) = @{_f(p_u, 6, 4)}@')
    ip.set_r(scalars={'sd': s, 'p': pv, 'p_l': p_l, 'p_u': p_u, 'sd_2': s2, 'sd_1': s1, 'F': F,
                      'df_2': df2, 'df_1': df1, 'N': n})


@command('sdtesti')
def cmd_sdtesti(ip, cmd, rest, by):
    p = parse_command(rest)
    level = _level(ip, p)
    toks = p.body.split()
    if len(toks) == 4:
        n, m, s, s0 = [_num(t) for t in toks]
        _chk_nms(n, m, s, 'one')
        _sd_chi(ip, ip.data, int(n), m, s, s0, toks[3], level, p.opts.get('xname', 1) or '')
    elif len(toks) == 6:
        n1, m1, s1, n2, m2, s2 = [_num(t) for t in toks]
        _chk_nms(n1, m1, s1, 'first')
        _chk_nms(n2, m2, s2, 'second')
        _sd_vrt(ip, ip.data, int(n1), m1, s1, int(n2), m2, s2, level,
                p.opts.get('xname', 1) or '', p.opts.get('yname', 1) or '')
    else:
        raise StataError('either four arguments for a one-sample test or six arguments for a two-sample '
                         'test must be specified', 198)


# ====================================================================== ttesti
@command('ttesti')
def cmd_ttesti(ip, cmd, rest, by):
    p = parse_command(rest)
    level = _level(ip, p)
    toks = p.body.split()
    d = ip.data
    xname = unquote(p.opts.get('xname', 1) or '')
    yname = unquote(p.opts.get('yname', 1) or '')
    if len(toks) == 4:
        n, m, s, m0 = [_num(t) for t in toks]
        _chk_nms(n, m, s, 'one')
        _ttesti_one(ip, d, int(n), m, s, m0, toks[3], level, xname)
    elif len(toks) == 6:
        n1, m1, s1, n2, m2, s2 = [_num(t) for t in toks]
        _chk_nms(n1, m1, s1, 'first')
        _chk_nms(n2, m2, s2, 'second')
        _ttesti_two(ip, d, int(n1), m1, s1, int(n2), m2, s2, level, xname, yname,
                    p.opts.has('unequal', 3), p.opts.has('welch'))
    else:
        raise StataError('either four arguments for a one-sample test or six arguments for a two-sample '
                         'test must be specified', 198)


def _tsides(t, df):
    pv = 2 * sps.t.sf(abs(t), df)
    if t < 0:
        pl = pv / 2
        pr = 1 - pl
    else:
        pr = pv / 2
        pl = 1 - pr
    return pv, pl, pr


def _ttesti_one(ip, d, n, m, s, m0, m0txt, level, xname):
    if n == 1:
        s = np.nan
    t = (m - m0) * math.sqrt(n) / s
    se = s / math.sqrt(n)
    pv, pl, pr = _tsides(t, n - 1)
    ip.txt('\nOne-sample t test\n')
    _tt_header(ip, level, xname, d)
    xn = xname or 'x'
    _, lb, ub = _tt_table(ip, level, xn, n, m, s)
    _tt_line(ip, '-')
    if len(m0txt) > 8:
        m0txt = g_fmt(m0, 8).strip()
    ip.txt('    mean = mean(')
    ip.res(xn)
    ip.txt(')' + ' ' * max(0, 66 - 16 - len(xn) - 1) + 't = ')
    ip.res(f'{_f(t, 8, 4)}\n')
    ip.txt('H0: mean = ')
    ip.res(m0txt)
    ip.txt(' ' * max(1, 49 - 11 - len(m0txt)) + 'Degrees of freedom = ')
    ip.res(f'{_f(n - 1, 8, 0)}\n\n')
    _center2(ip, f'Ha: mean < @{m0txt}@', f'Ha: mean != @{m0txt}@', f'Ha: mean > @{m0txt}@')
    _center2(ip, f'Pr(T < t) = @{_f(pl, 6, 4)}@', f'Pr(|T| > |t|) = @{_f(pv, 6, 4)}@', f'Pr(T > t) = @{_f(pr, 6, 4)}@')
    ip.set_r(scalars={'ub_1': ub, 'lb_1': lb, 'level': level, 'sd_1': s, 'se': se, 'p_u': pr, 'p_l': pl,
                      'p': pv, 't': t, 'df_t': n - 1, 'mu_1': m, 'N_1': n})


def _ttesti_two(ip, d, n1, m1, s1, n2, m2, s2, level, xname, yname, unequal, welch):
    if n1 == 1:
        s1 = np.nan
    if n2 == 1:
        s2 = np.nan
    if unequal or welch:
        un = 'un'
        var = s1 ** 2 / n1 + s2 ** 2 / n2
        if welch:
            df = -2 + var ** 2 / ((s1 ** 2 / n1) ** 2 / (n1 + 1) + (s2 ** 2 / n2) ** 2 / (n2 + 1))
        else:
            df = var ** 2 / ((s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1))
    else:
        un = ''
        df = n1 + n2 - 2
        var = (((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / df) * (1 / n1 + 1 / n2)
    se = math.sqrt(var)
    t = (m1 - m2) / se
    pv, pl, pr = _tsides(t, df)
    ip.txt(f'\nTwo-sample t test with {un}equal variances\n')
    _tt_header(ip, level, xname, d)
    xn, yn = xname or 'x', yname or 'y'
    se1, lb1, ub1 = _tt_table(ip, level, xn, n1, m1, s1)
    se2, lb2, ub2 = _tt_table(ip, level, yn, n2, m2, s2)
    _tt_line(ip, '+')
    n, m, s = _combined(n1, m1, s1, n2, m2, s2)
    sec, lbc, ubc = _tt_table(ip, level, 'Combined', n, m, s)
    _tt_line(ip, '+')
    lbd, ubd = _tt_dtable(ip, level, 'diff', n, m1 - m2, se, df)
    _tt_line(ip, '-')
    if welch:
        dft, dfc = "Welch's degrees of freedom = ", 42
    elif unequal:
        dft, dfc = "Satterthwaite's degrees of freedom = ", 34
    else:
        dft, dfc = 'Degrees of freedom = ', 50
    a1, a2 = abbrev(xn, 16), abbrev(yn, 16)
    ip.txt('    diff = mean(')
    ip.res(a1)
    ip.txt(') - mean(')
    ip.res(a2)
    used = 16 + len(a1) + 9 + len(a2) + 1
    ip.txt(')' + ' ' * max(0, 66 - used) + 't = ')
    ip.res(f'{_f(t, 8, 4)}\n')
    ip.txt('H0: diff = 0'.ljust(dfc - 1) + dft)
    ip.res(f'{g_fmt(df, 8):>8}\n\n')
    _center2(ip, 'Ha: diff < 0', 'Ha: diff != 0', 'Ha: diff > 0')
    _center2(ip, f'Pr(T < t) = @{_f(pl, 6, 4)}@', f'Pr(|T| > |t|) = @{_f(pv, 6, 4)}@', f'Pr(T > t) = @{_f(pr, 6, 4)}@')
    ip.set_r(scalars={'ub_diff': ubd, 'lb_diff': lbd, 'mu_diff': m1 - m2, 'ub_combined': ubc,
                      'lb_combined': lbc, 'se_combined': sec, 'mu_combined': m, 'N_combined': n,
                      'ub_2': ub2, 'lb_2': lb2, 'se_2': se2, 'ub_1': ub1, 'lb_1': lb1, 'se_1': se1,
                      'level': level, 'sd': s, 'sd_2': s2, 'sd_1': s1, 'se': se, 'p_u': pr, 'p_l': pl,
                      'p': pv, 't': t, 'df_t': df, 'mu_2': m2, 'N_2': n2, 'mu_1': m1, 'N_1': n1})


# ====================================================================== prtesti
def _pr_header(ip, level, name, d, show):
    name = abbrev(name, 12)
    ls = _lvstr(level)
    cil = len(ls)
    col1 = ''
    if name:
        col1 = 'Variable' if _isvar(d, name) else '   Group'
    ip.txt('-' * 13 + '-' + '-' * 64 + '\n')
    h = f'    {col1}'.ljust(13) + '|' + ' ' * 7 + 'Mean   Std. err.'
    if show:
        h = h.ljust(43) + 'z'
        h = h.ljust(48) + 'P>|z|'
    h = h.ljust(60 - cil) + f'[{ls}% conf. interval]'
    ip.txt(h + '\n')
    ip.txt('-' * 13 + '+' + '-' * 64 + '\n')


def _pr_row(ip, name, n, mean, se, level):
    if n == 1:
        se = np.nan
    q = sps.norm.ppf(1 - (100 - level) / 200)
    ip.txt(f'{abbrev(name, 12):>12} |')
    ip.res(f'  {_G(mean)}  {_G(se)}{"":21}{_G(mean - q * se)}   {_G(mean + q * se)}\n')


def _zsides(z):
    pv = 2 * sps.norm.cdf(-abs(z))
    if z < 0:
        pl = pv / 2
        pr = 1 - pl
    else:
        pr = pv / 2
        pl = 1 - pr
    return pv, pl, pr


@command('prtesti')
def cmd_prtesti(ip, cmd, rest, by):
    p = parse_command(rest)
    level = _level(ip, p)
    toks = p.body.split()
    d = ip.data
    count = p.opts.has('count')
    q = sps.norm.ppf((100 + level) / 200)
    if len(toks) == 4:
        n1, p1, n2, p2 = [_num(t) for t in toks]
        for v in (n1, n2) + ((p1, p2) if count else ()):
            if v != int(v):
                raise StataError(f"'{num_to_macro(v)}' found where integer expected", 7)
        if count:
            if p1 <= n1:
                p1 = p1 / n1
            if p2 <= n2:
                p2 = p2 / n2
        for v in (p1, p2):
            if v > 1 or v < 0:
                raise StataError(f'{num_to_macro(v)} not in [0,1]', 198)
        if n1 <= 1:
            raise StataError('insufficient observations', 2001)
        xorig = unquote(p.opts.get('xname', 1) or '')
        xn = xorig.strip()[:12] or 'x'
        yn = unquote(p.opts.get('yname', 1) or '').strip()[:12] or 'y'
        pp = (n1 * p1 + n2 * p2) / (n1 + n2)
        dp = p1 - p2
        ip.txt('\n')
        ip.txt('Two-sample test of proportions'.ljust(52 - len(xn)))
        ip.res(xn)
        ip.txt(': Number of obs = ')
        ip.res(f'{g_fmt(n1, 8):>8}\n')
        ip.txt(' ' * (52 - len(yn)))
        ip.res(yn)
        ip.txt(': Number of obs = ')
        ip.res(f'{g_fmt(n2, 8):>8}\n')
        s1 = math.sqrt(p1 * (1 - p1) / n1)
        s2 = math.sqrt(p2 * (1 - p2) / n2)
        sp = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        spp = math.sqrt(pp * (1 - pp) / n1 + pp * (1 - pp) / n2)
        _pr_header(ip, level, xorig, d, True)
        _pr_row(ip, xn, n1, p1, s1, level)
        _pr_row(ip, yn, n2, p2, s2, level)
        ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
        tval = dp / spp
        pval = 2 * (1 - sps.norm.cdf(abs(tval)))
        ip.txt(f'{"diff":>12} |')
        ip.res(f'  {_G(dp)}  {_G(sp)}{"":21}{_G(dp - q * sp)}   {_G(dp + q * sp)}\n')
        ip.txt(' ' * 13 + '|  under H0:  ')
        ip.res(f'{_G(spp)} {_f(tval, 8, 2)}   {_f(pval, 5, 3)}\n')
        ip.txt('-' * 13 + '-' + '-' * 64 + '\n')
        z = dp / spp
        ip.txt('        diff = prop(')
        ip.res(xn)
        ip.txt(') - prop(')
        ip.res(yn)
        used = 20 + len(xn) + 9 + len(yn) + 1
        ip.txt(')' + ' ' * max(0, 66 - used) + 'z = ')
        ip.res(f'{_f(z, 8, 4)}\n')
        ip.txt('    H0: diff = 0\n\n')
        _center2(ip, 'Ha: diff < 0', 'Ha: diff != 0', 'Ha: diff > 0')
        pv, pl, pr = _zsides(z)
        _center2(ip, f'Pr(Z < z) = @{_f(pl, 6, 4)}@', f'Pr(|Z| > |z|) = @{_f(pv, 6, 4)}@', f'Pr(Z > z) = @{_f(pr, 6, 4)}@')
        ip.set_r(scalars={'N1': n1, 'N2': n2, 'P1': p1, 'P2': p2, 'P_diff': dp, 'se1': s1, 'se2': s2,
                          'se_diff0': spp, 'se_diff': sp, 'lb1': p1 - q * s1, 'ub1': p1 + q * s1,
                          'lb2': p2 - q * s2, 'ub2': p2 + q * s2, 'lb_diff': dp - q * sp,
                          'ub_diff': dp + q * sp, 'z': z, 'p_l': pl, 'p': pv, 'p_u': pr, 'level': level})
        return
    if len(toks) != 3:
        raise StataError('either three arguments for a one-sample test or four arguments for a two-sample '
                         'test must be specified', 198)
    n1, p1, p0 = [_num(t) for t in toks]
    if n1 != int(n1):
        raise StataError(f"'{toks[0]}' found where integer expected", 7)
    if p0 > 1 or p0 < 0:
        raise StataError(f'{toks[2]} not in [0,1]', 198)
    if count and p1 <= n1:
        p1 = p1 / n1
    if p1 > 1 or p1 < 0:
        raise StataError(f'{toks[1]} not in [0,1]', 198)
    if n1 <= 1:
        raise StataError('insufficient observations', 2001)
    xn = 'x'
    ip.txt('\n')
    ip.txt('One-sample test of proportion'.ljust(52 - len(xn)))
    ip.res(xn)
    ip.txt(': Number of obs = ')
    ip.res(f'{g_fmt(n1, 8):>8}\n')
    s = math.sqrt(p1 * (1 - p1) / n1)
    _pr_header(ip, level, '', d, False)
    _pr_row(ip, xn, n1, p1, s, level)
    ip.txt('-' * 13 + '-' + '-' * 64 + '\n')
    z = (p1 - p0) / math.sqrt(p0 * (1 - p0) / n1)
    if p0 < 1e-6:
        m0 = g_fmt(p0, 8)
    elif p0 > 1 - 1e-6:
        m0 = '0.999999'
    else:
        m0 = f'{p0:8.6f}'
        for _ in range(6):
            if m0.endswith('0'):
                m0 = m0[:-1]
            else:
                break
    m0 = m0.strip()
    ip.txt('    p = proportion(')
    ip.res(xn)
    ip.txt(')' + ' ' * max(0, 66 - 19 - len(xn) - 1) + 'z = ')
    ip.res(f'{_f(z, 8, 4)}\n')
    ip.txt('H0: p = ')
    ip.res(m0 + '\n')
    ip.txt('\n')
    _center2(ip, f'Ha: p < @{m0}@', f'Ha: p != @{m0}@', f'Ha: p > @{m0}@')
    pv, pl, pr = _zsides(z)
    _center2(ip, f'Pr(Z < z) = @{_f(pl, 6, 4)}@', f'Pr(|Z| > |z|) = @{_f(pv, 6, 4)}@', f'Pr(Z > z) = @{_f(pr, 6, 4)}@')
    ip.set_r(scalars={'N': n1, 'P': p1, 'se': s, 'ub': p1 + q * s, 'lb': p1 - q * s, 'z': z,
                      'p_l': pl, 'p': pv, 'p_u': pr, 'level': level})


# ====================================================================== robvar
def _wrap(text, width):
    words = text.split()
    lines, cur = [], ''
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += ' ' + w
        else:
            lines.append(cur)
            cur = w
        while len(cur) > width:
            lines.append(cur[:width])
            cur = cur[width:]
    if cur:
        lines.append(cur)
    return lines or ['']


def _tab_sum(ip, d, g, v, sel):
    """tabulate g, summarize(v) as robvar shows it."""
    gv = d.cols[g]
    x = d.cols[v]
    lv = sorted(set(gv[sel].tolist()))
    W = 11
    H = _wrap(d.varlab.get(g) or g, W)
    if len(H) == 1:
        H = [''] + H
    title = 'Summary of ' + (d.varlab.get(v) or v)
    ip.txt('\n')
    for h in H[:-2]:
        ip.txt(f'{h:>{W}} |\n')
    ip.txt((f'{H[-2]:>{W}} |' + ' ' * max(0, (36 - len(title)) // 2) + title).rstrip() + '\n')
    ip.txt(f'{H[-1]:>{W}} |        Mean   Std. dev.       Freq.\n')
    ip.txt('-' * (W + 1) + '+' + '-' * 36 + '\n')

    def row(lab, xx):
        n, m, s = _summ(xx)
        ip.txt(f'{lab:>{W}} |')
        ip.res(f'{g_fmt(m, 10):>12}{g_fmt(s, 10):>12}{comma_int(n):>12}\n')
    for l in lv:
        row(_lab(d, g, l)[:9], x[sel & (gv == l)])
    ip.txt('-' * (W + 1) + '+' + '-' * 36 + '\n')
    row('Total', x[sel])


def _levene(x, gid, center):
    ng = int(gid.max()) + 1
    N = x.size
    z = np.abs(x - center)
    zb = np.array([z[gid == k].mean() for k in range(ng)])
    nk = np.array([(gid == k).sum() for k in range(ng)])
    zp = z.mean()
    den = np.sum(nk * (zb - zp) ** 2) / (ng - 1)
    num = np.sum((z - zb[gid]) ** 2) / (N - ng)
    return den / num, ng


@command('robvar')
def cmd_robvar(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    v = d.resolve(p.body.strip())
    if not p.opts.has('by'):
        raise StataError('option by() required', 198)
    g = d.resolve(p.opts.get('by'))

    def run(extra):
        sel = ip.mark(p) & extra & ~np.isnan(d.cols[v])
        gv = d.cols[g]
        sel &= (gv != '') if d.isstr(g) else ~np.isnan(gv)
        N = int(sel.sum())
        if N == 0:
            raise StataError('no observations', 2000)
        x = d.cols[v][sel]
        gs = gv[sel]
        lv = sorted(set(gs.tolist()))
        gid = np.array([lv.index(t) for t in gs.tolist()])
        ng = len(lv)
        mean_c = np.array([x[gid == k].mean() for k in range(ng)])[gid]
        med_c = np.array([_stata_pctile(x[gid == k], 50) for k in range(ng)])[gid]
        tm = []
        for k in range(ng):
            xk = x[gid == k]
            lo, hi = _stata_pctile(xk, 10), _stata_pctile(xk, 90)
            tm.append(xk[(xk >= lo) & (xk <= hi)].mean())
        tm_c = np.array(tm)[gid]
        df1, df2 = ng - 1, N - ng
        res = {}
        for key, c in (('w0', mean_c), ('w50', med_c), ('w10', tm_c)):
            w, _ = _levene(x, gid, c)
            res[key] = w
            res['p_' + key] = sps.f.sf(w, df1, df2)
        _tab_sum(ip, d, g, v, sel)
        # dynamic formats as robvar.ado builds them
        fmtlen, right = 0, 0
        for key in ('w0', 'w50', 'w10'):
            s = display_num(res[key])
            ln = len(s) + (1 if s.startswith('.') else 0)
            rl = len(s) - s.index('.') - 1 if '.' in s else -1
            fmtlen = max(fmtlen, ln)
            right = max(right, rl)
        fmtlen += 1

        def wf(w):
            if right < 0:
                return display_num(w)
            return f'{w:{fmtlen}.{right}f}'

        def pf(pv):
            if pv == 0:
                return display_num(pv)
            s = display_num(pv)
            k = len(s) - 1
            return f'{pv:0{k + 2}.{k}f}'
        for lab, key in (('W0 ', 'w0'), ('W50', 'w50'), ('W10', 'w10')):
            ip.txt(f'\n{lab} = ')
            ip.res(wf(res[key]))
            ip.txt('   df(')
            ip.res(f'{df1}, {df2}')
            ip.txt(')     Pr > F = ')
            ip.res(pf(res['p_' + key]) + '\n')
        ip.set_r(scalars={'N': N, 'w10': res['w10'], 'p_w10': res['p_w10'], 'w50': res['w50'],
                          'p_w50': res['p_w50'], 'w0': res['w0'], 'p_w0': res['p_w0'],
                          'df_1': df1, 'df_2': df2})
    by_loop(ip, by, run)


# ====================================================================== spearman
def _center_ranks(r):
    m = r.mean()
    c = m if abs(m) < 1 else float(int(m))
    return r - c


def _recurse(x):
    x = np.sort(x)
    N = x.size
    mean = x.mean()
    sd2 = x.var(ddof=1)
    S1 = np.cumsum(x)
    S2 = np.cumsum(x ** 2)
    S3 = np.cumsum(x ** 3)
    S4 = np.sum(x ** 4)

    def rec(terms, start):
        t = np.array(terms, dtype=float)
        t[:start] = 0.0
        return np.cumsum(t)
    sh = lambda a: np.concatenate([[0.0], a[:-1]])
    sumxx = rec(x * sh(S1), 1)
    sumx2x = rec(x * (sh(S2) + x * sh(S1)), 1)
    sumxxx = rec(x * sh(sumxx), 2)
    sumx3x = rec(x * (sh(S3) + x ** 2 * sh(S1)), 1)
    sumx2x2 = rec(x ** 2 * sh(S2), 1)
    sumx2xx = rec(x * (sh(sumx2x) + x * sh(sumxx)), 2)
    sumxxxx = rec(x * sh(sumxxx), 3)
    return dict(N=N, mean=mean, sd2=sd2, sumx3=S3[-1], sumx2x=sumx2x[-1], sumxxx=sumxxx[-1], sumx4=S4,
                sumx3x=sumx3x[-1], sumx2x2=sumx2x2[-1], sumx2xx=sumx2xx[-1], sumxxxx=sumxxxx[-1])


def _beta_p(rx, ry):
    """spearman.ado Moments + BetaFit: returns (p_l, p_u) or None."""
    x = _center_ranks(rx)
    y = _center_ranks(ry)
    stat = float(np.sum(x * y))
    a = _recurse(x)
    b = _recurse(y)
    N = a['N']
    m1 = N * a['mean'] * b['mean']
    m2 = (N - 1) * a['sd2'] * b['sd2']
    m3 = ((a['sumx3'] * b['sumx3'] + (3 * a['sumx2x'] * b['sumx2x'] + 36 * a['sumxxx'] * b['sumxxx'] / (N - 2))
           / (N - 1)) / N - 3 * m1 * m2 - m1 ** 3)
    m4 = ((a['sumx4'] * b['sumx4'] + (4 * a['sumx3x'] * b['sumx3x'] + 12 * a['sumx2x2'] * b['sumx2x2']
                                      + (24 * a['sumx2xx'] * b['sumx2xx'] + 576 * a['sumxxxx'] * b['sumxxxx']
                                         / (N - 3)) / (N - 2)) / (N - 1)) / N
          - 4 * m1 * m3 - 6 * m1 ** 2 * m2 - m1 ** 4)
    if not (m2 > 0):
        return None
    g4 = m4 / m2 ** 2
    g3 = m3 / math.sqrt(m2) ** 3
    v = m2
    den = (6 + 3 * g3 ** 2 - 2 * g4)
    if den == 0:
        return None
    r = 6 * (g4 - g3 ** 2 - 1) / den
    dd = 1 - 24 * (r + 1) / ((r + 2) * (r + 3) * g4 - 3 * (r - 6) * (r + 1))
    if not (dd >= 0):
        dd = 0.0
    dd = math.sqrt(dd)
    if g3 > 0:
        al, be = (r / 2) * (1 - dd), (r / 2) * (1 + dd)
    else:
        al, be = (r / 2) * (1 + dd), (r / 2) * (1 - dd)
    if not (al > 0 and be > 0):
        return None
    e = math.sqrt(v * (al + be + 1) / (al * be))
    lo = m1 - al * e
    hi = m1 + be * e
    if lo >= hi:
        return None
    st = (stat - lo) / (hi - lo)
    st = min(max(st, 0.0), 1.0)
    return sps.beta.cdf(st, al, be), sps.beta.sf(st, al, be)


def _spearman2(x, y):
    N = x.size
    if N <= 1:
        return {'N': N}
    rx = sps.rankdata(x)
    ry = sps.rankdata(y)
    with np.errstate(all='ignore'):
        rho = float(np.corrcoef(rx, ry)[0, 1])
    if rho != rho:
        return {'N': N, 'rho': np.nan, 'p': np.nan, 'p_l': np.nan, 'p_u': np.nan}
    rho = max(-1.0, min(1.0, rho))
    bp = _beta_p(rx, ry) if N >= 4 else None
    if bp is None:
        st = math.sqrt(N - 1) * rho
        p_l, p_u = sps.norm.cdf(st), sps.norm.cdf(-st)
    else:
        p_l, p_u = bp
    pv = min(1.0, 2 * min(p_l, p_u))
    return {'N': N, 'rho': rho, 'p': pv, 'p_l': p_l, 'p_u': p_u}


def _numvars(ip, d, toks):
    vars_ = d.expand_varlist(toks)
    out = []
    for v in vars_:
        if d.isstr(v):
            ip.txt(f'note: {v} ignored because string variable.\n')
        else:
            out.append(v)
    return out


def _nobs_line(ip, Nm):
    vals = Nm[np.isfinite(Nm)]
    mn, mx, av = vals.min(), vals.max(), vals.mean()
    if mn == mx:
        ip.txt('\nNumber of observations = ')
        ip.res(comma_int(mn) + '\n')
    else:
        sm, sa, sx = comma_int(mn), f'{av:,.0f}', comma_int(mx)
        w = max(len(sm), len(sa), len(sx))
        ip.txt('\nNumber of observations:\n')
        for lab, s in (('min', sm), ('avg', sa), ('max', sx)):
            ip.txt(f'                      {lab} = ')
            ip.res(f'{s:>{w}}\n')


def _key_box(ip, items):
    ip.txt('\n+' + '-' * 17 + '+\n|  Key' + ' ' * 12 + '|\n|' + '-' * 17 + '|\n')
    for it in items:
        ip.txt(f'|  {" " + it:<15}|\n')
    ip.txt('+' + '-' * 17 + '+\n')


@command('spearman')
def cmd_spearman(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    vars_ = _numvars(ip, d, toks) if toks else [v for v in d.vars if not d.isstr(v)]
    k = len(vars_)
    if k < 2:
        raise StataError('too few variables specified', 102)
    stats_ = (p.opts.get('stats') or '').split() or ['rho']
    for s in stats_:
        if s not in ('rho', 'obs', 'p'):
            raise StataError(f'statistic {s} not allowed in option stats()', 198)
    show = [s for s in ('rho', 'obs', 'p') if s in stats_]
    pw = p.opts.has('pw') and k > 2
    star = float(p.opts.get('star', 2)) if p.opts.has('star', 2) else -1
    prt = float(p.opts.get('print', 1)) if p.opts.has('print', 1) else -1
    bonf = p.opts.has('bonferroni', 1)
    sidak = p.opts.has('sidak', 3)
    matrix = k > 2 or p.opts.has('matrix', 3)

    def adjust(r):
        npairs = k * (k - 1) / 2
        for key in ('p', 'p_l', 'p_u'):
            if key in r and r[key] == r[key]:
                if bonf:
                    r[key] = min(1.0, npairs * r[key])
                elif sidak:
                    r[key] = min(1.0, 1 - (1 - r[key]) ** npairs)
        return r

    def run(extra):
        base = ip.mark(p) & extra
        X = np.column_stack([d.cols[v] for v in vars_])
        if not pw:
            base = base & ~np.isnan(X).any(axis=1)
        if not matrix:
            n = int(base.sum())
            if n == 0:
                raise StataError('no observations', 2000)
            if n == 1:
                raise StataError('insufficient observations', 2001)
            r = adjust(_spearman2(X[base, 0], X[base, 1]))
            sn = comma_int(r['N'])
            srho = f'{r["rho"]:.4f}'
            w = max(len(sn), len(srho))
            ip.txt('\nNumber of observations = ')
            ip.res(f'{sn:>{w}}\n')
            ip.txt("        Spearman's rho = ")
            ip.res(f'{srho:>{w}}\n')
            ip.txt('\nTest of H0: ')
            ip.res(vars_[0])
            ip.txt(' and ')
            ip.res(vars_[1])
            ip.txt(' are independent\n')
            ip.txt('                  Prob = ')
            ip.res(f'{r["p"]:{w}.4f}\n')
            ip.set_r(scalars={'N': r['N'], 'rho': r['rho'], 'p': r['p'], 'p_l': r['p_l'], 'p_u': r['p_u']})
            return
        Nm = np.full((k, k), np.nan)
        R = np.full((k, k), np.nan)
        P = np.full((k, k), np.nan)
        for i in range(k):
            Nm[i, i] = float((base & ~np.isnan(X[:, i])).sum())
            R[i, i] = 1.0
        last = {}
        for i in range(k - 1):
            for j in range(i + 1, k):
                s = base & ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
                r = _spearman2(X[s, i], X[s, j])
                if r['N'] > 1:
                    r = adjust(r)
                    R[i, j] = R[j, i] = r['rho']
                    P[i, j] = P[j, i] = r['p']
                Nm[i, j] = Nm[j, i] = r['N']
                last = r
        _nobs_line(ip, Nm)
        if 'obs' in show or 'p' in show:
            _key_box(ip, [{'rho': 'rho', 'obs': 'Number of obs', 'p': 'p-value'}[s] for s in show])
        start = (ip.linesize - 15) // 9 - 1
        j0 = 0
        while j0 < k:
            j1 = min(j0 + start, k - 1)
            ip.txt('\n' + ' ' * 13 + '|' + ''.join(f'{abbrev(vars_[j], 8):>9}' for j in range(j0, j1 + 1)) + '\n')
            ip.txt('-' * 13 + '+' + '-' * (9 * (j1 - j0 + 1)) + '\n')
            for i in range(j0, k):
                ip.txt(f'{abbrev(vars_[i], 12):>12} | ')
                je = min(j1, i)
                first = True
                for st in show:
                    if not first:
                        ip.txt(' ' * 13 + '| ')
                    first = False
                    cells = ''
                    for j in range(j0, je + 1):
                        okp = (P[i, j] <= prt if P[i, j] == P[i, j] else False) or prt == -1 or i == j
                        if not okp:
                            cells += ' ' * 9
                            continue
                        if st == 'rho':
                            ast = '*' if (i != j and P[i, j] == P[i, j] and P[i, j] <= star) else ' '
                            cells += ' ' + _f(R[i, j], 7, 4) + ast
                        elif st == 'obs':
                            cells += ' ' + f'{g_fmt(Nm[i, j], 7):>7}' + ' '
                        else:
                            cells += ' ' + _f(P[i, j], 7, 4) + ' '
                    ip.res(cells + '\n')
                if len(show) > 1:
                    ip.txt(' ' * 13 + '|\n')
            j0 += start + 1
        names = list(vars_)
        sc = {}
        for key in ('N', 'rho', 'p', 'p_l', 'p_u'):
            if key in last:
                sc[key] = last[key]
        ip.set_r(scalars=sc, matrices={'Nobs': E.Matrix(Nm, names, names), 'Rho': E.Matrix(R, names, names),
                                       'P': E.Matrix(P, names, names)})
    by_loop(ip, by, run)


# ====================================================================== ktau
def _ties(v):
    _, c = np.unique(v, return_counts=True)
    c = c.astype(float)
    return float(np.sum(c * (c - 1) * (2 * c + 5))), float(np.sum(c * (c - 1))), float(np.sum(c * (c - 1) * (c - 2)))


def _kscore(x, y):
    n = x.size
    if n <= 3000:
        S = 0
        for i in range(n - 1):
            S += int(np.sum(np.sign(x[i + 1:] - x[i]) * np.sign(y[i + 1:] - y[i])))
        return float(S)
    tau = sps.kendalltau(x, y, variant='b').statistic
    if tau != tau:
        return 0.0
    _, xt2, _ = _ties(x)
    _, yt2, _ = _ties(y)
    NN = n * (n - 1)
    return float(round(tau * math.sqrt((NN / 2 - xt2 / 2) * (NN / 2 - yt2 / 2))))


def _ktau2(x, y):
    N = x.size
    if N < 3:
        raise StataError('insufficient observations', 2001)
    S = _kscore(x, y)
    xt, xt2, xt3 = _ties(x)
    yt, yt2, yt3 = _ties(y)
    NN = N * (N - 1)
    tau_a = 2 * S / NN
    with np.errstate(all='ignore'):
        tau_b = 2 * S / math.sqrt((NN - xt2) * (NN - yt2)) if (NN - xt2) * (NN - yt2) > 0 else np.nan
    se = math.sqrt((1 / 18) * (NN * (2 * N + 5) - xt - yt) + xt3 * yt3 / (9 * NN * (N - 2)) + xt2 * yt2 / (2 * NN))
    pv = 1.0 if S == 0 else 2 * (1 - sps.norm.cdf((abs(S) - 1) / se))
    return {'N': N, 'tau_a': tau_a, 'tau_b': tau_b, 'score': S, 'se_score': se, 'p': pv, 'xt2': xt2, 'yt2': yt2}


@command('ktau')
def cmd_ktau(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    vars_ = _numvars(ip, d, toks) if toks else [v for v in d.vars if not d.isstr(v)]
    k = len(vars_)
    if k < 2:
        raise StataError('too few variables specified', 102)
    stats_ = (p.opts.get('stats') or '').split()
    allowed = ('taua', 'taub', 'score', 'se', 'obs', 'p')
    for s in stats_:
        if s not in allowed:
            raise StataError('stats() must contain one or more of taua, taub, score, se, obs, and p', 198)
    show = [s for s in allowed if s in stats_] if stats_ else ['taua']
    pw = p.opts.has('pw')
    star = float(p.opts.get('star', 2)) if p.opts.has('star', 2) else -1
    prt = float(p.opts.get('print', 1)) if p.opts.has('print', 1) else -1
    nrho = k * (k - 1) / 2
    adj = nrho if p.opts.has('bonferroni', 1) else 1
    sidak = p.opts.has('sidak', 3)

    def run(extra):
        base = ip.mark(p) & extra
        X = np.column_stack([d.cols[v] for v in vars_])
        if not pw:
            base = base & ~np.isnan(X).any(axis=1)
        if k <= 2 and not p.opts.has('matrix', 3):
            r = _ktau2(X[base, 0], X[base, 1])
            ip.txt('\n  Number of obs = ')
            ip.res(f'{_f(r["N"], 7, 0)}\n')
            ip.txt("Kendall's tau-a = ")
            ip.res(f'{_f(r["tau_a"], 12, 4)}\n')
            ip.txt("Kendall's tau-b = ")
            ip.res(f'{_f(r["tau_b"], 12, 4)}\n')
            ip.txt("Kendall's score = ")
            ip.res(f'{_f(r["score"], 7, 0)}\n')
            ip.txt('    SE of score = ')
            ip.res(f'{_f(r["se_score"], 11, 3)}')
            if r['xt2'] > 0 or r['yt2'] > 0:
                ip.txt('   (corrected for ties)')
            ip.txt('\n\n')
            ip.txt(f'Test of H0: {abbrev(vars_[0], 20)} and {abbrev(vars_[1], 20)} are independent\n')
            ip.txt('     Prob > |z| = ')
            ip.res(f'{_f(r["p"], 12, 4)}')
            ip.txt('  (continuity corrected)\n')
            ip.set_r(scalars={'N': r['N'], 'tau_a': r['tau_a'], 'tau_b': r['tau_b'], 'score': r['score'],
                              'se_score': r['se_score'], 'p': r['p']})
            return
        rowmiss = np.isnan(X[base]).any(axis=1)
        if pw and rowmiss.any():
            if 'obs' not in show:
                ip.txt('note: number of observations varies.\n')
        elif 'obs' not in show:
            ip.txt('\nNumber of observations = ')
            ip.res(comma_int(int((base & ~np.isnan(X[:, 0])).sum())) + '\n')
        if not (len(stats_) <= 1 and show == ['taua']):
            lab = {'taua': 'tau_a', 'taub': 'tau_b', 'score': 'score', 'se': 'se of score',
                   'obs': 'Number of obs', 'p': 'p-value'}
            _key_box(ip, [lab[s] for s in show])
        M = {s: np.zeros((k, k)) for s in ('N', 'tau_a', 'tau_b', 'score', 'se_score', 'p')}
        last = None
        start = (ip.linesize - 15) // 11 - 1
        j0 = 0
        while j0 < k:
            ip.txt('\n')
            j1 = min(j0 + start, k - 1)
            ip.txt(' ' * 13 + '|' + ''.join(f'{abbrev(vars_[j], 8):>11}' for j in range(j0, j1 + 1)) + '\n')
            ip.txt('-' * 13 + '+' + '-' * (11 * (j1 - j0 + 1)) + '\n')
            for i in range(j0, k):
                ip.txt(f'{abbrev(vars_[i], 12):>12} | ')
                cells = {}
                for j in range(j0, min(j1, i) + 1):
                    s = base & ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
                    try:
                        r = _ktau2(X[s, i], X[s, j])
                    except StataError:
                        r = {'N': int(s.sum()), 'tau_a': np.nan, 'tau_b': np.nan, 'score': np.nan,
                             'se_score': np.nan, 'p': np.nan}
                    pj = min(adj * r['p'], 1) if r['p'] == r['p'] else np.nan
                    if sidak and pj == pj:
                        pj = min(1, 1 - (1 - pj) ** nrho)
                    if i == j:
                        pj = np.nan
                    r = dict(r)
                    r['padj'] = pj
                    cells[j] = r
                    for key in M:
                        val = pj if key == 'p' else r[key]
                        M[key][i, j] = M[key][j, i] = val
                    if i == k - 1 and j == k - 2:
                        last = dict(r)
                        last['p'] = pj
                first = True
                for st in show:
                    if not first:
                        ip.txt(' ' * 13 + '| ')
                    first = False
                    out = ''
                    for j in range(j0, min(j1, i) + 1):
                        r = cells[j]
                        pj = r['padj']
                        okp = (pj == pj and pj <= prt) or prt == -1 or i == j
                        if not okp:
                            out += ' ' * 11
                            continue
                        if st in ('taua', 'taub'):
                            ast = '*' if (pj == pj and pj <= star and i != j) else ' '
                            out += ' ' + _f(r['tau_a' if st == 'taua' else 'tau_b'], 9, 4) + ast
                        elif st == 'score':
                            out += ' ' + _f(r['score'], 9, 4) + ' '
                        elif st == 'se':
                            out += ' ' + _f(r['se_score'], 9, 4) + ' '
                        elif st == 'obs':
                            out += ' ' + f'{g_fmt(r["N"], 9):>9}' + ' '
                        else:
                            out += ' ' + _f(pj, 9, 4) + ' '
                    ip.res(out + '\n')
                if len(stats_) > 1:
                    ip.txt(' ' * 13 + '|\n')
            j0 += start + 1
        names = list(vars_)
        sc = {}
        if last:
            sc = {'N': last['N'], 'tau_a': last['tau_a'], 'tau_b': last['tau_b'], 'score': last['score'],
                  'se_score': last['se_score'], 'p': last['p']}
        mats = {}
        for key, nm in (('N', 'Nobs'), ('tau_a', 'Tau_a'), ('tau_b', 'Tau_b'), ('score', 'Score'),
                        ('se_score', 'Se_Score'), ('p', 'P')):
            mats[nm] = E.Matrix(M[key], names, names)
        ip.set_r(scalars=sc, matrices=mats)
    by_loop(ip, by, run)


# ====================================================================== centile
def _binom_ge(n, k, p):
    """Stata Binomial(n,k,p): Pr(X >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sps.binom.sf(k - 1, n, p))


@command('centile')
def cmd_centile(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    vars_ = d.expand_varlist(toks) if toks else list(d.vars)
    level = _level(ip, p)
    cl = p.opts.get('centile', 1)
    if cl in (None, ''):
        cents = [50.0]
        ctxt = ['50']
    else:
        from .syntax import parse_numlist
        try:
            cents = [float(c) for c in parse_numlist(cl)]
        except Exception:  # noqa: BLE001
            cents = [float(c) for c in cl.replace(',', ' ').split()]
        ctxt = [num_to_macro(c) for c in cents]
        for c in cents:
            if c < 0 or c > 100:
                raise StataError('centile() invalid -- invalid numlist has elements outside of allowed range', 125)
    cci = p.opts.has('cci', 2)
    normal = p.opts.has('normal', 1)
    meansd = p.opts.has('meansd', 1)

    def run(extra):
        base = ip.mark(p) & extra
        if not meansd:
            if not normal:
                ip.txt('\n' + ' ' * 55 + ('   Binomial exact   ' if cci else '   Binom. interp.   ') + '\n')
            else:
                ip.txt('\n' + ' ' * 35 + '-- Normal, based on observed centiles --\n')
        else:
            ip.txt('\n' + ' ' * 35 + '-- Normal, based on mean and std. dev.--\n')
        ls = _lvstr(level)
        sp = {2: '   ', 4: ' '}.get(len(ls), '')
        ip.txt(f'    Variable |       Obs  Percentile    Centile     {sp}[{ls}% conf. interval]\n')
        ip.txt('-' * 13 + '+' + '-' * 61 + '\n')
        alpha2 = (100 - level) / 200
        zal = -sps.norm.ppf(alpha2)
        anymark = False
        sc = {}
        nobs = 0
        for v in [v for v in vars_ if not d.isstr(v)]:
            x = d.cols[v][base]
            x = np.sort(x[~np.isnan(x)])
            nobs = x.size
            fmt = d.formats.get(v, '%9.0g')
            if fmt.endswith('fc'):
                ofmt = '%9.' + fmt[-3:]
            elif fmt.endswith('f'):
                ofmt = '%9.' + fmt[-2:]
            else:
                ofmt = '%9.0g'
            X = lambda i: x[i - 1]  # 1-based
            mean = x.mean() if nobs else np.nan
            sd = x.std(ddof=1) if nobs > 1 else np.nan
            sc = {}
            for j, (q100, qt) in enumerate(zip(cents, ctxt), 1):
                mark = ''
                quant = q100 / 100
                cen = lo = hi = np.nan
                if meansd and nobs > 0:
                    z = sps.norm.ppf(quant)
                    cen = mean + z * sd
                    se = sd * math.sqrt(1 / nobs + z ** 2 / (2 * (nobs - 1)))
                    lo, hi = cen - zal * se, cen + zal * se
                elif nobs > 0:
                    f1 = (nobs + 1) * quant
                    i1 = int(f1)
                    f1 -= i1
                    if i1 >= nobs:
                        cen = X(nobs)
                    elif i1 < 1:
                        cen = X(1)
                    else:
                        cen = X(i1) + f1 * (X(i1 + 1) - X(i1))
                    if not normal:
                        nq = nobs * quant
                        zz = math.sqrt(nq * (1 - quant)) * zal
                        rzlo = int(.5 + nq - zz)
                        rzhi = 1 + int(.5 + nq + zz)
                        r1 = min(rzhi, nobs + 1)
                        r0 = r1 - 1
                        p0 = _binom_ge(nobs, r0, quant)
                        p1 = _binom_ge(nobs, r1, quant)
                        for _ in range(100000):
                            if p0 > alpha2:
                                if p1 <= alpha2:
                                    break
                                r0, p0 = r1, p1
                                r1 += 1
                                p1 = _binom_ge(nobs, r1, quant)
                            elif p0 == alpha2:
                                r1, p1 = r0, p0
                                break
                            else:
                                r1, p1 = r0, p0
                                r0 -= 1
                                p0 = _binom_ge(nobs, r0, quant)
                        if r0 >= nobs:
                            hi = X(nobs)
                            mark = '*'
                        elif r0 < 1:
                            hi = X(1)
                            mark = '*'
                        else:
                            hi = X(r1) if cci else X(r0) + ((p0 - alpha2) / (p0 - p1)) * (X(r1) - X(r0))
                        r1 = max(rzlo, 0)
                        r0 = r1 - 1
                        p0 = 1 - _binom_ge(nobs, r0 + 1, quant)
                        p1 = 1 - _binom_ge(nobs, r1 + 1, quant)
                        for _ in range(100000):
                            if p1 > alpha2:
                                if p0 <= alpha2:
                                    break
                                r1, p1 = r0, p0
                                r0 -= 1
                                p0 = 1 - _binom_ge(nobs, r0 + 1, quant)
                            elif p0 == alpha2:
                                r0, p0 = r1, p1
                                break
                            else:
                                r0, p0 = r1, p1
                                r1 += 1
                                p1 = 1 - _binom_ge(nobs, r1 + 1, quant)
                        if r1 >= nobs:
                            lo = X(nobs)
                            mark = '*'
                        elif r1 < 1:
                            lo = X(1)
                            mark = '*'
                        else:
                            lo = X(r1) if cci else X(r1) + ((alpha2 - p0) / (p1 - p0)) * (X(r1 + 1) - X(r1))
                    else:
                        dens = math.exp(-0.5 * ((cen - mean) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
                        se = math.sqrt(quant * (1 - quant) / nobs) / dens
                        lo, hi = cen - zal * se, cen + zal * se
                if mark:
                    anymark = True
                O = lambda val: fmt_num(val, ofmt) if ofmt != '%9.0g' else _G(val)
                if nobs > 0:
                    if j == 1:
                        ip.txt(f'{abbrev(v, 12):>12} |')
                        ip.res(f'{comma_int(nobs):>10}')
                    else:
                        ip.txt(' ' * 13 + '|')
                        ip.res(' ' * 10)
                    ip.res(f'    {g_fmt(q100, 7):>7}   {O(cen)}       {O(lo)}   {O(hi)}')
                    ip.txt(mark + '\n')
                elif j == 1:
                    ip.txt(f'{abbrev(v, 12):>12} |')
                    ip.res(f'{nobs:>8}\n')
                sc[f'c_{j}'] = cen
                sc[f'lb_{j}'] = lo
                sc[f'ub_{j}'] = hi
        if anymark:
            ip.txt('\n* Lower (upper) confidence limit held at minimum (maximum) of sample\n')
        out = {'n_cent': len(cents), 'N': nobs}
        for j in range(len(cents), 0, -1):
            for key in ('ub', 'lb', 'c'):
                if f'{key}_{j}' in sc:
                    out[f'{key}_{j}'] = sc[f'{key}_{j}']
        ip.set_r(scalars=out, macros={'centiles': ' '.join(ctxt)})
    by_loop(ip, by, run)


# ====================================================================== proportion
@command('proportion')
def cmd_proportion(ip, cmd, rest, by):
    if by:
        raise StataError('proportion may not be combined with by', 190)
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'proportion':
            ip.est['replay'](ip)
            return
        raise StataError('varlist required', 100)
    vars_ = d.expand_varlist(toks)
    level = _level(ip, p)
    base = ip.mark(p)
    for v in vars_:
        base &= (d.cols[v] != '') if d.isstr(v) else ~np.isnan(d.cols[v])
    over = d.resolve(p.opts.get('over')) if p.opts.has('over') else None
    if over:
        ov = d.cols[over]
        base &= (ov != '') if d.isstr(over) else ~np.isnan(ov)
        olev = sorted(set(ov[base].tolist()))
    N = int(base.sum())
    if N == 0:
        raise StataError('no observations', 2000)
    cells = []   # (var, level, overlevel, p, n_g, count)
    for v in vars_:
        x = d.cols[v]
        lv = sorted(set(x[base].tolist()))
        for l in lv:
            if over:
                for o in olev:
                    sg = base & (ov == o)
                    ng = int(sg.sum())
                    c = int((sg & (x == l)).sum())
                    cells.append((v, l, o, c / ng, ng, c))
            else:
                c = int((base & (x == l)).sum())
                cells.append((v, l, None, c / N, N, c))
    K = len(cells)
    b = np.array([c[3] for c in cells])
    V = np.zeros((K, K))
    for i, ci in enumerate(cells):
        for j, cj in enumerate(cells):
            if ci[0] == cj[0] and ci[2] == cj[2]:
                V[i, j] = (ci[3] * (1 - ci[3]) if i == j else -ci[3] * cj[3]) / ci[4]
    se = np.sqrt(np.diag(V))
    df = N - 1
    tcrit = sps.t.ppf((1 + level / 100) / 2, df)

    def fv(val):
        return num_to_macro(val) if not isinstance(val, str) else val
    if over:
        names = [f'{fv(c[1])}.{c[0]}@{fv(c[2])}.{over}' for c in cells]
    else:
        names = [f'{fv(c[1])}.{c[0]}' for c in cells]
    with np.errstate(all='ignore'):
        lg = np.log(b / (1 - b))
        sel = se / (b * (1 - b))
        lb = 1 / (1 + np.exp(-(lg - tcrit * sel)))
        ub = 1 / (1 + np.exp(-(lg + tcrit * sel)))
    deg = (b == 0) | (b == 1)
    lb[deg] = np.nan
    ub[deg] = np.nan

    def rowlab(c):
        t = _lab(d, c[0], c[1])
        if over:
            t += ' ' + _lab(d, over, c[2])
        return t
    rlabs = [rowlab(c) for c in cells]
    heads = [(f'{v}@{over}' if over else v) for v in vars_]
    lw = max([12] + [len(t) + 1 for t in rlabs] + [len(h) for h in heads])
    lw = min(lw, 32)
    width = lw + 1 + 1 + 48
    sample = base.copy()
    title = 'Proportion estimation'

    def replay(ip_):
        ip_.txt('\n')
        right = 'Number of obs = ' + comma_int(N)
        ip_.txt(title + ' ' * max(1, width - len(title) - len(right)))
        ip_.txt(right[:16])
        ip_.res(right[16:] + '\n')
        ip_.txt('\n' + '-' * width + '\n')
        ip_.txt(' ' * (lw + 1) + '|' + ' ' * 35 + 'Logit\n')
        ls = _lvstr(level)
        ip_.txt(' ' * (lw + 1) + f'| Proportion   Std. err.     [{ls}% conf. interval]\n')
        ip_.txt('-' * (lw + 1) + '+' + '-' * 48 + '\n')
        prev = None
        for k, c in enumerate(cells):
            if c[0] != prev:
                if prev is not None:
                    ip_.txt(' ' * (lw + 1) + '|\n')
                h = f'{c[0]}@{over}' if over else c[0]
                ip_.txt(f'{abbrev(h, lw):>{lw}} |\n')
                prev = c[0]
            ip_.txt(f'{rlabs[k][:lw - 1]:>{lw - 1}}  |')
            ip_.res(f'  {_G(b[k])}  {_G(se[k])}     {_G(lb[k])}   {_G(ub[k])}\n')
        ip_.txt('-' * width + '\n')
    rank = int(np.linalg.matrix_rank(V)) if K else 0
    tab = np.vstack([b, se, b / se, 2 * sps.t.sf(np.abs(b / se), df), lb, ub,
                     np.full(K, df), np.full(K, tcrit), np.zeros(K)])
    ests = {'names': names, 'b': b, 'V': V, 'sample': sample, 'cmd': 'proportion', 'df_r': df,
            'scalars': {'df_r': df, 'N_over': len(olev) if over else 1, 'N': N, 'k_eq': 1, 'rank': rank},
            'macros': {'cmdline': ('proportion ' + rest.strip()).strip(), 'cmd': 'proportion', 'vce': 'analytic',
                       'title': title, 'estat_cmd': 'estat_vce_only',
                       'varlist': ' '.join(dict.fromkeys(f'{fv(c[1])}.{c[0]}' for c in cells)),
                       'marginsnotok': '_ALL'},
            'matrices': {'freq': E.Matrix(np.array([[c[5] for c in cells]], float), ['y1'], names),
                         '_N': E.Matrix(np.array([[c[4] for c in cells]], float), ['y1'], names),
                         'error': E.Matrix(np.zeros((1, K)), ['y1'], names)}}
    if over:
        ests['macros']['over'] = over
    ests['macros']['properties'] = 'b V'
    ests['replay'] = replay
    ip.set_estimation(ests)
    replay(ip)
    ip.set_r(matrices={'table': E.Matrix(tab, ['b', 'se', 't', 'pvalue', 'll', 'ul', 'df', 'crit', 'eform'], names)})


# ====================================================================== inspect
@command('inspect')
def cmd_inspect(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    vars_ = d.expand_varlist(toks) if toks else list(d.vars)

    def run(extra):
        base = ip.mark(p) & extra
        res = {}
        for v in vars_:
            res = _inspect1(ip, d, v, base)
        ip.set_r(scalars=res)
    by_loop(ip, by, run)
    if by:
        ip.txt('\n')


def _inspect1(ip, d, v, base):
    nobs = int(base.sum())
    if d.isstr(v):
        x = np.zeros(0)
        nmiss = nobs
    else:
        xa = d.cols[v][base]
        x = xa[~np.isnan(xa)]
        nmiss = int(np.isnan(xa).sum())
    n = x.size
    isint = x == np.trunc(x)
    neg, zero, pos = x < 0, x == 0, x > 0
    cnt = {'neg': (int(neg.sum()), int((neg & isint).sum())), 'zero': (int(zero.sum()), int(zero.sum())),
           'pos': (int(pos.sum()), int((pos & isint).sum()))}
    uniq = np.unique(x)
    nu = uniq.size
    # histogram heights (6 rows, 5 columns)
    heights = [0] * 5
    counts = [0] * 5
    if n:
        if nu <= 5:
            for j, u in enumerate(uniq):
                counts[j] = int((x == u).sum())
        else:
            lo, hi = x.min(), x.max()
            w = (hi - lo) / 5
            bi = np.minimum(np.floor((x - lo) / w).astype(int), 4)
            counts = np.bincount(bi, minlength=5).tolist()
        mx = max(counts)
        heights = [int(math.floor(6 * c / mx)) for c in counts]
    hist = []
    for r in range(6):
        row = '|' + ' ' * 22
        row = list(row)
        for j in range(5):
            h = heights[j]
            ch = ' '
            if h >= 6 - r:
                ch = '#'
            elif r == 5 and counts[j] > 0:
                ch = '.'
            row[3 + 4 * j] = ch
        hist.append(''.join(row))
    lab = d.varlab.get(v, '')
    head = f'{v}:  {lab}' if lab else f'{v}:'
    dash = len(f'{v}:  {lab}'.rstrip()) if lab else len(v) + 2
    if not lab:
        dash = len(v) + 3
    ip.txt('\n' + (head.ljust(48) + 'Number of observations') + '\n')
    ip.txt(('-' * dash).ljust(39) + '-' * 39 + '\n')
    ip.txt(' ' * 45 + 'Total      Integers   Nonintegers\n')
    dashc = lambda k: comma_int(k) if k else '-'
    labs = [('Negative', cnt['neg']), ('Zero', cnt['zero']), ('Positive', cnt['pos'])]
    for r, (nm, (tot, it)) in enumerate(labs):
        ip.txt(f'{hist[r]:<29}{nm:<8}')
        ip.res(f'{dashc(tot):>13}{dashc(it):>14}{dashc(tot - it):>14}\n')
    ip.txt(f'{hist[3]:<37}  {"-" * 11}   {"-" * 11}   {"-" * 11}\n')
    ti = cnt['neg'][1] + cnt['zero'][1] + cnt['pos'][1]
    ip.txt(f'{hist[4]:<29}{"Total":<8}')
    ip.res(f'{dashc(n):>13}{dashc(ti):>14}{dashc(n - ti):>14}\n')
    ip.txt(f'{hist[5]:<29}{"Missing":<8}')
    ip.res(f'{dashc(nmiss):>13}\n')
    ip.txt('+' + '-' * 22 + ' ' * 16 + '-' * 11 + '\n')
    if n:
        smin, smax = g_fmt(x.min(), 9).strip(), g_fmt(x.max(), 9).strip()
        axis = smin + (' ' * max(1, 23 - len(smin) - len(smax)) + smax if nu > 1 else '')
    else:
        axis = '.' + ' ' * 13 + '-9.0e+307'
    ip.txt(f'{axis:<23}')
    ip.res(f'{comma_int(n + nmiss):>27}\n')
    if nu > 99:
        ip.txt('(More than 99 unique values)\n')
    else:
        ip.txt(f'{"(" + str(nu):>5} unique value{"s" if nu > 1 else ""})\n')
    undoc = np.nan
    lname = d.vallab.get(v) if not d.isstr(v) else None
    if lname is not None:
        labset = d.labels.get(lname, {})
        keys = set()
        for kk in labset:
            try:
                keys.add(float(kk))
            except (TypeError, ValueError):
                pass
        undoc = int(sum(1 for t in x if float(t) not in keys))
        if undoc == 0:
            ip.txt(f'\n      {v} is labeled and all values are documented in the label.\n')
        else:
            ip.txt(f'\n      {v} is labeled but {undoc} value{"s are" if undoc > 1 else " is"} NOT documented in the label.\n')
    return {'N_neg': cnt['neg'][0], 'N_negint': cnt['neg'][1], 'N_0': cnt['zero'][0], 'N_pos': cnt['pos'][0],
            'N_posint': cnt['pos'][1], 'N': n, 'N_unique': nu if nu <= 99 else np.nan, 'N_undoc': undoc}


# ====================================================================== drawnorm
def _vec_arg(ip, s, k, what):
    from .cmds_core import _matrix_expr
    s = s.strip()
    if s in ip.matrices:
        M = ip.matrices[s].a
    elif s.startswith('('):
        M = _matrix_expr(ip, s).a
    else:
        txt = s.replace(',', ' ').split()
        if '\\' in s:
            M = _matrix_expr(ip, '(' + s + ')').a
        else:
            try:
                M = np.array([[float(ip.eval_scalar(t)) for t in txt]])
            except StataError:
                raise StataError(f'{what}({s}) invalid', 198)
    M = np.asarray(M, float)
    if np.isnan(M).any():
        raise StataError(f'{what}({s}) has missing values', 504)
    return M


def _expand_newvars(toks):
    """x1-x3 -> x1 x2 x3 (newvarlist ranges)."""
    out = []
    for t in toks:
        m = re.match(r'^([A-Za-z_]\w*?)(\d+)-(?:\1)?(\d+)$', t)
        if m:
            out.extend(f'{m.group(1)}{i}' for i in range(int(m.group(2)), int(m.group(3)) + 1))
        else:
            out.append(t)
    return out


@command('drawnorm')
def cmd_drawnorm(ip, cmd, rest, by):
    from .data import Data
    p = parse_command(rest)
    names = _expand_newvars(split_top(p.body))
    k = len(names)
    if k == 0:
        raise StataError('varlist required', 100)
    d = ip.data
    nopt = p.opts.get('n')
    clear = p.opts.has('clear')
    if nopt not in (None, ''):
        nn = int(float(ip.eval_scalar(nopt)))
        if nn <= 0:
            raise StataError('no observations', 2000)
        if nn == d.n:
            nopt = None
    if nopt in (None, ''):
        if d.n <= 0:
            raise StataError('no observations', 2000)
        if clear:
            n0 = d.n
            ip.data = Data()
            ip.data.set_obs(n0)
    else:
        ip.data = Data()
        ip.data.set_obs(nn)
    d = ip.data
    for nm in names:
        if nm in d.cols:
            raise StataError(f'variable {nm} already defined', 110)
    if p.opts.has('seed'):
        sd_ = p.opts.get('seed')
        ip.seed = int(float(sd_))
        ip.rng = np.random.default_rng(ip.seed)
    cov = p.opts.get('cov')
    corr = p.opts.get('corr')
    if cov and corr:
        raise StataError('cov() and corr() may not be specified together', 198)
    cst = (p.opts.get('cstorage', 2) or '').strip().lower()
    P = np.eye(k)
    if cov or corr:
        what = 'cov' if cov else 'corr'
        C = _vec_arg(ip, cov or corr, k, what)
        if C.shape == (k, k):
            if not np.allclose(C, C.T):
                raise StataError(f'{what}({cov or corr}) is not symmetric', 505)
        elif C.size == k * (k + 1) // 2 and min(C.shape) == 1:
            if cst not in ('lower', 'upper', 'l', 'u', 'lo', 'up', 'low', 'lowe', 'uppe', 'upp'):
                raise StataError('option cstorage() required with vectorized corr/cov matrix', 198)
            v = C.ravel()
            C = np.eye(k)
            idx = 0
            for i in range(k):
                for j in (range(i + 1) if cst.startswith('l') else range(i, k)):
                    C[i, j] = C[j, i] = v[idx]
                    idx += 1
        else:
            raise StataError(f'{what}() must be a {k} x {k} matrix', 503)
        if corr:
            if not np.allclose(np.diag(C), 1):
                raise StataError(f'corr({corr}) incorrectly specified\ndiagonal elements should be 1', 198)
        ev, L = np.linalg.eigh(C)
        if ev.min() < -1e-8 * max(1.0, abs(ev.max())):
            raise StataError(f'{what}({cov or corr}) is not positive semidefinite', 506)
        try:
            P = np.linalg.cholesky(C)
            if not np.all(np.isfinite(P)):
                # Pyodide's numpy returns NaN instead of raising for a singular matrix
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            P = L @ np.diag(np.sqrt(np.maximum(ev, 0)))
    M = np.zeros(k)
    S = np.ones(k)
    if p.opts.has('means', 1):
        mm = _vec_arg(ip, p.opts.get('means', 1), k, 'means')
        if mm.size != k or min(mm.shape) != 1:
            raise StataError(f'{k} variables specified but specified means() is {mm.shape[0]} x {mm.shape[1]}', 503)
        M = mm.ravel()
    if p.opts.has('sds', 2):
        if cov:
            raise StataError('cov() and sds() may not be specified together', 198)
        ss = _vec_arg(ip, p.opts.get('sds', 2), k, 'sds')
        if ss.size != k or min(ss.shape) != 1:
            raise StataError(f'{k} variables specified but specified sds() is {ss.shape[0]} x {ss.shape[1]}', 503)
        S = ss.ravel()
        if (S < 0).any():
            raise StataError('option sds() incorrectly specified\nall entries should be nonnegative', 198)
    Z = np.column_stack([ip.rng.standard_normal(d.n) for _ in range(k)])
    Xn = Z @ P.T
    typ = 'double' if p.opts.has('double') else 'float'
    for i, nm in enumerate(names):
        d.add_var(nm, Xn[:, i] * S[i] + M[i], typ)
    if nopt not in (None, ''):
        ip.txt(f'(obs {comma_int(d.n)})\n')


# ====================================================================== anova
def _anova_terms(d, body, contvars):
    toks = split_top(body)
    terms = []

    def comp(c):
        c = c.strip()
        if c.startswith('c.'):
            return ('c', d.resolve(c[2:]))
        if c.startswith('i.'):
            return ('i', d.resolve(c[2:]))
        v = d.resolve(c)
        return ('c' if v in contvars else 'i', v)
    for t in toks:
        if '|' in t:
            raise StataError('nested terms (|) are not supported', 198)
        if '##' in t:
            comps = [comp(c) for c in t.split('##')]
            # Stata order: a, b, a#b, c, a#c, b#c, a#b#c (binary counting over the components)
            for code in range(1, 2 ** len(comps)):
                terms.append(tuple(comps[j] for j in range(len(comps)) if code >> j & 1))
        else:
            terms.append(tuple(comp(c) for c in t.split('#')))
    seen, out = set(), []
    for t in terms:
        key = tuple(sorted(t))
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def _term_name(t):
    return '#'.join(c[1] for c in t)


def _effect_cols(x):
    lv = np.unique(x)
    K = lv.size
    M = np.zeros((x.size, max(K - 1, 0)))
    for j in range(K - 1):
        M[:, j] = (x == lv[j]).astype(float) - (x == lv[-1]).astype(float)
    return M


def _rss_rank(X, y):
    if X.shape[1] == 0:
        return float(y @ y), 0
    b, _, rk, _ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return float(r @ r), int(np.linalg.matrix_rank(X))


def _overparam_cols(d, mask, t, levels):
    """Columns of term t in the over-parameterised design: every level / every cell (empty cells kept),
    first variable varying slowest, continuous components multiplied in."""
    N = int(mask.sum())
    B = np.ones((N, 1))
    for c in t:
        x = d.cols[c[1]][mask].astype(float)
        if c[0] == 'i':
            Mx = np.column_stack([(x == l).astype(float) for l in levels[c[1]]])
        else:
            Mx = x.reshape(-1, 1)
        B = np.einsum('ni,nj->nij', B, Mx).reshape(N, -1)
    return B


def _g2_hermite(A):
    """g2-inverse of a symmetric psd matrix by sweeping the columns in order, and the Hermite form G A."""
    k = A.shape[0]
    scale = np.sqrt(np.maximum(np.diag(A), 1e-300))
    As = A / np.outer(scale, scale)
    piv = []
    for j in range(k):
        if As[j, j] <= 1e-12:
            continue
        if piv:
            sub = As[np.ix_(piv, piv)]
            r = As[j, j] - As[j, piv] @ np.linalg.solve(sub, As[piv, j])
        else:
            r = As[j, j]
        if r > 1e-9 * As[j, j]:
            piv.append(j)
    G = np.zeros((k, k))
    if piv:
        G[np.ix_(piv, piv)] = np.linalg.inv(As[np.ix_(piv, piv)])
    G = G / np.outer(scale, scale)
    return G, G @ A


def _type3_ss(blocks, terms, X, y):
    """Partial (type III) SS of each term, as Stata's anova: Hermite-form estimable functions of the term,
    made orthogonal to those of every term that contains it."""
    XtX = X.T @ X
    G, H = _g2_hermite(XtX)
    b = G @ (X.T @ y)
    idx, c0 = [], 1
    for B in blocks:
        idx.append(list(range(c0, c0 + B.shape[1])))
        c0 += B.shape[1]
    out = []
    sets = [set(c[1] for c in t) for t in terms]
    for k, t in enumerate(terms):
        HF = H[idx[k]]
        HF = HF[np.abs(HF).max(axis=1) > 1e-10] if HF.size else HF
        cont = [j for j in range(len(terms)) if j != k and sets[k] < sets[j]]
        HC = H[sum((idx[j] for j in cont), [])] if cont else np.zeros((0, X.shape[1]))
        if HC.shape[0]:
            HC = HC[np.abs(HC).max(axis=1) > 1e-10]
        L = HF
        if HC.shape[0] and L.shape[0]:
            _, S_, Vt = np.linalg.svd(HC, full_matrices=False)
            r_ = int(np.sum(S_ > 1e-9 * S_[0])) if S_.size else 0
            V = Vt[:r_]
            L = L - (L @ V.T) @ V
        if L.shape[0] == 0:
            out.append((0.0, 0))
            continue
        _, S_, Vt = np.linalg.svd(L, full_matrices=False)
        r_ = int(np.sum(S_ > 1e-8 * S_[0])) if S_.size and S_[0] > 0 else 0
        if r_ == 0:
            out.append((0.0, 0))
            continue
        L = Vt[:r_]
        Lb = L @ b
        M = L @ G @ L.T
        out.append((float(Lb @ np.linalg.pinv(M) @ Lb), r_))
    return out


@command('anova')
def cmd_anova(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'anova':
            ip.est['anova_replay'](ip)
            return
        raise StataError('varlist required', 100)
    if p.weight:
        raise StataError('weights not supported by this anova implementation', 101)
    yv = d.resolve(toks[0])
    contvars = set(d.expand_varlist(split_top(p.opts.get('continuous', 4) or ''))) if p.opts.has('continuous', 4) else set()
    terms = _anova_terms(d, ' '.join(toks[1:]), contvars)
    if not terms:
        raise StataError('too few variables specified', 102)
    seq = p.opts.has('sequential', 3)

    def run(extra):
        mask = ip.mark(p) & extra & ~np.isnan(d.cols[yv])
        allv = []
        for t in terms:
            for c in t:
                if c[1] not in allv:
                    allv.append(c[1])
                if d.isstr(c[1]):
                    raise StataError(f'{c[1]}: string variables may not be used as factor variables', 109)
                mask &= ~np.isnan(d.cols[c[1]])
        for t in terms:
            for c in t:
                if c[0] == 'i':
                    vv = d.cols[c[1]][mask]
                    if np.any(vv < 0) or np.any(vv != np.trunc(vv)):
                        raise StataError(f'{c[1]}: factor variables may not contain noninteger or negative values', 452)
        y = d.cols[yv][mask].astype(float)
        N = y.size
        if N == 0:
            raise StataError('no observations', 2000)
        blocks = []
        for t in terms:
            B = np.ones((N, 1))
            for c in t:
                x = d.cols[c[1]][mask].astype(float)
                if c[0] == 'i':
                    Mx = _effect_cols(x)
                else:
                    Mx = x.reshape(-1, 1)
                B = np.einsum('ni,nj->nij', B, Mx).reshape(N, -1)
            blocks.append(B)
        one = np.ones((N, 1))
        Xf = np.hstack([one] + blocks)
        rss, rk = _rss_rank(Xf, y)
        tss = float(np.sum((y - y.mean()) ** 2))
        df_m = rk - 1
        df_r = N - rk
        mss = tss - rss
        mse = rss / df_r if df_r > 0 else np.nan
        tss_ = []
        if seq:
            prev_rss, prev_rk = tss, 1
            for k in range(len(blocks)):
                Xr = np.hstack([one] + blocks[:k + 1])
                r_, k_ = _rss_rank(Xr, y)
                tss_.append((prev_rss - r_, k_ - prev_rk))
                prev_rss, prev_rk = r_, k_
        else:
            levels = {}
            for t in terms:
                for c in t:
                    if c[0] == 'i' and c[1] not in levels:
                        levels[c[1]] = sorted(np.unique(d.cols[c[1]][mask]).tolist())
            oblocks = [_overparam_cols(d, mask, t, levels) for t in terms]
            Xo = np.hstack([one] + oblocks)
            tss_ = _type3_ss(oblocks, terms, Xo, y)
        F = (mss / df_m) / mse if df_m > 0 and mse > 0 else np.nan
        r2 = mss / tss if tss > 0 else np.nan
        r2a = 1 - (1 - r2) * (N - 1) / df_r if df_r > 0 else np.nan
        rmse = math.sqrt(mse) if mse == mse else np.nan
        ll = -0.5 * N * (math.log(2 * math.pi) + math.log(rss / N) + 1) if rss > 0 else np.nan
        ll0 = -0.5 * N * (math.log(2 * math.pi) + math.log(tss / N) + 1) if tss > 0 else np.nan
        tnames = [_term_name(t) for t in terms]
        sc = {'N': N, 'sum_w': N, 'df_m': df_m, 'df_r': df_r, 'F': F, 'r2': r2, 'rmse': rmse, 'mss': mss,
              'rss': rss, 'r2_a': r2a, 'll': ll, 'll_0': ll0, 'rank': rk}
        for k, (ss, dfk) in enumerate(tss_, 1):
            Fk = (ss / dfk) / mse if dfk > 0 and mse > 0 else np.nan
            if k <= 2:
                sc[f'ss_{k}'] = ss
                sc[f'df_{k}'] = dfk
                sc[f'F_{k}'] = Fk
            else:
                sc[f'ss_{k}'] = ss
                sc[f'F_{k}'] = Fk
                sc[f'df_{k}'] = dfk
        mac = {'cmdline': ('anova ' + rest.strip()), 'depvar': yv, 'cmd': 'anova', 'varnames': ' '.join(allv),
               'estat_cmd': 'anova_estat'}
        for k in range(len(terms), 0, -1):
            mac[f'term_{k}'] = tnames[k - 1]
        mac.update({'sstype': 'sequential' if seq else 'partial', 'properties': 'b V', 'predict': 'regres_p',
                    'model': 'ols'})

        def show(ip_):
            ip_.txt('\n')
            ip_.txt(' ' * 25 + 'Number of obs = ')
            ip_.res(f'{comma_int(N):>10}')
            ip_.txt('    R-squared     = ')
            ip_.res(f'{_f(r2, 7, 4)}\n')
            ip_.txt(' ' * 25 + 'Root MSE      = ')
            ip_.res(f'{fmt_num(rmse, "%10.6g"):>10}')
            ip_.txt('    Adj R-squared = ')
            ip_.res(f'{_f(r2a, 7, 4)}\n\n')
            ip_.txt(f'{"Source":>24} | {"Seq. SS" if seq else "Partial SS":>10}         df         MS        F    Prob>F\n')
            dw = min(24, max([10] + [len(nm) for nm in tnames]) + 1)
            ip_.txt(' ' * (25 - dw) + '-' * dw + '+' + '-' * 52 + '\n')

            def row(name, ss, dfk, withF=True):
                ip_.txt(f'{abbrev(name, 24):>24} |')
                ms = ss / dfk if dfk > 0 else np.nan
                out = f'{g_fmt(ss, 10):>11}{comma_int(dfk):>11}{g_fmt(ms, 10):>12}'
                if withF:
                    Fk = ms / mse if mse > 0 else np.nan
                    pk = sps.f.sf(Fk, dfk, df_r) if Fk == Fk else np.nan
                    out += f'{_f(Fk, 10, 2)}{_f(pk, 8, 4)}'
                else:
                    out += '  '
                ip_.res(out + '\n')
            row('Model', mss, df_m)
            ip_.txt(' ' * 24 + ' |\n')
            for nm, (ss, dfk) in zip(tnames, tss_):
                row(nm, ss, dfk)
            ip_.txt(' ' * 24 + ' |\n')
            row('Residual', rss, df_r, False)
            ip_.txt(' ' * (25 - dw) + '-' * dw + '+' + '-' * 52 + '\n')
            row('Total', tss, N - 1, False)
        # regression parameterisation for e(b), e(V) and -regress- replay
        est = None
        try:
            from .estim import prepare_linear, ols_core, make_ols_est
            rtoks = ['#'.join(('i.' if c[0] == 'i' else 'c.') + c[1] for c in t) for t in terms]
            p2 = parse_command(' '.join([yv] + rtoks))
            ym, yy, cols, m2, w, wtype = prepare_linear(ip, p2, d, rtoks, yv, extra_mask=mask)
            fit = ols_core(ip, d, yy, cols, m2, None, None, 'ols', None, False)
            fit.depvar = yv
            est = make_ols_est(ip, fit, 'regress', p2)
            try:
                from .estim import _store_rhs
                _store_rhs(est, rtoks, cols, d)
            except Exception:  # noqa: BLE001
                pass
            try:
                X = fit.Xfull
                keep = [j for j in range(X.shape[1]) if fit.info[j].kind != 'cons']
                sdy = float(np.std(fit.y, ddof=1))
                bet = np.array([[fit.b[j] * float(np.std(X[:, j], ddof=1)) / sdy for j in keep]])
                est['matrices'] = {'beta': E.Matrix(bet, ['y1'], [fit.names[j] for j in keep])}
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            est = None
        if est is None:
            est = {'names': [], 'b': np.zeros(0), 'V': np.zeros((0, 0)), 'sample': mask}
        est['cmd'] = 'anova'
        est['scalars'] = sc
        est['macros'] = mac
        est['sample'] = mask
        est['anova_replay'] = show
        ip.set_estimation(est)
        show(ip_=ip)
    by_loop(ip, by, run)


# ====================================================================== power
def _pw_t(N, delta_std, alpha, onesided, df, z=False):
    """Power of t (or z) test with noncentrality delta_std*sqrt(factor)."""
    ncp = delta_std
    if z:
        if onesided:
            return sps.norm.sf(sps.norm.ppf(1 - alpha) - abs(ncp))
        c = sps.norm.ppf(1 - alpha / 2)
        return sps.norm.sf(c - ncp) + sps.norm.cdf(-c - ncp)
    if onesided:
        c = sps.t.ppf(1 - alpha, df)
        return sps.nct.sf(c, df, abs(ncp))
    c = sps.t.ppf(1 - alpha / 2, df)
    return sps.nct.sf(c, df, ncp) + sps.nct.cdf(-c, df, ncp)


def _solve_n(fpow, target, init, lo):
    """Newton iterations on the fractional sample size, as power's iterative solver does.
    Returns (n, iterations, last step, last function value)."""
    x = max(float(init), lo + 1e-6)
    it, dx, fx = 0, 0.0, fpow(x) - target
    for it in range(1, 501):
        h = max(1e-6, 1e-6 * x)
        der = (fpow(x + h) - fpow(x - h)) / (2 * h)
        if not (der > 0):
            break
        dx = -fx / der
        xn = x + dx
        if xn <= lo:
            xn = (x + lo) / 2
        x = xn
        fx = fpow(x) - target
        if abs(dx) <= 1e-12 * max(1.0, abs(x)) or abs(fx) <= 1e-12:
            break
    return x, it, abs(dx), fx ** 2


@command('power')
def cmd_power(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = p.body.split()
    if not toks:
        raise StataError('method required', 198)
    meth = toks[0]
    args = [float(ip.eval_scalar(t)) for t in toks[1:]]
    alpha = float(p.opts.get('alpha', 1) or 0.05) if p.opts.has('alpha', 1) else 0.05
    onesided = p.opts.has('onesided', 4)
    if p.opts.has('power', 1):
        target = float(p.opts.get('power', 1))
    elif p.opts.has('beta', 1):
        target = 1 - float(p.opts.get('beta', 1))
    else:
        target = None
    nval = float(p.opts.get('n')) if p.opts.has('n') else None
    if meth in ('twomeans', 'twomean', 'twom', 'twomea'):
        _power_twomeans(ip, p, args, alpha, onesided, target, nval)
    elif meth in ('onemean', 'onem', 'onemea'):
        _power_onemean(ip, p, args, alpha, onesided, target, nval)
    else:
        raise StataError(f'method {meth} not supported', 198)


def _pv(lab, val, fmt='%9.4f'):
    return f'{lab:>13} = {fmt_num(val, fmt):>9}'


def _power_twomeans(ip, p, args, alpha, onesided, target, nval):
    if len(args) < 2:
        raise StataError('control-group mean and experimental-group mean must be specified', 198)
    m1, m2 = args[0], args[1]
    if p.opts.has('sd1') or p.opts.has('sd2'):
        raise StataError('options sd1() and sd2() are not supported; use sd()', 198)
    sd = float(p.opts.get('sd')) if p.opts.has('sd') else 1.0
    known = p.opts.has('knownsds', 6)
    diff = m2 - m1
    if nval is None and target is None:
        target = 0.8
    test = 'z' if known else 't'
    hdr_ha = ('>' if diff > 0 else '<') if onesided else '!='

    def fpow(n):   # n per group (fractional)
        ncp = diff / (sd * math.sqrt(2 / n))
        return _pw_t(2 * n, ncp, alpha, onesided, 2 * n - 2, z=known)
    common = [('delta', diff), ('m1', m1), ('m2', m2), ('sd', sd)]
    if nval is None:
        zc = sps.norm.ppf(1 - alpha) if onesided else sps.norm.ppf(1 - alpha / 2)
        init = math.ceil(2 * (zc + sps.norm.ppf(target)) ** 2 * sd ** 2 / diff ** 2)
        nfr, it, dxl, fxl = _solve_n(fpow, target, init, 1.0 if known else 1.0)
        n1 = math.ceil(nfr - 1e-8)
        N = 2 * n1
        ip.txt('\nPerforming iteration ...\n\n')
        ip.txt('Estimated sample sizes for a two-sample means test\n')
        ip.txt(f'{test} test assuming sd1 = sd2 = sd\n')
        ip.txt(f'H0: m2 = m1  versus  Ha: m2 {hdr_ha} m1\n\n')
        ip.txt('Study parameters:\n\n')
        for lab, val in [('alpha', alpha), ('power', target)] + common:
            ip.txt(_pv(lab, val) + '\n')
        ip.txt('\nEstimated sample sizes:\n\n')
        ip.txt(_pv('N', N, '%9.0f') + '\n')
        ip.txt(_pv('N per group', n1, '%9.0f') + '\n')
        ip.set_r(scalars={'power': target, 'beta': 1 - target, 'alpha': alpha, 'delta': diff, 'nfractional': 0,
                          'onesided': int(onesided), 'init': init, 'converged': 1, 'iter': it, 'maxiter': 500,
                          'deltax': dxl, 'tolerance': 1e-12, 'function': fxl, 'ftolerance': 1e-12, 'N': N,
                          'unequal': 0, 'knownsds': int(known), 'sd2': sd, 'sd1': sd, 'sd': sd, 'diff': diff,
                          'm2': m2, 'm1': m1, 'nratio': 1, 'N2': n1, 'N1': n1},
                 macros={'type': 'test', 'method': 'twomeans'})
        return
    Nin = int(nval)
    n1 = Nin // 2
    N = 2 * n1
    pw = fpow(n1)
    ip.txt('\nEstimated power for a two-sample means test\n')
    ip.txt(f'{test} test assuming sd1 = sd2 = sd\n')
    ip.txt(f'H0: m2 = m1  versus  Ha: m2 {hdr_ha} m1\n\n')
    ip.txt('Study parameters:\n\n')
    ip.txt(_pv('alpha', alpha) + '\n')
    ip.txt(_pv('N', Nin, '%9.0f') + '\n')
    if Nin == N:
        ip.txt(_pv('N per group', n1, '%9.0f') + '\n')
    for lab, val in common:
        ip.txt(_pv(lab, val) + '\n')
    if Nin != N:
        ip.txt('\nActual sample sizes:\n\n')
        ip.txt(_pv('N', N, '%9.0f') + '\n')
        ip.txt(_pv('N per group', n1, '%9.0f') + '\n')
    ip.txt('\nEstimated power:\n\n')
    ip.txt(_pv('power', pw) + '\n')
    ip.set_r(scalars={'power': pw, 'beta': 1 - pw, 'alpha': alpha, 'delta': diff, 'nfractional': 0,
                      'onesided': int(onesided), 'N': N, 'N1': n1, 'N2': n1, 'nratio': 1, 'm1': m1, 'm2': m2,
                      'diff': diff, 'sd': sd, 'sd1': sd, 'sd2': sd, 'knownsds': int(known), 'unequal': 0},
             macros={'type': 'test', 'method': 'twomeans'})


def _power_onemean(ip, p, args, alpha, onesided, target, nval):
    if len(args) < 2:
        raise StataError('null mean and alternative mean must be specified', 198)
    m0, ma = args[0], args[1]
    sd = float(p.opts.get('sd')) if p.opts.has('sd') else 1.0
    known = p.opts.has('knownsd', 6)
    diff = ma - m0
    delta = diff / sd
    if nval is None and target is None:
        target = 0.8
    test = 'z' if known else 't'
    hdr_ha = ('>' if diff > 0 else '<') if onesided else '!='

    def fpow(N):
        return _pw_t(N, delta * math.sqrt(N), alpha, onesided, N - 1, z=known)
    common = [('delta', delta), ('m0', m0), ('ma', ma), ('sd', sd)]
    if nval is None:
        zc = sps.norm.ppf(1 - alpha) if onesided else sps.norm.ppf(1 - alpha / 2)
        init = (zc + sps.norm.ppf(target)) ** 2 / delta ** 2
        nfr, it, dxl, fxl = _solve_n(fpow, target, init, 1.0)
        N = math.ceil(nfr - 1e-8)
        ip.txt('\nPerforming iteration ...\n\n')
        ip.txt('Estimated sample size for a one-sample mean test\n')
        ip.txt(f'{test} test\n')
        ip.txt(f'H0: m = m0  versus  Ha: m {hdr_ha} m0\n\n')
        ip.txt('Study parameters:\n\n')
        for lab, val in [('alpha', alpha), ('power', target)] + common:
            ip.txt(_pv(lab, val) + '\n')
        ip.txt('\nEstimated sample size:\n\n')
        ip.txt(_pv('N', N, '%9.0f') + '\n')
        ip.set_r(scalars={'power': target, 'beta': 1 - target, 'alpha': alpha, 'N': N, 'nfractional': 0,
                          'onesided': int(onesided), 'init': init, 'converged': 1, 'iter': it, 'maxiter': 500,
                          'deltax': dxl, 'tolerance': 1e-12, 'function': fxl, 'ftolerance': 1e-12, 'm0': m0,
                          'delta': delta, 'knownsd': int(known), 'sd': sd, 'diff': diff, 'ma': ma},
                 macros={'type': 'test', 'method': 'onemean'})
        return
    N = int(nval)
    pw = fpow(N)
    ip.txt('\nEstimated power for a one-sample mean test\n')
    ip.txt(f'{test} test\n')
    ip.txt(f'H0: m = m0  versus  Ha: m {hdr_ha} m0\n\n')
    ip.txt('Study parameters:\n\n')
    ip.txt(_pv('alpha', alpha) + '\n')
    ip.txt(_pv('N', N, '%9.0f') + '\n')
    for lab, val in common:
        ip.txt(_pv(lab, val) + '\n')
    ip.txt('\nEstimated power:\n\n')
    ip.txt(_pv('power', pw) + '\n')
    ip.set_r(scalars={'power': pw, 'beta': 1 - pw, 'alpha': alpha, 'N': N, 'onesided': int(onesided),
                      'm0': m0, 'ma': ma, 'diff': diff, 'sd': sd, 'delta': delta, 'knownsd': int(known)},
             macros={'type': 'test', 'method': 'onemean'})
