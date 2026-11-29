"""Univariate time-series commands: dfuller, pperron, dfgls, kpss (SSC, Baum),
corrgram, ac, pac, wntestq, tsfilter (hp, bk, cf), tssmooth (ma, exponential).

Formulas and layouts follow the Stata 19 ado sources (dfuller.ado, pperron.ado,
dfgls.ado, corrgram.ado, ac.ado, pac.ado, wntestq.ado, tsfilter.ado,
tssmooth.ado, _tsma.ado, _ts_exp.ado) and kpss.ado 1.2.3 (C F Baum); numbers
were matched against Stata MP 19 output.
"""
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .errors import StataError
from .fmt import g_fmt, comma_int, abbrev
from .interp import command
from .syntax import parse_command

# These are ado-files in Stata, so (as in Stata) they cannot be abbreviated.
EN = chr(0x2013)   # Stata 19 prints Dickey-Fuller, Phillips-Perron, Newey-West with an en dash (U+2013)


# ====================================================================== helpers
def _f(x, w, dec):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return f'{".":>{w}}'
    s = f'{x:.{dec}f}'
    if re.fullmatch(r'-0\.?0*', s):
        s = s[1:]
    return f'{s:>{w}}'


def _gd(x, w, dd):
    """Stata %w.ddg (dd significant digits, integer part never put in exponent form when it fits)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return f'{".":>{w}}'
    s = f'{x:.{dd}g}'
    if 'e' in s:
        ax = abs(x)
        if ax >= 1 and len(str(int(round(x)))) <= w:
            s = str(int(round(x)))
        else:
            s = g_fmt(x, w)
    if s.startswith('0.'):
        s = s[1:]
    elif s.startswith('-0.'):
        s = '-' + s[2:]
    return f'{s:>{w}}'


def _int_opt(p, name, minlen=None, default=None):
    if not p.opts.has(name, minlen):
        return default
    v = (p.opts.get(name, minlen) or '').strip()
    try:
        fv = float(v)
    except ValueError:
        raise StataError(f"option {name}() incorrectly specified", 198)
    if fv != int(fv):
        raise StataError(f"option {name}() incorrectly specified", 198)
    return int(fv)


def _tsinfo(d):
    if not d.ts or not d.ts.get('time'):
        raise StataError('time variable not set, use tsset varname ...', 111)
    return d.ts['time'], d.ts.get('panel'), float(d.ts.get('delta') or 1.0)


def _unit(d):
    tv = d.ts.get('time')
    f = (d.formats.get(tv) or '').lower()
    m = re.match(r'^%-?t([cCdwmqhyb])', f)
    if not m:
        return ''
    return {'c': 'clocktime', 'd': 'daily', 'w': 'weekly', 'm': 'monthly', 'q': 'quarterly',
            'h': 'halfyearly', 'y': 'yearly', 'b': 'daily'}.get(m.group(1).lower(), '')


_TSV_RE = re.compile(r'^((?:[LlDdFfSs]\d*)+)\.([A-Za-z_][A-Za-z0-9_]*)$')


class Series:
    """A (possibly time-series operated) variable: values, base name and operator counts."""
    def __init__(self, ip, d, spec):
        spec = spec.strip()
        m = _TSV_RE.match(spec)
        ops = []
        if m:
            base = d.resolve(m.group(2))
            for o, k in re.findall(r'([LlDdFfSs])(\d*)', m.group(1)):
                ops.append((o.upper(), int(k) if k else 1))
        else:
            if '.' in spec:
                raise StataError(f'{spec} invalid name', 198)
            base = d.resolve(spec)
        if d.isstr(base):
            raise StataError('string variables not allowed in varlist;\n' + base + ' is a string variable', 109)
        self.ip, self.d, self.base = ip, d, base
        self.lag = sum(k for o, k in ops if o == 'L')
        self.diff = sum(k for o, k in ops if o == 'D')
        self.other = [(o, k) for o, k in ops if o in ('F', 'S')]
        x = d.cols[base].astype(float)
        if ops:
            _tsinfo(d)
        for o, k in ops:
            x = _apply(ip, d, x, o, k)
        self.x = x
        self.name = self._canon() if ops else base

    def _canon(self):
        if self.other:
            s = ''
            for o, k in self.other:
                s += o + (str(k) if k > 1 else '')
            pre = s
        else:
            pre = ''
        pre += _opstr(self.lag, self.diff, one=False)
        return f'{pre}.{self.base}' if pre else self.base

    def shifted(self, lag=0, diff=0):
        """Values of L(lag)D(diff) applied on top of this series."""
        x = self.x
        for _ in range(diff):
            x = x - self.ip._lag(self.d, x, 1)
        if lag:
            x = self.ip._lag(self.d, x, lag)
        return x


def _apply(ip, d, x, o, k):
    if o == 'L':
        return ip._lag(d, x, k)
    if o == 'F':
        return ip._lag(d, x, -k)
    if o == 'D':
        for _ in range(k):
            x = x - ip._lag(d, x, 1)
        return x
    if o == 'S':
        return x - ip._lag(d, x, k)
    raise StataError('unknown time-series operator', 198)


def _opstr(lag, diff, one=True):
    """Stata operator prefix: L1. / D1. inside a coefficient group, L. / LD. / L2D. in names."""
    s = ''
    if lag:
        s += 'L' + (str(lag) if lag > 1 or (one and not diff) else '')
    if diff:
        s += 'D' + (str(diff) if diff > 1 or (one and not lag) else '')
    return s


def _sorted_index(d):
    tv, pv, _ = _tsinfo(d)
    t = d.cols[tv].astype(float)
    t = np.where(np.isnan(t), np.inf, t)
    if pv:
        pvv = d.cols[pv].astype(float)
        return np.lexsort((t, np.where(np.isnan(pvv), np.inf, pvv)))
    return np.argsort(t, kind='stable')


def _onepanel(d, mask):
    tv, pv, _ = _tsinfo(d)
    if pv:
        vals = d.cols[pv][mask]
        if len(np.unique(vals[~np.isnan(vals)])) > 1:
            raise StataError('sample may not include multiple panels', 459)


def _touse(ip, d, p, series):
    tv, _, _ = _tsinfo(d)
    m = ip.mark(p)
    for s in series:
        m &= ~np.isnan(s.x)
    m &= ~np.isnan(d.cols[tv].astype(float))
    _onepanel(d, m)
    return m


def _gaps(d, mask):
    tv, _, delta = _tsinfo(d)
    t = np.sort(d.cols[tv][mask].astype(float))
    if len(t) < 2:
        return 0
    return int(np.sum(np.abs(np.diff(t) - delta) > 1e-9 * max(1.0, delta)))


def _gaps_report(ip, d, mask):
    """tsreport, report: print the number of gaps (if any) and return it."""
    g = _gaps(d, mask)
    if g:
        ip.txt(f'\nNumber of gaps in sample = {g}\n')
    return g


def _ols(y, X):
    """OLS without weights. Returns dict with b, V, se, rss, N, df_r, resid."""
    n, k = X.shape
    if n == 0:
        raise StataError('no observations', 2000)
    if n <= k:
        raise StataError('insufficient observations', 2001)
    q, r = np.linalg.qr(X)
    b = np.linalg.solve(r, q.T @ y)
    e = y - X @ b
    rss = float(e @ e)
    df_r = n - k
    s2 = rss / df_r
    ri = np.linalg.inv(r)
    XtXi = ri @ ri.T
    V = s2 * XtXi
    return {'b': b, 'V': V, 'se': np.sqrt(np.maximum(np.diag(V), 0)), 'rss': rss, 'N': n,
            'df_r': df_r, 'resid': e, 'rmse': math.sqrt(s2), 'k': k}


def _interp_crit(tab, N, cuts):
    """dfuller/pperron GetCrit: linear interpolation in sample size."""
    # cuts: list of (upper N, column index lo, column index hi, base N, span)
    col = None
    for upper, lo, hi, base, span in cuts:
        if N <= upper:
            col = (lo, hi, base, span)
            break
    out = []
    for row in tab:
        if col is None:
            out.append(row[-1])
        else:
            lo, hi, base, span = col
            if hi is None:
                out.append(row[lo])
            else:
                out.append(row[lo] + (N - base) / span * (row[hi] - row[lo]))
    return out


_CUTS_DF = [(25, 0, None, 0, 1), (50, 0, 1, 25, 25), (100, 1, 2, 50, 50), (250, 2, 3, 100, 150),
            (500, 3, 4, 250, 250)]

_ZT = {1: [[-2.66, -2.62, -2.60, -2.58, -2.58, -2.58],
           [-1.95, -1.95, -1.95, -1.95, -1.95, -1.95],
           [-1.60, -1.61, -1.61, -1.62, -1.62, -1.62]],
       2: [[-3.75, -3.58, -3.51, -3.46, -3.44, -3.43],
           [-3.00, -2.93, -2.89, -2.88, -2.87, -2.86],
           [-2.63, -2.60, -2.58, -2.57, -2.57, -2.57]],
       4: [[-4.38, -4.15, -4.04, -3.99, -3.98, -3.96],
           [-3.60, -3.50, -3.45, -3.43, -3.42, -3.41],
           [-3.24, -3.18, -3.15, -3.13, -3.13, -3.12]]}
_ZP = {1: [[-11.9, -12.9, -13.3, -13.6, -13.7, -13.8],
           [-7.3, -7.7, -7.9, -8.0, -8.0, -8.1],
           [-5.3, -5.5, -5.6, -5.7, -5.7, -5.7]],
       2: [[-17.2, -18.9, -19.8, -20.3, -20.5, -20.7],
           [-12.5, -13.3, -13.7, -14.0, -14.0, -14.1],
           [-10.2, -10.7, -11.0, -11.2, -11.2, -11.3]],
       4: [[-22.5, -25.7, -27.4, -28.4, -28.9, -29.5],
           [-17.9, -19.8, -20.7, -21.3, -21.5, -21.8],
           [-15.6, -16.8, -17.5, -18.0, -18.1, -18.3]]}


def _macp(trend, tau):
    """MacKinnon (1994) approximate p-value, as in dfuller.ado/pperron.ado MacP."""
    g3 = 0.0
    mn = mx = math.inf
    if not trend:
        if tau > -1.61:
            mn, mx, g0, g1, g2, g3 = -9999, 2.74, 1.7339, 0.93202, -0.12745, -0.010368
        else:
            mn, g0, g1, g2 = -18.83, 2.1659, 1.4412, 0.038269
    else:
        if tau > -2.89:
            mn, mx, g0, g1, g2, g3 = -9999, 0.70, 2.5261, 0.61654, -0.37956, -0.060285
        else:
            mn, g0, g1, g2 = -16.18, 3.2512, 1.6047, 0.049588
    h = g0 + g1 * tau + g2 * tau ** 2 + g3 * tau ** 3
    if tau < mn:
        return 0.0
    if tau > mx:
        return 1.0
    return float(sps.norm.cdf(h))


def _align(vals, fmt):
    """_align: format, trim, right-align to the longest."""
    out = []
    for v in vals:
        if isinstance(v, str):
            s = v
        elif fmt == 'gc':
            s = comma_int(int(v)) if v == int(v) else g_fmt(v, 11)
        elif fmt == '9g':
            s = g_fmt(v, 9) if v == v else '.'
        elif fmt == '2f':
            s = '.' if v != v else f'{v:.0f}'
        else:
            s = str(v)
        out.append(s.strip())
    m = max(len(s) for s in out)
    return m, [s.rjust(m) for s in out]


def _pad(ip, cur, col):
    """Emulate _col(col): pad from current length cur (0-based chars written) to column col."""
    n = col - 1 - cur
    if n > 0:
        ip.txt(' ' * n)
        return col - 1
    return cur


# ---------------------------------------------------------------- regression table
def _regtable(ip, depname, cols, fit, colnames):
    """Coefficient table as printed by `regress, noheader` for time-series regressors.

    cols: list of (group, label): group = base variable for operator rows, None for plain rows."""
    b, se, df = fit['b'], fit['se'], fit['df_r']
    crit = sps.t.ppf(0.975, df)
    ip.txt('-' * 78 + '\n')
    dn = abbrev(depname, 12)
    ip.txt(f'{dn:>12} | Coefficient  Std. err.      t    P>|t|     [95% conf. interval]\n')
    ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
    lastgroup = None
    rows = []
    for j, (grp, lab) in enumerate(cols):
        if grp is not None:
            if grp != lastgroup:
                if lastgroup is not None or j > 0:
                    ip.txt(f'{"":>12} |\n')
                ip.txt(f'{abbrev(grp, 12):>12} |\n')
                lastgroup = grp
            rn = f'{lab:>12}'
        else:
            if lastgroup is not None:
                ip.txt(f'{"":>12} |\n')
                lastgroup = None
            rn = f'{abbrev(lab, 12):>12}'
        t = b[j] / se[j] if se[j] > 0 else np.nan
        pv = 2 * sps.t.sf(abs(t), df) if t == t else np.nan
        lo, hi = b[j] - crit * se[j], b[j] + crit * se[j]
        ip.txt(f'{rn} |')
        ip.res(f'{g_fmt(b[j], 9):>11}{g_fmt(se[j], 9):>11}{t:9.2f}{pv:8.3f}{g_fmt(lo, 9):>13}{g_fmt(hi, 9):>12}\n')
        rows.append([b[j], se[j], t, pv, lo, hi, df, crit, 0.0])
    ip.txt('-' * 78 + '\n')
    A = np.array(rows, float).T
    return E.Matrix(A, ['b', 'se', 't', 'pvalue', 'll', 'ul', 'df', 'crit', 'eform'], colnames)


# ====================================================================== dfuller
@command('dfuller')
def cmd_dfuller(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    tv, _, _ = _tsinfo(d)
    toks = p.body.split()
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    trend = p.opts.has('trend', 2)
    nocons = p.opts.has('noconstant', 4)
    drift = p.opts.has('drift', 2)
    regress = p.opts.has('regress', 3)
    lags = _int_opt(p, 'lags', 1, -1)
    if drift and nocons:
        raise StataError('cannot specify drift if constant is excluded', 198)
    if drift and trend:
        raise StataError('cannot specify drift if time trend is included', 198)
    if nocons and not trend:
        case = 1
    elif not nocons and not trend and not drift:
        case = 2
    elif not nocons and not trend and drift:
        case = 3
    elif not nocons and trend:
        case = 4
    else:
        raise StataError('cannot choose trend if constant is excluded', 198)
    s = Series(ip, d, toks[0])
    touse = _touse(ip, d, p, [s])
    if lags < 0:
        lags = 0
    t = d.cols[tv].astype(float)
    dy = s.shifted(0, 1)
    regs = [(s.shifted(1, 0), (s.lag + 1, s.diff))]
    for i in range(1, lags + 1):
        regs.append((s.shifted(i, 1), (s.lag + i, s.diff + 1)))
    X = [r[0] for r in regs]
    tt = None
    if trend:
        tt = t - np.nanmin(t[touse])
        X.append(tt)
    m = touse & ~np.isnan(dy)
    for x in X:
        m &= ~np.isnan(x)
    Xm = np.column_stack([x[m] for x in X] + ([] if nocons else [np.ones(int(m.sum()))]))
    fit = _ols(dy[m], Xm)
    T = fit['N']
    Zt = fit['b'][0] / fit['se'][0]
    ztp = None
    if case in (2, 4):
        ztp = _macp(case == 4, Zt)
    if case == 3:
        ztp = float(sps.t.cdf(Zt, fit['df_r']))
        cv = [sps.t.ppf(1 - q, fit['df_r']) for q in (0.99, 0.95, 0.90)]
    else:
        cv = _interp_crit(_ZT[case], T, _CUTS_DF)
    sname = abbrev(s.name, 16)
    maxlen, (dinobs, dilag) = _align([T, lags], 'gc')
    col = 62 - 14 - 3 - maxlen + 1
    aug = 'Augmented ' if lags > 0 else ''
    ip.txt('\n' + aug + f'Dickey{EN}Fuller test for unit root')
    if not aug:
        cur = len(f'Dickey{EN}Fuller test for unit root')
        _pad(ip, cur, col)
        ip.txt('Number of obs  = ')
        ip.res(dinobs + '\n')
        ip.txt('Variable: ')
        ip.res(sname)
        _pad(ip, 10 + len(sname), col)
        ip.txt('Number of lags = ')
        ip.res(dilag + '\n')
    else:
        ip.txt('\n\n')
        ip.txt('Variable: ')
        ip.res(sname)
        _pad(ip, 10 + len(sname), col)
        ip.txt('Number of obs  = ')
        ip.res(dinobs + '\n')
        ip.txt(' ' * (col - 1) + 'Number of lags = ')
        ip.res(dilag + '\n')
    h0 = {2: 'without drift, d = 0', 1: 'without drift, a = 0, d = 0', 3: 'with drift, d = 0',
          4: 'with or without drift'}[case]
    ip.txt(f'\nH0: Random walk {h0}\n\n')
    if case == 3:
        ip.txt(' ' * 38 + 't-distribution\n')
    else:
        ip.txt(' ' * 39 + f'Dickey{EN}Fuller\n')
    _crit_head(ip)
    ip.txt(' Z(t)' + ' ' * 7)
    ip.res(f'{_f(Zt, 11, 3)}  {_f(cv[0], 11, 3)}  {_f(cv[1], 11, 3)}  {_f(cv[2], 11, 3)}\n')
    ip.txt('-' * 62 + '\n')
    if case == 3:
        ip.txt('p-value for Z(t) = ')
        ip.res(f'{ztp:6.4f}\n')
    elif ztp is not None:
        ip.txt('MacKinnon approximate p-value for Z(t) = ')
        ip.res(f'{ztp:6.4f}')
        ip.txt('.\n')
    table = None
    if regress:
        ip.txt('\nRegression table\n')
        cols, names = [], []
        for _, (lg, df_) in regs:
            cols.append((s.base, _opstr(lg, df_) + '.'))
            names.append(_opstr(lg, df_, one=False) + '.' + s.base)
        if trend:
            cols.append((None, '_trend'))
            names.append('_trend')
        if not nocons:
            cols.append((None, '_cons'))
            names.append('_cons')
        table = _regtable(ip, _depname(s.base, s.lag, s.diff + 1), cols, fit, names)
    sc = {'lags': lags, 'N': T, 'Zt': Zt}
    if ztp is not None:
        sc['p'] = ztp
    sc.update({'cv_1': cv[0], 'cv_5': cv[1], 'cv_10': cv[2]})
    ip.set_r(scalars=sc, matrices={'table': table} if table is not None else None)


def _depname(base, lag, diff):
    pre = _opstr(lag, diff, one=False)
    return f'{pre}.{base}' if pre else base


def _crit_head(ip):
    ip.txt(' ' * 19 + 'Test' + ' ' * 6 + '-' * 8 + ' critical value ' + '-' * 9 + '\n')
    ip.txt(' ' * 14 + 'statistic' + f'{"1%":>13}{"5%":>13}{"10%":>13}\n')
    ip.txt('-' * 62 + '\n')


# ====================================================================== pperron
@command('pperron')
def cmd_pperron(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    tv, _, _ = _tsinfo(d)
    toks = p.body.split()
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    trend = p.opts.has('trend', 2)
    nocons = p.opts.has('noconstant', 4)
    regress = p.opts.has('regress', 3)
    lags = _int_opt(p, 'lags', 1, -1)
    if nocons and not trend:
        case = 1
    elif not nocons and not trend:
        case = 2
    elif not nocons and trend:
        case = 4
    else:
        raise StataError('cannot choose trend if constant is excluded', 198)
    s = Series(ip, d, toks[0])
    touse = _touse(ip, d, p, [s])
    t = d.cols[tv].astype(float)
    y = s.x
    X = [s.shifted(1, 0)]
    if trend:
        X.append(t - np.nanmin(t[touse]))
    m = touse & ~np.isnan(y)
    for x in X:
        m &= ~np.isnan(x)
    Xm = np.column_stack([x[m] for x in X] + ([] if nocons else [np.ones(int(m.sum()))]))
    fit = _ols(y[m], Xm)
    T = fit['N']
    sres = fit['rmse']
    rho, sig = fit['b'][0], fit['se'][0]
    if lags < 0:
        lags = int(4 * (T / 100) ** (2 / 9))
    u = np.full(d.n, np.nan)
    u[m] = fit['resid']
    gam0 = float(np.nansum(u * u)) / T
    Zp0 = T * (rho - 1)
    Zt0 = (rho - 1) / sig
    lam = gam0
    for i in range(1, lags + 1):
        gi = float(np.nansum(u * ip._lag(d, u, i))) / T
        lam += 2 * (1 - i / (lags + 1)) * gi
    Zp = Zp0 - ((T * sig / sres) ** 2) * (lam - gam0) / 2
    Zt = Zt0 * math.sqrt(gam0 / lam) - .5 * (lam - gam0) * (T * sig / sres) / math.sqrt(lam)
    ztp = _macp(case == 4, Zt) if case in (2, 4) else None
    cp = _interp_crit(_ZP[case], T, _CUTS_DF)
    ct = _interp_crit(_ZT[case], T, _CUTS_DF)
    sname = abbrev(s.name, 16)
    maxlen, (dinobs, dilag) = _align([T, lags], 'gc')
    col = 62 - 15 - 3 - maxlen + 1
    space = 62 - 34 - maxlen - 15 - 3
    title = f'Phillips{EN}Perron test for unit root'
    ip.txt('\n' + title)
    if space > 2:
        _pad(ip, len(title), col)
        ip.txt('Number of obs   = ')
        ip.res(dinobs + '\n')
        ip.txt('Variable: ')
        ip.res(sname)
        _pad(ip, 10 + len(sname), col)
    else:
        ip.txt('\n\n')
        ip.txt('Variable: ')
        ip.res(sname)
        _pad(ip, 10 + len(sname), col)
        ip.txt('Number of obs   = ')
        ip.res(dinobs + '\n')
        ip.txt(' ' * (col - 1))
    ip.txt(f'Newey{EN}West lags = ')
    ip.res(dilag + '\n')
    h0 = {2: 'without drift, d = 0', 1: 'without drift, a = 0, d = 0', 4: 'with or without drift'}[case]
    ip.txt(f'\nH0: Random walk {h0}\n\n')
    ip.txt(' ' * 39 + f'Dickey{EN}Fuller\n')
    _crit_head(ip)
    ip.txt(' Z(rho)' + ' ' * 5)
    ip.res(f'{_f(Zp, 11, 3)}  {_f(cp[0], 11, 3)}  {_f(cp[1], 11, 3)}  {_f(cp[2], 11, 3)}\n')
    ip.txt(' Z(t)' + ' ' * 7)
    ip.res(f'{_f(Zt, 11, 3)}  {_f(ct[0], 11, 3)}  {_f(ct[1], 11, 3)}  {_f(ct[2], 11, 3)}\n')
    ip.txt('-' * 62 + '\n')
    if ztp is not None:
        ip.txt('MacKinnon approximate p-value for Z(t) = ')
        ip.res(f'{ztp:6.4f}')
        ip.txt('.\n')
    cvm = E.Matrix(np.array([[Zp] + cp, [Zt] + ct]), ['Z(rho)', 'Z(t)'],
                   ['test stat', '1% cvalue', '5% cvalue', '10% cvalue'])
    table = None
    if regress:
        ip.txt('\nRegression table\n')
        cols = [(s.base, _opstr(s.lag + 1, s.diff) + '.')]
        names = [_opstr(s.lag + 1, s.diff, one=False) + '.' + s.base]
        if trend:
            cols.append((None, '_trend'))
            names.append('_trend')
        if not nocons:
            cols.append((None, '_cons'))
            names.append('_cons')
        table = _regtable(ip, s.name, cols, fit, names)
    sc = {'N': T, 'lags': lags, 'Zrho': Zp, 'Zt': Zt}
    if ztp is not None:
        sc['pval'] = ztp
    mats = {'cvalues': cvm}
    if table is not None:
        mats['table'] = table
    ip.set_r(scalars=sc, matrices=mats)


# ====================================================================== dfgls
def _crit_ers(N):
    zt = [[-3.77, -3.58, -3.46, -3.48], [-3.19, -3.03, -2.93, -2.89], [-2.89, -2.74, -2.64, -2.57]]
    cuts = [(50, 0, None, 0, 1), (100, 0, 1, 50, 50), (200, 1, 2, 100, 100)]
    return _interp_crit(zt, N, cuts)


def _crit_cl(N, p, trend):
    """Cheung and Lai (1995) response surfaces (dfgls GetCritT / GetCritM): (resp5, resp10)."""
    if trend:
        r10 = (-2.550, -20.166, 155.215, 1.133, 9.808, -20.313)
        r05 = (-2.838, -20.328, 124.191, 1.267, 10.530, -24.600)
    else:
        r10 = (-1.624, -19.888, 155.231, 0.709, 5.480, -16.055)
        r05 = (-1.948, -17.839, 104.086, 0.802, 5.558, -18.332)
    n1 = 1.0 / N
    pt = p / N

    def f(r):
        return r[0] + r[1] * n1 + r[2] * n1 ** 2 + r[3] * pt + r[4] * pt ** 2 + r[5] * pt ** 3
    return f(r05), f(r10)


@command('dfgls')
def cmd_dfgls(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = p.body.split()
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    trend = not p.opts.has('notrend', 3)
    ers = p.opts.has('ers')
    gen = (p.opts.get('generate', 3) or '').strip() if p.opts.has('generate', 3) else ''
    if gen and d.has(gen):
        raise StataError(f'{gen} already exists: specify new variable with generate( ) option', 110)
    s = Series(ip, d, toks[0])
    touse = _touse(ip, d, p, [s])
    if _gaps_report(ip, d, touse):
        raise StataError('sample may not contain gaps', 498)
    stat = 'tau' if trend else 'mu'
    order = _sorted_index(d)
    pos = np.empty(d.n, dtype=float)
    pos[order] = np.arange(1, d.n + 1)
    cnt = np.empty(d.n)
    cnt[order] = np.cumsum(touse[order])
    nobs = int(touse.sum())
    if nobs == 0:
        raise StataError('no observations', 2000)
    if p.opts.has('maxlag', 1):
        maxlag = _int_opt(p, 'maxlag', 1)
        if maxlag < 0:
            raise StataError('maxlag() must be >= 0', 125)
        kmax = 'Lag selection: User specified'
    else:
        maxlag = int(12 * (nobs / 100) ** 0.25)
        kmax = 'Lag selection: Schwert criterion'
    cbar = -13.5 if trend else -7.0
    alpha = 1 + cbar / nobs
    x = s.x
    Lx = ip._lag(d, x, 1)
    trd = pos
    Ltrd = ip._lag(d, trd, 1)
    first = cnt == 1
    yq = np.where(first, x, x - alpha * Lx)
    iota = np.where(first, 1.0, 1 - alpha)
    yq = np.where(cnt >= 1, yq, np.nan)
    cols = [iota]
    if trend:
        qd = np.where(first, trd, trd - alpha * Ltrd)
        cols.append(qd)
    m = touse & ~np.isnan(yq)
    for c in cols:
        m &= ~np.isnan(c)
    g = _ols(yq[m], np.column_stack([c[m] for c in cols]))
    bg = g['b']
    dty = x - bg[0] - (bg[1] * trd if trend else 0)
    t2 = np.where(touse, 1.0, np.nan)
    tu = touse.copy()
    for k in range(1, maxlag + 2):
        tu &= ~np.isnan(ip._lag(d, t2, k))
    Ldty = ip._lag(d, dty, 1)
    sldty2 = float(np.nansum(np.where(tu, Ldty ** 2, np.nan)))
    if trend:
        rz = _crit_ers(nobs)
    else:
        rz = _interp_crit(_ZT[1], nobs, _CUTS_DF)
    Ddty = dty - Ldty
    tu &= ~np.isnan(Ddty)
    nobs2 = int(tu.sum())
    maxlen, (dinobs, dilag) = _align([nobs2, maxlag], 'gc')
    col = 62 - 13 - 3 - maxlen + 1
    title = 'DF-GLS test for unit root'
    ip.txt('\n' + title)
    _pad(ip, len(title), col)
    ip.txt('Number of obs = ')
    ip.res(dinobs + '\n')
    ip.txt('Variable: ')
    ip.res(s.name + '\n')
    ip.txt(kmax)
    _pad(ip, len(kmax), col)
    ip.txt('Maximum lag   = ')
    ip.res(dilag + '\n\n')
    # header
    hcol = 15 if stat == 'mu' else 14
    if ers:
        ip.txt(' ' * 34 + f'Elliott{EN}Rothenberg{EN}Stock\n')
        crit = 'critical'
    else:
        crit = 'Critical'
    ip.txt(' ' * 29 + '-' * 8 + f' {crit} value ' + '-' * 9 + '\n')
    hd = ' [lags]'
    hd += ' ' * (hcol - 1 - len(hd)) + f'DF-GLS {stat}'
    ip.txt(hd + f'{"1%":>13}{"5%":>13}{"10%":>13}\n')
    ip.txt('-' * 62 + '\n')

    def out_row(lag, dft, c1, c5, c10):
        ip.txt(f'{str(lag):>7}' + '   ')
        ip.res(f'  {_f(dft, 11, 3)}  {_f(c1, 11, 3)}  {_f(c5, 11, 3)}  {_f(c10, 11, 3)}\n')

    def adf(i):
        X = [Ldty] + [ip._lag(d, Ddty, j) for j in range(1, i + 1)]
        mm = tu.copy()
        for c in X:
            mm &= ~np.isnan(c)
        return _ols(Ddty[mm], np.column_stack([c[mm] for c in X])), mm

    if maxlag == 0:
        f0, mm = adf(0)
        dft0 = f0['b'][0] / f0['se'][0]
        rmse0 = math.sqrt(f0['rss'] / nobs2)
        r5, r10 = _crit_cl(nobs2, 0, trend)
        if ers:
            cvs = (rz[0], rz[1], rz[2])
        else:
            cvs = (rz[0], r5, r10)
        out_row(0, dft0, *cvs)
        ip.txt('-' * 62 + '\n')
        if gen:
            v = np.full(d.n, np.nan)
            v[mm] = f0['resid']
            d.add_var(gen, v, 'double')
        ip.set_r(scalars={'N': nobs2, 'cv_1': cvs[0], 'cv_5': cvs[1], 'cv_10': cvs[2],
                          'rmse0': rmse0, 'dft0': dft0})
        return
    results, cvals = [], []
    lopt, brmse = -1, math.nan
    bsc, rlsc = math.inf, None
    bmaic, rlmaic = math.inf, None
    for ri, i in enumerate(range(maxlag, 0, -1)):
        fi, mm = adf(i)
        if gen and ri == 0:
            v = np.full(d.n, np.nan)
            v[mm] = fi['resid']
            d.add_var(gen, v, 'double')
        dfti = fi['b'][0] / fi['se'][0]
        armse = math.sqrt(fi['rss'] / nobs2)
        tl = fi['b'][-1] / fi['se'][-1]
        tprob = 2 * sps.t.sf(abs(tl), fi['df_r'])
        if tprob < 0.10 and lopt == -1:
            lopt, brmse = i, armse
        sci = math.log(armse ** 2) + (i + 1) * math.log(nobs2) / nobs2
        if sci < bsc:
            rlsc = ri
        bsc = min(bsc, sci)
        tau = (armse ** 2) ** (-1) * fi['b'][0] ** 2 * sldty2
        maici = math.log(armse ** 2) + 2 * (tau + i) / nobs2
        if maici < bmaic:
            rlmaic = ri
        bmaic = min(bmaic, maici)
        results.append([i, maici, sci, armse, dfti])
        r5, r10 = _crit_cl(nobs2, i, trend)
        cvs = (rz[0], rz[1], rz[2]) if ers else (rz[0], r5, r10)
        out_row(i, dfti, *cvs)
        cvals.append([i, dfti, cvs[0], cvs[1], cvs[2]])
    ip.txt('-' * 62 + '\n')
    sc = {}
    if maxlag > 1:
        R = results
        _, dr = _align([brmse if lopt != -1 else '.', R[rlsc][3], R[rlmaic][3]], '9g')
        _, dl = _align([float(lopt), float(R[rlsc][0]), float(R[rlmaic][0])], '2f')
        if lopt != -1:
            ip.txt(f'Opt lag (Ng{EN}Perron seq t) = ')
            ip.res(dl[0])
            ip.txt(' with RMSE = ')
            ip.res(dr[0] + '\n')
        else:
            ip.txt(f'Opt lag (Ng{EN}Perron seq t) = 0, use option maxlag(0)\n')
        ip.txt('Min SIC  = ')
        ip.res(f'{g_fmt(R[rlsc][2], 9):>9}')
        ip.txt(' at lag ')
        ip.res(dl[1])
        ip.txt(' with RMSE = ')
        ip.res(dr[1] + '\n')
        ip.txt('Min MAIC = ')
        ip.res(f'{g_fmt(R[rlmaic][1], 9):>9}')
        ip.txt(' at lag ')
        ip.res(dl[2])
        ip.txt(' with RMSE = ')
        ip.res(dr[2] + '\n')
        sc = {'maxlag': maxlag, 'N': nobs2, 'siclag': R[rlsc][0], 'maiclag': R[rlmaic][0],
              'maicrmse': R[rlmaic][3], 'maicmin': R[rlmaic][1], 'sicrmse': R[rlsc][3],
              'sicmin': R[rlsc][2]}
        if lopt != -1:
            sc['optrmse'] = brmse
        sc['optlag'] = lopt
    else:
        sc = {'maxlag': maxlag, 'N': nobs2}
    rn = ['r1'] * len(results)
    mats = {'cvalues': E.Matrix(np.array(cvals), rn, ['k', 'DFGLS', '1% cvalue', '5% cvalue', '10% cvalue']),
            'results': E.Matrix(np.array(results), rn, ['k', 'MAIC', 'SIC', 'RMSE', 'DFGLS'])}
    ip.set_r(scalars=sc, matrices=mats)


# ====================================================================== kpss (SSC)
@command('kpss')
def cmd_kpss(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = p.body.split()
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    s = Series(ip, d, toks[0])
    touse = _touse(ip, d, p, [s])
    if _gaps_report(ip, d, touse):
        ip.err('sample may not contain gaps\n')
        return
    unit = _unit(d)
    schwert = 12 if unit in ('monthly', '') else 4
    trend = not p.opts.has('notrend', 3)
    if trend:
        stat, p1, p2h, p5, p10 = 'trend stationary', '0.216', '0.176', '0.146', '0.119'
    else:
        stat, p1, p2h, p5, p10 = 'level stationary', '0.739', '0.574', '0.463', '0.347'
    order = _sorted_index(d)
    nobs = int(touse.sum())
    maxlag = _int_opt(p, 'maxlag', 1, -1)
    if maxlag == -1:
        maxlag = int(schwert * (nobs / 100) ** 0.25)
        kmax = f'Maxlag = {maxlag} chosen by Schwert criterion'
    else:
        kmax = f'Maxlag = {maxlag}'
    qsk = p.opts.has('qs')
    kernel = 'Quadratic Spectral kernel' if qsk else 'Bartlett kernel'
    nt = 0
    if p.opts.has('auto'):
        nt = int(nobs ** (2 / 25)) if qsk else int(nobs ** (2 / 9))
        maxlag = nt
    x = s.x
    if trend:
        pos = np.empty(d.n)
        pos[order] = np.arange(1, d.n + 1)
        X = np.column_stack([pos[touse], np.ones(nobs)])
    else:
        X = np.ones((nobs, 1))
    f = _ols(x[touse], X)
    dty = np.full(d.n, np.nan)
    dty[touse] = f['resid']
    s20 = f['rss'] / f['N']
    nobs = f['N']
    ds = dty[order]
    ps = np.cumsum(np.where(np.isnan(ds), 0, ds))
    ps = ps[~np.isnan(ds)]
    sumst2 = float(np.mean(ps ** 2)) / nobs
    kpss0 = sumst2 / s20
    if nt > 0:
        lagsm = [ip._lag(d, dty, l) for l in range(1, nt + 1)]
        mm = ~np.isnan(dty)
        for lv in lagsm:
            mm &= ~np.isnan(lv)
        A = [float(np.sum(dty[mm] * lv[mm])) for lv in lagsm]
        s0 = s20 + sum(2.0 * a for a in A)
        s1 = sum(2.0 * (l + 1) * a for l, a in enumerate(A))
        es2 = sum(2.0 * (l + 1) ** 2 * a for l, a in enumerate(A))
        if not qsk:
            gamma = 1.1447 * ((s1 / s0) ** 2) ** (1 / 3)
            maxlag = min(nobs, int(gamma * nobs ** (1 / 3)))
        else:
            gamma = 1.3221 * ((es2 / s0) ** 2) ** (1 / 5)
            maxlag = min(nobs, int(gamma * nobs ** (1 / 5)))
        kmax = f'Automatic bandwidth selection (maxlag) = {maxlag}'
    kv = {}
    if maxlag > 0:
        # kpss.ado: gen `ac'=sum(...) is a float variable, so the sum is stored in single precision
        AC = [_f32(np.nansum(dty * ip._lag(d, dty, l))) for l in range(1, maxlag + 1)]
        for l in range(1, maxlag + 1):
            s2 = 0.0
            for ss in range(1, l + 1):
                if not qsk:
                    w = 1 - ss / (l + 1)
                else:
                    z = 6 * math.pi * (ss / l) / 5
                    w = (25 / (12 * math.pi ** 2 * (ss / l) ** 2)) * (math.sin(z) / z - math.cos(z))
                s2 += w * AC[ss - 1]
            s2 = 2.0 * s2 / nobs + s20
            kv[l] = sumst2 / s2
    yname = s.name
    ip.txt(' \n')
    ip.txt(f'KPSS test for {yname}\n \n{kmax}\nAutocovariances weighted by {kernel}\n \n')
    ip.txt(f'Critical values for H0: {yname} is {stat}\n \n')
    ip.txt(f'10%: {p10}  5% : {p5}  2.5%: {p2h}  1% : {p1}\n \n')
    ip.txt('Lag order    Test statistic\n')
    if (nt > 0 and maxlag == 0) or nt == 0:
        ip.txt('    0       ')
        ip.res(_gd(kpss0, 8, 3) + '\n')
    for l in range(1, maxlag + 1):
        if (nt > 0 and maxlag == l) or nt == 0:
            ip.txt(f'   {l:2.0f}       ')
            ip.res(_gd(kv[l], 8, 3) + '\n')
    sc = {}
    for l in range(maxlag, 0, -1):
        sc[f'kpss{l}'] = kv[l]
    if maxlag > 0:
        sc['maxlag'] = maxlag
    sc.update({'p10': float(p10), 'p05': float(p5), 'p025': float(p2h), 'p01': float(p1),
               'kpss0': kpss0, 'N': nobs})
    ip.set_r(scalars=sc)


# ====================================================================== ac / pac / corrgram
def _ac_core(ip, d, x, touse, lags):
    """Autocorrelations and Bartlett standard errors (ac.ado, non-fft branch)."""
    n = int(touse.sum())
    xs = x[touse]
    mean = xs.mean()
    R0 = float(np.sum((xs - mean) ** 2))
    xm = np.where(touse, x - mean, np.nan)
    ac = np.full(lags, np.nan)
    pse = np.full(lags, np.nan)
    pse[0] = 1 / math.sqrt(n)
    for i in range(1, lags + 1):
        ac[i - 1] = float(np.nansum(xm * ip._lag(d, xm, i))) / R0
        if i > 1:
            pse[i - 1] = math.sqrt((1 + 2 * np.sum(ac[:i - 1] ** 2)) / n)
    return ac, pse


def _pac_core(ip, d, x, touse, lags, yw=False, ac=None):
    xs = x[touse]
    xm = np.where(touse, x - xs.mean(), np.nan)
    pac = np.full(lags, np.nan)
    if yw:
        if ac is None:
            ac, _ = _ac_core(ip, d, x, touse, lags)
        P = np.zeros((lags, lags))
        P[0, 0] = ac[0]
        for s_ in range(2, lags + 1):
            sm1 = s_ - 1
            sumsmj = sum(P[sm1 - 1, j - 1] * ac[s_ - j - 1] for j in range(1, sm1 + 1))
            sumj = sum(P[sm1 - 1, j - 1] * ac[j - 1] for j in range(1, sm1 + 1))
            P[s_ - 1, s_ - 1] = (ac[s_ - 1] - sumsmj) / (1 - sumj)
            for j in range(1, sm1 + 1):
                P[s_ - 1, j - 1] = P[sm1 - 1, j - 1] - P[s_ - 1, s_ - 1] * P[sm1 - 1, s_ - j - 1]
        return np.diag(P).copy()
    L = [ip._lag(d, xm, j) for j in range(1, lags + 1)]
    for i in range(1, lags + 1):
        m = ~np.isnan(xm)
        for j in range(i):
            m &= ~np.isnan(L[j])
        k = int(m.sum())
        if k <= i + 1:
            continue
        X = np.column_stack([L[j][m] for j in range(i)] + [np.ones(k)])
        try:
            f = _ols(xm[m], X)
        except (StataError, np.linalg.LinAlgError):
            continue
        if f['se'][i - 1] != 0 and np.isfinite(f['se'][i - 1]):
            pac[i - 1] = f['b'][i - 1]
    return pac


def _ac_setup(ip, p):
    d = ip.data
    toks = p.body.split()
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    s = Series(ip, d, toks[0])
    touse = _touse(ip, d, p, [s])
    n = int(touse.sum())
    if n == 0:
        raise StataError('no observations', 2000)
    return d, s, touse, n


def _gap_note(ip, d, touse):
    g = _gaps(d, touse)
    if g > 1:
        ip.txt(f'(note: time series has {g} gaps)\n')
    elif g == 1:
        ip.txt('(note: time series has 1 gap)\n')


def _lags_opt(p, default):
    v = _int_opt(p, 'lags', 3, None)
    return default if v is None else v


@command('corrgram')
def cmd_corrgram(ip, cmd, rest, by):
    p = parse_command(rest)
    d, s, touse, n = _ac_setup(ip, p)
    lags = _lags_opt(p, -999)
    if lags == -999:
        lags = max(1, min(n // 2 - 2, 40))
    elif lags >= n:
        raise StataError(f'lags() too large; must be less than {n}', 498)
    elif lags <= 0:
        raise StataError('lags() must be greater than zero', 498)
    _gap_note(ip, d, touse)
    ac, _ = _ac_core(ip, d, s.x, touse, lags)
    plags = n // 2 - 2 if lags > n // 2 - 2 else lags
    pac = np.full(lags, np.nan)
    if plags > 0:
        pac[:plags] = _pac_core(ip, d, s.x, touse, plags, yw=p.opts.has('yw'), ac=ac[:plags])
    q = n * (n + 2) * np.cumsum(ac ** 2 / (n - np.arange(1, lags + 1)))
    pv = sps.chi2.sf(q, np.arange(1, lags + 1))
    noplot = p.opts.has('noplot', 4)
    if not noplot:
        ip.txt('\n' + ' ' * 42 + '-1       0       1 -1       0       1\n')
        ip.txt(' LAG       AC       PAC      Q     Prob>Q  [Autocorrelation]  [Partial autocor]\n')
        ip.txt('-' * 79 + '\n')
    else:
        ip.txt('\n LAG       AC       PAC      Q     Prob>Q\n')
        ip.txt('-' * 41 + '\n')
    for i in range(1, lags + 1):
        a, pa, qq = ac[i - 1], pac[i - 1], q[i - 1]
        ip.txt(f'{str(i):<6}  ')
        ip.res(f'{_f(a, 7, 4)}  {_f(pa, 7, 4)}  {g_fmt(qq, 7):>7}  {_f(pv[i - 1], 6, 4)}')
        if noplot:
            ip.txt(' ' * 21 + '\n')
        else:
            ip.txt('  ' + (_mkstring(a) or ' ' * 17) + '  ' + _mkstring(pa) + '\n')
    sc = {}
    for i in range(min(lags, 10), 0, -1):
        sc[f'p{i}'] = pv[i - 1]
        sc[f'q{i}'] = q[i - 1]
        sc[f'pac{i}'] = pac[i - 1] if pac[i - 1] == pac[i - 1] else None
        sc[f'ac{i}'] = ac[i - 1]
    names = [f'lag{i}' for i in range(1, lags + 1)]
    mats = {}

    def lastok(v):
        k = 0
        for z in v:
            if z != z:
                break
            k += 1
        return k
    kq = lastok(q)
    if kq:
        mats['P'] = E.Matrix(pv[:kq].reshape(1, -1), ['r1'], names[:kq])
        mats['Q'] = E.Matrix(q[:kq].reshape(1, -1), ['r1'], names[:kq])
    kp = lastok(pac)
    if kp:
        mats['PAC'] = E.Matrix(pac[:kp].reshape(1, -1), ['r1'], names[:kp])
    ka = lastok(ac)
    if ka:
        mats['AC'] = E.Matrix(ac[:ka].reshape(1, -1), ['r1'], names[:ka])
    ip.set_r(scalars={'lags': lags, **sc}, matrices=mats)


def _mkstring(corr):
    if corr != corr:
        return ''
    if corr >= 0:
        vb = 9
        ve = int(8 * corr) + vb
    else:
        ve = 9
        vb = int(8 * corr) + ve
    out = []
    for k in range(1, 18):
        ch = ' '
        if vb <= k <= ve:
            ch = '-'
        if k == 9 and vb <= 9 <= ve:
            ch = '|'
        out.append(ch)
    return ''.join(out)


@command('wntestq')
def cmd_wntestq(ip, cmd, rest, by):
    p = parse_command(rest)
    d, s, touse, n = _ac_setup(ip, p)
    if n == 1:
        raise StataError('insufficient observations', 2001)
    lags = _lags_opt(p, -999)
    if lags == -999:
        lags = max(1, min(n // 2 - 2, 40))
    elif lags >= n:
        raise StataError(f'lags() too large; must be less than {n}', 498)
    elif lags <= 0:
        raise StataError('lags() must be greater than zero', 498)
    _gap_note(ip, d, touse)
    ac, _ = _ac_core(ip, d, s.x, touse, lags)
    ok = ~np.isnan(ac)
    df = int(ok.sum())
    stat = float(np.sum(np.where(ok, ac ** 2 / (n - np.arange(1, lags + 1)), 0))) * n * (n + 2)
    pv = float(sps.chi2.sf(stat, df))
    ip.txt('\nPortmanteau test for white noise\n' + '-' * 39 + '\n')
    ip.txt(' Portmanteau (Q) statistic = ')
    ip.res(f'{_f(stat, 10, 4)}\n')
    lab = f' Prob > chi2({df}) '
    ip.txt(' Prob > chi2(')
    ip.res(str(df))
    ip.txt(') ' + ' ' * max(0, 27 - len(lab)) + '= ')
    ip.res(f'{_f(pv, 10, 4)}\n')
    ip.set_r(scalars={'df': df, 'p': pv, 'stat': stat})


def _level_opt(ip, p):
    lv = p.opts.get('level', 1)
    if lv in (None, ''):
        return float(ip.globals.get('S_level', '95') or 95)
    return float(lv)


def _lvl_str(lv):
    return str(int(lv)) if lv == int(lv) else g_fmt(lv)


def _ac_graph(ip, p, lagsv, vals, lo, hi, ytitle, note):
    from .graphs import Figure, stata_color, apply_global_options, finish_graph, PALETTE
    from matplotlib.ticker import FuncFormatter
    fig = Figure(ip)
    ax = fig.ax
    from matplotlib.ticker import MaxNLocator
    ax.fill_between(lagsv, lo, hi, color=(0.86, 0.86, 0.86, 1.0), lw=0, zorder=1)
    c = stata_color(PALETTE[0])
    ok = ~np.isnan(vals)
    ax.vlines(lagsv[ok], 0, vals[ok], color=c, lw=1.2, zorder=2)
    ax.scatter(lagsv[ok], vals[ok], color=c, s=16, zorder=3)
    ax.axhline(0, color='#c8ccd0', lw=0.8, zorder=0)
    allv = np.concatenate([np.asarray(lo, float), np.asarray(hi, float), vals[ok], [0.0]])
    ymin, ymax = float(np.nanmin(allv)), float(np.nanmax(allv))
    loc = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
    ticks = loc.tick_values(ymin, ymax)
    ticks = ticks[(ticks >= ymin - (ticks[1] - ticks[0])) & (ticks <= ymax + (ticks[1] - ticks[0]))]
    ax.set_yticks(ticks)
    pad = 0.03 * (ticks[-1] - ticks[0])
    ax.set_ylim(min(ticks[0], ymin) - pad, max(ticks[-1], ymax) + pad)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:.2f}'.replace('-0.00', '0.00')))
    fig.set_default_titles(xtitle='Lag', ytitle=ytitle)
    fig.titles.setdefault('note', note)
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


def _gen_opt(p, d):
    if not p.opts.has('generate', 3):
        return None
    g = (p.opts.get('generate', 3) or '').split()
    if len(g) != 1:
        raise StataError('generate() should name one new variable', 198)
    if d.has(g[0]):
        raise StataError(f'variable {g[0]} already defined', 110)
    return g[0]


def _store_series(d, name, vals, label):
    v = np.full(d.n, np.nan)
    k = min(len(vals), d.n)
    v[:k] = vals[:k]
    d.add_var(name, v, 'double', fmt='%10.0g', label=label)


@command('ac')
def cmd_ac(ip, cmd, rest, by):
    p = parse_command(rest)
    nograph = p.opts.has('nograph', 4)
    d, s, touse, n = _ac_setup(ip, p)
    gen = _gen_opt(p, d)
    if nograph and not gen:
        raise StataError('generate() must be specified with nograph', 198)
    if n == 1:
        raise StataError('insufficient observations', 2001)
    lags = _lags_opt(p, -999)
    if lags == -999:
        lags = max(1, min(n // 2 - 2, 40))
    elif lags >= n:
        raise StataError(f'lags() too large; must be less than {n}', 498)
    elif lags <= 0:
        raise StataError('lags() must be greater than zero', 498)
    _gap_note(ip, d, touse)
    ac, pse = _ac_core(ip, d, s.x, touse, lags)
    if not nograph:
        lv = _level_opt(ip, p)
        z = sps.norm.ppf((100 + lv) / 200)
        lg = np.arange(1, lags + 1)
        ls = _lvl_str(lv)
        _ac_graph(ip, p, lg, ac, -z * pse, z * pse, f'Autocorrelations of {s.name}',
                  f"Bartlett's formula for MA(q) {ls}% confidence bands")
    if gen:
        _store_series(d, gen, ac, f'Autocorrelations of {s.name}')


@command('pac')
def cmd_pac(ip, cmd, rest, by):
    p = parse_command(rest)
    nograph = p.opts.has('nograph', 4)
    d, s, touse, n = _ac_setup(ip, p)
    gen = _gen_opt(p, d)
    if nograph and not gen:
        raise StataError('generate() must be specified with nograph', 198)
    if n < 6:
        raise StataError('number of observations must be greater than 5', 2001)
    lags = _lags_opt(p, -999)
    if lags == -999:
        lags = min(n // 2 - 2, 40)
    elif lags > n // 2 - 2:
        raise StataError(f'lags() too large; must be less than {n // 2 - 2}', 498)
    elif lags <= 0:
        raise StataError('lags() must be greater than zero', 498)
    _gap_note(ip, d, touse)
    pac = _pac_core(ip, d, s.x, touse, lags, yw=p.opts.has('yw'))
    if not nograph:
        lv = _level_opt(ip, p)
        u = sps.norm.ppf((100 + lv) / 200) / math.sqrt(n)
        lg = np.arange(1, lags + 1)
        ls = _lvl_str(lv)
        _ac_graph(ip, p, lg, pac, -u * np.ones(lags), u * np.ones(lags),
                  f'Partial autocorrelations of {s.name}', f'{ls}% Confidence bands [se = 1/sqrt(n)]')
    if gen:
        _store_series(d, gen, pac, f'Partial autocorrelations of {s.name}')


# ====================================================================== tsfilter
def _parse_newvar_eq(body):
    """'[type] newvar = rhs' -> (type, newvar, rhs)."""
    if '=' not in body:
        raise StataError('invalid syntax, missing = sign', 198)
    left, right = body.split('=', 1)
    lt = left.split()
    typ = 'float'
    if len(lt) == 2 and lt[0] in ('float', 'double'):
        typ, lt = lt[0], lt[1:]
    if len(lt) != 1:
        raise StataError('invalid syntax', 198)
    return typ, lt[0], right.strip()


def _hp(x, lam):
    from scipy.linalg import solveh_banded
    n = len(x)
    # A = I + lam*K'K, K the (n-2) x n second-difference matrix; lower banded storage
    main = np.full(n, 6.0)
    main[[0, -1]] = 1.0
    if n > 2:
        main[[1, -2]] = 5.0
    if n == 3:
        main[1] = 4.0
    off1 = np.full(n - 1, -4.0)
    off1[[0, -1]] = -2.0
    off2 = np.ones(n - 2)
    ab = np.zeros((3, n))
    ab[0] = 1 + lam * main
    ab[1, :n - 1] = lam * off1
    ab[2, :n - 2] = lam * off2
    return solveh_banded(ab, x, lower=True)


def _bk_weights(pl, ph, K, stationary):
    a, b = 2 * math.pi / ph, 2 * math.pi / pl
    j = np.arange(1, K + 1)
    w = np.empty(K + 1)
    w[0] = (b - a) / math.pi
    w[1:] = (np.sin(j * b) - np.sin(j * a)) / (math.pi * j)
    if not stationary:
        theta = -(w[0] + 2 * w[1:].sum()) / (2 * K + 1)
        w = w + theta
    return w


def _cf(x, pl, ph, drift):
    """Christiano-Fitzgerald asymmetric random-walk filter (cycle)."""
    T = len(x)
    if drift:
        x = x - (np.arange(T)) * (x[-1] - x[0]) / (T - 1)
    a, b = 2 * math.pi / ph, 2 * math.pi / pl
    j = np.arange(1, T + 1)
    B = np.empty(T + 1)
    B[0] = (b - a) / math.pi
    B[1:] = (np.sin(j * b) - np.sin(j * a)) / (math.pi * j)
    cs = np.cumsum(B)        # cs[k] = B0 + ... + Bk
    c = np.empty(T)
    for t in range(T):       # 0-based t
        nf = T - 1 - t       # number of future observations
        nb = t
        v = B[0] * x[t]
        if nf > 1:
            v += np.dot(B[1:nf], x[t + 1:T - 1])
        v += (-B[0] / 2 - (cs[max(nf - 1, 0)] - B[0])) * x[T - 1]
        if nb > 1:
            v += np.dot(B[1:nb], x[t - 1:0:-1])
        v += (-B[0] / 2 - (cs[max(nb - 1, 0)] - B[0])) * x[0]
        c[t] = v
    return c


def _bw(x, ph, n):
    """Butterworth high-pass filter in Pollock's finite-sample form (difference order = n):
    cycle = lam * Q (S_L + lam * Q'Q)^-1 Q'y, S_L the Toeplitz matrix of (1+L)^n (1+F)^n."""
    from scipy.linalg import solveh_banded
    T = len(x)
    lam = 1 / math.tan(math.pi / ph) ** (2 * n)
    c = np.array([(-1) ** j * math.comb(n, j) for j in range(n + 1)], float)
    m = T - n
    qy = np.zeros(m)
    for j in range(n + 1):
        qy += c[j] * x[j:j + m]
    ab = np.zeros((n + 1, m))
    for k in range(n + 1):
        ab[k, :m - k] = math.comb(2 * n, n + k) * (1 + lam * (-1) ** k)
    b = solveh_banded(ab, qy, lower=True)
    out = np.zeros(T)
    for j in range(n + 1):
        out[j:j + m] += c[j] * b
    return lam * out


def _num_opt(p, name, minlen=None):
    v = p.opts.get(name, minlen)
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        raise StataError(f'{name}() does not contain a number', 7)


@command('tsfilter')
def cmd_tsfilter(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    body = p.body.strip()
    parts = body.split(None, 1)
    if not parts:
        raise StataError('filter invalid; valid values are bk, bw, cf, or hp', 198)
    filt = parts[0]
    if filt not in ('hp', 'bk', 'cf', 'bw'):
        raise StataError(f'filter {filt} invalid; valid values are bk, bw, cf, or hp', 198)
    if filt == 'bw' and (p.opts.has('maorder', 2) or p.opts.has('difference', 1)):
        raise StataError('maorder() and difference() are not available in Stata Web', 198)
    if filt != 'hp' and p.opts.has('smooth', 1):
        raise StataError('smooth() option is invalid with this filter', 198)
    typ, newv, rhs = _parse_newvar_eq(parts[1] if len(parts) > 1 else '')
    if d.has(newv):
        raise StataError(f'variable {newv} already defined', 110)
    _tsinfo(d)
    s = Series(ip, d, rhs)
    touse = _touse(ip, d, p, [s])
    n = int(touse.sum())
    if n == 0:
        raise StataError('no observations', 2000)
    if n == 1:
        raise StataError('insufficient observations', 2001)
    if _gaps_report(ip, d, touse):
        raise StataError('sample may not contain gaps', 498)
    tname, ttyp = None, 'float'
    if p.opts.has('trend', 1):
        tt = (p.opts.get('trend', 1) or '').split()
        if len(tt) == 2 and tt[0] in ('float', 'double'):
            ttyp, tt = tt[0], tt[1:]
        if len(tt) != 1:
            raise StataError('trend() invalid', 198)
        tname = tt[0]
        if d.has(tname) or tname == newv:
            raise StataError(f'variable {tname} already defined', 110)
    unit = _unit(d)
    order = _sorted_index(d)
    idx = order[touse[order]]
    x = s.x[idx]
    cyc = np.full(d.n, np.nan)
    trd = np.full(d.n, np.nan)
    sc, mac, mats = {}, {}, {}
    if filt == 'hp':
        if p.opts.has('smooth', 1):
            lam = _num_opt(p, 'smooth', 1)
        else:
            lam = {'yearly': 6.25, 'monthly': 129600, 'weekly': 1600 * 12 ** 4, 'daily': 1600 * (365.0 / 4) ** 4,
                   'halfyearly': 100}.get(unit, 1600)
        if lam <= 0:
            raise StataError('smooth() must be greater than 0', 198)
        if n <= 2:
            raise StataError('insufficient observations for the specified sample', 498)
        tr = _hp(x, lam)
        cyc[idx] = x - tr
        trd[idx] = tr
        method = 'Hodrick-Prescott'
        sc = {'smooth': lam}
    elif filt == 'bw':
        ph = _num_opt(p, 'maxperiod', 3)
        if ph is None:
            ph = {'yearly': 8, 'monthly': 96, 'weekly': 416, 'daily': 2920, 'halfyearly': 16}.get(unit, 32)
        if ph <= 2:
            raise StataError('maxperiod() must be greater than 2', 198)
        order_ = _int_opt(p, 'order', 2, 2)
        if order_ < 1:
            raise StataError('order() must be greater than 0', 198)
        if n - order_ < 1:
            raise StataError('order of the filter is too large for the specified sample', 498)
        cv = _bw(x, ph, order_)
        cyc[idx] = cv
        trd[idx] = x - cv
        method = 'Butterworth'
        sc = {'order': order_, 'maxperiod': ph}
        mac_extra = {}
    else:
        pl = _num_opt(p, 'minperiod', 3)
        ph = _num_opt(p, 'maxperiod', 3)
        if pl is None:
            pl = {'yearly': 2, 'monthly': 18, 'weekly': 78, 'daily': 548, 'halfyearly': 3}.get(unit, 6)
        if ph is None:
            ph = {'yearly': 8, 'monthly': 96, 'weekly': 416, 'daily': 2920, 'halfyearly': 16}.get(unit, 32)
        if pl < 2:
            raise StataError('minperiod() must be greater than or equal to 2', 198)
        if pl >= ph:
            raise StataError('minperiod() must be less than maxperiod()', 198)
        stationary = p.opts.has('stationary', 4)
        drift = p.opts.has('drift', 1)
        if filt == 'bk':
            if drift:
                raise StataError('drift option is not allowed with the Baxter-King filter', 198)
            K = _int_opt(p, 'smaorder', 3, None)
            if K is None:
                K = {'yearly': 3, 'monthly': 36, 'weekly': 156, 'daily': 1095, 'halfyearly': 6}.get(unit, 12)
            if n < 2 * K + 1:
                raise StataError('insufficient number of observations for symmetric, fixed-length filter '
                                 f'with smaorder({K})', 198)
            w = _bk_weights(pl, ph, K, stationary)
            full = np.concatenate([w[:0:-1], w])
            cv = np.full(n, np.nan)
            for t in range(K, n - K):
                cv[t] = np.dot(full, x[t - K:t + K + 1][::-1])
            cyc[idx] = cv
            trd[idx] = x - cv
            method = 'Baxter-King'
            sc = {'smaorder': K, 'minperiod': pl, 'maxperiod': ph}
            mac_extra = {'stationary': 'yes' if stationary else 'no'}
            mats = {'filter': E.Matrix(w.reshape(-1, 1), [f'b{i}' for i in range(K + 1)], ['Weight'])}
        else:
            if p.opts.has('smaorder', 3) or stationary:
                raise StataError('tsfilter cf with smaorder() or stationary is not available in Stata Web yet', 199)
            cv = _cf(x, pl, ph, drift)
            cyc[idx] = cv
            trd[idx] = x - cv
            method = 'Christiano-Fitzgerald'
            sc = {'minperiod': pl, 'maxperiod': ph}
            mac_extra = {'drift': 'yes' if drift else 'no', 'symmetric': 'no', 'stationary': 'no'}
    d.add_var(newv, cyc, typ, label=f'{s.name} cyclical component from {filt} filter')
    if tname:
        d.add_var(tname, trd, ttyp, label=f'{s.name} trend component from {filt} filter')
    mac = {'varlist': s.name, 'filterlist': newv}
    if tname:
        mac['trendlist'] = tname
    mac['method'] = method
    if unit:
        mac['unit'] = unit
    if filt != 'hp':
        mac.update(mac_extra)
    ip.set_r(scalars=sc, macros=mac, matrices=mats or None)


# ====================================================================== tssmooth
def _f32(v):
    return float(np.float32(v))


def _exp_smooth(old, order, touse2, a, s0=None, s0samp=None, f32=False):
    """_ts_exp recursion. old/touse2 indexed in time order (gapless). Returns (new, info)."""
    n = len(old)
    okin = touse2 & ~np.isnan(old)
    if not okin.any():
        return np.full(n, np.nan), None
    firstin = int(np.flatnonzero(okin)[0])
    lastin = int(np.flatnonzero(okin)[-1])
    bcount = np.cumsum(okin)
    if s0 is not None:
        s01 = s0
        nps = None
    else:
        nps = s0samp if s0samp is not None else int(.5 * (lastin - firstin + 1))
        sel = (np.arange(n) >= firstin) & (bcount <= nps) & ~np.isnan(old)
        s01 = float(np.mean(old[sel]))
    new = np.full(n, np.nan)
    rnd = _f32 if f32 else (lambda z: z)
    new[firstin] = rnd(s01)
    for t in range(firstin + 1, n):
        if not touse2[t]:
            continue
        if not np.isnan(old[t - 1]):
            new[t] = rnd(a * old[t - 1] + (1 - a) * new[t - 1])
        else:
            new[t] = new[t - 1]
    err = np.where(touse2, old - new, np.nan)
    e2 = np.where(np.isnan(err), np.nan, (err ** 2).astype(np.float32).astype(float))
    ok = ~np.isnan(e2)
    N = int(ok.sum())
    rss = float(e2[ok].sum()) if N else math.nan
    rmse = math.sqrt(float(e2[ok].mean())) if N else math.nan
    return new, {'N': N, 'rss': rss, 'rmse': rmse, 's1_0': s01, 'N_pre': nps}


def _loc16(x):
    """A number as stored in a local macro (16 significant digits)."""
    return float(f'{x:.16g}')


def _locnum(x):
    """A number as stored by `local x = exp` and truncated by _ts_exp (bsubstr(..., 1, 14))."""
    s = f'{x:.16g}'
    if s.startswith('0.'):
        s = s[1:]
    return float(s[:14])


@command('tssmooth')
def cmd_tssmooth(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    body = p.body.strip()
    parts = body.split(None, 1)
    if not parts:
        raise StataError('invalid syntax', 198)
    sm = parts[0]
    kind = None
    if sm in ('ma', 'nl'):
        kind = sm
    else:
        for full in ('exponential', 'dexponential', 'hwinters', 'shwinters'):
            if full.startswith(sm):
                kind = full
                break
    if kind is None:
        raise StataError(f'{sm} is not a valid smoother', 198)
    if kind not in ('ma', 'exponential'):
        raise StataError(f'tssmooth {kind} is not available in Stata Web yet', 199)
    typ, newv, rhs = _parse_newvar_eq(parts[1] if len(parts) > 1 else '')
    tv, pv, _ = _tsinfo(d)
    replace = p.opts.has('replace', 3)
    if d.has(newv):
        if not replace:
            raise StataError(f'variable {newv} already defined', 110)
        d.drop_vars([newv])
    touse = ip.mark(p)
    Nobs = int(touse.sum())
    if Nobs == 0:
        raise StataError('no observations', 198)
    if pv:
        _onepanel(d, touse)
    expr = rhs
    myexp = '= ' + expr
    vals = ip.eval(expr, d)
    vals = np.asarray(vals, dtype=float) * np.ones(d.n)
    old = np.where(touse, vals, np.nan)
    order = _sorted_index(d)
    if kind == 'ma':
        if p.opts.has('weights', 2):
            raise StataError('tssmooth ma, weights() is not available in Stata Web yet; use window()', 199)
        if not p.opts.has('window', 1):
            raise StataError('either window() or weights() must be specified', 198)
        try:
            w = [int(float(z)) for z in (p.opts.get('window', 1) or '').split()]
        except ValueError:
            raise StataError(f"window({p.opts.get('window', 1)}) invalid", 198)
        if not 1 <= len(w) <= 3:
            raise StataError(f"window({p.opts.get('window', 1)}) invalid", 198)
        bt = w[0]
        a0 = w[1] if len(w) > 1 else 0
        ft = w[2] if len(w) > 2 else 0
        if a0 < 0 or a0 > 1:
            raise StataError('coefficient on x(t) specified in window() is neither 0 nor 1\n'
                             f"window({p.opts.get('window', 1)}) invalid", 198)
        lbl = f'{a0}*x(t)'
        for i in range(1, bt + 1):
            lbl = f'x(t-{i}) + ' + lbl
        for i in range(1, ft + 1):
            lbl += f' + x(t+{i})'
        terms = a0 + bt + ft
        lbl = f'(1/{terms})*[{lbl}]'
        ssum = np.where(np.isnan(old), 0.0, a0 * old)
        scale = np.where(np.isnan(old), 0.0, float(a0))
        for li in range(1, bt + 1):
            lv = ip._lag(d, old, li)
            ssum = ssum + np.where(np.isnan(lv), 0.0, lv)
            scale = scale + np.where(np.isnan(lv), 0.0, 1.0)
        for i in range(1, ft + 1):
            lv = ip._lag(d, old, -i)
            ssum = ssum + np.where(np.isnan(lv), 0.0, lv)
            scale = scale + np.where(np.isnan(lv), 0.0, 1.0)
        with np.errstate(invalid='ignore', divide='ignore'):
            res = np.where(scale != 0, ssum / np.where(scale == 0, 1, scale), np.nan)
        d.add_var(newv, res, typ, label=f"ma: x(t){myexp}: window({' '.join(str(z) for z in w)})")
        ip.txt('The smoother applied was\n')
        ip.res(_wrap5(f'{lbl}; x(t){myexp}'))
        ip.txt('Note: Missing values are given a weight of zero in the smoother.\n')
        sc = {'N': Nobs, 'w0': a0}
        for i in range(ft, 0, -1):
            sc[f'wlead{i}'] = 1
        for i in range(1, bt + 1):
            sc[f'wlag{i}'] = 1
        mac = {'exp': expr.strip(), 'timevar': tv}
        if pv:
            mac['panelvar'] = pv
        ip.set_r(scalars=sc, macros=mac)
        return
    # ---------------- exponential
    if p.opts.has('forecast', 1):
        raise StataError('tssmooth exponential, forecast() is not available in Stata Web yet', 199)
    parms = _num_opt(p, 'parms', 1)
    samp0 = _int_opt(p, 'samp0', 2, None)
    s0 = _num_opt(p, 's0')
    nodisp = p.opts.has('nodisplay', 4)
    if samp0 is not None and s0 is not None:
        raise StataError('specify samp0() or s0(), not both', 198)
    if parms is not None and not 0 < parms < 1:
        raise StataError('parms() invalid -- invalid numlist has elements outside of allowed range', 125)
    # time-ordered arrays
    oo = old[order]
    tu = touse[order]
    bc = np.cumsum(~np.isnan(oo) & tu)
    tu2 = tu & (bc > 0)
    f32 = typ != 'double'
    vlab = myexp
    if parms is not None:
        a = _locnum(parms)
        new, info = _exp_smooth(oo, order, tu2, a, s0, samp0, f32=f32)
        res = np.full(d.n, np.nan)
        res[order] = new
        d.add_var(newv, res, typ, label=f'exp parms({a:6.4f}) {vlab}')
        if not nodisp:
            ip.txt('\nexponential coefficient  = ')
            ip.res(f'{a:12.4f}\n')
            ip.txt('sum-of-squared residuals = ')
            ip.res(_gd(info['rss'], 12, 5) + '\n')
            ip.txt('root mean squared error  = ')
            ip.res(_gd(info['rmse'], 12, 5) + '\n')
        sc = {'alpha': a}
        if info['N_pre'] is not None:
            sc['N_pre'] = info['N_pre']
        sc.update({'s1_0': info['s1_0'], 'rmse': info['rmse'], 'rss': info['rss'], 'N': info['N']})
    else:
        if not nodisp:
            ip.txt('\ncomputing optimal exponential  coefficient (0,1)\n')

        def rss_at(a):
            return _exp_smooth(oo, order, tu2, _locnum(a), s0, samp0)[1]['rss']
        xL, yL = .0001, rss_at(.0001)
        xR, yR = .9999, rss_at(.9999)
        xM, yM = .5, rss_at(.5)
        delta = 1.0
        while abs(delta) > 1e-4:
            xn = _loc16(.5 * (xM + xR))
            r = rss_at(xn)
            if yM < r:
                xR, yR = xn, r
            else:
                xL, yL, xM, yM = xM, yM, xn, r
            xn = _loc16(.5 * (xL + xM))
            r = rss_at(xn)
            if yM < r:
                xL, yL = xn, r
            else:
                xR, yR, xM, yM = xM, yM, xn, r
            delta = xR - xL
        new, info = _exp_smooth(oo, order, tu2, _locnum(xM), s0, samp0)
        res = np.full(d.n, np.nan)
        res[order] = new
        d.add_var(newv, res, typ, label=f'parms({xM:6.4f}) {vlab}')
        if not nodisp:
            ip.txt('\noptimal exponential coefficient = ' + ' ')
            ip.res(f'{float(f"{xM:6.4f}"):12.4f}\n')
            ip.txt('sum-of-squared residuals        = ' + ' ')
            ip.res(_gd(info['rss'], 12, 8) + '\n')
            ip.txt('root mean squared error         = ' + ' ')
            ip.res(_gd(info['rmse'], 12, 8) + '\n')
        sc = {'alpha': xM, 'rmse': info['rmse'], 'rss': yM}
        if samp0 is not None:
            sc['N_pre'] = samp0
        sc.update({'s1_0': info['s1_0'], 'N': info['N']})
    mac = {'method': 'exponential', 'exp': expr.strip()}
    if pv:
        mac['panelvar'] = pv
    mac['timevar'] = tv
    ip.set_r(scalars=sc, macros=mac)


def _wrap5(text, width=79):
    """{p 5 5 5}text{p_end}: indent 5, wrap at the line width."""
    words = text.split(' ')
    lines, cur = [], ''
    for w in words:
        cand = (cur + ' ' + w) if cur else w
        if len(cand) + 5 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    lines.append(cur)
    return ''.join('     ' + ln + '\n' for ln in lines)
