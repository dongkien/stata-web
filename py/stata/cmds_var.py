"""Multivariate time series: var, varsoc, vargranger, varlmar, varstable, varnorm,
irf (set/create/table/graph/describe/drop), fcast (compute/graph), vecrank, vec.

Formulas and layouts follow the Stata 19 ado sources (var.ado, _qsur.ado, varsoc.ado,
vargranger.ado, varlmar.ado, varstable_w.ado, varnorm.ado, varirf_ctable.ado,
_varfcast_fcast.ado, _vecu.ado, vecrank.ado, vec.ado, _vecauxdisp.ado); numbers were matched
against Stata MP 19 output (webuse lutkepohl2, balance2, rdinc).

Stata keeps irf results in .irf files; here they live in the session (ip.var_irf), with the
same command syntax (irf set / irf create ..., set() / irf table / irf graph).
Asymptotic standard errors of IRF/OIRF/FEVD use the delta method (Lutkepohl), computed with a
numerical Jacobian of the functions with respect to e(b) and vech(e(Sigma)).
"""
import datetime
import os
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .errors import StataError
from .fmt import g_fmt, abbrev, comma_int
from .interp import command, alias
from .syntax import parse_command, split_top, parse_numlist

alias('varsoc', 'varso')
alias('vargranger', 'vargr', 'vargra', 'vargran', 'vargrang', 'vargrange')
alias('varstable', 'varstab', 'varstabl')


# ====================================================================== formatting helpers
def _g(x, w, d=None):
    """Stata %w.dg (d = maximum significant digits; one column kept for the sign)."""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return '.'
    s = g_fmt(x, w)
    if d is None or 'e' in s:
        return s
    digits = re.sub(r'[^0-9]', '', s).lstrip('0')
    if len(digits) <= d:
        return s
    ax = abs(float(x))
    if ax == 0:
        return '0'
    mag = int(math.floor(math.log10(ax)))
    dec = max(0, d - 1 - mag)
    t = f'{ax:.{dec}f}'
    if '.' in t:
        t = t.rstrip('0').rstrip('.')
    if t.startswith('0.'):
        t = t[1:]
    if len(t) > w - 1:
        return s
    return ('-' if x < 0 else '') + t


def _f(x, w, dec):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return f'{".":>{w}}'
    return f'{x:>{w}.{dec}f}'


_MON = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def tfmt(v, fmt):
    """Display a time value with its %t format (%tq, %tm, %ty, %th, %tw, %td) or %g."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '.'
    f = (fmt or '').lower()
    m = re.match(r'^%-?t([cdwmqhyb])', f)
    v = float(v)
    if not m:
        return g_fmt(v, 9)
    k = m.group(1)
    iv = int(math.floor(v + 1e-9))
    if k == 'q':
        return f'{1960 + iv // 4}q{iv % 4 + 1}'
    if k == 'm':
        return f'{1960 + iv // 12}m{iv % 12 + 1}'
    if k == 'h':
        return f'{1960 + iv // 2}h{iv % 2 + 1}'
    if k == 'w':
        return f'{1960 + iv // 52}w{iv % 52 + 1}'
    if k == 'y':
        return str(iv)
    if k in ('d', 'b'):
        dt = datetime.date(1960, 1, 1) + datetime.timedelta(days=iv)
        return f'{dt.day:02d}{_MON[dt.month - 1]}{dt.year}'
    return g_fmt(v, 9)


def _date_value(kind, lit):
    lit = lit.strip().lower()
    if kind == 'y':
        return float(int(lit))
    if kind in ('q', 'm', 'h', 'w'):
        m = re.match(r'^(-?\d+)\s*' + kind + r'\s*(\d+)$', lit)
        if not m:
            raise StataError(f't{kind}({lit}) invalid', 198)
        y, p = int(m.group(1)), int(m.group(2))
        per = {'q': 4, 'm': 12, 'h': 2, 'w': 52}[kind]
        return float((y - 1960) * per + p - 1)
    if kind == 'd':
        m = re.match(r'^(\d+)([a-z]+)(\d+)$', lit)
        if not m:
            raise StataError(f'td({lit}) invalid', 198)
        mon = _MON.index(m.group(2)[:3]) + 1
        dt = datetime.date(int(m.group(3)), mon, int(m.group(1)))
        return float((dt - datetime.date(1960, 1, 1)).days)
    raise StataError('invalid date literal', 198)


def _time_kind(d):
    tv = d.ts.get('time') if d.ts else None
    f = (d.formats.get(tv) or '').lower() if tv else ''
    m = re.match(r'^%-?t([cdwmqhyb])', f)
    return m.group(1) if m else 'g'


def date_literals(s, d=None):
    """Replace tq(1978q4)-style date literals and tin()/twithin() by numbers (the expression
    evaluator of the engine has no date literals)."""
    if not s:
        return s

    def rep(m):
        return repr(_date_value(m.group(1), m.group(2)))
    s = re.sub(r'\bt([qmhwyd])\(\s*([^()]*?)\s*\)', rep, s)

    def rep_tin(m):
        if d is not None:
            ensure_tsset(d)
        if d is None or not d.ts or not d.ts.get('time'):
            raise StataError('time variable not set', 111)
        tv = d.ts['time']
        k = _time_kind(d)
        a, b = [x.strip() for x in m.group(2).split(',')]
        va = _date_value(k, a) if a and k != 'g' else (float(a) if a else -1e300)
        vb = _date_value(k, b) if b and k != 'g' else (float(b) if b else 1e300)
        if m.group(1) == 'twithin':
            return f'({tv}>{va!r}&{tv}<{vb!r})'
        return f'inrange({tv},{va!r},{vb!r})'
    s = re.sub(r'\b(tin|twithin)\(\s*([^()]*?)\s*\)', rep_tin, s)
    return s


def _install_date_functions():
    def yq(c, a):
        return E._fn2(lambda y, q: (y - 1960) * 4 + q - 1)(c, a)

    def ym(c, a):
        return E._fn2(lambda y, q: (y - 1960) * 12 + q - 1)(c, a)

    def yh(c, a):
        return E._fn2(lambda y, q: (y - 1960) * 2 + q - 1)(c, a)
    for nm, fn in (('yq', yq), ('ym', ym), ('yh', yh)):
        E.FUNCS.setdefault(nm, fn)


_install_date_functions()


# ====================================================================== time-series variables
_TSV_RE = re.compile(r'^((?:[LlDdFfSs]\d*)+)\.(.+)$')


def _ops_parse(opstr):
    return [(o.upper(), int(k) if k else 1) for o, k in re.findall(r'([LlDdFfSs])(\d*)', opstr)]


def _op_canon(ops):
    """Stata canonical operator string: L2D, LD, D2, F ..."""
    nl = sum(k for o, k in ops if o == 'L')
    nf = sum(k for o, k in ops if o == 'F')
    nd = sum(k for o, k in ops if o == 'D')
    s_ops = [k for o, k in ops if o == 'S']
    if nl and nf:
        if nl >= nf:
            nl, nf = nl - nf, 0
        else:
            nf, nl = nf - nl, 0
    out = ''
    if nl:
        out += 'L' + (str(nl) if nl > 1 else '')
    if nf:
        out += 'F' + (str(nf) if nf > 1 else '')
    if nd:
        out += 'D' + (str(nd) if nd > 1 else '')
    for k in s_ops:
        out += 'S' + (str(k) if k > 1 else '')
    return out


def ts_name(ops, base):
    c = _op_canon(ops)
    return f'{c}.{base}' if c else base


def split_tsname(name):
    """'L2D.y' -> ('L2D', 'y'); 'y' -> ('', 'y')."""
    m = _TSV_RE.match(name)
    if m and re.match(r'^[A-Za-z_]', m.group(2)):
        return _op_canon(_ops_parse(m.group(1))), m.group(2)
    return '', name


def _apply_ops(ip, d, x, ops):
    for o, k in ops:
        if o == 'L':
            x = ip._lag(d, x, k)
        elif o == 'F':
            x = ip._lag(d, x, -k)
        elif o == 'D':
            for _ in range(k):
                x = x - ip._lag(d, x, 1)
        elif o == 'S':
            x = x - ip._lag(d, x, k)
    return x


def _dta_ts_chars(path):
    """_dta[_TStvar], _dta[_TSpanel], _dta[_TSdelta] from a .dta file (formats 117-119)."""
    import struct
    with open(path, 'rb') as fh:
        raw = fh.read()
    i = raw.find(b'<characteristics>')
    j = raw.find(b'</characteristics>')
    if i < 0 or j < 0:
        return {}
    bo = '<' if b'LSF' in raw[:200] else '>'
    rel = re.search(rb'<release>(\d+)</release>', raw[:200])
    release = int(rel.group(1)) if rel else 118
    nl = 129 if release >= 118 else 33
    seg = raw[i + len(b'<characteristics>'):j]
    pos, out = 0, {}
    while seg.startswith(b'<ch>', pos):
        ln = struct.unpack(bo + 'I', seg[pos + 4:pos + 8])[0]
        body = seg[pos + 8:pos + 8 + ln]
        vn = body[:nl].split(b'\0')[0].decode('utf-8', 'replace')
        cn = body[nl:2 * nl].split(b'\0')[0].decode('utf-8', 'replace')
        val = body[2 * nl:].split(b'\0')[0].decode('utf-8', 'replace')
        if vn == '_dta' and cn.startswith('_TS'):
            out[cn] = val
        pos += 8 + ln + len(b'</ch>')
    return out


def ensure_tsset(d):
    """Datasets saved after tsset carry _dta[_TStvar]; Stata treats them as tsset on use/webuse."""
    if d.ts and d.ts.get('time'):
        return
    import os
    fn = getattr(d, 'filename', '') or ''
    if not fn:
        return
    base = os.path.basename(fn)
    for cand in (fn, os.path.join('data', base), base, os.path.join('/examples/data', base)):
        try:
            if os.path.exists(cand):
                ch = _dta_ts_chars(cand)
                tv = ch.get('_TStvar')
                if tv and tv in d.cols:
                    pv = ch.get('_TSpanel') or None
                    if pv and pv not in d.cols:
                        pv = None
                    try:
                        delta = float(ch.get('_TSdelta') or 1)
                    except ValueError:
                        delta = 1.0
                    d.ts = {'panel': pv, 'time': tv, 'delta': delta}
                return
        except Exception:  # noqa: BLE001
            return


def _need_ts(d):
    ensure_tsset(d)
    if not d.ts or not d.ts.get('time'):
        raise StataError('time variable not set, use tsset varname ...', 111)
    return d.ts['time'], d.ts.get('panel'), float(d.ts.get('delta') or 1.0)


def ts_expand(ip, d, tokens):
    """Expand a ts varlist into [(name, ops, base)]; supports L(1/2).(x y), D.x, x-y, x*."""
    out = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        m = re.match(r'^((?:[LlDdFfSs](?:\d+|\([^)]*\))?)+)\.(.+)$', tok)
        if m:
            opspec, rest = m.group(1), m.group(2)
            if rest.startswith('(') and rest.endswith(')'):
                bases = d.expand_varlist(rest[1:-1].split())
            else:
                bases = d.expand_varlist([rest])
            # expand numlists inside operators: L(1/2)
            parts = re.findall(r'([LlDdFfSs])(\d+|\([^)]*\))?', opspec)
            combos = [[]]
            for o, k in parts:
                if k.startswith('('):
                    ks = [int(v) for v in parse_numlist(k[1:-1])]
                else:
                    ks = [int(k) if k else 1]
                combos = [c + [(o.upper(), kk)] for c in combos for kk in ks]
            for b in bases:
                for c in combos:
                    c2 = [(o, k) for o, k in c if k != 0]
                    out.append((ts_name(c2, b), c2, b))
        else:
            for b in d.expand_varlist([tok]):
                out.append((b, [], b))
    return out


def ts_values(ip, d, ops, base):
    x = d.cols[base].astype(float)
    if ops:
        _need_ts(d)
        x = _apply_ops(ip, d, x, ops)
    return x


def _eqname(name):
    return name.replace('.', '_')


def _gaps(d, mask):
    tv = d.cols[d.ts['time']]
    delta = float(d.ts.get('delta') or 1.0)
    t = np.sort(tv[mask])
    if len(t) < 2:
        return 0
    return int(np.sum(np.diff(t) > delta * 1.000001))


def _sample_line(ip, d, mask, fmt=None, right=None, indent=0):
    tv = d.ts['time']
    t = d.cols[tv][mask]
    fmt = fmt or d.formats.get(tv)
    s = f'{" " * indent}Sample: '
    ip.txt(s)
    ip.res(tfmt(t.min(), fmt))
    ip.txt(' thru ')
    ip.res(tfmt(t.max(), fmt))
    used = len(s) + len(tfmt(t.min(), fmt)) + 6 + len(tfmt(t.max(), fmt))
    if _gaps(d, mask) > 0:
        g = ', but with gaps' if _gaps(d, mask) > 1 else ', but with a gap'
        ip.txt(g)
        used += len(g)
    return used


def _mark(ip, d, p):
    """if/in sample with date literals."""
    m = np.ones(d.n, dtype=bool)
    if p.if_exp:
        v = E.eval_expr(date_literals(p.if_exp, d), E.Ctx(ip, d))
        if isinstance(v, np.ndarray):
            m &= (v != 0) & ~np.isnan(v)
        else:
            m &= bool(v != 0)
    if p.in_range:
        m &= ip.in_mask(p.in_range, d)
    return m


# ====================================================================== multivariate OLS core
class Sys:
    """Equation-by-equation OLS with common regressors (VAR / VECM short run, _qsur.ado)."""
    pass


def fit_system(Y, X, xnames, eqnames, has_cons, dfk=False, small=False, dfmodel=0, test_idx=None):
    T, K = Y.shape
    k = X.shape[1]
    XtX = X.T @ X
    try:
        XtXi = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtXi = np.linalg.pinv(XtX)
    if k:
        B = np.linalg.lstsq(X, Y, rcond=None)[0]
    else:
        B = np.zeros((0, Y.shape[1]))
    U = Y - X @ B
    s = Sys()
    s.T, s.K, s.k, s.B, s.U, s.XtXi = T, K, k, B, U, XtXi
    s.xnames, s.eqnames = list(xnames), list(eqnames)
    rss = np.sum(U ** 2, axis=0)
    s.rss = rss
    s.rmse = np.sqrt(rss / (T - k))
    if has_cons:
        tss = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
    else:
        tss = np.sum(Y ** 2, axis=0)
    s.r2 = 1 - rss / tss
    s.ll_eq = -0.5 * T * (1 + math.log(2 * math.pi) + np.log(rss / T))
    s.df_m = np.full(K, k - 1 if has_cons else k, dtype=float)
    s.k_eq = np.full(K, k, dtype=float)
    eqparm = float(k)
    s.tparms = float(k * K)
    if dfmodel > 0:
        eqparm = float(dfmodel)
        dfk = True
    s.eqparm = eqparm
    Sml = U.T @ U / T
    s.Sigma_ml = Sml
    s.detsig_ml = float(np.linalg.det(Sml))
    if dfk:
        S = Sml * T / (T - eqparm)
    else:
        S = Sml
    s.Sigma = S
    s.detsig = float(np.linalg.det(S))
    s.V = np.kron(S, XtXi)
    s.b = B.T.reshape(-1)
    s.names = [f'{eq}:{x}' for eq in eqnames for x in xnames]
    s.ll = -0.5 * T * (K * math.log(2 * math.pi) + math.log(s.detsig_ml) + K)
    s.ll_dfk = -0.5 * T * (K * math.log(2 * math.pi) + math.log(s.detsig) + K) if dfk else None
    s.dfk = dfk
    s.small = small
    s.df_r = T - k
    if test_idx is None:
        test_idx = [j for j, nm in enumerate(xnames) if nm != '_cons']
    s.chi2, s.F, s.p = np.zeros(K), np.zeros(K), np.zeros(K)
    for i in range(K):
        idx = [i * k + j for j in test_idx]
        if not idx:
            s.chi2[i] = s.F[i] = s.p[i] = np.nan
            continue
        bb = s.b[idx]
        VV = s.V[np.ix_(idx, idx)]
        W = float(bb @ np.linalg.pinv(VV) @ bb)
        q = np.linalg.matrix_rank(VV)
        s.chi2[i] = W
        if small:
            s.F[i] = W / q
            s.p[i] = sps.f.sf(s.F[i], s.df_m[i], s.df_r)
        else:
            s.p[i] = sps.chi2.sf(W, s.df_m[i])
    return s


# ====================================================================== coefficient table
def _row_label(op):
    if op in ('L', 'D', 'F', 'S'):
        return op + '1.'
    return op + '.'


def eq_coef_table(ip, eqs, names, b, V, stat='z', df_r=None, level=95, depvar='', special=None):
    """Multi-equation table with time-series operator groups as in Stata 19.
    eqs: list of (eqname, [indices]); special(i) -> 'normal' | 'omitted' | 'fixed'."""
    se = np.sqrt(np.maximum(np.diag(V), 0))
    alpha = (100 - level) / 200
    if stat == 't' and df_r is not None:
        crit = sps.t.ppf(1 - alpha, df_r)
    else:
        crit = sps.norm.ppf(1 - alpha)
    lab = '      t    P>|t|' if stat == 't' else '      z    P>|z|'
    tail = '     [95% conf. interval]' if level == 95 else f'     [{g_fmt(level, 9)}% conf. interval]'
    ip.txt('-' * 78 + '\n')
    ip.txt(f'{abbrev(depvar, 12):>12} | Coefficient  Std. err.{lab}{tail}\n')
    for e_i, (eq, idx) in enumerate(eqs):
        ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
        ip.res(f'{abbrev(eq, 12):<12}')
        ip.txt(' |\n')
        prev_group = None
        n = len(idx)
        for r, j in enumerate(idx):
            nm = names[j].split(':', 1)[1] if ':' in names[j] else names[j]
            op, base = split_tsname(nm)
            if op:
                if prev_group != base:
                    ip.txt(f'{abbrev(base, 12):>12} |\n')
                rowname = _row_label(op)
                prev_group = base
            else:
                rowname = abbrev(nm, 12)
                prev_group = None
            ip.txt(f'{rowname:>12} |')
            kind = special(j) if special else 'normal'
            bj, sj = b[j], se[j]
            if kind == 'omitted' or (sj == 0 and bj == 0 and kind == 'normal' and nm != '_cons'):
                ip.res(f'{"0":>11}')
                ip.txt('  (omitted)\n')
            elif kind == 'fixed' or sj == 0:
                ip.res(f'{g_fmt(bj, 9):>11}{".":>11}{".":>9}{".":>8}{".":>13}{".":>12}\n')
            else:
                z = bj / sj
                if stat == 't' and df_r is not None:
                    pv = 2 * sps.t.sf(abs(z), df_r)
                else:
                    pv = 2 * sps.norm.sf(abs(z))
                lo, hi = bj - crit * sj, bj + crit * sj
                ip.res(f'{g_fmt(bj, 9):>11}{g_fmt(sj, 9):>11}{z:9.2f}{pv:8.3f}{g_fmt(lo, 9):>13}'
                       f'{g_fmt(hi, 9):>12}\n')
            # blank line closing an operator group
            if op and r < n - 1:
                nm2 = names[idx[r + 1]].split(':', 1)[1] if ':' in names[idx[r + 1]] else names[idx[r + 1]]
                op2, base2 = split_tsname(nm2)
                if not (op2 and base2 == base):
                    ip.txt(f'{"":>12} |\n')
    ip.txt('-' * 78 + '\n')


def _right_header(ip, left, key, val, eq='= '):
    """left part, then key at column 49 and '=' at column 67."""
    if isinstance(left, tuple):
        (lt, lv) = left
        ip.txt(lt)
        ip.res(lv)
        used = len(lt) + len(lv)
    elif left is None:
        used = 0
    else:
        ip.txt(left)
        used = len(left)
    if key is None:
        ip.txt('\n')
        return
    ip.txt(' ' * max(1, 48 - used) + f'{key:<18}{eq}')
    ip.res(val + '\n')


# ====================================================================== var
def _parse_lags(p, default='1 2'):
    raw = p.opts.get('lags', 2)
    if raw is None:
        raw = default
    lags = sorted(set(int(v) for v in parse_numlist(raw)))
    if any(l < 1 for l in lags):
        raise StataError('lags() must contain positive integers', 125)
    return lags


def _var_setup(ip, p, d, toks, lags, exog_toks, cons, extra_exog=None):
    _need_ts(d)
    endog = ts_expand(ip, d, toks)
    if len(endog) < 1:
        raise StataError('varlist required', 100)
    mask = _mark(ip, d, p)
    Ycols = [ts_values(ip, d, ops, base) for _, ops, base in endog]
    xnames, Xcols = [], []
    for name, ops, base in endog:
        for l in lags:
            o2 = ops + [('L', l)]
            xnames.append(ts_name(o2, base))
            Xcols.append(ts_values(ip, d, o2, base))
    exog = ts_expand(ip, d, exog_toks) if exog_toks else []
    for name, ops, base in exog:
        xnames.append(name)
        Xcols.append(ts_values(ip, d, ops, base))
    for nm, vals in (extra_exog or []):
        xnames.append(nm)
        Xcols.append(vals)
    if cons:
        xnames.append('_cons')
        Xcols.append(np.ones(d.n))
    for c in Ycols + Xcols:
        mask &= ~np.isnan(c)
    return endog, exog, mask, Ycols, Xcols, xnames


def var_estimate(ip, d, p, toks, lags, exog_toks, cons, dfk, small, lutstats=False, extra_exog=None,
                 mask_override=None):
    endog, exog, mask, Ycols, Xcols, xnames = _var_setup(ip, p, d, toks, lags, exog_toks, cons, extra_exog)
    if mask_override is not None:
        mask &= mask_override
    T = int(mask.sum())
    if T <= 2:
        raise StataError(f'cannot fit a model with {max(lags) if lags else 0} lags on the current sample', 498)
    Y = np.column_stack([c[mask] for c in Ycols])
    X = np.column_stack([c[mask] for c in Xcols]) if Xcols else np.zeros((T, 0))
    eqnames = [_eqname(n) for n, _, _ in endog]
    s = fit_system(Y, X, xnames, eqnames, cons, dfk=dfk, small=small)
    s.endog = endog
    s.exog = exog
    s.extra_exog = list(extra_exog or [])
    s.lags = lags
    s.mask = mask
    s.cons = cons
    K = s.K
    mlag = max(lags) if lags else 0
    s.mlag = mlag
    s.fpe = ((T + s.eqparm) / (T - s.eqparm)) ** K * s.detsig_ml
    if not lutstats:
        s.aic = -2 * s.ll / T + 2 * s.tparms / T
        s.hqic = -2 * s.ll / T + 2 * math.log(math.log(T)) / T * s.tparms
        s.sbic = -2 * s.ll / T + math.log(T) / T * s.tparms
    else:
        arp = len(lags) * K * K
        s.aic = math.log(s.detsig_ml) + 2 * arp / T
        s.hqic = math.log(s.detsig_ml) + 2 * math.log(math.log(T)) / T * arp
        s.sbic = math.log(s.detsig_ml) + math.log(T) / T * arp
    s.lutstats = lutstats
    tv = d.cols[d.ts['time']]
    s.tmin, s.tmax = float(np.nanmin(tv[mask])), float(np.nanmax(tv[mask]))
    s.N_gaps = _gaps(d, mask)
    # e(G): (1/T) Z'Z with _cons and L1..Lmaxlag of endog (zeros for skipped lags)
    gcols, gnames = [], []
    if cons:
        gcols.append(np.ones(T))
        gnames.append('_cons')
    for l in range(1, mlag + 1):
        for name, ops, base in endog:
            if l in lags:
                gcols.append(ts_values(ip, d, ops + [('L', l)], base)[mask])
                gnames.append(ts_name(ops + [('L', l)], base))
            else:
                gcols.append(np.zeros(T))
                gnames.append('zero')
    if gcols:
        Z = np.column_stack(gcols)
        s.G = Z.T @ Z / T
        s.Gnames = gnames
    else:
        s.G, s.Gnames = None, []
    # e(bf): coefficients with zeros for skipped lags
    bf, bfn = [], []
    nex = len(exog)
    for i, eq in enumerate(eqnames):
        cnt = 0
        for name, ops, base in endog:
            for l in range(1, mlag + 1):
                if l in lags:
                    bf.append(s.B[cnt, i])
                    cnt += 1
                else:
                    bf.append(0.0)
                bfn.append(f'{eq}:L{l}.{name}')
        for j in range(nex):
            bf.append(s.B[cnt, i])
            bfn.append(f'{eq}:{exog[j][0]}')
            cnt += 1
        if cons:
            bf.append(s.B[cnt, i])
            bfn.append(f'{eq}:_cons')
    s.bf, s.bfnames = np.array(bf), bfn
    return s


def _companion(s):
    """A_1..A_p (K x K each, zeros for skipped lags) from the VAR fit."""
    K, p = s.K, s.mlag
    A = [np.zeros((K, K)) for _ in range(p)]
    for jv in range(K):
        for li, l in enumerate(s.lags):
            row = jv * len(s.lags) + li
            A[l - 1][:, jv] = s.B[row, :]
    return A


def _var_display(ip, d, est):
    s = est['_sys']
    ip.txt('\nVector autoregression\n\n')
    used = _sample_line(ip, d, s.mask)
    ip.txt(' ' * max(1, 48 - used) + f'{"Number of obs":<18}= ')
    ip.res(f'{comma_int(s.T):>10}\n')
    luts = '(lutstats)' if s.lutstats else ''
    left = ('Log likelihood =  ', f'{_g(s.ll, 9, 8):>9}')
    ip.txt(left[0])
    ip.res(left[1])
    if luts:
        ip.txt(' ' * (37 - 27) + luts)
        ip.txt(' ' * (48 - 37 - len(luts)) + f'{"AIC":<18}=  ')
    else:
        ip.txt(' ' * (48 - 27) + f'{"AIC":<18}=  ')
    ip.res(f'{_g(s.aic, 9, 8):>9}\n')
    for lab, val, key, kv in (('FPE', s.fpe, 'HQIC', s.hqic), ('Det(Sigma_ml)', s.detsig_ml, 'SBIC', s.sbic)):
        ip.txt(f'{lab:<15}=  ')
        ip.res(f'{_g(val, 9, 8):>9}')
        ip.txt(' ' * (48 - 27) + f'{key:<18}=  ')
        ip.res(f'{_g(kv, 9, 8):>9}\n')
    ip.txt('\n')
    _rmse_table(ip, s.eqnames, s.k_eq, s.rmse, s.r2, s.F if s.small else s.chi2, s.p, s.small)
    ip.txt('\n')
    names = est['names']
    k = s.k
    eqs = [(eq, list(range(i * k, (i + 1) * k))) for i, eq in enumerate(s.eqnames)]
    eq_coef_table(ip, eqs, names, est['b'], est['V'], stat='t' if s.small else 'z',
                  df_r=s.df_r if s.small else None, level=est.get('level', 95))
    if s.dfk:
        ip.txt('Note: Small-sample degrees-of-freedom adjustment applied when estimating\n'
               '      covariance matrix of residuals.\n')


def _rmse_table(ip, eqnames, kk, rmse, r2, stat, pv, small=False):
    if small:
        ip.txt('Equation           Parms      RMSE     R-sq        F       P > F\n')
    else:
        ip.txt('Equation           Parms      RMSE     R-sq      chi2     P>chi2\n')
    ip.txt('-' * 64 + '\n')
    for i, eq in enumerate(eqnames):
        ip.txt(f'{abbrev(eq, 16):<16} ')
        ip.res(f'{kk[i]:6.0f}{_g(rmse[i], 8, 7):>12}{r2[i]:>9.4f}{_g(stat[i], 9, 8):>11}{_f(pv[i], 9, 4)}\n')
    ip.txt('-' * 64 + '\n')


def _set_var_e(ip, d, s, cmdline, level):
    K = s.K
    sc = {}
    sc['N'] = s.T
    sc['df_eq'] = s.eqparm
    sc['k'] = s.tparms
    for i in range(K - 1):
        j = i + 1
        sc[f'obs_{j}'] = s.T
        sc[f'k_{j}'] = s.k_eq[i]
        sc[f'rmse_{j}'] = s.rmse[i]
        sc[f'r2_{j}'] = s.r2[i]
        sc[f'll_{j}'] = s.ll_eq[i]
        sc[f'df_m{j}'] = s.df_m[i]
        if s.small:
            sc[f'df_r{j}'] = s.df_r
    sc[f'obs_{K}'] = s.T
    if not s.small:
        sc[f'k_{K}'] = s.k_eq[K - 1]
        sc[f'rmse_{K}'] = s.rmse[K - 1]
    sc['rank'] = len(s.b)
    sc['sbic'] = s.sbic
    sc['hqic'] = s.hqic
    sc['aic'] = s.aic
    sc['fpe'] = s.fpe
    sc['mlag'] = s.mlag
    sc['tmax'] = s.tmax
    sc['tmin'] = s.tmin
    sc['N_gaps'] = s.N_gaps
    sc['k_dv'] = K
    sc['k_eq'] = K
    sc['detsig'] = s.detsig
    sc['detsig_ml'] = s.detsig_ml
    if s.dfk:
        sc['ll_dfk'] = s.ll_dfk
    sc['ll'] = s.ll
    if s.dfk:
        sc['df_m'] = s.k
    for i in range(K - 1, -1, -1):
        sc[f'p_{i + 1}'] = s.p[i]
        if s.small:
            sc[f'F_{i + 1}'] = s.F[i]
        else:
            sc[f'chi2_{i + 1}'] = s.chi2[i]
    if s.small:
        sc['df_r'] = s.df_r
        sc[f'df_r{K}'] = s.df_r
    sc[f'df_m{K}'] = s.df_m[K - 1]
    sc[f'll_{K}'] = s.ll_eq[K - 1]
    sc[f'r2_{K}'] = s.r2[K - 1]
    if s.small:
        sc[f'rmse_{K}'] = s.rmse[K - 1]
        sc[f'k_{K}'] = s.k_eq[K - 1]
    eqn = s.eqnames
    mac = {'vce': 'unadjusted', 'cmd': 'var', 'cmdline': cmdline, 'predict': 'var_p',
           'marginsdefault': ' '.join(f'predict(xb equation({e}))' for e in eqn),
           'marginsnotok': 'stdp Residuals', 'marginsok': 'xb default'}
    if s.small:
        mac['small'] = 'small'
    if s.exog:
        mac['exlags'] = ' '.join('0' for _ in s.exog)
        mac['exogvars'] = ' '.join(b for _, _, b in s.exog)
        mac['exog'] = ' '.join(n for n, _, _ in s.exog)
    mac['lags'] = ' '.join(str(l) for l in s.lags)
    mac['endog'] = ' '.join(n for n, _, _ in s.endog)
    mac['timevar'] = d.ts['time']
    mac['tsfmt'] = d.formats.get(d.ts['time'], '%9.0g')
    if s.dfk:
        mac['dfk'] = 'dfk'
    if s.lutstats:
        mac['lutstats'] = 'lutstats'
    if not s.cons:
        mac['nocons'] = 'nocons'
    mac['title'] = 'Vector autoregression'
    mac['eqnames'] = ' '.join(eqn) + ' '
    mac['depvar'] = ' '.join(n for n, _, _ in s.endog)
    mac['properties'] = 'b V'
    mats = {'bf': E.Matrix(s.bf.reshape(1, -1), ['y1'], s.bfnames)}
    if s.G is not None:
        mats['G'] = E.Matrix(s.G, s.Gnames, s.Gnames)
    endn = [n for n, _, _ in s.endog]
    mats['Sigma'] = E.Matrix(s.Sigma, endn, endn)
    if s.exog:
        mats['exlagsm'] = E.Matrix(np.zeros((1, len(s.exog))), ['r1'], [b for _, _, b in s.exog])
    est = {'names': s.names, 'b': s.b, 'V': s.V, 'colinfo': None, 'df_r': s.df_r if s.small else None,
           'depvar': ' '.join(endn), 'sample': s.mask, 'cmd': 'var', 'stat': 't' if s.small else 'z',
           'vce': 'unadjusted', 'scalars': sc, 'macros': mac, 'matrices': mats, 'nomargins': True,
           '_sys': s, 'level': level}
    _attach_predict(est, s)
    ip.set_estimation(est)
    # keep Stata's order: b, V, bf, G, Sigma
    return est


def _attach_predict(est, s):
    def predict_multi(ip_, pp, typ, tk):
        d = ip_.data
        if not tk:
            raise StataError('varlist required', 100)
        name = tk[0]
        eqopt = pp.opts.get('equation', 2)
        eqs = s.eqnames
        if eqopt:
            eqopt = eqopt.strip()
            if eqopt.startswith('#'):
                i = int(eqopt[1:]) - 1
            else:
                cand = [j for j, e in enumerate(eqs) if e == eqopt.replace('.', '_')]
                if not cand:
                    raise StataError(f'equation {eqopt} not found', 303)
                i = cand[0]
        else:
            i = 0
        kinds = [n for n in pp.opts.names() if not n.startswith('eq')]
        kind = kinds[0] if kinds else 'xb'
        k = s.k
        X = np.column_stack([_xcol(ip_, d, nm) for nm in s.xnames])
        bi = s.b[i * k:(i + 1) * k]
        xb = X @ bi
        if kind.startswith('r'):
            y = _xcol(ip_, d, s.endog[i][0])
            vals = y - xb
            lab = 'Residuals'
        elif kind == 'stdp':
            Vi = s.V[i * k:(i + 1) * k, i * k:(i + 1) * k]
            vals = np.sqrt(np.einsum('ij,jk,ik->i', X, Vi, X))
            lab = 'S.E. of the prediction'
        else:
            vals = xb
            lab = 'Linear prediction'
            if not kinds:
                ip_.txt('(option xb assumed; fitted values)\n')
        mask = ip_.mark(pp)
        vals = np.where(mask, vals, np.nan)
        d.add_var(name, vals, typ or 'float')
        d.varlab[name] = f'{lab}, {eqs[i]}' if kind not in ('xb',) or eqopt else lab
        nm = int(np.isnan(d.cols[name]).sum())
        if nm:
            ip_.txt(f'({nm} missing value{"s" if nm > 1 else ""} generated)\n')
    est['predict_multi'] = predict_multi


def _xcol(ip, d, nm):
    if nm == '_cons':
        return np.ones(d.n)
    op, base = split_tsname(nm)
    if op:
        return ts_values(ip, d, _ops_parse(op), d.resolve(base))
    return d.cols[d.resolve(nm)].astype(float)


@command('var')
def cmd_var(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    if not p.body.strip():
        est = ip.est
        if est is None or est.get('cmd') != 'var':
            raise StataError('last estimates not found', 301)
        _var_display(ip, d, est)
        return
    if p.opts.has('constraints', 5):
        raise StataError('constraints() not supported in this version of var', 198)
    toks = split_top(p.body)
    lags = _parse_lags(p)
    exog_raw = p.opts.get('exog', 2)
    exog_toks = split_top(exog_raw) if exog_raw else []
    cons = not p.opts.has('noconstant', 4)
    dfk = p.opts.has('dfk')
    small = p.opts.has('small', 2)
    lut = p.opts.has('lutstats', 3)
    level = float(p.opts.get('level', 1) or 95)
    s = var_estimate(ip, d, p, toks, lags, exog_toks, cons, dfk, small, lutstats=lut)
    cmdline = 'var ' + rest.strip()
    est = _set_var_e(ip, d, s, cmdline, level)
    if p.opts.has('nodisplay'):
        return
    _var_display(ip, d, est)


def _need_var(ip, what):
    est = ip.est
    if est is None or est.get('cmd') not in ('var',) or '_sys' not in est:
        raise StataError(f'{what} only works with estimates from var', 198)
    return est, est['_sys']


# ====================================================================== vargranger
@command('vargranger')
def cmd_vargranger(ip, cmd, rest, by):
    est, s = _need_var(ip, 'vargranger')
    K, k = s.K, s.k
    eqn = s.eqnames
    endn = [n for n, _, _ in s.endog]
    rows, rn = [], []
    b, V = est['b'], est['V']
    for i in range(K):
        allidx = []
        for jv in range(K):
            if jv == i:
                continue
            idx = [i * k + jv * len(s.lags) + li for li in range(len(s.lags))]
            allidx += idx
            rows.append(_wald(b, V, idx, s))
            rn.append((eqn[i], endn[jv]))
        rows.append(_wald(b, V, allidx, s))
        rn.append((eqn[i], 'ALL'))
    ip.txt('\n   Granger causality Wald tests\n')
    if not s.small:
        ip.txt('  +' + '-' * 66 + '+\n')
        ip.txt('  |          Equation           Excluded |   chi2     df Prob > chi2 |\n')
        ip.txt('  |' + '-' * 38 + '+' + '-' * 27 + '|\n')
    else:
        ip.txt('  +' + '-' * 72 + '+\n')
        ip.txt('  |          Equation           Excluded |     F      df    df_r  Prob > F |\n')
        ip.txt('  |' + '-' * 38 + '+' + '-' * 33 + '|\n')
    for r, ((eq, ex), st) in enumerate(zip(rn, rows)):
        if r > 0 and r % K == 0:
            if not s.small:
                ip.txt('  |' + '-' * 38 + '+' + '-' * 27 + '|\n')
            else:
                ip.txt('  |' + '-' * 38 + '+' + '-' * 33 + '|\n')
        ip.txt('  |' + f'{abbrev(eq, 17):>18}' + f'{abbrev(ex, 17):>19}' + ' |')
        if not s.small:
            ip.res(f'{_g(st[0], 7, 6):>8}{st[1]:>6.0f}{st[2]:>9.3f}')
            ip.txt('    |\n')
        else:
            ip.res(f'{_g(st[0], 7, 6):>8}{st[1]:>6.0f}{st[3]:>8.0f}{st[2]:>9.4f}')
            ip.txt('  |\n')
    if not s.small:
        ip.txt('  +' + '-' * 66 + '+\n')
        M = np.array([[st[0], st[1], st[2]] for st in rows])
        cn = ['chi2', 'df', 'p']
    else:
        ip.txt('  +' + '-' * 72 + '+\n')
        M = np.array([[st[0], st[1], st[3], st[2]] for st in rows])
        cn = ['F', 'df', 'df_r', 'p']
    ip.set_r(matrices={'gstats': E.Matrix(M, [f'{a}:{c}' for a, c in rn], cn)})


def _wald(b, V, idx, s):
    bb = b[idx]
    VV = V[np.ix_(idx, idx)]
    W = float(bb @ np.linalg.pinv(VV) @ bb)
    q = int(np.linalg.matrix_rank(VV))
    if s.small:
        F = W / q
        return (F, q, float(sps.f.sf(F, q, s.df_r)), s.df_r)
    return (W, q, float(sps.chi2.sf(W, q)), None)


# ====================================================================== varlmar
@command('varlmar')
def cmd_varlmar(ip, cmd, rest, by):
    p = parse_command(rest)
    est, s = _need_var(ip, 'varlmar')
    _lmar(ip, p, s)


def _lmar(ip, p, s):
    mlag = int(p.opts.get('mlag', 2) or 2)
    if mlag >= s.T - 1:
        raise StataError(f'mlag() invalid: insufficient observations to fit a model with {mlag} lags', 498)
    d = ip.data
    K = s.K
    # residuals on the estimation sample
    U = np.full((d.n, K), np.nan)
    U[s.mask] = s.U
    res = []
    from .syntax import Parsed
    for j in range(1, mlag + 1):
        extra = []
        for i in range(K):
            e = ip._lag(d, U[:, i], j)
            e = np.where(np.isnan(e) & s.mask, 0.0, e)
            extra.append((f'__lmres{i + 1}_{j}', e))
        pp = Parsed()
        endtoks = [n for n, _, _ in s.endog]
        extok = [n for n, _, _ in s.exog]
        aux = var_estimate(ip, d, pp, endtoks, s.lags, extok, s.cons, False, False,
                           extra_exog=list(getattr(s, 'extra_exog', None) or []) + extra, mask_override=s.mask)
        mdf = s.T - aux.eqparm - 0.5
        lm = mdf * math.log(s.detsig_ml / np.linalg.det(aux.Sigma))
        df = K * K
        res.append((j, lm, df, float(sps.chi2.sf(lm, df))))
    ip.txt('\n   Lagrange-multiplier test\n')
    ip.txt('  +--------------------------------------+\n')
    ip.txt('  | lag  |      chi2    df   Prob > chi2 |\n')
    ip.txt('  |------+-------------------------------|\n')
    for j, lm, df, pv in res:
        ip.txt(f'  |{j:>4.0f}  |')
        ip.res(f'{lm:>10.4f}  {df:>4.0f}  {pv:>10.5f}')
        ip.txt('   |\n')
    ip.txt('  +--------------------------------------+\n')
    ip.txt('   H0: no autocorrelation at lag order\n')
    ip.set_r(matrices={'lm': E.Matrix(np.array(res, float), [str(r[0]) for r in res], ['j', 'chi2', 'df', 'p'])})


# ====================================================================== varstable
def _stable_table(ip, A, K, mlag):  # noqa: C901
    dim = K * mlag
    Big = np.zeros((dim, dim))
    for i in range(mlag):
        Big[:K, i * K:(i + 1) * K] = A[i]
    if mlag > 1:
        Big[K:, :dim - K] = np.eye(dim - K)
    ev = np.linalg.eigvals(Big)
    mod = np.abs(ev)
    order = sorted(range(dim), key=lambda i: (-round(mod[i], 10), -ev[i].imag))
    ev = ev[order]
    mod = mod[order]
    ip.txt('\n   Eigenvalue stability condition\n')
    ip.txt('  +----------------------------------------+\n')
    ip.txt('  |        Eigenvalue        |   Modulus   |\n')
    ip.txt('  |--------------------------+-------------|\n')
    for e, m in zip(ev, mod):
        re_ = f'{_g(e.real, 10, 7):>11} '
        if abs(e.imag) > 1e-10 * max(1.0, abs(e.real)):
            sign = '-' if e.imag < 0 else '+'
            c_el = f'{sign}{_g(abs(e.imag), 10, 7):>10}i'
        else:
            c_el = ''
        ip.txt('  |')
        ip.res(re_ + f'{c_el:<14}')
        ip.txt('|')
        ip.res(f'  {_g(m, 8, 7):>8}   ')
        ip.txt('|\n')
    ip.txt('  +----------------------------------------+\n')
    return ev, mod


@command('varstable')
def cmd_varstable(ip, cmd, rest, by):
    p = parse_command(rest)
    est, s = _need_var(ip, 'varstable')
    A = _companion(s)
    ev, mod = _stable_table(ip, A, s.K, s.mlag)
    if np.all(mod < 1):
        ip.txt('   All the eigenvalues lie inside the unit circle.\n   VAR satisfies stability condition.\n')
    else:
        ip.txt('   At least one eigenvalue is at least 1.0.\n   VAR does not satisfy stability condition.\n')
    cn = [f'c{i + 1}' for i in range(len(ev))]
    ip.set_r(matrices={'Modulus': E.Matrix(mod.reshape(1, -1), ['r1'], cn),
                       'Im': E.Matrix(ev.imag.reshape(1, -1), ['r1'], cn),
                       'Re': E.Matrix(ev.real.reshape(1, -1), ['r1'], cn)})
    if p.opts.has('graph', 3):
        _roots_graph(ip, p, ev, mod)


def _roots_graph(ip, p, ev, mod, title='Roots of the companion matrix'):
    from .graphs import Figure, stata_color, apply_global_options, finish_graph
    fig = Figure(ip, figsize=(5.8, 5.4))
    ax = fig.ax
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color=stata_color('gray'), lw=1.0)
    ax.scatter(ev.real, ev.imag, color=stata_color('stc1'), s=22, zorder=3)
    ax.set_aspect('equal')
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    if p.opts.has('dlabel', 2):
        for e, m in zip(ev, mod):
            ax.annotate(f'{_g(m, 8, 3)}', (e.real, e.imag), fontsize=7, xytext=(3, 3), textcoords='offset points')
    fig.set_default_titles(title=title, xtitle='Real', ytitle='Imaginary')
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


# ====================================================================== varnorm
@command('varnorm')
def cmd_varnorm(ip, cmd, rest, by):
    p = parse_command(rest)
    est, s = _need_var(ip, 'varnorm')
    _norm(ip, p, s)


def _norm(ip, p, s):
    show = [x for x in ('jbera', 'skewness', 'kurtosis') if p.opts.has(x, 1)]
    if not show:
        show = ['jbera', 'skewness', 'kurtosis']
    T, K = s.T, s.K
    P = np.linalg.cholesky(s.Sigma)
    W = s.U @ np.linalg.inv(P).T
    b1 = np.mean(W ** 3, axis=0)
    b2 = np.mean(W ** 4, axis=0) - 3
    b1c = T / 6 * b1 ** 2
    b2c = T / 24 * b2 ** 2
    jb = b1c + b2c
    lam1, lam2 = float(b1c.sum()), float(b2c.sum())
    lam3 = lam1 + lam2
    eqn = s.eqnames + ['ALL']
    JB = np.column_stack([np.append(jb, lam3), np.append(np.full(K, 2.0), 2 * K),
                          np.append(sps.chi2.sf(jb, 2), sps.chi2.sf(lam3, 2 * K))])
    SK = np.column_stack([np.append(b1, np.nan), np.append(b1c, lam1), np.append(np.ones(K), K),
                          np.append(sps.chi2.sf(b1c, 1), sps.chi2.sf(lam1, K))])
    KU = np.column_stack([np.append(b2 + 3, np.nan), np.append(b2c, lam2), np.append(np.ones(K), K),
                          np.append(sps.chi2.sf(b2c, 1), sps.chi2.sf(lam2, K))])

    def table(title, head, M, first):
        ip.txt(f'\n   {title} test\n')
        ip.txt('  +' + '-' * 56 + '+\n')
        ip.txt(f'  |           Equation | {head:>8}   chi2   df  Prob > chi2 |\n')
        ip.txt('  |--------------------+-----------------------------------|\n')
        for i, eq in enumerate(eqn):
            ip.txt(f'  |{abbrev(eq, 19):>19} |')
            if first:
                c1 = ' ' * 10
                vals = M[i, 0], M[i, 1], M[i, 2]
            else:
                c1 = f'{_g(M[i, 0], 7, 6):>8}  ' if not np.isnan(M[i, 0]) else ' ' * 10
                vals = M[i, 1], M[i, 2], M[i, 3]
            ip.res(f'{c1}{vals[0]:>7.3f}{vals[1]:>4.0f}{vals[2]:>11.5f}')
            ip.txt('   |\n')
        ip.txt('  +' + '-' * 56 + '+\n')
    if 'jbera' in show:
        table('Jarque-Bera', '', JB, True)
    if 'skewness' in show:
        table('Skewness', 'Skewness', SK, False)
    if 'kurtosis' in show:
        table('Kurtosis', 'Kurtosis', KU, False)
    if s.dfk:
        ip.txt('   dfk estimator used in computations\n')
    mats = {'kurtosis': E.Matrix(KU, eqn, ['kurtosis', 'chi2', 'df', 'p']),
            'skewness': E.Matrix(SK, eqn, ['skewness', 'chi2', 'df', 'p'])}
    if 'jbera' in show:
        mats['jb'] = E.Matrix(JB, eqn, ['Jarque-Bera', 'df', 'p'])
    ip.set_r(macros={'dfk': 'dfk'} if s.dfk else {}, matrices=mats)


# ====================================================================== varsoc
@command('varsoc')
def cmd_varsoc(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body) if p.body.strip() else []
    est = ip.est
    from_est = not toks and est is not None and est.get('cmd') == 'var' and '_sys' in est
    mask_extra = None
    if from_est:
        s0 = est['_sys']
        toks = [n for n, _, _ in s0.endog]
        exog_toks = [n for n, _, _ in s0.exog]
        cons = s0.cons
        lut = s0.lutstats
        maxlag = int(p.opts.get('maxlag', 1)) if p.opts.get('maxlag', 1) else s0.mlag
        if not p.if_exp and not p.in_range:
            mask_extra = s0.mask.copy()
    else:
        if not toks:
            raise StataError('either specify a varlist or the estimates() from var or svar', 198)
        exog_raw = p.opts.get('exog', 2)
        exog_toks = split_top(exog_raw) if exog_raw else []
        cons = not p.opts.has('noconstant', 4)
        lut = p.opts.has('lutstats', 3)
        maxlag = int(p.opts.get('maxlag', 1) or 4)
    if maxlag < 2:
        raise StataError('maxlag() must be at least 2', 198)
    from .syntax import Parsed
    pp = p
    if from_est:
        pp = Parsed()
        pp.if_exp, pp.in_range = p.if_exp, p.in_range
    if mask_extra is not None:
        # varsoc after var uses e(sample) as the starting sample
        full = var_estimate(ip, d, pp, toks, list(range(1, maxlag + 1)), exog_toks, cons, False, False, lut,
                            mask_override=mask_extra)
    else:
        full = var_estimate(ip, d, pp, toks, list(range(1, maxlag + 1)), exog_toks, cons, False, False, lut)
    m = full.mask
    rows = []
    blag = 1 if (not cons and not exog_toks) else 0
    llt = np.nan
    for i in range(blag, maxlag):
        if i == 0:
            sfit = _zero_lag_fit(ip, d, toks, exog_toks, cons, m, lut)
        else:
            sfit = var_estimate(ip, d, pp, toks, list(range(1, i + 1)), exog_toks, cons, False, False, lut,
                                mask_override=m)
        if i > 0:
            df = sfit.K ** 2
            lr = 2 * (sfit.ll - llt)
            pv = float(sps.chi2.sf(lr, df)) if lr > 0 else np.nan
        else:
            lr = df = pv = None
        llt = sfit.ll
        rows.append([i, sfit.ll, lr, df, pv, sfit.fpe, sfit.aic, sfit.hqic, sfit.sbic])
    lr = 2 * (full.ll - llt)
    df = full.K ** 2
    pv = float(sps.chi2.sf(lr, df)) if lr > 0 else np.nan
    rows.append([maxlag, full.ll, lr, df, pv, full.fpe, full.aic, full.hqic, full.sbic])
    R = len(rows)
    size = 0.05
    lrs = R - 1 if (rows[-1][4] is not None and rows[-1][4] <= size) else -1
    best = {5: R - 1, 6: R - 1, 7: R - 1, 8: R - 1}
    for i in range(R - 2, -1, -1):
        if lrs < 0 and rows[i][4] is not None and not np.isnan(rows[i][4]) and rows[i][4] <= size:
            lrs = i
        for c in (5, 6, 7, 8):
            if rows[i][c] < rows[best[c]][c]:
                best[c] = i
    ip.txt('\n')
    ip.txt("Lutkepohl's lag-order selection criteria\n" if lut else 'Lag-order selection criteria\n')
    ip.txt('\n')
    used = _sample_line(ip, d, m, indent=3)
    nstr = comma_int(full.T)
    ip.txt(' ' * max(1, 78 - len('Number of obs = ' + nstr) - used) + 'Number of obs = ')
    ip.res(nstr + '\n')
    ip.txt('  +' + '-' * 75 + '+\n')
    ip.txt('  | Lag |    LL      LR      df    p     FPE       AIC      HQIC      SBIC    |\n')
    ip.txt('  |-----+' + '-' * 69 + '|\n')
    for r, row in enumerate(rows):
        i, ll, lr_, df_, pv_, fpe, aic, hq, sb = row
        ip.txt(f'  |{i:>4.0f} |')
        line = f'{_g(ll, 8, 7):>9}'
        if lr_ is None:
            line += ' ' * 20
        else:
            line += f'{_g(lr_, 7, 6):>8}' + ('*' if r == lrs else ' ') + f'{df_:>4.0f} ' + _f(pv_, 6, 3)
        line += f'{_g(fpe, 8, 7):>8}' + ('*' if r == best[5] else ' ')
        line += f'{_g(aic, 8, 7):>9}' + ('*' if r == best[6] else ' ')
        line += f'{_g(hq, 8, 7):>9}' + ('*' if r == best[7] else ' ')
        line += f'{_g(sb, 8, 7):>9}' + ('*' if r == best[8] else ' ') + ' '
        ip.res(line)
        ip.txt('|\n')
    ip.txt('  +' + '-' * 75 + '+\n')
    ip.txt('   * optimal lag\n')
    endstr = ' '.join(toks)
    exstr = ' '.join(exog_toks) + ('  _cons' if cons else '')
    ip.txt('   Endogenous: ')
    ip.res(endstr + '\n')
    ip.txt('    Exogenous: ')
    ip.res(exstr.strip() if not exog_toks else exstr)
    ip.txt('\n')
    M = np.array([[np.nan if v is None else v for v in row] for row in rows], float)
    BMISS = np.nan
    for r in range(R):
        if rows[r][2] is None:
            M[r, 2:5] = BMISS
    rn = [f'r{i + 1}' for i in range(R - 1)] + ['r1']
    macs = {}
    if lut:
        macs['lutstats'] = 'lutstats'
    if exstr.strip():
        macs['exog'] = exstr.strip()
    macs['endog'] = endstr
    if not cons:
        macs['constant'] = 'noconstant'
    ip.set_r(scalars={'N_gaps': full.N_gaps, 'mlag': maxlag, 'N': full.T, 'tmax': full.tmax, 'tmin': full.tmin},
             macros=macs,
             matrices={'stats': E.Matrix(M, rn, ['lag', 'LL', 'LR', 'df', 'p', 'FPE', 'AIC', 'HQIC', 'SBIC'])})


def _zero_lag_fit(ip, d, toks, exog_toks, cons, mask, lut):
    from .syntax import Parsed
    pp = Parsed()
    s = var_estimate(ip, d, pp, toks, [], exog_toks, cons, False, False, lut, mask_override=mask)
    return s


# ====================================================================== IRF machinery
def _A_from_b(s, b):
    K, p, k = s.K, s.mlag, s.k
    A = [np.zeros((K, K)) for _ in range(p)]
    nl = len(s.lags)
    for i in range(K):
        for jv in range(K):
            for li, l in enumerate(s.lags):
                A[l - 1][i, jv] = b[i * k + jv * nl + li]
    return A


def _phi(A, K, H):
    p = len(A)
    Phi = [np.eye(K)]
    for i in range(1, H + 1):
        M = np.zeros((K, K))
        for j in range(1, min(i, p) + 1):
            M += Phi[i - j] @ A[j - 1]
        Phi.append(M)
    return Phi


def _irf_all(A, Sigma, K, H):
    """dict stat -> array (H+1, K(resp), K(imp))."""
    Phi = _phi(A, K, H)
    P = np.linalg.cholesky(Sigma)
    irf = np.array(Phi)
    oirf = np.array([F @ P for F in Phi])
    cirf = np.cumsum(irf, axis=0)
    coirf = np.cumsum(oirf, axis=0)
    # fevd at step h: share of the h-step forecast error variance (Theta_0..Theta_{h-1})
    fevd = np.zeros_like(oirf)
    sq = np.cumsum(oirf ** 2, axis=0)   # sq[h] = sum_{i<=h}
    for h in range(1, H + 1):
        tot = sq[h - 1].sum(axis=1, keepdims=True)
        fevd[h] = sq[h - 1] / tot
    return {'irf': irf, 'oirf': oirf, 'cirf': cirf, 'coirf': coirf, 'fevd': fevd}


def _vech(S):
    K = S.shape[0]
    return np.array([S[i, j] for j in range(K) for i in range(j, K)])


def _unvech(v, K):
    S = np.zeros((K, K))
    c = 0
    for j in range(K):
        for i in range(j, K):
            S[i, j] = S[j, i] = v[c]
            c += 1
    return S


def _duplication_plus(K):
    n = K * (K + 1) // 2
    D = np.zeros((K * K, n))
    c = 0
    for j in range(K):
        for i in range(j, K):
            D[j * K + i, c] = 1
            D[i * K + j, c] = 1
            c += 1
    return np.linalg.pinv(D)


def irf_compute(s, H, level=95):
    K = s.K
    b0 = s.b.copy()
    S0 = s.Sigma.copy()
    res0 = _irf_all(_A_from_b(s, b0), S0, K, H)
    # covariance of b: e(V); of vech(Sigma): 2 D+ (S x S) D+' / T
    Vb = s.V
    Dp = _duplication_plus(K)
    Vs = 2 * Dp @ np.kron(S0, S0) @ Dp.T / s.T
    # only lag coefficients matter for the IRF
    lagidx = [i * s.k + j for i in range(K) for j in range(K * len(s.lags))]
    v0 = _vech(S0)
    stats = list(res0.keys())
    flat0 = np.concatenate([res0[k].ravel() for k in stats])
    npar = len(lagidx) + len(v0)
    J = np.zeros((len(flat0), npar))
    for c in range(npar):
        if c < len(lagidx):
            j = lagidx[c]
            h = 1e-6 * max(1.0, abs(b0[j]))
            bp, bm = b0.copy(), b0.copy()
            bp[j] += h
            bm[j] -= h
            fp = _irf_all(_A_from_b(s, bp), S0, K, H)
            fm = _irf_all(_A_from_b(s, bm), S0, K, H)
        else:
            j = c - len(lagidx)
            h = 1e-6 * max(abs(v0[j]), 1e-8) if v0[j] != 0 else 1e-10
            vp, vm = v0.copy(), v0.copy()
            vp[j] += h
            vm[j] -= h
            fp = _irf_all(_A_from_b(s, b0), _unvech(vp, K), K, H)
            fm = _irf_all(_A_from_b(s, b0), _unvech(vm, K), K, H)
        J[:, c] = (np.concatenate([fp[k].ravel() for k in stats]) -
                   np.concatenate([fm[k].ravel() for k in stats])) / (2 * h)
    Vall = np.zeros((npar, npar))
    na = len(lagidx)
    Vall[:na, :na] = Vb[np.ix_(lagidx, lagidx)]
    Vall[na:, na:] = Vs
    # simple irf does not depend on Sigma; cirf likewise
    var = np.einsum('ij,jk,ik->i', J, Vall, J)
    se = np.sqrt(np.maximum(var, 0))
    out = {}
    pos = 0
    for k in stats:
        n = res0[k].size
        out[k] = res0[k]
        out['std' + k] = se[pos:pos + n].reshape(res0[k].shape)
        pos += n
    return out


def _irf_state(ip):
    st = getattr(ip, 'var_irf', None)
    if st is None:
        st = {'active': None, 'files': {}}
        ip.var_irf = st
    return st


def _irf_touch(ip):
    st = _irf_state(ip)
    now = datetime.datetime.now()
    st.setdefault('dated', {})[st['active']] = f'{now.day} {now.strftime("%b %Y %H:%M")}'
    try:
        _irf_write(ip, st['active'])
    except Exception:
        pass


_IRF_LABELS = {
    'irfname': 'Names of IRF results', 'impulse': 'Impulse variable', 'response': 'Response variable',
    'step': 'Step', 'irf': 'Impulse–response function', 'cirf': 'Cumulative IRF',
    'oirf': 'Orthogonalized IRF', 'coirf': 'Cumulative orthogonalized IRF', 'sirf': 'Structural IRF',
    'dm': 'Dynamic multipliers', 'cdm': 'Cumulative dynamic multipliers',
    'fevd': 'Fraction of MSE due to impulse', 'sfevd': 'Structural fraction of MSE due to impulse',
    'mse': 'SE of forecast of response variable',
}
_IRF_VAR_STATS = ['irf', 'cirf', 'oirf', 'coirf', 'sirf', 'dm', 'cdm', 'stdirf', 'stdcirf', 'stdoirf',
                  'stdcoirf', 'stdsirf', 'stddm', 'stdcdm', 'fevd', 'sfevd', 'mse', 'stdfevd', 'stdsfevd']


def _irf_write(ip, fn):
    """Write the active irf file as the Stata dataset that `use file.irf' reads: for dsge,
    irfname impulse response step irf stdirf (one row per irfname/impulse/response/step);
    for var/vec, the full set of statistics (rows by step, response, impulse)."""
    from .data import Data, write_dta
    if not fn:
        return
    st = _irf_state(ip)
    f = st['files'].get(fn, {})
    rows = []          # (irfname, impulse, response, step, {stat: value})
    is_dsge = all(r['model'] in ('dsge', 'dsgenl') for r in f.values()) and bool(f)
    for nm, r in f.items():
        order = r['order']
        res = r['res']
        if r['model'] in ('dsge', 'dsgenl'):
            imps = sorted(r.get('impulses') or order)
            for im in imps:
                ii = order.index(im)
                for rs in sorted(order):
                    jj = order.index(rs)
                    for h in range(r['step'] + 1):
                        rows.append((nm, im, rs, h, {k: float(res[k][h, jj, ii]) for k in ('irf', 'stdirf') if k in res}))
        else:
            for h in range(r['step'] + 1):
                for rs in order:
                    jj = order.index(rs)
                    for im in order:
                        ii = order.index(im)
                        vals = {}
                        for k in _IRF_VAR_STATS:
                            if k in res:
                                vals[k] = float(res[k][h, jj, ii])
                        rows.append((nm, im, rs, h, vals))
    d = Data()
    n = len(rows)
    d.set_obs(n)
    w = lambda i: max([1] + [len(t[i]) for t in rows])
    if is_dsge:
        d.add_var('irfname', [t[0] for t in rows], f'str{w(0)}', fmt='%9s', label=_IRF_LABELS['irfname'])
        d.add_var('impulse', [t[1] for t in rows], f'str{w(1)}', fmt='%9s', label=_IRF_LABELS['impulse'])
        d.add_var('response', [t[2] for t in rows], f'str{w(2)}', fmt='%9s', label=_IRF_LABELS['response'])
        d.add_var('step', np.array([t[3] for t in rows], float), 'float', label='Step')
        for k in ('irf', 'stdirf'):
            d.add_var(k, np.array([t[4].get(k, np.nan) for t in rows], float), 'double', fmt='%10.0g',
                      label=_IRF_LABELS.get(k, 'Standard error of ' + k[3:]))
    else:
        d.add_var('irfname', [t[0] for t in rows], 'str15', fmt='%15s', label=_IRF_LABELS['irfname'])
        d.add_var('step', np.array([t[3] for t in rows], float), 'int', fmt='%10.0g', label='Step')
        for k in _IRF_VAR_STATS:
            lab = _IRF_LABELS.get(k) or ('Standard error of ' + k[3:])
            d.add_var(k, np.array([t[4].get(k, np.nan) for t in rows], float), 'double', fmt='%10.0g', label=lab)
        d.add_var('response', [t[2] for t in rows], f'str{w(2)}', fmt='%9s', label=_IRF_LABELS['response'])
        d.add_var('impulse', [t[1] for t in rows], f'str{w(1)}', fmt='%9s', label=_IRF_LABELS['impulse'])
    path = ip.path(fn)
    dd = os.path.dirname(path)
    if dd:
        os.makedirs(dd, exist_ok=True)
    write_dta(d, path)


def _irf_fname(raw):
    f = raw.strip().strip('"')
    if not f.lower().endswith('.irf'):
        f += '.irf'
    return f


def _irf_set(ip, raw):
    st = _irf_state(ip)
    parts = raw.split(',')
    fn = _irf_fname(parts[0])
    repl = len(parts) > 1 and 'replace' in parts[1]
    if fn not in st['files'] or repl:
        st['files'][fn] = {}
        ip.txt(f'(file {fn} created)\n')
        st['active'] = fn
        _irf_touch(ip)
    st['active'] = fn
    ip.txt(f'(file {fn} now active)\n')


@command('irf')
def cmd_irf(ip, cmd, rest, by):
    rest = rest.strip()
    sub = rest.split(None, 1)[0] if rest else ''
    body = rest[len(sub):]
    st = _irf_state(ip)
    if not sub:
        ip.txt(f'(file {st["active"]} now active)\n' if st['active'] else 'no irf file active\n')
        return
    if sub == 'set':
        p = parse_command(body)
        if p.opts.has('clear'):
            st['active'] = None
            ip.txt('irf file has been cleared\n')
            return
        if not p.body.strip():
            if st['active']:
                ip.txt(f'(file {st["active"]} now active)\n')
            else:
                ip.txt('no irf file active\n')
            return
        _irf_set(ip, p.body + (', replace' if p.opts.has('replace') else ''))
        return
    if sub in ('create', 'cr', 'cre', 'crea', 'creat'):
        return _irf_create(ip, body)
    if sub in ('table', 'tab', 'tabl', 'ctable'):
        return _irf_table(ip, body)
    if sub in ('graph', 'gr', 'gra', 'grap', 'cgraph', 'ograph'):
        return _irf_graph(ip, body)
    if sub in ('describe', 'd', 'de', 'des', 'desc', 'descr', 'descri', 'describ'):
        if not st['active']:
            raise StataError('no irf file active', 198)
        f = st['files'][st['active']]
        dated = st.get('dated', {}).get(st['active'], '')
        ip.txt(f'Contains irf results from {st["active"]}' + (f' (dated {dated})' if dated else '') + '\n\n')
        ip.txt('       irfname | model    endogenous variables and order (*)\n')
        ip.txt('-' * 15 + '+' + '-' * 63 + '\n')
        for nm, r in f.items():
            ip.txt(f'{nm:>14} | ')
            ip.res(f'{r["model"]:<9}{" ".join(r["order"])}\n')
        ip.txt('-' * 79 + '\n')
        ip.txt('  (*) order is relevant only when model is var\n')
        ip.set_r(macros={'irfnames': ' '.join(f.keys())})
        return
    if sub == 'drop':
        if not st['active']:
            raise StataError('no irf file active', 198)
        f = st['files'][st['active']]
        for nm in body.split(',')[0].split():
            if nm not in f:
                raise StataError(f'irfname {nm} not found in {st["active"]}', 498)
            del f[nm]
            ip.txt(f'({nm} dropped)\n')
        _irf_touch(ip)
        ip.txt(f'(file {st["active"]} updated)\n')
        return
    if sub == 'rename':
        f = st['files'][st['active']]
        a, b = body.split()[:2]
        f[b] = f.pop(a)
        ip.txt(f'({a} renamed {b})\n')
        return
    raise StataError(f'irf {sub}: subcommand not supported', 198)


def _irf_create(ip, body):
    p = parse_command(body)
    name = p.body.strip()
    if not name:
        raise StataError('irf name required', 198)
    est = ip.est
    hook = est.get('irf_hook') if est is not None else None   # dsge / dsgenl (cmds_dsge)
    if hook is None and (est is None or est.get('cmd') not in ('var', 'vec')):
        raise StataError('irf create can only be used after var or svar', 198)
    st = _irf_state(ip)
    setraw = p.opts.get('set')
    if setraw:
        _irf_set(ip, setraw)
    if not st['active']:
        raise StataError('no irf file active\nspecify set() option or use irf set command', 198)
    f = st['files'][st['active']]
    if p.opts.has('replace'):
        if name in f:
            del f[name]
        else:
            ip.txt(f'(irfname {name} not found in {st["active"]})\n')
    if name in f:
        raise StataError(f'irfname {name} is already in {st["active"]}', 498)
    step = int(p.opts.get('step', 2) or 8)
    level = float(p.opts.get('level', 1) or 95)
    order = p.opts.get('order', 1)
    imps = None
    if hook is not None:
        r, endn, model, imps = hook(step, level)
    elif est.get('cmd') == 'var':
        s = est['_sys']
        endn = [n for n, _, _ in s.endog]
        if order:
            o = order.split()
            perm = [endn.index(v) for v in o]
            s = _permute_sys(s, perm)
            endn = [endn[i] for i in perm]
        r = irf_compute(s, step, level)
        model = 'var'
    else:
        r, endn = _vec_irf(est, step)
        model = 'vec'
    f[name] = {'res': r, 'order': endn, 'step': step, 'model': model, 'level': level, 'impulses': imps}
    _irf_touch(ip)
    ip.txt(f'(file {st["active"]} updated)\n')


def _permute_sys(s, perm):
    """Reorder the endogenous variables of a VAR fit (Cholesky order)."""
    import copy
    K, k, nl = s.K, s.k, len(s.lags)
    t = copy.copy(s)
    idxmap = []
    for ni, i in enumerate(perm):
        rows = []
        for nj, j in enumerate(perm):
            for li in range(nl):
                rows.append(i * k + j * nl + li)
        rows += [i * k + c for c in range(K * nl, k)]
        idxmap += rows
    t.b = s.b[idxmap]
    t.V = s.V[np.ix_(idxmap, idxmap)]
    t.Sigma = s.Sigma[np.ix_(perm, perm)]
    t.endog = [s.endog[i] for i in perm]
    t.eqnames = [s.eqnames[i] for i in perm]
    return t


_STATNAMES = ['irf', 'oirf', 'sirf', 'cirf', 'coirf', 'csirf', 'fevd', 'sfevd', 'dm', 'cdm']


def _irf_table(ip, body):
    p = parse_command(body)
    st = _irf_state(ip)
    if not st['active']:
        raise StataError('no irf file active', 198)
    f = st['files'][st['active']]
    stats = p.body.split()
    irfn = p.opts.get('irf', 2)
    names = irfn.split() if irfn else list(f.keys())
    for nm in names:
        if nm not in f:
            raise StataError(f'irfname {nm} not found', 498)
    noci = p.opts.has('noci')
    stderr = p.opts.has('stderror', 3)
    stepmax = p.opts.get('step', 2)
    level = 95.0       # Stata's irf table applies c(level); see varirf_ctable.ado
    z = sps.norm.ppf(level / 100 + (100 - level) / 200)
    imp_opt = p.opts.get('impulse', 1)
    resp_opt = p.opts.get('response', 1)
    title = None
    if len(names) == 1:
        title = f'Results from {names[0]}'
    elif len(names) == 2:
        title = f'Results from {names[0]} and {names[1]}'
    else:
        title = 'Results from ' + ', '.join(names[:-1]) + ', and ' + names[-1]
    if p.opts.get('title', 2):
        title = p.opts.get('title', 2).strip('"')
    # columns: list of (k_u, header, values(H+1))
    blocks = []
    triples = []
    for nm in names:
        r = f[nm]
        if not stats:
            stl = ['irf'] if r['model'] in ('dsge', 'dsgenl') else ['irf', 'oirf', 'sirf', 'fevd', 'sfevd']
        else:
            stl = stats
        order = r['order']
        imps = imp_opt.split() if imp_opt else (r.get('impulses') or order)
        resps = resp_opt.split() if resp_opt else order
        for im in imps:
            if im not in order or (r.get('impulses') is not None and im not in r['impulses']):
                raise StataError(f'{im} is not a valid impulse', 498)
            for rs in resps:
                if rs not in order:
                    raise StataError(f'{rs} is not a valid response', 498)
                key = (nm, im, rs)
                if key not in triples:
                    triples.append(key)
                ku = triples.index(key) + 1
                ii, jj = order.index(im), order.index(rs)
                ci = not noci and r['model'] in ('var', 'dsge', 'dsgenl')
                for sname in stl:
                    if sname not in _STATNAMES:
                        raise StataError(f'{sname} invalid statistic', 198)
                    if r['model'] == 'dsge' and sname not in r['res']:
                        raise StataError(f'statistic {sname} not available after dsge', 198)
                    if r['model'] == 'dsgenl' and sname not in r['res']:
                        raise StataError(f'{sname} not valid', 198)
                    if sname in r['res']:
                        v = r['res'][sname][:, jj, ii]
                        sd = r['res']['std' + sname][:, jj, ii] if ('std' + sname) in r['res'] else \
                            np.full(len(v), np.nan)
                    else:
                        v = np.full(r['step'] + 1, np.nan)
                        sd = np.full(r['step'] + 1, np.nan)
                    blk = [(ku, sname, v)]
                    if ci:
                        blk += [(ku, 'Lower', v - z * sd), (ku, 'Upper', v + z * sd)]
                    if stderr:
                        blk += [(ku, 'S.E.', sd)]
                    blocks.append(blk)
    H = max(f[nm]['step'] for nm in names)
    if stepmax:
        H = min(H, int(stepmax))
    ip.txt('\n' + title + '\n')
    lstepc, lcol, linesize = 10, 12, ip.linesize if ip.linesize else 80
    b = 0
    while b < len(blocks):
        tb = [blocks[b]]
        cpos = lstepc + len(blocks[b]) * lcol
        b += 1
        while b < len(blocks) and cpos - lcol + (1 + len(blocks[b])) * lcol <= linesize:
            tb.append(blocks[b])
            cpos += len(blocks[b]) * lcol
            b += 1
        _irf_print_table(ip, tb, H)
    if not noci and any(f[nm]['model'] in ('var', 'dsge', 'dsgenl') for nm in names):
        ip.txt(f'{g_fmt(level, 9)}% lower and upper bounds reported.\n')
    for i, (nm, im, rs) in enumerate(triples):
        line = f'({i + 1}) irfname = {nm}, impulse = {im}, and response = {rs}.'
        ip.txt(_wrap(line, 79, 4) + '\n')


def _wrap(text, width, indent):
    words = text.split(' ')
    lines, cur = [], ''
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = ' ' * indent + w
        else:
            cur = (cur + ' ' + w) if cur else w
    lines.append(cur)
    return '\n'.join(lines)


def _irf_print_table(ip, tb, H):
    cols = [c for blk in tb for c in blk]
    ends = set()
    pos = 0
    for blk in tb:
        pos += len(blk)
        ends.add(pos - 1)
    tline = '-' * 9 + '-'
    tline2 = '-' * 9 + '+'
    hd1 = ' ' * 9 + '|'
    hd2 = '    Step |'
    cpos = 10
    for ci, (ku, head, _) in enumerate(cols):
        endblock = ci in ends
        if endblock:
            tline += '-' * 11
            tline2 += '-' * 11
        else:
            tline += '-' * 12
            tline2 += '-' * 12
        lab = f'({ku})'
        hd1p = cpos + (lcol_half(len(str(ku))))
        hd1 = hd1.ljust(hd1p - 1) + lab
        if endblock:
            hd1 = hd1.ljust(cpos + 12 - 1)
        hd2p = cpos + 12 - len(head) - 2
        hd2 = hd2.ljust(hd2p - 1) + head
        if endblock:
            hd2 = hd2.ljust(cpos + 12 - 1)
        cpos += 12
    ip.txt('\n' + tline + '\n' + hd1 + '\n' + hd2 + '\n' + tline2 + '\n')
    for s in range(H + 1):
        ip.txt(f'{s:>8} |')
        line = ''
        cp = 10
        for ku, head, vals in cols:
            v = vals[s] if s < len(vals) else np.nan
            sv = _g(v, 8, 6) if not (isinstance(v, float) and math.isnan(v)) else '.'
            stind = 2 + cp
            line = line.ljust(stind - 1 - 10) + f'{sv:>8}'
            cp += 12
        ip.res(line + '\n')
    ip.txt(tline.replace('+', '-') + '\n')


def lcol_half(lk):
    return int((12 - lk) / 2) + 2


def _irf_graph(ip, body):
    from .graphs import Figure, stata_color, apply_global_options, finish_graph
    p = parse_command(body)
    st = _irf_state(ip)
    if not st['active']:
        raise StataError('no irf file active', 198)
    f = st['files'][st['active']]
    stats = p.body.split() or ['irf']
    irfn = p.opts.get('irf', 2)
    names = irfn.split() if irfn else list(f.keys())
    imp_opt = p.opts.get('impulse', 1)
    resp_opt = p.opts.get('response', 1)
    noci = p.opts.has('noci')
    z = sps.norm.ppf(0.975)
    panels = []
    for nm in names:
        r = f[nm]
        order = r['order']
        imps = imp_opt.split() if imp_opt else (r.get('impulses') or order)
        resps = resp_opt.split() if resp_opt else order
        for im in imps:
            for rs in resps:
                panels.append((nm, im, rs))
    panels.sort(key=lambda t: (t[0], t[1], t[2]))
    n = len(panels)
    ncols = 1 if n == 1 else (2 if n <= 4 else 3)
    nrows = int(math.ceil(n / ncols))
    fig = Figure(ip, nrows, ncols, figsize=(7.5 if n > 1 else 6.5, 2.0 + 1.6 * nrows if n > 1 else 4.8),
                 share=True)
    labels = {'irf': 'IRF', 'oirf': 'Orthogonalized IRF', 'cirf': 'Cumulative IRF',
              'coirf': 'Cumulative orthogonalized IRF', 'fevd': 'Fraction of MSE due to impulse',
              'sirf': 'Structural IRF', 'sfevd': 'Structural FEVD'}
    colors = ['stc1', 'stc2', 'stc3']
    handles = {}
    for ax_i, (nm, im, rs) in enumerate(panels):
        ax = fig.axes[ax_i]
        r = f[nm]
        ii, jj = r['order'].index(im), r['order'].index(rs)
        steps = np.arange(r['step'] + 1)
        for si, sname in enumerate(stats):
            v = r['res'][sname][:, jj, ii]
            col = stata_color(colors[si % 3])
            if not noci and r['model'] in ('var', 'dsge', 'dsgenl') and ('std' + sname) in r['res']:
                sd = r['res']['std' + sname][:, jj, ii]
                h = ax.fill_between(steps, v - z * sd, v + z * sd, color=(0.85, 0.85, 0.85), lw=0)
                handles.setdefault('95% CI' if len(stats) == 1 else f'95% CI for {sname}', h)
            ln, = ax.plot(steps, v, color=col, lw=1.2)
            handles.setdefault(labels.get(sname, sname), ln)
        ax.set_title(f'{nm}, {im}, {rs}', fontsize=8.5, fontweight='normal', backgroundcolor='#eaeaea')
    for ax in fig.axes[n:]:
        ax.set_visible(False)
    hl = list(handles.items())
    H_in = fig.fig.get_figheight()
    fig.fig.legend([h for _, h in hl], [k for k, _ in hl], loc='lower center', ncol=len(hl), frameon=False,
                   fontsize=9, bbox_to_anchor=(0.5, 0.28 / H_in))
    fig.fig.text(0.02, 0.06 / H_in, 'Graphs by irfname, impulse variable, and response variable', fontsize=7.5)
    fig.bottom_extra = 0.95 / H_in
    fig.fig.supxlabel('Step', fontsize=10, y=0.75 / H_in)
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


# ====================================================================== fcast
@command('fcast')
def cmd_fcast(ip, cmd, rest, by):
    rest = rest.strip()
    sub = rest.split(None, 1)[0] if rest else ''
    body = rest[len(sub):]
    if sub in ('compute', 'c', 'co', 'com', 'comp', 'compu', 'comput'):
        return _fcast_compute(ip, body)
    if sub in ('graph', 'gr', 'gra', 'grap'):
        return _fcast_graph(ip, body)
    raise StataError(f'fcast {sub} not supported', 198)


def _fcast_compute(ip, body):
    p = parse_command(body)
    prefix = p.body.strip()
    est = ip.est
    if est is None or est.get('cmd') not in ('var', 'vec'):
        raise StataError('fcast compute requires var or vec estimates', 301)
    d = ip.data
    tv, panel, delta = _need_ts(d)
    steps = int(p.opts.get('step', 2) or 1)
    level = float(p.opts.get('level', 1) or 95)
    nose = p.opts.has('nose')
    if p.opts.has('dynamic', 1):
        raise StataError('dynamic() not supported in this version of fcast compute', 198)
    if est.get('cmd') == 'vec':
        return _vec_fcast(ip, est, prefix, steps, level, p)
    s = est['_sys']
    mask = s.mask
    tvals = d.cols[tv]
    idx = np.flatnonzero(mask)
    lastob = int(idx.max())
    tlast = tvals[lastob]
    # append observations if needed (tsappend)
    need = lastob + steps + 1 - d.n
    if need > 0:
        old = d.n
        d.set_obs(old + need)
        tmax = np.nanmax(tvals)
        newt = tmax + delta * np.arange(1, need + 1)
        col = d.cols[tv].copy()
        col[old:] = newt
        d.cols[tv] = col
        tvals = d.cols[tv]
    targets = [tlast + delta * h for h in range(1, steps + 1)]
    rows = []
    for t in targets:
        w = np.flatnonzero(tvals == t)
        if len(w) == 0:
            raise StataError('time gap in forecast horizon', 498)
        rows.append(int(w[0]))
    K = s.K
    endn = [n for n, _, _ in s.endog]
    # history for the recursion: y values by time
    hist = {}
    for jv, (nm, ops, base) in enumerate(s.endog):
        hist[jv] = ts_values(ip, d, ops, base)

    def yval(jv, t):
        w = np.flatnonzero(tvals == t)
        if len(w) == 0:
            return np.nan
        return hist[jv][w[0]]
    fc = np.zeros((steps, K))
    k = s.k
    nl = len(s.lags)
    exog_vals = [ts_values(ip, d, ops, base) for _, ops, base in s.exog]
    for h in range(steps):
        t = targets[h]
        for i in range(K):
            v = 0.0
            for jv in range(K):
                for li, l in enumerate(s.lags):
                    tt = t - l * delta
                    hh = int(round((tt - tlast) / delta))
                    yv = fc[hh - 1, jv] if hh >= 1 else yval(jv, tt)
                    v += s.b[i * k + jv * nl + li] * yv
            c = K * nl
            for ex in exog_vals:
                v += s.b[i * k + c] * ex[rows[h]]
                c += 1
            if s.cons:
                v += s.b[i * k + c]
            fc[h, i] = v
    newnames = []
    fmt_t = d.formats.get(tv)
    dyn = tfmt(targets[0], fmt_t)
    for i, eq in enumerate(s.eqnames):
        nm = prefix + eq
        if nm in d.cols:
            if p.opts.has('replace'):
                d.drop_vars([nm])
            else:
                raise StataError(f'variable {nm} already defined', 110)
        vals = np.full(d.n, np.nan)
        vals[lastob] = hist[i][lastob]
        for h in range(steps):
            vals[rows[h]] = fc[h, i]
        d.add_var(nm, vals, 'double', fmt='%10.0g')
        d.varlab[nm] = f'{nm}, dyn({dyn})'
        newnames.append(nm)
    if s.exog and not nose:
        ip.txt('asymptotic standard error not available with exogenous variables\n')
        nose = True
    if nose:
        return
    se = _var_fcast_se(ip, d, s, steps)
    zc = abs(sps.norm.ppf((1 - level / 100) / 2))
    lv = g_fmt(level, 9)
    for i, eq in enumerate(s.eqnames):
        nm = prefix + eq
        for suf, f in (('_lb', -1), ('_ub', 1), ('_se', 0)):
            vals = np.full(d.n, np.nan)
            for h in range(steps):
                vals[rows[h]] = fc[h, i] + f * zc * se[h, i] if f else se[h, i]
            vn = nm + suf
            if vn in d.cols:
                d.drop_vars([vn])
            d.add_var(vn, vals, 'double', fmt='%10.0g')
            d.varlab[vn] = (f'{lv}% LB for {nm}' if suf == '_lb' else f'{lv}% UB for {nm}' if suf == '_ub'
                            else f'SE for {nm}')
    ip.var_fcast = {'prefix': prefix, 'names': [prefix + e for e in s.eqnames], 'level': level,
                    'rows': rows, 'lastob': lastob, 'observed': endn}


def _var_fcast_se(ip, d, s, steps):
    """MSE with parameter uncertainty (Lutkepohl 1993, 3.5.2; _varfcast_fcast.ado)."""
    K, p = s.K, s.mlag
    cons = s.cons
    A = _A_from_b(s, s.b)
    Phi = _phi(A, K, steps)
    nu = np.array([s.b[i * s.k + s.k - 1] for i in range(K)]) if cons else None
    dim = K * p + (1 if cons else 0)
    B = np.zeros((dim, dim))
    off = 1 if cons else 0
    if cons:
        B[0, 0] = 1
        B[1:K + 1, 0] = nu
    for l in range(p):
        B[off:off + K, off + l * K:off + (l + 1) * K] = A[l]
    if p > 1:
        B[off + K:, off:off + K * (p - 1)] = np.eye(K * (p - 1))
    # Z_t rows: (1, y_{t-1}', ..., y_{t-p}')
    T = s.T
    zc = []
    if cons:
        zc.append(np.ones(d.n))
    zero = []
    for l in range(1, p + 1):
        for nm, ops, base in s.endog:
            zc.append(ts_values(ip, d, ops + [('L', l)], base))
            zero.append(l not in s.lags)
    Z = np.column_stack(zc)[s.mask]
    # e(G) of var.ado has zero columns for skipped lags; Z_t in _varfstd keeps the actual lags
    Zg = Z.copy()
    Zg[:, [off + i for i, z_ in enumerate(zero) if z_]] = 0.0
    G = Zg.T @ Zg / T
    # generalized inverse: zero rows/cols for skipped lags
    nz = np.abs(np.diag(G)) > 0
    Ginv = np.zeros_like(G)
    Ginv[np.ix_(nz, nz)] = np.linalg.inv(G[np.ix_(nz, nz)])
    V2 = np.kron(Ginv, s.Sigma) / T
    Bt = [np.eye(dim)]
    for i in range(1, steps):
        Bt.append(Bt[-1] @ B.T)
    out = np.zeros((steps, K))
    for h in range(1, steps + 1):
        sig = np.zeros((K, K))
        for i in range(h):
            sig += Phi[i] @ s.Sigma @ Phi[i].T
        # Q_t = sum_i kron(z_t B'^(h-1-i), Phi_i), stacked over t
        W = np.array([Z @ Bt[h - 1 - i] for i in range(h)])          # (h, T, dim)
        Ph = np.array(Phi[:h])                                        # (h, K, K)
        Q = np.einsum('itm,iab->tamb', W, Ph).reshape(Z.shape[0], K, dim * K)
        Om = np.einsum('tij,jk,tlk->il', Q, V2, Q) / T
        out[h - 1] = np.sqrt(np.diag(sig + Om))
    return out


def _fcast_graph(ip, body):
    from .graphs import Figure, stata_color, apply_global_options, finish_graph
    p = parse_command(body)
    d = ip.data
    names = d.expand_varlist(p.body.split())
    fc = getattr(ip, 'var_fcast', None)
    tv = d.ts['time']
    n = len(names)
    ncols = 1 if n == 1 else 2
    nrows = int(math.ceil(n / ncols))
    fig = Figure(ip, nrows, ncols, figsize=(7.0 if n > 1 else 6.0, 4.6 if nrows == 1 else 2.4 * nrows + 1))
    noci = p.opts.has('noci')
    observed = p.opts.has('observed', 3)
    t = d.cols[tv]
    fmt_t = d.formats.get(tv)
    for i, nm in enumerate(names):
        ax = fig.axes[i]
        v = d.cols[nm]
        ok = ~np.isnan(v)
        order = np.argsort(t[ok])
        h_ci = None
        if not noci and (nm + '_lb') in d.cols:
            lb, ub = d.cols[nm + '_lb'], d.cols[nm + '_ub']
            ok2 = ~np.isnan(lb)
            o2 = np.argsort(t[ok2])
            h_ci = ax.fill_between(t[ok2][o2], lb[ok2][o2], ub[ok2][o2], color=(0.85, 0.85, 0.85), lw=0)
        hf, = ax.plot(t[ok][order], v[ok][order], color=stata_color('stc1'), lw=1.1)
        if observed:
            base = nm[len(fc['prefix']):] if fc and nm.startswith(fc['prefix']) else None
            if base and base in d.cols:
                ax.plot(t[ok][order], d.cols[base][ok][order], color=stata_color('stc2'), lw=1.1)
        ax.set_title(f'Forecast for {nm[len(fc["prefix"]):] if fc and nm.startswith(fc["prefix"]) else nm}',
                     fontsize=9, fontweight='normal', backgroundcolor='#eaeaea')
        ticks = ax.get_xticks()
        ax.set_xticks(ticks)
        ax.set_xticklabels([tfmt(x, fmt_t) for x in ticks], fontsize=8)
        ax.set_xlim(t[ok].min() - 0.5, t[ok].max() + 0.5)
    for ax in fig.axes[n:]:
        ax.set_visible(False)
    hl = ([('95% CI', h_ci)] if h_ci is not None else []) + [('Forecast', hf)]
    fig.fig.legend([h for _, h in hl], [k for k, _ in hl], loc='lower center', ncol=len(hl), frameon=False,
                   fontsize=9)
    fig.bottom_extra = 0.07
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)


# ====================================================================== Johansen / vecrank / vec
_CV_MAX95 = [[3.84, 9.24, 3.76, 12.52, 3.74], [11.44, 15.67, 14.07, 18.96, 16.87],
             [17.89, 22.00, 20.97, 25.54, 23.78], [23.80, 28.14, 27.07, 31.46, 30.33],
             [30.04, 34.40, 33.46, 37.52, 36.41], [36.36, 40.30, 39.37, 43.97, 42.48],
             [41.51, 46.45, 45.28, 49.42, 48.45], [47.99, 52.00, 51.42, 55.50, 54.25],
             [53.69, 57.42, 57.12, 61.29, 60.29], [59.06, 63.57, 62.81, 66.23, 66.10],
             [65.30, 69.74, 68.83, 72.72, 71.68]]
_CV_MAX99 = [[6.51, 12.97, 6.65, 16.26, 6.40], [15.69, 20.20, 18.63, 23.65, 21.47],
             [22.99, 26.81, 25.52, 30.34, 28.83], [28.82, 33.24, 32.24, 36.65, 35.68],
             [35.17, 39.79, 38.77, 42.36, 41.58], [41.00, 46.82, 45.10, 49.51, 48.17],
             [47.15, 51.91, 51.57, 54.71, 54.48], [53.90, 57.95, 57.69, 62.46, 60.81],
             [59.78, 63.71, 62.80, 67.88, 66.91], [65.21, 69.94, 69.09, 73.73, 72.96],
             [72.36, 76.63, 75.95, 79.23, 78.51]]
_CV_TR95 = [[3.84, 9.42, 3.76, 12.25, 3.74], [12.53, 19.96, 15.41, 25.32, 18.17],
            [24.31, 34.91, 29.68, 42.44, 34.55], [39.89, 53.12, 47.21, 62.99, 54.64],
            [59.46, 76.07, 68.52, 87.31, 77.74], [82.49, 102.14, 94.15, 114.90, 104.94],
            [109.99, 131.70, 124.24, 146.76, 136.61], [141.20, 165.58, 156.00, 182.82, 170.80],
            [175.77, 202.92, 192.89, 222.21, 208.97], [212.67, 244.15, 233.13, 263.42, 250.84],
            [255.27, 291.40, 277.71, 310.81, 295.99]]
_CV_TR99 = [[6.51, 12.97, 6.65, 16.26, 6.40], [16.31, 24.60, 20.04, 30.45, 23.46],
            [29.75, 41.07, 35.65, 48.45, 40.49], [45.58, 60.16, 54.46, 70.05, 61.21],
            [66.52, 84.45, 76.07, 96.58, 85.78], [90.45, 111.01, 103.18, 124.75, 114.36],
            [119.80, 143.09, 133.57, 158.49, 146.99], [152.32, 177.20, 168.36, 196.08, 182.51],
            [187.31, 215.74, 204.95, 234.41, 222.46], [226.40, 257.68, 247.18, 279.07, 263.94],
            [269.81, 307.64, 293.44, 327.45, 312.58]]
_TRENDS = {'none': (1, 'Trend: <none>'), 'rconstant': (2, 'Trend: Restricted constant'),
           'constant': (3, 'Trend: Constant'), 'rtrend': (4, 'Trend: Restricted'),
           'trend': (5, 'Trend: Linear')}


def _parse_trend(raw):
    t = (raw or 'constant').strip().lower()
    if t in ('none', 'rconstant', 'constant', 'rtrend', 'trend'):
        return t
    for full, mn in (('rconstant', 2), ('rtrend', 2), ('constant', 1), ('trend', 1), ('none', 1)):
        if full.startswith(t) and len(t) >= mn:
            return full
    raise StataError(f'trend({raw}) invalid', 198)


def _msqrt_inv(S):
    w, v = np.linalg.eigh(S)
    d = np.where(w <= 1e-15, 0.0, 1 / np.sqrt(np.maximum(w, 1e-300)))
    return v @ np.diag(d) @ v.T


class Joh:
    pass


def johansen(ip, d, p, toks, lags, trend):
    """Reduced-rank regression of _vecu.ado: S matrices, eigenvalues, beta, LL by rank."""
    tv, panel, delta = _need_ts(d)
    vars_ = ts_expand(ip, d, toks)
    K = len(vars_)
    if K < 2:
        raise StataError('too few variables specified', 102)
    mask = _mark(ip, d, p)
    Ylev = [ts_values(ip, d, ops, base) for _, ops, base in vars_]
    for c in Ylev:
        mask &= ~np.isnan(c)
    pm1 = lags - 1
    dY = [ts_values(ip, d, ops + [('D', 1)], base) for _, ops, base in vars_]
    LY = [ts_values(ip, d, ops + [('L', 1)], base) for _, ops, base in vars_]
    z2cols, z2names = [], []
    for (nm, ops, base) in vars_:
        for l in range(1, pm1 + 1):
            o2 = ops + [('L', l), ('D', 1)]
            z2cols.append(ts_values(ip, d, o2, base))
            z2names.append(ts_name(o2, base))
    for c in dY + LY + z2cols:
        mask &= ~np.isnan(c)
    tvals = d.cols[tv]
    tmin = float(np.min(tvals[mask]))
    tmax = float(np.max(tvals[mask]))
    T = int(mask.sum())
    if _gaps(d, mask) > 0:
        raise StataError('gaps in the data are not allowed', 498)
    # _trend = running count of t >= tmin (in time order)
    order = np.argsort(tvals, kind='stable')
    trendv = np.zeros(d.n)
    trendv[order] = np.cumsum((tvals[order] >= tmin).astype(float))
    ones = np.ones(d.n)
    z1ex = []
    dt, dtn = [], []
    if trend == 'rconstant':
        z1ex = [('_cons', ones)]
        nz1, nz2 = K + 1, K * pm1
    elif trend == 'constant':
        dt, dtn = [ones], ['_cons']
        nz1, nz2 = K, K * pm1 + 1
    elif trend == 'rtrend':
        z1ex = [('_trend', trendv)]
        dt, dtn = [ones], ['_cons']
        nz1, nz2 = K + 1, K * pm1 + 1
    elif trend == 'trend':
        dt, dtn = [trendv, ones], ['_trend', '_cons']
        nz1, nz2 = K, K * pm1 + 2
    else:
        nz1, nz2 = K, K * pm1
    Z0 = np.column_stack([c[mask] for c in dY])
    Z1 = np.column_stack([c[mask] for c in LY] + [c[mask] for _, c in z1ex])
    Z2list = [c[mask] for c in z2cols] + [c[mask] for c in dt]
    if Z2list:
        Z2 = np.column_stack(Z2list)
        Pz = Z2 @ np.linalg.pinv(Z2.T @ Z2) @ Z2.T
        R0 = Z0 - Pz @ Z0
        R1 = Z1 - Pz @ Z1
    else:
        R0, R1 = Z0, Z1
    S00 = R0.T @ R0 / T
    S01 = R0.T @ R1 / T
    S10 = S01.T
    S11 = R1.T @ R1 / T
    S11h = _msqrt_inv(S11)
    M = S11h @ S10 @ np.linalg.inv(S00) @ S01 @ S11h
    M = (M + M.T) / 2
    lam, u = np.linalg.eigh(M)
    o = np.argsort(-lam)
    lam, u = lam[o], u[:, o]
    beta = S11h @ u
    j = Joh()
    j.K, j.T, j.mask, j.lags, j.pm1, j.trend = K, T, mask, lags, pm1, trend
    j.vars = vars_
    j.S00, j.S01, j.S11 = S00, S01, S11
    j.lam_all, j.beta_all = lam, beta
    j.lam = lam[:K]
    j.nz1, j.nz2 = nz1, nz2
    j.tmin, j.tmax = tmin, tmax
    j.trendv = trendv
    j.z1ex = z1ex
    j.z2names = z2names
    j.dtn = dtn
    j.dt = dt
    llcons = -0.5 * T * K * math.log(2 * math.pi) - 0.5 * T * math.log(np.linalg.det(S00)) - 0.5 * T * K
    j.ll = np.array([llcons - 0.5 * T * np.sum(np.log1p(-j.lam[:r])) for r in range(K + 1)])
    j.parms = np.array([K * nz2 + (K + nz1 - r) * r for r in range(K + 1)], float)
    j.aic = (-2 * j.ll + 2 * j.parms) / T
    j.sbic = (-2 * j.ll + math.log(T) * j.parms) / T
    j.hqic = (-2 * j.ll + 2 * math.log(math.log(T)) * j.parms) / T
    j.maxst = -T * np.log1p(-j.lam)
    j.trace = np.array([np.sum(j.maxst[r:]) for r in range(K)])
    return j


def _cv(test, level, K, r, trendnum):
    tab = {('max', 95): _CV_MAX95, ('max', 99): _CV_MAX99, ('trace', 95): _CV_TR95,
           ('trace', 99): _CV_TR99}[(test, level)]
    row = K - r - 1
    if row >= len(tab):
        return np.nan
    return tab[row][trendnum - 1]


def _col(s, c):
    """Pad s so the next text starts at 1-based column c (Stata {col c} / _col(c))."""
    return s + ' ' * (c - 1 - len(s)) if len(s) < c - 1 else s


@command('vecrank')
def cmd_vecrank(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    if not p.body.strip():
        est = ip.est
        if est is None or est.get('cmd') != 'vecrank':
            raise StataError('last estimates not found', 301)
        o = dict(est['_opts'])
        for k in ('max', 'ic', 'level99', 'levela'):
            o[k] = p.opts.has(k)
        o['notrace'] = p.opts.has('notrace', 4)
        return _vecrank_disp(ip, d, est['_joh'], o)
    toks = split_top(p.body)
    lags = int(p.opts.get('lags', 2) or 2)
    trend = _parse_trend(p.opts.get('trend', 1))
    j = johansen(ip, d, p, toks, lags, trend)
    K, T = j.K, j.T
    tn = _TRENDS[trend][0]
    sel = {}
    for lev in (95, 99):
        r_sel = None
        for r in range(K):
            if j.trace[r] <= _cv('trace', lev, K, r, tn):
                r_sel = r
                break
        sel[lev] = r_sel
    sbic_r = int(np.argmin(j.sbic[:K]))
    hqic_r = int(np.argmin(j.hqic[:K]))
    cn0 = [f'{i}_ce' for i in range(K)]
    cn1 = [f'{i}_ce' for i in range(1, K + 1)]
    cn2 = [f'{i}_ce' for i in range(K + 1)]
    mats = {'max': E.Matrix(j.maxst.reshape(1, -1), ['max'], cn0),
            'trace': E.Matrix(j.trace.reshape(1, -1), ['trace'], cn0),
            'lambda': E.Matrix(j.lam.reshape(1, -1), ['eigenvalues'], cn1),
            'k_rank': E.Matrix(j.parms.reshape(1, -1), ['parameters'], cn2),
            'hqic': E.Matrix(j.hqic.reshape(1, -1), ['HQIC'], cn2),
            'sbic': E.Matrix(j.sbic.reshape(1, -1), ['SBIC'], cn2),
            'aic': E.Matrix(j.aic.reshape(1, -1), ['AIC'], cn2),
            'll': E.Matrix(j.ll.reshape(1, -1), ['LL'], cn2)}
    sc = {'N': T, 'k_eq': K, 'k_dv': K, 'n_lags': lags, 'tmin': j.tmin, 'tmax': j.tmax,
          'k_ce95': sel[95] if sel[95] is not None else np.nan,
          'k_ce99': sel[99] if sel[99] is not None else np.nan,
          'k_cesbic': sbic_r, 'k_cehqic': hqic_r}
    mac = {'cmdline': 'vecrank ' + rest.strip(), 'cmd': 'vecrank',
           'tsfmt': d.formats.get(d.ts['time'], '%9.0g'), 'trend': trend}
    opts = {'notrace': p.opts.has('notrace', 4), 'max': p.opts.has('max'), 'ic': p.opts.has('ic'),
            'level99': p.opts.has('level99'), 'levela': p.opts.has('levela')}
    est = {'names': [], 'b': np.zeros(0), 'V': np.zeros((0, 0)), 'cmd': 'vecrank', 'scalars': sc,
           'macros': mac, 'matrices': mats, 'sample': j.mask, '_joh': j, '_opts': opts, 'nomargins': True}
    ip.set_estimation(est)
    _vecrank_disp(ip, d, j, opts, sel, sbic_r, hqic_r)
    ip.set_r(scalars={'trendnumber': _TRENDS[trend][0]}, macros={'ttext': _TRENDS[trend][1]})


def _vecrank_disp(ip, d, j, o, sel=None, sbic_r=None, hqic_r=None):
    K, T = j.K, j.T
    tn, ttext = _TRENDS[j.trend]
    if sel is None:
        sel = {95: ip.e.scalars.get('k_ce95'), 99: ip.e.scalars.get('k_ce99')}
        sel = {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else int(v))
               for k, v in sel.items()}
        sbic_r, hqic_r = int(ip.e.scalars['k_cesbic']), int(ip.e.scalars['k_cehqic'])
    both = o['levela']
    lev = 99 if (o['level99'] and not both) else 95
    tabwd = 79 if both else (74 if o['ic'] else 62)
    diN, dil = comma_int(T), str(j.lags)
    ml = max(len(diN), len(dil))
    diN, dil = diN.rjust(ml), dil.rjust(ml)
    col = tabwd - 14 - 3 - ml + 1
    fmt_t = d.formats.get(d.ts['time'])
    stars = False
    ip.txt('\nJohansen tests for cointegration\n')
    ip.txt(_col(ttext, col) + 'Number of obs  = ')
    ip.res(diN + '\n')
    s1 = f'Sample: {tfmt(j.tmin, fmt_t)} thru {tfmt(j.tmax, fmt_t)}'
    ip.txt('Sample: ')
    ip.res(tfmt(j.tmin, fmt_t))
    ip.txt(' thru ')
    ip.res(tfmt(j.tmax, fmt_t))
    ip.txt(' ' * max(1, col - 1 - len(s1)) + 'Number of lags = ')
    ip.res(dil + '\n')
    ip.txt('-' * tabwd + '\n')
    tests = []
    if not o['notrace']:
        tests.append('trace')
    if o['max']:
        tests.append('max')
    for ti, test in enumerate(tests):
        if ti > 0:
            ip.txt('-' * tabwd + '\n')
        if test == 'max':
            e1 = _col('Maximum', 32) + '------Eigenvalue-----'
            e2pre = _col(_col(_col('   rank', 10) + 'Params', 27) + 'LL', 46) + 'Maximum'
        else:
            e1 = _col('Maximum', 44) + f'{"Trace":>9}'
            e2pre = _col(_col(_col(_col('   rank', 10) + 'Params', 27) + 'LL', 31) + 'Eigenvalue', 44) + 'statistic'
        if both:
            ip.txt(_col(e1, 58) + '----Critical value----\n')
            ip.txt(_col(_col(e2pre, 65) + '5%', 78) + '1%\n')
        else:
            ip.txt(_col('', 55) + 'Critical\n')
            ip.txt(_col(e1, 58) + 'value\n')
            ip.txt(_col(e2pre, 55) + f'{str(100 - lev) + "%":>8}\n')
        stat = j.trace if test == 'trace' else j.maxst
        for i in range(K + 1):
            line = _col('', 5) + f'{i:3.0f}'
            line = _col(line, 14) + f'{int(j.parms[i]):<4d}'
            line = _col(line, 19) + f'{_g(j.ll[i], 10, 9):>10}'
            if i > 0 or not both:
                ev = j.lam[i - 1] if i > 0 else np.nan
                line = _col(line, 33) + _f(ev, 8, 5)
            if i < K:
                star = ''
                if test == 'trace':
                    if both:
                        star = ('*1' if sel[99] == i else '') + ('*5' if sel[95] == i else '')
                    elif sel[lev] == i:
                        star = '*'
                if star:
                    stars = True
                line = _col(line, 44) + f'{stat[i]:9.4f}' + star
                if both:
                    line = _col(line, 60) + f'{_cv(test, 95, K, i, tn):7.2f}'
                    line = _col(line, 73) + f'{_cv(test, 99, K, i, tn):7.2f}'
                else:
                    line = _col(line, 56) + f'{_cv(test, lev, K, i, tn):7.2f}'
            ip.res(line + '\n')
    if o['ic']:
        if tests:
            ip.txt('-' * tabwd + '\n')
        ip.txt('Maximum\n')
        hdr = _col(_col(_col(_col(_col('   rank', 10) + 'Params', 27) + 'LL', 31) + 'Eigenvalue', 49) + 'SBIC', 60)
        ip.txt(_col(hdr + 'HQIC', 72) + 'AIC\n')
        for i in range(K + 1):
            line = _col('', 5) + f'{i:3.0f}'
            line = _col(line, 14) + f'{int(j.parms[i]):<4d}'
            line = _col(line, 19) + f'{_g(j.ll[i], 10, 9):>10}'
            if i > 0:
                line = _col(line, 33) + _f(j.lam[i - 1], 8, 5)
            rb = '*' if sbic_r == i else ''
            rh = '*' if hqic_r == i else ''
            if rb or rh:
                stars = True
            line = _col(line, 44) + f'{_g(j.sbic[i], 9, 8):>9}' + rb
            line = _col(line, 55) + f'{_g(j.hqic[i], 9, 8):>9}' + rh
            line = _col(line, 66) + f'{_g(j.aic[i], 9, 8):>9}'
            ip.res(line + '\n')
    ip.txt('-' * tabwd + '\n')
    if stars:
        ip.txt('* selected rank\n')


def _ortho(M):
    """Orthogonal complement (columns spanning the null space of M')."""
    u, s, vt = np.linalg.svd(M, full_matrices=True)
    rnk = int(np.sum(s > 1e-10 * max(s.max(), 1)))
    return u[:, rnk:]


def _vec_fit(ip, d, p, toks, lags, trend, r):
    j = johansen(ip, d, p, toks, lags, trend)
    K, T, nz1, nz2 = j.K, j.T, j.nz1, j.nz2
    if r >= K or r < 1:
        raise StataError('rank must be less than the number of endogenous variables', 498)
    beta_u = j.beta_all[:, :r]
    beta2 = beta_u @ np.linalg.inv(beta_u[:r, :r])
    beta2[:r, :r] = np.eye(r)
    S00, S01, S11 = j.S00, j.S01, j.S11
    alpha = S01 @ beta2 @ np.linalg.inv(beta2.T @ S11 @ beta2)
    omega = S00 - alpha @ beta2.T @ S01.T
    ll = -0.5 * T * K * math.log(2 * math.pi) - 0.5 * T * math.log(abs(np.linalg.det(omega))) - 0.5 * T * K
    parms1 = K * nz2 + (K + nz1 - r) * r
    df = int(parms1 / K)
    aic = (-2 * ll + 2 * parms1) / T
    sbic = (-2 * ll + math.log(T) * parms1) / T
    hqic = (-2 * ll + 2 * math.log(math.log(T)) * parms1) / T
    vars_ = j.vars
    endn = [n for n, _, _ in vars_]
    eqn = ['D_' + _eqname(n) for n in endn]
    Ylev = np.column_stack([ts_values(ip, d, ops, base) for _, ops, base in vars_])
    zex = [c for _, c in j.z1ex]

    def ce_values(bfull, extra):
        base = np.column_stack([Ylev] + zex + extra)
        return base @ bfull

    def regress(CE):
        mask = j.mask
        Xc, xn = [], []
        for c in range(r):
            Xc.append(ip._lag(d, CE[:, c], 1))
            xn.append(f'L._ce{c + 1}')
        for (nm, ops, base) in vars_:
            for l in range(1, j.pm1 + 1):
                o2 = ops + [('L', l), ('D', 1)]
                Xc.append(ts_values(ip, d, o2, base))
                xn.append(ts_name(o2, base))
        for nm_, c in zip(j.dtn, j.dt):
            Xc.append(c)
            xn.append(nm_)
        X = np.column_stack([c[mask] for c in Xc])
        Y = np.column_stack([ts_values(ip, d, ops + [('D', 1)], base)[mask] for _, ops, base in vars_])
        return fit_system(Y, X, xn, eqn, False, dfmodel=df, test_idx=list(range(len(xn))))
    sysf = regress(ce_values(beta2, []))
    beta_rows = endn + [n for n, _ in j.z1ex]
    beta3 = beta2
    p0 = p1 = None
    if trend in ('constant', 'rtrend', 'trend'):
        mu0 = sysf.B[sysf.xnames.index('_cons'), :]
        AA = np.linalg.inv(alpha.T @ alpha) @ alpha.T
        p0 = AA @ mu0
        extra, rows_add = [], []
        if trend == 'trend':
            mu1 = sysf.B[sysf.xnames.index('_trend'), :]
            p1 = AA @ mu1
            rows_add.append(p1.reshape(1, -1))
            extra.append(j.trendv)
            beta_rows = beta_rows + ['_trend']
        rows_add.append(p0.reshape(1, -1))
        extra.append(np.ones(d.n))
        beta_rows = beta_rows + ['_cons']
        beta3 = np.vstack([beta2] + rows_add)
        sysf = regress(ce_values(beta3, extra))
    # VCE of beta under the Johansen normalisation
    omegai = np.linalg.inv(omega)
    rho = alpha.T @ omegai @ alpha
    H = np.vstack([np.zeros((r, nz1 - r)), np.eye(nz1 - r)])
    base = H.T @ S11 @ H
    Ithetai = (1 / (T - df)) * np.linalg.inv(np.kron(rho, base))
    H2 = np.kron(np.eye(r), H)
    Vbeta = H2 @ Ithetai @ H2.T
    if trend in ('constant', 'rtrend'):
        blk = np.kron(np.eye(r), np.vstack([np.eye(nz1), np.zeros((1, nz1))]))
        Vbeta = blk @ Vbeta @ blk.T
    elif trend == 'trend':
        blk = np.kron(np.eye(r), np.vstack([np.eye(K), np.zeros((2, K))]))
        Vbeta = blk @ Vbeta @ blk.T
    bvec = beta3.T.reshape(-1)
    cel = [f'_ce{c + 1}' for c in range(r)]
    bnames = [f'{ce}:{rn}' for ce in cel for rn in beta_rows]
    sigbb = np.linalg.inv(beta2.T @ S11 @ beta2)
    Pi = alpha @ beta2.T
    picols = [ts_name(ops + [('L', 1)], base) for _, ops, base in vars_] + [n for n, _ in j.z1ex]
    pinames = [f'{e}:{n}' for e in eqn for n in picols]
    V_pi = (1 / (T - df)) * np.kron(omega, beta2 @ sigbb @ beta2.T)
    V_alpha = (1 / (T - df)) * np.kron(omega, sigbb)
    anames = [f'{e}:L.{ce}' for e in eqn for ce in cel]
    # long-run (moving-average) impact matrix C = b_o (a_o' Gamma b_o)^-1 a_o'
    Gam = np.eye(K)
    for i in range(K):
        for jv in range(K):
            for l in range(j.pm1):
                Gam[i, jv] -= sysf.B[r + jv * j.pm1 + l, i]
    bo = _ortho(beta2[:K, :])
    ao = _ortho(alpha)
    C = bo @ np.linalg.inv(ao.T @ Gam @ bo) @ ao.T
    # V_mai (_vecu.ado with _vecmkapvp.ado): delta method through alpha and Gamma_i
    pm1 = j.pm1
    abar = alpha @ np.linalg.inv(alpha.T @ alpha)
    xi1 = (C.T @ Gam.T - np.eye(K)) @ abar
    xi = np.hstack([xi1] + ([np.kron(np.ones((1, pm1)), C.T)] if pm1 > 0 else []))
    z = sysf.k
    sel = []
    for ir in range(K):
        sel += [ir * z + jr for jr in range(r)]
        for mc in range(pm1):
            for jc in range(K):
                sel.append(ir * z + r + jc * pm1 + mc)
    dofw2 = sysf.V[np.ix_(sel, sel)]
    smat = np.kron(C, xi)
    C_V = ((T - df) / T) * smat @ dofw2 @ smat.T
    v = Joh()
    v.j, v.K, v.T, v.r, v.df, v.parms1 = j, K, T, r, df, parms1
    v.alpha, v.beta2, v.beta3, v.omega = alpha, beta2, beta3, omega
    v.ll, v.aic, v.sbic, v.hqic = ll, aic, sbic, hqic
    v.sys = sysf
    v.Vbeta, v.bvec, v.bnames, v.beta_rows = Vbeta, bvec, bnames, beta_rows
    v.Pi, v.V_pi, v.pinames = Pi, V_pi, pinames
    v.V_alpha, v.anames = V_alpha, anames
    v.C, v.endn, v.eqn, v.cel = C, endn, eqn, cel
    v.C_V = C_V
    v.p0, v.p1, v.Gam = p0, p1, Gam
    return v


def _vec_header(ip, d, v, lead=True):
    ip.txt(('\n' if lead else '') + 'Vector error-correction model\n\n')
    used = _sample_line(ip, d, v.j.mask)
    ip.txt(' ' * max(1, 48 - used) + f'{"Number of obs":<18}= ')
    ip.res(f'{comma_int(v.T):>10}\n')
    ip.txt(' ' * 48 + f'{"AIC":<18}=  ')
    ip.res(f'{_g(v.aic, 9, 8):>9}\n')
    ip.txt('Log likelihood = ')
    ip.res(f'{_g(v.ll, 9, 8):>9}')
    ip.txt(' ' * (48 - 26) + f'{"HQIC":<18}=  ')
    ip.res(f'{_g(v.hqic, 9, 8):>9}\n')
    ip.txt(f'{"Det(Sigma_ml)":<15}= ')
    ip.res(f'{_g(np.linalg.det(v.omega), 9, 8):>9}')
    ip.txt(' ' * (48 - 26) + f'{"SBIC":<18}=  ')
    ip.res(f'{_g(v.sbic, 9, 8):>9}\n')


def _aux_table(ip, rows):
    ip.txt('\nEquation           Parms    chi2     P>chi2\n')
    ip.txt('-' * 43 + '\n')
    for nm, q, w, pv in rows:
        ip.txt(f'{abbrev(nm, 16):<16} ')
        ip.res(f'{q:6.0f}{_g(w, 9, 8):>11}{_f(pv, 9, 4)}\n')
    ip.txt('-' * 43 + '\n')


def _wald_rows(b, V, groups):
    out = []
    for nm, idx in groups:
        idx = [i for i in idx if V[i, i] > 0]
        if not idx:
            out.append((nm, 0, np.nan, np.nan))
            continue
        bb = b[idx]
        VV = V[np.ix_(idx, idx)]
        W = float(bb @ np.linalg.pinv(VV) @ bb)
        q = int(np.linalg.matrix_rank(VV))
        out.append((nm, q, W, float(sps.chi2.sf(W, q))))
    return out


def _vec_display(ip, d, est, o):
    v = est['_vec']
    s = v.sys
    level = est.get('level', 95)
    _vec_header(ip, d, v, lead=not o.get('replay'))
    if not o.get('noetable'):
        ip.txt('\n')
        _rmse_table(ip, v.eqn, s.k_eq, s.rmse, s.r2, s.chi2, s.p)
        ip.txt('\n')
        k = s.k
        eqs = [(eq, list(range(i * k, (i + 1) * k))) for i, eq in enumerate(v.eqn)]
        eq_coef_table(ip, eqs, s.names, s.b, s.V, level=level)
    if not o.get('nobtable'):
        nz = len(v.beta_rows)
        groups = [(ce, [c * nz + i for i in range(v.K)]) for c, ce in enumerate(v.cel)]
        ip.txt('\nCointegrating equations\n')
        _aux_table(ip, _wald_rows(v.bvec, v.Vbeta, groups))
        ip.txt('\nIdentification:  beta is exactly identified\n\n')
        ip.txt(' ' * 17 + 'Johansen normalization restriction' + ('s' if v.r > 1 else '') + ' imposed\n')
        eqs = [(ce, list(range(c * nz, (c + 1) * nz))) for c, ce in enumerate(v.cel)]
        eq_coef_table(ip, eqs, v.bnames, v.bvec, v.Vbeta, level=level, depvar='beta')
    if o.get('alpha'):
        ab = v.alpha.reshape(-1)
        groups = [(e, list(range(i * v.r, (i + 1) * v.r))) for i, e in enumerate(v.eqn)]
        ip.txt('\nAdjustment parameters\n')
        _aux_table(ip, _wald_rows(ab, v.V_alpha, groups))
        eq_coef_table(ip, groups, v.anames, ab, v.V_alpha, level=level, depvar='alpha')
    if o.get('pi'):
        pb = v.Pi.reshape(-1)
        nc = v.Pi.shape[1]
        groups = [(e, list(range(i * nc, (i + 1) * nc))) for i, e in enumerate(v.eqn)]
        ip.txt('\nImpact parameters\n')
        _aux_table(ip, _wald_rows(pb, v.V_pi, groups))
        eq_coef_table(ip, groups, v.pinames, pb, v.V_pi, level=level, depvar='Pi')


@command('vec')
def cmd_vec(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    o = {'alpha': p.opts.has('alpha', 2), 'pi': p.opts.has('pi'), 'noetable': p.opts.has('noetable', 5),
         'nobtable': p.opts.has('nobtable', 5)}
    if not p.body.strip():
        est = ip.est
        if est is None or est.get('cmd') != 'vec':
            raise StataError('last estimates not found', 301)
        o['replay'] = True
        return _vec_display(ip, d, est, o)
    if p.opts.has('bconstraints', 2) or p.opts.has('aconstraints', 2):
        raise StataError('aconstraints()/bconstraints() not supported in this version of vec', 198)
    toks = split_top(p.body)
    lags = int(p.opts.get('lags', 2) or 2)
    trend = _parse_trend(p.opts.get('trend', 1))
    rank = int(p.opts.get('rank', 1) or 1)
    level = float(p.opts.get('level', 1) or 95)
    v = _vec_fit(ip, d, p, toks, lags, trend, rank)
    s = v.sys
    K = v.K
    sc = {'r2_1': s.r2[0], 'df_m1': s.df_m[0], 'chi2_1': s.chi2[0]}
    for i in range(1, K):
        sc[f'k_{i + 1}'] = s.k_eq[i]
        sc[f'rmse_{i + 1}'] = s.rmse[i]
        sc[f'r2_{i + 1}'] = s.r2[i]
        sc[f'df_m{i + 1}'] = s.df_m[i]
        sc[f'chi2_{i + 1}'] = s.chi2[i]
    sc.update({'rank': len(s.b), 'N': v.T, 'beta_iden': 1, 'beta_icnt': rank ** 2, 'df_lr': 0, 'k_ce': rank,
               'n_lags': lags, 'k_eq': K, 'k_dv': K, 'k_rank': v.parms1, 'df_m': v.df, 'll': v.ll,
               'chi2_res': 0, 'tmin': v.j.tmin, 'tmax': v.j.tmax, 'aic': v.aic, 'sbic': v.sbic,
               'hqic': v.hqic, 'detsig_ml': float(np.linalg.det(v.omega)), 'k_1': s.k_eq[0],
               'rmse_1': s.rmse[0]})
    cov = ' '.join(v.j.z2names) if v.j.z2names else '_NONE'
    mac = {'properties': 'b V', 'trend': trend, 'tsfmt': d.formats.get(d.ts['time'], '%9.0g'),
           'tvar': d.ts['time'], 'endog': ' '.join(v.endn), 'eqnames': ' '.join(v.eqn), 'covariates': cov,
           'marginsok': 'xb', 'marginsnotok': 'stdp Residuals ce Levels Usece(passthru)',
           'marginsdefault': ' '.join(f'predict(xb equation({e}))' for e in v.eqn), 'predict': 'vec_p',
           'cenames': ' '.join(v.cel), 'title': 'Vector error-correction model', 'cmd': 'vec',
           'cmdline': 'vec ' + rest.strip()}
    ab = v.alpha.reshape(-1)
    bv_names = [f'{ce}:{rn}' for ce in v.cel for rn in (v.endn + [n for n, _ in v.j.z1ex])]
    mats = {'alpha': E.Matrix(ab.reshape(1, -1), ['alpha'], v.anames),
            'V_alpha': E.Matrix(v.V_alpha, v.anames, v.anames),
            'beta': E.Matrix(v.bvec.reshape(1, -1), ['beta'], v.bnames),
            'V_beta': E.Matrix(v.Vbeta, v.bnames, v.bnames),
            'betavec': E.Matrix(v.beta2.T.reshape(1, -1), ['betavec'], bv_names),
            'pi': E.Matrix(v.Pi.reshape(1, -1), ['pi'], v.pinames),
            'V_pi': E.Matrix(v.V_pi, v.pinames, v.pinames),
            'omega': E.Matrix(v.omega, v.eqn, v.eqn),
            'mai': E.Matrix(v.C.reshape(1, -1), ['mai'], [f'{_eqname(a)}:{b}' for a in v.endn for b in v.endn]),
            'V_mai': E.Matrix(v.C_V, [f'{_eqname(a)}:{b}' for a in v.endn for b in v.endn],
                              [f'{_eqname(a)}:{b}' for a in v.endn for b in v.endn])}
    est = {'names': s.names, 'b': s.b, 'V': s.V, 'colinfo': None, 'df_r': None, 'depvar': ' '.join(v.eqn),
           'sample': v.j.mask, 'cmd': 'vec', 'stat': 'z', 'vce': '', 'scalars': sc, 'macros': mac,
           'matrices': mats, 'nomargins': True, '_vec': v, 'level': level}
    ip.set_estimation(est)
    _vec_display(ip, d, est, o)


# ====================================================================== vec postestimation
def _need_vec(ip, what):
    est = ip.est
    if est is None or est.get('cmd') != 'vec' or '_vec' not in est:
        raise StataError(f'{what} only works with estimates from vec', 301)
    return est, est['_vec']


def _vec_levels_A(v):
    """A_1..A_p of the VAR in levels implied by the VECM (_vecmka.ado)."""
    K, r, pm1 = v.K, v.r, v.j.pm1
    B = v.sys.B
    Pi = v.alpha @ v.beta2[:K, :].T
    G = []
    for l in range(pm1):
        Gl = np.zeros((K, K))
        for i in range(K):
            for jv in range(K):
                Gl[i, jv] = B[r + jv * pm1 + l, i]
        G.append(Gl)
    if pm1 > 0:
        A = [Pi + G[0] + np.eye(K)]
        for i in range(1, pm1):
            A.append(G[i] - G[i - 1])
        A.append(-G[pm1 - 1])
    else:
        A = [Pi + np.eye(K)]
    return A


def _vec_aux_var(ip, v):
    """VAR in first differences conditional on the cointegrating equations (_vec_postvar.ado)."""
    d = ip.data
    from .syntax import Parsed
    r = v.r
    Ylev = np.column_stack([ts_values(ip, d, ops, base) for _, ops, base in v.j.vars])
    cols = [Ylev]
    if v.j.trend in ('trend', 'rtrend'):
        cols.append(v.j.trendv.reshape(-1, 1))
    if v.j.trend != 'none':
        cols.append(np.ones((d.n, 1)))
    Z = np.column_stack(cols)
    CE = Z @ v.beta3
    extra = [(f'L._ce{c + 1}', ip._lag(d, CE[:, c], 1)) for c in range(r)]
    if v.j.trend == 'trend':
        extra.append(('_trend', v.j.trendv))
    cons = v.j.trend in ('constant', 'rtrend', 'trend')
    toks = [ts_name(ops + [('D', 1)], base) for _, ops, base in v.j.vars]
    lags = list(range(1, v.j.pm1 + 1)) or [1, 2]
    return var_estimate(ip, d, Parsed(), toks, lags, [], cons, False, False, extra_exog=extra,
                        mask_override=v.j.mask)


@command('veclmar')
def cmd_veclmar(ip, cmd, rest, by):
    p = parse_command(rest)
    est, v = _need_vec(ip, 'veclmar')
    _lmar(ip, p, _vec_aux_var(ip, v))


@command('vecnorm')
def cmd_vecnorm(ip, cmd, rest, by):
    p = parse_command(rest)
    est, v = _need_vec(ip, 'vecnorm')
    _norm(ip, p, _vec_aux_var(ip, v))


@command('vecstable')
def cmd_vecstable(ip, cmd, rest, by):
    p = parse_command(rest)
    est, v = _need_vec(ip, 'vecstable')
    A = _vec_levels_A(v)
    ev, mod = _stable_table(ip, A, v.K, len(A))
    roots = v.K - v.r
    if roots > 1:
        ip.txt(f'   The VECM specification imposes {roots} unit moduli.\n')
    else:
        ip.txt('   The VECM specification imposes a unit modulus.\n')
    n = len(ev)
    cn = [f'c{i + 1}' for i in range(n)]
    ip.set_r(scalars={'unitmod': roots},
             matrices={'Modulus': E.Matrix(mod.reshape(1, -1), ['r1'], cn),
                       'Im': E.Matrix(ev.imag.reshape(1, -1), ['r1'], cn),
                       'Re': E.Matrix(ev.real.reshape(1, -1), ['r1'], cn)})
    if p.opts.has('graph', 3):
        _roots_graph(ip, p, ev, mod)


def _vec_omega_adj(v):
    return v.T / (v.T - v.df) * v.omega


def _vec_irf(est, H):
    v = est['_vec']
    K = v.K
    A = _vec_levels_A(v)
    res = _irf_all(A, _vec_omega_adj(v), K, H)
    return res, list(v.endn)


def _vec_fcast(ip, est, prefix, steps, level, p):
    v = est['_vec']
    d = ip.data
    tv, panel, delta = _need_ts(d)
    K, r, pm1 = v.K, v.r, v.j.pm1
    nose = p.opts.has('nose')
    diffs = p.opts.has('differences', 2)
    tvals = d.cols[tv]
    lastob = int(np.flatnonzero(v.j.mask).max())
    tlast = tvals[lastob]
    need = lastob + steps + 1 - d.n
    if need > 0:
        old = d.n
        d.set_obs(old + need)
        col = d.cols[tv].copy()
        col[old:] = np.nanmax(tvals) + delta * np.arange(1, need + 1)
        d.cols[tv] = col
        tvals = d.cols[tv]
    targets = [tlast + delta * h for h in range(1, steps + 1)]
    rows = [int(np.flatnonzero(tvals == t)[0]) for t in targets]
    Ylev = np.column_stack([ts_values(ip, d, ops, base) for _, ops, base in v.j.vars])
    tmin = v.j.tmin
    lev = {}
    dif = {}

    def yl(t):
        if t in lev:
            return lev[t]
        w = np.flatnonzero(tvals == t)
        return Ylev[w[0]] if len(w) else np.full(K, np.nan)

    def dl(t):
        if t in dif:
            return dif[t]
        return yl(t) - yl(t - delta)
    B = v.sys.B
    xn = v.sys.xnames
    for h, t in enumerate(targets):
        ylag = yl(t - delta)
        zc = [ylag]
        if v.j.trend in ('trend', 'rtrend'):
            zc.append(np.array([max(0.0, (t - delta - tmin) / delta + 1)]))
        if v.j.trend != 'none':
            zc.append(np.array([1.0]))
        zrow = np.concatenate(zc)
        ce = zrow @ v.beta3
        dy = np.zeros(K)
        for i in range(K):
            val = 0.0
            for c in range(r):
                val += B[c, i] * ce[c]
            for jv in range(K):
                for l in range(1, pm1 + 1):
                    val += B[r + jv * pm1 + l - 1, i] * dl(t - l * delta)[jv]
            if '_trend' in xn:
                val += B[xn.index('_trend'), i] * ((t - tmin) / delta + 1)
            if '_cons' in xn:
                val += B[xn.index('_cons'), i]
            dy[i] = val
        dif[t] = dy
        lev[t] = ylag + dy
    A = _vec_levels_A(v)
    Phi = _phi(A, K, steps)
    Om = _vec_omega_adj(v)
    zc_ = abs(sps.norm.ppf((1 - level / 100) / 2))
    lv = g_fmt(level, 9)
    fmt_t = d.formats.get(tv)
    dyn = tfmt(targets[0], fmt_t)
    sig = np.zeros((K, K))
    se = np.zeros((steps, K))
    for h in range(steps):
        sig = sig + Phi[h] @ Om @ Phi[h].T
        se[h] = np.sqrt(np.diag(sig))
    for i, (nm0, ops, base) in enumerate(v.j.vars):
        vn = _eqname(nm0)
        nm = prefix + vn
        vals = np.full(d.n, np.nan)
        vals[lastob] = Ylev[lastob, i]
        for h, t in enumerate(targets):
            vals[rows[h]] = lev[t][i]
        for x in (nm, nm + '_se', nm + '_lb', nm + '_ub'):
            if x in d.cols and p.opts.has('replace'):
                d.drop_vars([x])
        d.add_var(nm, vals, 'double', fmt='%10.0g')
        d.varlab[nm] = f'{nm}, dyn({dyn})'
        if not nose:
            for suf, f in (('_se', 0), ('_lb', -1), ('_ub', 1)):
                vv = np.full(d.n, np.nan)
                for h in range(steps):
                    vv[rows[h]] = se[h, i] if f == 0 else lev[targets[h]][i] + f * zc_ * se[h, i]
                d.add_var(nm + suf, vv, 'double', fmt='%10.0g')
                d.varlab[nm + suf] = (f'SE for {nm}' if f == 0 else f'{lv}% LB for {nm}' if f < 0
                                      else f'{lv}% UB for {nm}')
        if diffs:
            dn = prefix + 'D_' + vn
            dv = np.full(d.n, np.nan)
            dv[lastob] = Ylev[lastob, i] - yl(tlast - delta)[i]
            for h, t in enumerate(targets):
                dv[rows[h]] = dif[t][i]
            d.add_var(dn, dv, 'double', fmt='%10.0g')
            d.varlab[dn] = f'D.{nm0} forecast, dyn({dyn})'
    ip.var_fcast = {'prefix': prefix, 'names': [prefix + _eqname(n) for n, _, _ in v.j.vars], 'level': level,
                    'rows': rows, 'lastob': lastob, 'observed': [n for n, _, _ in v.j.vars]}
