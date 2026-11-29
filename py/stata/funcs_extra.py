"""Extra expression functions (dates, regex, distributions) and Stata %t date display formats."""
import datetime as _dt
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .expr import FUNCS, MISS, is_arr

_EPOCH = _dt.date(1960, 1, 1)
_MON = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
_MONFULL = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
            'November', 'December']
_DOW = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']


def _nan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def _vec(fn, nargs_num=None):
    """Element-wise wrapper: any array argument makes the result an array (missing -> .)."""
    def g(ctx, a):
        if any(is_arr(v) for v in a):
            n = max(len(v) for v in a if is_arr(v))
            cols = [v if is_arr(v) else [v] * n for v in a]
            out = []
            for vals in zip(*cols):
                try:
                    r = fn(*vals)
                except (ValueError, TypeError, OverflowError, ZeroDivisionError):
                    r = MISS
                out.append(r)
            if all(isinstance(r, str) for r in out):
                return np.array(out, dtype=object)
            return np.array([np.nan if _nan(r) else r for r in out], dtype=float)
        try:
            r = fn(*a)
        except (ValueError, TypeError, OverflowError, ZeroDivisionError):
            r = MISS
        return r
    return g


def _date_of(d):
    if _nan(d):
        raise ValueError
    return _EPOCH + _dt.timedelta(days=int(math.floor(d)))


def _days(y, m, d):
    return float((_dt.date(int(y), int(m), int(d)) - _EPOCH).days)


# ---------------------------------------------------------------- date components
def _mdy(m, d, y):
    if any(_nan(v) for v in (m, d, y)):
        return MISS
    return _days(y, m, d)


def _year(d):
    return float(_date_of(d).year)


def _month(d):
    return float(_date_of(d).month)


def _day(d):
    return float(_date_of(d).day)


def _dow(d):
    return float((_date_of(d).weekday() + 1) % 7)   # Sunday = 0


def _doy(d):
    return float(_date_of(d).timetuple().tm_yday)


def _week(d):
    return float(min(52, (_doy(d) - 1) // 7 + 1))


def _quarter(d):
    return float((_date_of(d).month - 1) // 3 + 1)


def _halfyear(d):
    return float((_date_of(d).month - 1) // 6 + 1)


def _mofd(d):
    x = _date_of(d)
    return float((x.year - 1960) * 12 + x.month - 1)


def _qofd(d):
    x = _date_of(d)
    return float((x.year - 1960) * 4 + (x.month - 1) // 3)


def _hofd(d):
    x = _date_of(d)
    return float((x.year - 1960) * 2 + (x.month - 1) // 6)


def _wofd(d):
    x = _date_of(d)
    return float((x.year - 1960) * 52 + _week(d) - 1)


def _yofd(d):
    return float(_date_of(d).year)


def _dofm(m):
    m = int(math.floor(m))
    return _days(1960 + m // 12, m % 12 + 1, 1)


def _dofq(q):
    q = int(math.floor(q))
    return _days(1960 + q // 4, (q % 4) * 3 + 1, 1)


def _dofh(h):
    h = int(math.floor(h))
    return _days(1960 + h // 2, (h % 2) * 6 + 1, 1)


def _dofw(w):
    w = int(math.floor(w))
    return _days(1960 + w // 52, 1, 1) + 7 * (w % 52)


def _dofy(y):
    return _days(int(y), 1, 1)


def _ym(y, m):
    return float((int(y) - 1960) * 12 + int(m) - 1)


def _yq(y, q):
    return float((int(y) - 1960) * 4 + int(q) - 1)


def _yh(y, h):
    return float((int(y) - 1960) * 2 + int(h) - 1)


def _yw(y, w):
    return float((int(y) - 1960) * 52 + int(w) - 1)


# ---------------------------------------------------------------- string -> date
def _year_fix(y, topyear):
    y = int(y)
    if y < 100 and not _nan(topyear):
        top = int(topyear)
        y = (top // 100) * 100 + y
        if y > top:
            y -= 100
    return y


def _tokens(s):
    return re.findall(r'[A-Za-z]+|\d+', s or '')


def _parse_ymd(s, mask, topyear=MISS):
    """Stata date(s, "DMY"/"MDY"/"YMD"/...) with numeric or named months."""
    mask = re.sub(r'[^DMY#]', '', (mask or '').upper())
    toks = _tokens(s)
    if not toks:
        return MISS
    if len(toks) == 1 and toks[0].isdigit() and len(toks[0]) in (6, 8):
        t = toks[0]
        parts, i = [], 0
        for ch in mask:
            L = 4 if (ch == 'Y' and len(t) == 8) else 2
            parts.append(t[i:i + L])
            i += L
        toks = parts
    vals = {}
    k = 0
    for ch in mask:
        if ch == '#':
            k += 1
            continue
        if k >= len(toks):
            return MISS
        tok = toks[k]
        k += 1
        if ch == 'M' and tok.isalpha():
            nm = tok[:3].lower()
            if nm not in _MON:
                return MISS
            vals['M'] = _MON.index(nm) + 1
        elif tok.isdigit():
            vals[ch] = int(tok)
        else:
            return MISS
    if not all(c in vals for c in 'DMY' if c in mask):
        return MISS
    y = _year_fix(vals['Y'], topyear)
    try:
        return _days(y, vals.get('M', 1), vals.get('D', 1))
    except ValueError:
        return MISS


def _date(s, mask, topyear=MISS):
    return _parse_ymd(s, mask, topyear)


def _monthly(s, mask, topyear=MISS):
    mask = re.sub(r'[^MY]', '', mask.upper())
    toks = [t for t in _tokens(s) if t.lower() != 'm']
    toks = [t for t in toks]
    if len(toks) == 1 and re.match(r'^\d{4}m\d{1,2}$', s.strip().lower()):
        y, m = s.strip().lower().split('m')
        return _ym(_year_fix(y, topyear), int(m))
    vals = {}
    for ch, tok in zip(mask, toks):
        if ch == 'M' and tok.isalpha():
            vals['M'] = _MON.index(tok[:3].lower()) + 1
        else:
            vals[ch] = int(tok)
    return _ym(_year_fix(vals['Y'], topyear), vals['M'])


def _quarterly(s, mask, topyear=MISS):
    m = re.match(r'^\s*(\d{2,4})\s*[qQ]\s*([1-4])\s*$', s or '')
    if m and mask.upper().startswith('Y'):
        return _yq(_year_fix(m.group(1), topyear), int(m.group(2)))
    m = re.match(r'^\s*[qQ]?([1-4])\s*[qQ ]\s*(\d{2,4})\s*$', s or '')
    if m:
        return _yq(_year_fix(m.group(2), topyear), int(m.group(1)))
    toks = _tokens(s)
    if len(toks) >= 2 and mask.upper().startswith('Y'):
        return _yq(_year_fix(toks[0], topyear), int(re.sub(r'\D', '', toks[-1])))
    return MISS


# ---------------------------------------------------------------- regex
_LAST = {'m': None}


def _regexm_vec(ctx, a):
    s, p = a[0], a[1]
    rx = re.compile(p if isinstance(p, str) else str(p))
    if is_arr(s):
        ms = [rx.search(str(v)) for v in s]
        _LAST['m'] = ms
        _LAST['serial'] = getattr(ctx.ip, 'cmd_serial', 0) if ctx is not None else 0
        return np.array([1.0 if m else 0.0 for m in ms])
    m = rx.search(str(s))
    _LAST['m'] = m
    return 1.0 if m else 0.0


def _regexs(ctx, a):
    n = int(a[0]) if not is_arr(a[0]) else int(a[0][0])
    m = _LAST['m']
    if isinstance(m, list) and _LAST.get('serial') != getattr(getattr(ctx, 'ip', None), 'cmd_serial', 0):
        # regexm ran in an earlier command: Stata keeps only the last observation's match
        m = m[-1] if m else None

    def grp(mm):
        if mm is None:
            return ''
        try:
            g = mm.group(n)
        except IndexError:
            return ''
        return g or ''
    if isinstance(m, list):
        return np.array([grp(mm) for mm in m], dtype=object)
    return grp(m)


def _regexr(s, p, r):
    return re.sub(p, r.replace('\\', '\\\\'), s, count=1)


def _regexra(s, p, r):
    return re.sub(p, r.replace('\\', '\\\\'), s)


def _strwrap(fn):
    def g(*v):
        return fn(*[('' if _nan(x) else x) if isinstance(x, str) or _nan(x) else x for x in v])
    return g


# ---------------------------------------------------------------- distributions
def _binomial(n, k, p):
    return float(sps.binom.cdf(math.floor(k), int(n), p))


def _binomialtail(n, k, p):
    return float(sps.binom.sf(math.ceil(k) - 1, int(n), p))


def _binomialp(n, k, p):
    return float(sps.binom.pmf(int(k), int(n), p))


FUNCS.update({
    'mdy': _vec(_mdy), 'year': _vec(_year), 'month': _vec(_month), 'day': _vec(_day), 'dow': _vec(_dow),
    'doy': _vec(_doy), 'week': _vec(_week), 'quarter': _vec(_quarter), 'halfyear': _vec(_halfyear),
    'mofd': _vec(_mofd), 'qofd': _vec(_qofd), 'hofd': _vec(_hofd), 'wofd': _vec(_wofd), 'yofd': _vec(_yofd),
    'dofm': _vec(_dofm), 'dofq': _vec(_dofq), 'dofh': _vec(_dofh), 'dofw': _vec(_dofw), 'dofy': _vec(_dofy),
    'date': _vec(_date), 'daily': _vec(_date), 'monthly': _vec(_monthly), 'quarterly': _vec(_quarterly),
    'regexr': _vec(_strwrap(_regexr)), 'ustrregexrf': _vec(_strwrap(_regexr)),
    'ustrregexra': _vec(_strwrap(_regexra)), 'regexs': _regexs, 'ustrregexs': _regexs,
    'regexm': _regexm_vec, 'ustrregexm': _regexm_vec,
    'stritrim': _vec(lambda s: re.sub(r' {2,}', ' ', s)), 'itrim': _vec(lambda s: re.sub(r' {2,}', ' ', s)),
    'ustrtrim': _vec(lambda s: s.strip()), 'ustrupper': _vec(lambda s: s.upper()),
    'ustrlower': _vec(lambda s: s.lower()), 'strreverse': _vec(lambda s: s[::-1]),
    'strrpos': _vec(lambda s, t: float(s.rfind(t) + 1)),
    'subinword': _vec(lambda s, a, b, n: re.sub(r'\b' + re.escape(a) + r'\b', b, s,
                                                count=0 if _nan(n) else int(n))),
    'invnorm': FUNCS['invnormal'],
    'binomial': _vec(_binomial), 'binomialtail': _vec(_binomialtail), 'binomialp': _vec(_binomialp),
    'Fden': _vec(lambda d1, d2, f: float(sps.f.pdf(f, d1, d2))),
    'tden': _vec(lambda df, t: float(sps.t.pdf(t, df))),
    'chi2den': _vec(lambda df, x: float(sps.chi2.pdf(x, df))),
    'poisson': _vec(lambda m, k: float(sps.poisson.cdf(math.floor(k), m))),
    'poissontail': _vec(lambda m, k: float(sps.poisson.sf(math.ceil(k) - 1, m))),
    'poissonp': _vec(lambda m, k: float(sps.poisson.pmf(int(k), m))),
    'lnnormal': _vec(lambda z: float(sps.norm.logcdf(z))),
    'lnnormalden': _vec(lambda z, *ms: float(sps.norm.logpdf(z, *(ms or (0, 1))))),
    'ibeta': _vec(lambda a, b, x: float(sps.beta.cdf(x, a, b))),
    'betaden': _vec(lambda a, b, x: float(sps.beta.pdf(x, a, b))),
    'gammap': _vec(lambda a, x: float(sps.gamma.cdf(x, a))),
    'gammaptail': _vec(lambda a, x: float(sps.gamma.sf(x, a))),
    'invgammap': _vec(lambda a, p: float(sps.gamma.ppf(p, a))),
    'invgammaptail': _vec(lambda a, p: float(sps.gamma.isf(p, a))),
    # gammaden(a, b, g, x): shape a, scale b, location g (0 below g)
    'gammaden': _vec(lambda *v: float(sps.gamma.pdf(v[-1], v[0], loc=v[2], scale=v[1])) if len(v) == 4
                     else float(sps.gamma.pdf(v[1], v[0]))),
    'lngammaden': _vec(lambda a, b, g, x: float(sps.gamma.logpdf(x, a, loc=g, scale=b))),
    'exponential': _vec(lambda b, x: float(1 - math.exp(-x / b))),
    'invbinomial': _vec(lambda n, k, p: float('nan')),
})
for nm_, f_ in (('ym', _ym), ('yq', _yq), ('yh', _yh), ('yw', _yw)):
    FUNCS[nm_] = _vec(f_)


# ---------------------------------------------------------------- %t display formats
_TFMT_RE = re.compile(r'^%(-)?(\d*)t([dcmqhwy])(.*)$')


def _render_custom(d, spec):
    """%td codes: DD dd Mon mon Month month NN nn CCYY YY Dayname, and literal text."""
    out = ''
    i = 0
    codes = [('CCYY', lambda: f'{d.year:04d}'), ('CC', lambda: f'{d.year // 100:02d}'),
             ('YY', lambda: f'{d.year % 100:02d}'), ('Month', lambda: _MONFULL[d.month - 1]),
             ('month', lambda: _MONFULL[d.month - 1].lower()), ('Mon', lambda: _MON[d.month - 1].title()),
             ('mon', lambda: _MON[d.month - 1]), ('NN', lambda: f'{d.month:02d}'), ('nn', lambda: str(d.month)),
             ('DD', lambda: f'{d.day:02d}'), ('dd', lambda: str(d.day)),
             ('Dayname', lambda: _DOW[(d.weekday() + 1) % 7]), ('Dy', lambda: _DOW[(d.weekday() + 1) % 7][:3]),
             ('_', lambda: ' '), ('!', None)]
    while i < len(spec):
        for code, fn in codes:
            if spec.startswith(code, i):
                if code == '!':
                    out += spec[i + 1:i + 2]
                    i += 2
                else:
                    out += fn()
                    i += len(code)
                break
        else:
            out += spec[i]
            i += 1
    return out


def tfmt(x, fmt):
    """Render a number with a Stata %t format; returns None when fmt is not a %t format."""
    m = _TFMT_RE.match(fmt.strip())
    if not m:
        return None
    left, w, unit, spec = m.groups()
    if _nan(x) or (isinstance(x, float) and x >= 8.988e307):
        s = '.'
    else:
        v = int(math.floor(float(x)))
        try:
            if unit == 'd':
                d = _EPOCH + _dt.timedelta(days=v)
                s = _render_custom(d, spec) if spec else f'{d.day:02d}{_MON[d.month - 1]}{d.year}'
            elif unit == 'c':
                t = _dt.datetime(1960, 1, 1) + _dt.timedelta(milliseconds=float(x))
                s = t.strftime('%d') + _MON[t.month - 1] + t.strftime('%Y %H:%M:%S')
            elif unit == 'm':
                s = f'{1960 + v // 12}m{v % 12 + 1}'
            elif unit == 'q':
                s = f'{1960 + v // 4}q{v % 4 + 1}'
            elif unit == 'h':
                s = f'{1960 + v // 2}h{v % 2 + 1}'
            elif unit == 'w':
                s = f'{1960 + v // 52}w{v % 52 + 1}'
            else:
                s = str(v)
        except (OverflowError, ValueError):
            s = '.'
    w = int(w) if w else 0
    return s.ljust(w) if left else s.rjust(w)
