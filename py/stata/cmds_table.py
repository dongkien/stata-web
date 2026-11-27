"""table (Stata 17+ syntax): table rowvar [colvar] [if] [in], statistic(stat varlist) ... [nototals].
Also accepts the older contents(stat var ...) option."""
import math
import re

import numpy as np

from .errors import StataError
from .fmt import g_fmt, comma_int
from .interp import command
from .syntax import parse_command, split_top

_STAT_NAMES = {'frequency': 'Frequency', 'freq': 'Frequency', 'count': 'Count', 'mean': 'Mean',
               'sd': 'Standard deviation', 'median': 'Median', 'min': 'Minimum', 'max': 'Maximum',
               'sum': 'Sum', 'variance': 'Variance', 'var': 'Variance', 'iqr': 'Interquartile range',
               'semean': 'Standard error of mean', 'percent': 'Percent'}


def _stat(kind, x, n_total=None):
    x = x[~np.isnan(x)] if x is not None else None
    if kind in ('frequency', 'freq'):
        return float(n_total)
    if kind == 'percent':
        return np.nan
    if x is None or len(x) == 0:
        return np.nan
    if kind == 'count':
        return float(len(x))
    if kind == 'mean':
        return float(x.mean())
    if kind == 'sd':
        return float(x.std(ddof=1)) if len(x) > 1 else np.nan
    if kind in ('variance', 'var'):
        return float(x.var(ddof=1)) if len(x) > 1 else np.nan
    if kind == 'semean':
        return float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else np.nan
    if kind == 'median':
        return float(np.percentile(x, 50))
    if kind == 'min':
        return float(x.min())
    if kind == 'max':
        return float(x.max())
    if kind == 'sum':
        return float(x.sum())
    if kind == 'iqr':
        return float(np.percentile(x, 75) - np.percentile(x, 25))
    m = re.match(r'^p(\d+)$', kind)
    if m:
        return float(np.percentile(x, int(m.group(1))))
    raise StataError(f'statistic {kind} not supported', 198)


def _fmt(kind, v):
    if v != v:
        return '.'
    if kind in ('frequency', 'freq', 'count'):
        return comma_int(int(round(v)))
    return g_fmt(v, 9).strip()


@command('table')
def cmd_table(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    tv = [d.resolve(t) for t in split_top(p.body)]
    if not tv or len(tv) > 2:
        raise StataError('table: Stata Web hỗ trợ một biến hàng và tối đa một biến cột', 198)
    # statistics: statistic(stat vars) may repeat; contents(freq mean x sd y) is the old syntax
    stats = []
    raw =re.findall(r'\b(?:statistic|stat|statistics)\(([^()]*)\)', rest)
    for s in raw:
        toks = s.split()
        kind = toks[0].lower()
        vs = d.expand_varlist(toks[1:]) if len(toks) > 1 else [None]
        for v in vs:
            stats.append((kind, v))
    m = re.search(r'\bcontents?\(([^()]*)\)', rest)
    if m:
        toks = m.group(1).split()
        i = 0
        while i < len(toks):
            kind = toks[i].lower()
            if kind in ('freq', 'frequency'):
                stats.append(('frequency', None))
                i += 1
            else:
                stats.append((kind, d.resolve(toks[i + 1])))
                i += 2
    if not stats:
        stats = [('frequency', None)]
    totals = not p.opts.has('nototals')
    mask = ip.mark(p)
    for v in tv:
        mask &= ~np.isnan(d.cols[v].astype(float)) if d.types[v][:3] != 'str' else np.array(
            [x != '' for x in d.cols[v]])
    rv = tv[0]
    cv = tv[1] if len(tv) > 1 else None

    def levels(v):
        return sorted(set(d.cols[v][mask].tolist()))
    rl = levels(rv)
    cl = levels(cv) if cv else [None]

    def cell(rlev, clev, kind, var):
        m_ = mask.copy()
        if rlev is not None:
            m_ &= d.cols[rv] == rlev
        if cv and clev is not None:
            m_ &= d.cols[cv] == clev
        x = d.cols[var][m_].astype(float) if var else None
        return _stat(kind, x, int(m_.sum()))

    def lab(v, val):
        t = d.value_text(v, val)
        return t if t else (g_fmt(val).strip() if not isinstance(val, str) else val)

    def vlab(v):
        return d.varlab.get(v) or v
    rows = [(lab(rv, x), x) for x in rl] + ([('Total', None)] if totals else [])
    # result columns: (header, clev, kind, var)
    multi_var = len(set(v for _, v in stats if v is not None)) > 1
    multi_stat = len(set(k for k, v in stats if v is not None)) > 1

    def stat_head(kind, var):
        sn = _STAT_NAMES.get(kind, kind)
        if multi_var and multi_stat:
            return f'{sn} {var}' if var else sn
        if multi_var:
            return vlab(var) if var else sn
        return sn
    if cv:
        clevs = [(lab(cv, x), x) for x in cl] + ([('Total', None)] if totals else [])
        cols = [(ch, cx, k, v) for ch, cx in clevs for k, v in stats]
    else:
        cols = [(stat_head(k, v), None, k, v) for k, v in stats]
    body = [[_fmt(k, cell(rx, cx, k, v)) for (_, cx, k, v) in cols] for _, rx in rows]
    # widths
    stubw = max([len(vlab(rv))] + [len(r) + 2 for r, _ in rows]) + 1
    if cv:
        nc = len(cols)
        top = vlab(cv)
        cw = max([11] + [len(c[0]) + 2 for c in cols] + [len(b) + 2 for r in body for b in r]
                 + [math.ceil((len(top) + 3) / nc)])
        widths = [cw] * nc
    else:
        widths = [max(11, len(c[0]) + 2, *(len(r[j]) + 2 for r in body)) for j, c in enumerate(cols)]
    total_w = stubw + 1 + sum(widths)
    ip.txt('\n' + '-' * total_w + '\n')
    if cv:
        region = sum(widths)
        top = vlab(cv)
        ip.txt(f'{"":{stubw}}|' + top.center(region).rstrip().ljust(region) + '\n')
        if len(stats) > 1:
            ip.txt(f'{"":{stubw}}|' + ''.join(f'{c[0]:>{w}}' for c, w in zip(cols[::len(stats)], [w * len(stats) for w in widths[::len(stats)]])) + '\n')
            ip.txt(f'{"":{stubw}}|' + ''.join(f'{_STAT_NAMES.get(c[2], c[2]):>{w}}' for c, w in zip(cols, widths)) + '\n')
        else:
            ip.txt(f'{"":{stubw}}|' + ''.join(f'{c[0]:>{w}}' for c, w in zip(cols, widths)) + '\n')
    else:
        ip.txt(f'{"":{stubw}}|' + ''.join(f'{c[0]:>{w}}' for c, w in zip(cols, widths)) + '\n')
    ip.txt('-' * stubw + '+' + '-' * sum(widths) + '\n')
    ip.txt(f'{vlab(rv):<{stubw}}|' + ' ' * sum(widths) + '\n')
    for (rlab, _), vals in zip(rows, body):
        ip.txt(f'{"  " + rlab:<{stubw}}|')
        ip.res(''.join(f'{v:>{w}}' for v, w in zip(vals, widths)) + '\n')
    ip.txt('-' * total_w + '\n')
