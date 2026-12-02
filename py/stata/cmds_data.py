"""Data management commands."""
import io
import os
import math
import re

import numpy as np

from . import expr as E
from .data import Data, read_dta, write_dta, store_cast, promote_type, is_str_type, default_format, check_name
from .errors import StataError
from .fmt import fmt_num, comma_int, abbrev, g_fmt, num_to_macro
from .interp import command, alias
from .syntax import parse_command, split_top, unquote, Options, quoted_strings, parse_numlist

alias('generate', 'g', 'ge', 'gen', 'gene', 'gener', 'genera', 'generat')
alias('summarize', 'su', 'sum', 'summ', 'summa', 'summar', 'summari', 'summariz')
alias('describe', 'd', 'de', 'des', 'desc', 'descr', 'descri', 'describ')
alias('list', 'l', 'li', 'lis')
alias('use', 'u', 'us')
alias('save', 'sa', 'sav')
alias('count', 'cou', 'coun')
alias('rename', 'ren', 'rena', 'renam')
alias('format', 'form', 'forma')
alias('codebook', 'codeb', 'codebo', 'codeboo')
alias('browse', 'br', 'bro', 'brow', 'brows')
alias('tsset', 'tss')


def _require_data(ip):
    if ip.data.n == 0 and not ip.data.vars:
        raise StataError('no variables defined', 111)


def _by_ctx(ip, by):
    if not by:
        return None
    return ip.by_groups(by)


# ------------------------------------------------------------------ generate / replace
_GEN_RE = re.compile(r'^\s*(?:(byte|int|long|float|double|str\d+|strL|str)\s+)?([A-Za-z_]\w*)(?::(\w+))?\s*=(.*)$', re.S)


@command('generate')
def cmd_generate(ip, cmd, rest, by):
    p = parse_command(rest)
    m = _GEN_RE.match(p.body)
    if not m:
        raise StataError('invalid syntax', 198)
    typ, name, lblname, exp = m.group(1), m.group(2), m.group(3), m.group(4).strip()
    d = ip.data
    check_name(name)
    if name in d.cols:
        raise StataError(f'variable {name} already defined', 110)
    byc = _by_ctx(ip, by)
    mask = ip.mark(p, d, byc)
    val = _eval_with_draws(ip, exp, E.Ctx(ip, d, byc), mask)
    is_s = isinstance(val, str) or (isinstance(val, np.ndarray) and val.dtype == object)
    if typ and typ.startswith('str') and not is_s:
        raise StataError('type mismatch', 109)
    if is_s:
        arr = np.broadcast_to(np.asarray(val, dtype=object), (d.n,)).copy() if d.n else np.array([], dtype=object)
        arr = np.where(mask, arr, '')
        arr = np.array([str(x) for x in arr], dtype=object)
        w = max([len(x) for x in arr] + [1])
        if typ and typ != 'str' and typ != 'strL':
            w2 = int(typ[3:])
            arr = np.array([x[:w2] for x in arr], dtype=object)
            w = w2
        d.add_var(name, arr, f'str{w}')
        nmiss = int(np.sum(arr == ''))
    else:
        arr = np.broadcast_to(np.asarray(val, dtype=float), (d.n,)).copy() if d.n else np.array([])
        arr[~mask] = np.nan
        t = typ or 'float'
        d.add_var(name, arr, t)
        nmiss = int(np.isnan(d.cols[name]).sum())
    if lblname:
        d.vallab[name] = lblname
    if nmiss:
        ip.txt(f'({comma_int(nmiss)} missing value{"s" if nmiss != 1 else ""} generated)\n')


def _eval_with_draws(ip, exp, ctx, mask):
    """Evaluate a generate/replace expression; random functions draw only for the observations in
    mask, in data order (and alternate between calls within an observation), as Stata does."""
    from .srng import rand_plan
    plan = rand_plan(ip, exp, np.asarray(mask, bool)) if ctx.data is not None and ctx.data.n else None
    if plan is None:
        return E.eval_expr(exp, ctx)
    ip._rand_plan = plan
    try:
        return E.eval_expr(exp, ctx)
    finally:
        ip._rand_plan = None


def _self_lag(exp, name):
    """Largest lag by which a replace expression refers to its own target (L.x, L2.x, x[_n-1]); 0 if none.
    Stata's replace works observation by observation, so such recursions see the values just replaced."""
    K = 0
    for m in re.finditer(r'(?<![\w.])[Ll](\d*)\.' + re.escape(name) + r'\b', exp):
        K = max(K, int(m.group(1) or 1))
    for m in re.finditer(r'(?<![\w.])' + re.escape(name) + r'\s*\[\s*_n\s*-\s*(\d+)\s*\]', exp):
        K = max(K, int(m.group(1)))
    return K


def _replace_sequential(ip, d, name, exp, mask, byc, K):
    """Evaluate a self-referencing replace one observation at a time on a small window of K+1 rows."""
    from .data import Data
    node = E.parse(exp)
    n = d.n
    col = d.cols[name].astype(float).copy()
    if byc is None:
        start, size, pos = np.zeros(n, dtype=int), np.full(n, n), np.arange(n)
        gid = np.zeros(n, dtype=int)
    else:
        gid, start, size, pos = byc
    typ = d.types[name]
    w = Data()
    w.types, w.formats, w.varlab, w.vallab, w.labels = d.types, d.formats, d.varlab, d.vallab, d.labels
    w.ts = d.ts
    w.vars = list(d.vars)
    out = col.copy()
    from .srng import RAND_FUNCS
    has_rand = any(re.search(r'\b' + f + r'\s*\(', exp) for f in RAND_FUNCS)
    for i in np.flatnonzero(mask):
        lo = max(0, i - K, int(start[i]) if byc is not None else 0)
        w.cols = {v: (col if v == name else d.cols[v])[lo:i + 1] for v in d.vars}
        w.n = i + 1 - lo
        sl = slice(lo, i + 1)
        ctx = E.Ctx(ip, w, (gid[sl], np.asarray(start[sl]) - lo, size[sl], pos[sl]))
        if has_rand:
            # one observation at a time: each random call draws once, in order, as in Stata
            wm = np.zeros(w.n, bool)
            wm[-1] = True
            ip._rand_plan = {'mask': wm, 'sel': np.array([w.n - 1]), 'K': 0, 'next': 0, 'U': None}
            try:
                v = E.evaluate(node, ctx)
            finally:
                ip._rand_plan = None
        else:
            v = E.evaluate(node, ctx)
        if isinstance(v, np.ndarray):
            v = v[-1] if v.size else np.nan
        if isinstance(v, str):
            raise StataError('type mismatch', 109)
        v = float(v)
        # the stored (float) value is what the next observation sees
        col[i] = float(store_cast(np.array([v]), typ)[0]) if not math.isnan(v) else np.nan
        out[i] = v
    return out


@command('replace')
def cmd_replace(ip, cmd, rest, by):
    p = parse_command(rest)
    m = re.match(r'^\s*([A-Za-z_]\w*)\s*=(.*)$', p.body, re.S)
    if not m:
        raise StataError('invalid syntax', 198)
    d = ip.data
    name = d.resolve(m.group(1), allow_abbrev=False)
    byc = _by_ctx(ip, by)
    K = _self_lag(m.group(2), name)
    if K and not d.isstr(name) and d.n:
        mask = ip.mark(p, d, byc)
        val = _replace_sequential(ip, d, name, m.group(2).strip(), mask, byc, K)
    else:
        mask = ip.mark(p, d, byc)
        val = _eval_with_draws(ip, m.group(2).strip(), E.Ctx(ip, d, byc), mask)
    old = d.cols[name]
    if d.isstr(name):
        if not (isinstance(val, str) or (isinstance(val, np.ndarray) and val.dtype == object)):
            raise StataError('type mismatch', 109)
        new = np.broadcast_to(np.asarray(val, dtype=object), (d.n,))
        res = np.where(mask, new, old)
        res = np.array([str(x) for x in res], dtype=object)
        changes = int(np.sum(res != old))
        d.cols[name] = res
        w = max([len(x) for x in res] + [1])
        cur = d.types[name]
        if cur != 'strL':
            cw = int(cur[3:]) if cur[3:].isdigit() else 1
            if w > cw:
                d.types[name] = f'str{w}'
        ip.txt(f'({comma_int(changes)} real change{"s" if changes != 1 else ""} made)\n')
        return
    if isinstance(val, str) or (isinstance(val, np.ndarray) and val.dtype == object):
        raise StataError('type mismatch', 109)
    new = np.broadcast_to(np.asarray(val, dtype=float), (d.n,))
    res = np.where(mask, new, old)
    t = d.types[name]
    nt = promote_type(t, res[mask]) if mask.any() else t
    if nt != t:
        ip.txt(f'variable {name} was {t} now {nt}\n')
        d.types[name] = nt
    res = store_cast(res, d.types[name])
    a = np.where(np.isnan(old), np.inf, old)
    b = np.where(np.isnan(res), np.inf, res)
    changed = a != b
    changes = int(changed.sum())
    tomiss = int(np.sum(changed & np.isnan(res)))
    d.cols[name] = res
    if tomiss:
        ip.txt(f'({comma_int(changes)} real change{"s" if changes != 1 else ""} made, {comma_int(tomiss)} to missing)\n')
    else:
        ip.txt(f'({comma_int(changes)} real change{"s" if changes != 1 else ""} made)\n')


# ------------------------------------------------------------------ egen
@command('egen')
def cmd_egen(ip, cmd, rest, by):
    p = parse_command(rest)
    m = re.match(r'^\s*(?:(byte|int|long|float|double|str\d+)\s+)?([A-Za-z_]\w*)\s*=\s*(\w+)\((.*)\)\s*$', p.body, re.S)
    if not m:
        raise StataError('invalid egen syntax', 198)
    typ, name, fn, arg = m.group(1), m.group(2), m.group(3), m.group(4)
    d = ip.data
    byv = list(by or [])
    if p.opts.has('by'):
        byv += d.expand_varlist(p.opts.get('by').split())
    mask = ip.mark(p, d)
    n = d.n
    if byv:
        order = np.lexsort([np.where(np.isnan(d.cols[v]), np.inf, d.cols[v]) if not d.isstr(v)
                            else np.array([str(x) for x in d.cols[v]]) for v in reversed(byv)]) \
            if not any(d.isstr(v) for v in byv) else np.array(sorted(range(n), key=lambda i: tuple(str(d.cols[v][i]) for v in byv)))
        keys = [d.cols[v][order] for v in byv]
        newg = np.zeros(n, dtype=bool)
        if n:
            newg[0] = True
        for k in keys:
            kk = np.where(np.isnan(k.astype(float)), np.inf, k.astype(float)) if k.dtype != object else k
            newg[1:] |= kk[1:] != kk[:-1]
        gsorted = np.cumsum(newg) - 1
        gid = np.empty(n, dtype=int)
        gid[order] = gsorted
    else:
        gid = np.zeros(n, dtype=int)
    ngroups = int(gid.max()) + 1 if n else 0
    res = np.full(n, np.nan)
    fn_l = fn.lower()

    def xvals(a):
        return np.asarray(E.eval_expr(a, E.Ctx(ip, d)), dtype=float) * np.ones(n)

    if fn_l in ('mean', 'sd', 'total', 'sum', 'count', 'max', 'min', 'median', 'p50', 'std', 'iqr', 'mad', 'pctile', 'skew', 'kurt', 'mode', 'first', 'last'):
        x = xvals(arg)
        valid = mask & ~np.isnan(x)
        pct = None
        if fn_l == 'pctile':
            pct = float(p.opts.get('p', 50) or 50)
        for g in range(ngroups):
            sel = (gid == g)
            vv = x[sel & valid]
            if fn_l == 'mean':
                v = vv.mean() if vv.size else np.nan
            elif fn_l == 'sd':
                v = vv.std(ddof=1) if vv.size > 1 else np.nan
            elif fn_l in ('total', 'sum'):
                v = vv.sum()
            elif fn_l == 'count':
                v = float(vv.size)
            elif fn_l == 'max':
                v = vv.max() if vv.size else np.nan
            elif fn_l == 'min':
                v = vv.min() if vv.size else np.nan
            elif fn_l in ('median', 'p50'):
                v = _stata_pctile(vv, 50) if vv.size else np.nan
            elif fn_l == 'pctile':
                v = _stata_pctile(vv, pct) if vv.size else np.nan
            elif fn_l == 'iqr':
                v = _stata_pctile(vv, 75) - _stata_pctile(vv, 25) if vv.size else np.nan
            elif fn_l == 'std':
                mu = vv.mean() if vv.size else np.nan
                sd = vv.std(ddof=1) if vv.size > 1 else np.nan
                res[sel] = (x[sel] - mu) / sd
                continue
            else:
                v = np.nan
            res[sel] = v
        if fn_l not in ('std',):
            res[~mask] = np.nan
        else:
            res[~valid] = np.nan
    elif fn_l in ('group',):
        vars_ = d.expand_varlist(arg.split())
        keys = []
        for v in vars_:
            keys.append([str(x) if d.isstr(v) else (np.inf if np.isnan(x) else x) for x in d.cols[v]])
        tuples = list(zip(*keys))
        ok = mask.copy()
        for v in vars_:
            if not d.isstr(v):
                ok &= ~np.isnan(d.cols[v])
        uniq = sorted(set(t for t, o in zip(tuples, ok) if o))
        idx = {t: i + 1 for i, t in enumerate(uniq)}
        res = np.array([idx[t] if o else np.nan for t, o in zip(tuples, ok)], dtype=float)
        if not typ:
            typ = 'float'
    elif fn_l == 'tag':
        vars_ = d.expand_varlist(arg.split())
        seen = set()
        res = np.zeros(n)
        for i in range(n):
            if not mask[i]:
                continue
            t = tuple(d.cols[v][i] if d.isstr(v) else float(d.cols[v][i]) for v in vars_)
            if t not in seen:
                seen.add(t)
                res[i] = 1
        typ = typ or 'byte'
    elif fn_l in ('rowmean', 'rowtotal', 'rowmax', 'rowmin', 'rowsd', 'rownonmiss', 'rowmiss'):
        vars_ = d.expand_varlist(arg.split())
        M = np.column_stack([d.cols[v] for v in vars_])
        with np.errstate(all='ignore'), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            if fn_l == 'rowmean':
                res = np.nanmean(M, axis=1)
            elif fn_l == 'rowtotal':
                res = np.nansum(M, axis=1)
            elif fn_l == 'rowmax':
                res = np.nanmax(M, axis=1)
            elif fn_l == 'rowmin':
                res = np.nanmin(M, axis=1)
            elif fn_l == 'rowsd':
                res = np.nanstd(M, axis=1, ddof=1)
            elif fn_l == 'rownonmiss':
                res = (~np.isnan(M)).sum(axis=1).astype(float)
            else:
                res = np.isnan(M).sum(axis=1).astype(float)
        res[~mask] = np.nan
    elif fn_l == 'rank':
        x = xvals(arg)
        from scipy.stats import rankdata
        for g in range(ngroups):
            sel = (gid == g) & mask & ~np.isnan(x)
            if sel.any():
                res[sel] = rankdata(x[sel])
    elif fn_l == 'cut':
        x = xvals(arg)
        at = parse_numlist(p.opts.get('at'))
        res = np.full(n, np.nan)
        for k in range(len(at) - 1):
            sel = (x >= at[k]) & (x < at[k + 1])
            res[sel] = at[k]
    elif fn_l in ('rowfirst', 'rowlast', 'rowmedian'):
        vars_ = d.expand_varlist(arg.split())
        M = np.column_stack([d.cols[v].astype(float) for v in vars_])
        res = np.full(n, np.nan)
        for i in range(n):
            r = M[i][~np.isnan(M[i])]
            if r.size:
                res[i] = r[0] if fn_l == 'rowfirst' else (r[-1] if fn_l == 'rowlast' else _stata_pctile(r, 50))
        res[~mask] = np.nan
    elif fn_l in ('anymatch', 'anycount'):
        vars_ = d.expand_varlist(arg.split())
        vals = parse_numlist(p.opts.get('values', 1) or '')
        if not vals:
            raise StataError('option values() required', 198)
        M = np.column_stack([d.cols[v].astype(float) for v in vars_])
        hit = np.isin(M, np.array(vals, dtype=float))
        res = (hit.any(axis=1) if fn_l == 'anymatch' else hit.sum(axis=1)).astype(float)
        res[~mask] = np.nan
        typ = typ or ('byte' if fn_l == 'anymatch' else None)
    elif fn_l == 'concat':
        vars_ = d.expand_varlist(arg.split())
        pun = p.opts.get('punct', 2) or ''
        pun = unquote(pun) if pun else ''
        out = []
        for i in range(n):
            if not mask[i]:
                out.append('')
                continue
            parts = []
            for v in vars_:
                x = d.cols[v][i]
                if d.isstr(v):
                    parts.append(str(x))
                elif p.opts.has('decode', 3) and d.vallab.get(v) and not np.isnan(x):
                    parts.append(d.labels.get(d.vallab[v], {}).get(float(x), g_fmt(x)))
                else:
                    parts.append('.' if np.isnan(x) else g_fmt(x))
            out.append(pun.join(parts))
        w = max([len(s) for s in out] + [1])
        d.add_var(name, np.array(out, dtype=object), f'str{w}')
        return
    else:
        raise StataError(f'unknown egen function {fn}()', 133)
    d.add_var(name, res, typ or 'float')
    nmiss = int(np.isnan(d.cols[name]).sum())
    if nmiss:
        ip.txt(f'({comma_int(nmiss)} missing value{"s" if nmiss != 1 else ""} generated)\n')


def _stata_pctile(x, p):
    """Stata's default (altdef off) percentile definition."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0:
        return np.nan
    nq = n * p / 100.0
    i = int(np.floor(nq))
    if nq > i:
        return x[min(i, n - 1)]
    if i == 0:
        return x[0]
    if i >= n:
        return x[-1]
    return (x[i - 1] + x[i]) / 2.0


# ------------------------------------------------------------------ drop / keep
@command('drop')
def cmd_drop(ip, cmd, rest, by):
    _dropkeep(ip, rest, by, keep=False)


@command('keep')
def cmd_keep(ip, cmd, rest, by):
    _dropkeep(ip, rest, by, keep=True)


def _dropkeep(ip, rest, by, keep):
    p = parse_command(rest)
    d = ip.data
    if p.if_exp is not None or p.in_range is not None:
        if p.body.strip():
            raise StataError('invalid syntax', 198)
        byc = _by_ctx(ip, by)
        m = ip.mark(p, d, byc)
        if keep:
            nd = int((~m).sum())
            d.keep_obs(m)
        else:
            nd = int(m.sum())
            d.keep_obs(~m)
        ip.txt(f'({comma_int(nd)} observation{"s" if nd != 1 else ""} deleted)\n')
        return
    names = d.expand_varlist(split_top(p.body))
    if keep:
        drop = [v for v in d.vars if v not in names]
    else:
        drop = list(dict.fromkeys(names))
    d.drop_vars(drop)


@command('rename')
def cmd_rename(ip, cmd, rest, by):
    r = rest.strip()
    m = re.match(r'^\((.*?)\)\s*\((.*?)\)$', r)
    d = ip.data
    if m:
        olds = m.group(1).split()
        news = m.group(2).split()
        for o, nw in zip(olds, news):
            d.rename(d.resolve(o), nw)
        return
    parts = r.split()
    d.rename(d.resolve(parts[0]), parts[1])


@command('order')
def cmd_order(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    names = d.expand_varlist(split_top(p.body))
    others = [v for v in d.vars if v not in names]
    if p.opts.has('last'):
        d.vars = others + names
    else:
        d.vars = names + others


@command('sort')
def cmd_sort(ip, cmd, rest, by):
    p = parse_command(rest)
    names = ip.data.expand_varlist(split_top(p.body))
    ip.data.sort(names)


@command('gsort')
def cmd_gsort(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    arrays = []
    for t in reversed(toks):
        desc = t.startswith('-')
        v = d.resolve(t.lstrip('+-'))
        a = d.cols[v]
        if d.isstr(v):
            from scipy.stats import rankdata
            r = rankdata([str(x) for x in a], method='dense').astype(float)
        else:
            # missing values sort last, also in a descending ordering (unless mfirst)
            if desc:
                r = np.where(np.isnan(a), -np.inf if p.opts.has('mfirst') else np.inf, -a)
                arrays.append(r)
                continue
            r = np.where(np.isnan(a), np.inf, a)
        arrays.append(-r if desc else r)
    idx = np.lexsort(arrays)
    d.reorder(idx)
    d.sortedby = []


@command('expand')
def cmd_expand(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    k = np.asarray(E.eval_expr(p.body, E.Ctx(ip, d)), dtype=float) * np.ones(d.n)
    mask = ip.mark(p)
    k = np.where(mask & ~np.isnan(k), np.maximum(np.floor(k), 1), 1).astype(int)
    extra = np.repeat(np.arange(d.n), k - 1)
    idx = np.concatenate([np.arange(d.n), extra])
    for v in d.vars:
        d.cols[v] = d.cols[v][idx]
    added = len(extra)
    d.n = len(idx)
    d.sortedby = []
    ip.txt(f'({comma_int(added)} observation{"s" if added != 1 else ""} created)\n')


@command('duplicates')
def cmd_duplicates(ip, cmd, rest, by):
    p = parse_command(rest)
    parts = p.body.split()
    sub = parts[0]
    d = ip.data
    vars_ = d.expand_varlist(parts[1:]) if len(parts) > 1 else list(d.vars)
    tuples = list(zip(*[d.cols[v] if d.isstr(v) else np.where(np.isnan(d.cols[v]), np.inf, d.cols[v]) for v in vars_]))
    from collections import Counter
    cnt = Counter(tuples)
    if sub.startswith('r'):
        ip.txt(f'\nDuplicates in terms of {" ".join(vars_) if len(parts) > 1 else "all variables"}\n\n')
        ip.txt('--------------------------------------\n')
        ip.txt('   Copies | Observations       Surplus\n')
        ip.txt('----------+---------------------------\n')
        byc = Counter(cnt.values())
        for c in sorted(byc):
            obs = byc[c] * c
            ip.txt(f'{c:>9} | ')
            ip.res(f'{comma_int(obs):>12}{comma_int(obs - byc[c]):>14}\n')
        ip.txt('--------------------------------------\n')
    elif sub.startswith('drop'):
        seen = set()
        keep = np.ones(d.n, dtype=bool)
        for i, t in enumerate(tuples):
            if t in seen:
                keep[i] = False
            seen.add(t)
        nd = int((~keep).sum())
        d.keep_obs(keep)
        ip.txt(f'({comma_int(nd)} observations deleted)\n')
    elif sub.startswith('tag'):
        nm = p.opts.get('generate', 3)
        d.add_var(nm, np.array([cnt[t] - 1 for t in tuples], dtype=float), 'byte')
    elif sub.startswith('l'):
        pass


# ------------------------------------------------------------------ label
def do_label(ip, rest):
    r = rest.strip()
    d = ip.data
    m = re.match(r'^(?:var|vari|varia|variab|variabl|variable)\s+(\S+)\s*(.*)$', r, re.S)
    if m:
        v = d.resolve(m.group(1))
        d.varlab[v] = unquote(m.group(2).strip())[:80]
        return
    m = re.match(r'^(?:def|defi|defin|define)\s+(\w+)\s*(.*)$', r, re.S)
    if m:
        name, body = m.group(1), m.group(2)
        k = body.find(',')
        opts = ''
        # options only after last quote
        if ',' in body:
            lastq = max(body.rfind('"'), body.rfind("'"))
            k2 = body.find(',', lastq + 1)
            if k2 >= 0:
                opts = body[k2 + 1:]
                body = body[:k2]
        toks = split_top(body)
        lab = d.labels.get(name) if ('modify' in opts or 'add' in opts) else None
        if name in d.labels and not lab and 'replace' not in opts and 'modify' not in opts and 'add' not in opts:
            raise StataError(f'label {name} already defined', 110)
        lab = dict(lab or {})
        for i in range(0, len(toks) - 1, 2):
            lab[float(toks[i])] = unquote(toks[i + 1])
        d.labels[name] = lab
        return
    m = re.match(r'^(?:val|valu|value|values)\s+(.*)$', r)
    if m:
        toks = m.group(1).split()
        if len(toks) == 1:
            for v in d.expand_varlist(toks):
                d.vallab.pop(v, None)
            return
        lname = toks[-1]
        for v in d.expand_varlist(toks[:-1]):
            if lname == '.':
                d.vallab.pop(v, None)
            else:
                d.vallab[v] = lname
        return
    m = re.match(r'^(?:data)\s*(.*)$', r)
    if m:
        d.label = unquote(m.group(1))
        return
    m = re.match(r'^(?:drop)\s+(.*)$', r)
    if m:
        for nm in m.group(1).split():
            if nm == '_all':
                d.labels.clear()
            d.labels.pop(nm, None)
        return
    m = re.match(r'^(?:list|li|dir)\s*(.*)$', r)
    if m:
        names = m.group(1).split() or list(d.labels)
        for nm in names:
            ip.txt(f'{nm}:\n')
            for k, t in sorted(d.labels.get(nm, {}).items()):
                ip.res(f'{fmt_num(k, "%12.0g")} {t}\n')
        return
    raise StataError('label syntax not supported', 198)


@command('labmask')
def cmd_labmask(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    v = d.resolve(p.body.strip())
    src = d.resolve(p.opts.get('values'))
    lab = {}
    for a, b in zip(d.cols[v], d.cols[src]):
        if not np.isnan(a):
            lab[float(a)] = str(b) if d.isstr(src) else g_fmt(b)
    lname = p.opts.get('lblname') or v
    d.labels[lname] = lab
    d.vallab[v] = lname


@command('format')
def cmd_format(ip, cmd, rest, by):
    toks = rest.split()
    d = ip.data
    if toks and toks[0].startswith('%'):
        fmt, vars_ = toks[0], toks[1:]
    else:
        fmt, vars_ = toks[-1], toks[:-1]
    for v in d.expand_varlist(vars_):
        d.formats[v] = fmt


@command('recode')
def cmd_recode(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    body = p.body
    k = body.find('(')
    vars_ = d.expand_varlist(body[:k].split())
    rules = re.findall(r'\(([^()]*)\)', body[k:])
    mask = ip.mark(p)
    newnames = p.opts.get('generate', 3)
    newnames = newnames.split() if newnames else None
    for vi, v in enumerate(vars_):
        x = d.cols[v]
        out = x.copy()
        done = np.zeros(d.n, dtype=bool)
        lab = {}
        for r in rules:
            lhs, rhs = r.split('=', 1)
            rhs = rhs.strip()
            mlab = re.match(r'^(\S+)\s+"(.*)"$', rhs)
            if mlab:
                newv = float(mlab.group(1))
                lab[newv] = mlab.group(2)
            else:
                newv = float(rhs) if rhs not in ('.',) else np.nan
            sel = np.zeros(d.n, dtype=bool)
            for tok in lhs.split():
                if '/' in tok:
                    a, b = tok.split('/')
                    lo = -np.inf if a == 'min' else float(a)
                    hi = np.inf if b == 'max' else float(b)
                    xx = np.where(np.isnan(x), np.inf, x)
                    sel |= (xx >= lo) & (xx <= hi) & ~np.isnan(x)
                elif tok in ('missing', '.'):
                    sel |= np.isnan(x)
                elif tok == 'nonmissing':
                    sel |= ~np.isnan(x)
                elif tok == 'else' or tok == '*':
                    sel |= True
                else:
                    sel |= x == float(tok)
            sel &= ~done & mask
            out[sel] = newv
            done |= sel
        if newnames:
            nn = newnames[vi]
            d.add_var(nn, np.where(mask, out, np.nan), 'float')
            if lab:
                d.labels[nn] = lab
                d.vallab[nn] = nn
            ip.txt(f'({comma_int(int(mask.sum()))} differences between {v} and {nn})\n')
        else:
            changes = int(np.sum(out != x))
            d.cols[v] = store_cast(out, d.types[v])
            ip.txt(f'({v}: {changes} changes made)\n')


@command('encode')
def cmd_encode(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    v = d.resolve(p.body.strip())
    nm = p.opts.get('generate', 3)
    vals = sorted(set(x for x in d.cols[v] if x != ''))
    mp = {s: i + 1 for i, s in enumerate(vals)}
    d.add_var(nm, np.array([mp.get(x, np.nan) for x in d.cols[v]], dtype=float), 'long')
    d.labels[nm] = {float(i): s for s, i in mp.items()}
    d.vallab[nm] = nm


@command('destring')
def cmd_destring(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    for v in d.expand_varlist(p.body.split()):
        if d.isstr(v):
            vals = np.array([E._real(str(x)) if str(x) != '' else np.nan for x in d.cols[v]])
            if p.opts.has('replace'):
                d.types[v] = 'double'
                d.cols[v] = vals
                d.formats[v] = '%10.0g'


@command('tostring')
def cmd_tostring(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    for v in d.expand_varlist(p.body.split()):
        if not d.isstr(v):
            vals = np.array([g_fmt(x) if not np.isnan(x) else '' for x in d.cols[v]], dtype=object)
            d.types[v] = 'str%d' % max(1, max((len(s) for s in vals), default=1))
            d.cols[v] = vals


# ------------------------------------------------------------------ use / save / import
@command('use')
def cmd_use(ip, cmd, rest, by):
    p = parse_command(rest)
    fn = p.using if p.using is not None else unquote(p.body)
    if p.using is not None and p.body.strip():
        vars_ = p.body.split()
    else:
        vars_ = None
    if ip.data.n and not p.opts.has('clear') and False:
        raise StataError('no; dataset in memory has changed since last saved', 4)
    d = _load_dataset(ip, fn)
    if vars_:
        keep = d.expand_varlist(vars_)
        d.drop_vars([v for v in d.vars if v not in keep])
    if p.if_exp or p.in_range:
        old = ip.data
        ip.data = d
        m = ip.mark(p, d)
        d.keep_obs(m)
        ip.data = old
    if vars_ or p.if_exp or p.in_range:
        d.saved_fp = d.fingerprint()      # use with a subset is not a change (Stata)
    ip.data = d
    if d.label:
        ip.txt(f'({d.label})\n')


def _load_dataset(ip, fn):
    fn = fn.strip()
    if fn.startswith('http'):
        base = os.path.basename(fn)
        if not os.path.splitext(base)[1]:
            base += '.dta'
            fn += '.dta'
        ip.ensure_example(base)
        local = ip.path(base, must_exist=False)
        for cand in (local, os.path.join(ip.workdir, 'data', base), os.path.join(ip.workdir, base),
                     os.path.join('/examples/data', base)):
            if os.path.exists(cand):
                d = read_dta(cand)
                d.filename = base
                return d
        try:
            from .web import fetch_bytes
            data = fetch_bytes(fn)
            with open(local, 'wb') as f:
                f.write(data)
            d = read_dta(local)
            d.filename = base
            return d
        except Exception as e:  # noqa: BLE001
            raise StataError(f'file {fn} could not be opened ({e})', 601)
    path = ip.path(fn, must_exist=True, ext='.dta')
    d = read_dta(path)
    d.filename = os.path.basename(path)
    return d


@command('webuse', 'sysuse')
def cmd_webuse(ip, cmd, rest, by):
    p = parse_command(rest)
    nm = unquote(p.body.strip())
    if not nm.endswith('.dta'):
        nm += '.dta'
    ip.ensure_example(nm)
    for cand in (os.path.join(ip.workdir, 'data', nm), os.path.join(ip.workdir, nm), os.path.join('/examples/data', nm)):
        if os.path.exists(cand):
            d = read_dta(cand)
            # Stata names the source: the stata-press URL for webuse, the base ado folder for sysuse
            d.filename = ('https://www.stata-press.com/data/r19/' + nm) if cmd == 'webuse' else nm
            ip.data = d
            if d.label:
                ip.txt(f'({d.label})\n')
            return
    try:
        from .web import fetch_bytes
        raw = fetch_bytes('https://www.stata-press.com/data/r18/' + nm)
        path = os.path.join(ip.workdir, 'data', nm)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(raw)
        d = read_dta(path)
        d.filename = nm
        ip.data = d
    except Exception as e:  # noqa: BLE001
        raise StataError(f'file {nm} not found\n(Trình duyệt chặn tải trực tiếp từ stata-press.com. Hãy tải '
                         f'https://www.stata-press.com/data/r18/{nm} về máy rồi đặt vào thư mục làm việc '
                         f'hoặc kéo thả vào web, sau đó chạy lại.)', 601)


@command('save')
def cmd_save(ip, cmd, rest, by):
    p = parse_command(rest)
    fn = unquote(p.body.strip()) or ip.data.filename
    path = ip.path(fn, ext='.dta')
    existed = os.path.exists(path)
    shown = fn if os.path.splitext(fn)[1] else fn + '.dta'
    if existed and not p.opts.has('replace'):
        raise StataError(f'file {shown} already exists', 602)
    if p.opts.has('replace') and not existed:
        ip.txt(f'(file {shown} not found)\n')
    dd = os.path.dirname(path)
    if dd:
        os.makedirs(dd, exist_ok=True)
    write_dta(ip.data, path)
    ip.data.filename = os.path.basename(path)
    import datetime as _dt
    _now = _dt.datetime.now()
    ip.data.timestamp = f'{_now.day} {_now.strftime("%b %Y %H:%M")}'
    ip.data.saved_fp = ip.data.fingerprint()
    # a file whose extension is not .dta (a tempfile such as /tmp/St123.000001) is "saved as .dta format"
    ip.txt(f'file {shown} saved' + ('\n' if shown.lower().endswith('.dta') else ' as .dta format\n'))


def _colname_to_idx(c):
    n = 0
    for ch in c.upper():
        n = n * 26 + ord(ch) - 64
    return n - 1


def _stata_name(raw, used, k, case):
    import unicodedata
    nm = str(raw).strip()
    nm = unicodedata.normalize('NFKD', nm.replace('đ', 'd').replace('Đ', 'D')).encode('ascii', 'ignore').decode()
    nm = re.sub(r'[^A-Za-z0-9_]', '_', nm)
    nm = re.sub(r'_+', '_', nm).strip('_')
    if case == 'lower':
        nm = nm.lower()
    elif case == 'upper':
        nm = nm.upper()
    if not nm or nm[0].isdigit():
        nm = ('_' + nm) if nm else f'v{k + 1}'
    nm = nm[:32]
    base, j = nm, 1
    while nm in used:
        nm = f'{base[:30]}{j}'
        j += 1
    used.add(nm)
    return nm


def _frame_to_data(ip, df, names_from, case, allstring=False, strcols=(), realtype='double'):
    """strcols: 0-based column positions kept as strings (import delimited, stringcols(numlist))."""
    import pandas as pd
    d = Data()
    d.n = len(df)
    used = set()
    for k, c in enumerate(df.columns):
        raw = names_from[k] if names_from is not None else None
        good = raw is not None and str(raw).strip() not in ('', 'nan', 'None')
        nm = _stata_name(raw, used, k, case) if good else _stata_name(f'v{k + 1}', used, k, 'preserve')
        col = df[c]
        num = pd.to_numeric(col, errors='coerce')
        nonnull = col.notna() & (col.astype(str).str.strip() != '')
        if allstring or k in strcols or (nonnull.sum() and num[nonnull].isna().any()):
            vals = np.array(['' if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x) for x in col], dtype=object)
            d.add_var(nm, vals, 'str%d' % max(1, max((len(s_) for s_ in vals), default=1)))
        else:
            a = num.to_numpy(dtype=float)
            ok = a[~np.isnan(a)]
            if ok.size and np.all(ok == np.trunc(ok)):
                mx, mn = ok.max(), ok.min()
                t = 'byte' if (mx <= 100 and mn >= -127) else ('int' if (mx <= 32740 and mn >= -32767) else
                                                               ('long' if abs(mx) < 2.1e9 and abs(mn) < 2.1e9 else 'double'))
            else:
                t = realtype     # import delimited: float unless asdouble (Stata 19)
            d.add_var(nm, a, t)
        if good and str(raw) != nm:
            d.varlab[nm] = str(raw)[:80]
    return d


@command('import', 'insheet')
def cmd_import(ip, cmd, rest, by):
    import pandas as pd
    p = parse_command(rest)
    if cmd == 'insheet':
        kind = 'delimited'
        body = p.body
    else:
        bb = p.body.split(None, 1)
        kind = bb[0] if bb else ''
        body = bb[1] if len(bb) > 1 else ''
    fn = p.using if p.using is not None else unquote(body.strip())
    path = ip.path(fn, must_exist=True)
    o = p.opts
    if kind.startswith('exc'):
        sheet = unquote(o.get('sheet') or '') or 0
        try:
            raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
        except ImportError:
            raise StataError('import excel needs openpyxl (loading...) — run the command again', 198)
        cr = o.get('cellrange')
        if cr:
            m = re.match(r'^([A-Za-z]+)(\d+)?(?::([A-Za-z]+)(\d+)?)?$', cr.strip())
            c0 = _colname_to_idx(m.group(1))
            r0 = int(m.group(2)) - 1 if m.group(2) else 0
            c1 = _colname_to_idx(m.group(3)) + 1 if m.group(3) else raw.shape[1]
            r1 = int(m.group(4)) if m.group(4) else raw.shape[0]
            raw = raw.iloc[r0:r1, c0:c1]
        raw = raw.dropna(how='all').dropna(axis=1, how='all')
        if o.has('firstrow'):
            names = list(raw.iloc[0])
            df = raw.iloc[1:].reset_index(drop=True)
        else:
            names = [_excel_col(raw.columns.get_loc(c)) for c in raw.columns] if False else \
                [None] * raw.shape[1]
            df = raw.reset_index(drop=True)
            if names[0] is None:
                names = [_excel_letter(k + (_colname_to_idx(re.match(r'[A-Za-z]+', cr).group(0)) if cr else 0)) for k in range(raw.shape[1])]
        case = (o.get('case') or 'preserve').strip()
        d = _frame_to_data(ip, df, names, case, allstring=o.has('allstring'))
        for k, nm in enumerate(d.vars):
            if not o.has('firstrow'):
                d.varlab.pop(nm, None)
    elif kind.startswith('delim') or kind == '':
        delim = o.get('delimiters', 5)
        delim = unquote(delim) if delim else None
        if delim in ('tab', '\\t'):
            delim = '\t'
        enc = unquote(o.get('encoding') or 'utf-8')
        if not o.get('encoding'):
            # Stata detects the encoding when none is given and says which one it picked
            try:
                with open(path, 'rb') as fh_:
                    fh_.read().decode('utf-8')
                ip.txt('(encoding automatically selected: UTF-8)\n')
            except (UnicodeDecodeError, OSError):
                enc = 'latin-1'
                ip.txt('(encoding automatically selected: ISO-8859-1)\n')
        vn = (o.get('varnames') or '1').strip()
        try:
            raw = pd.read_csv(path, sep=delim, header=None, dtype=str, encoding=enc, engine='python',
                              keep_default_na=False, skipinitialspace=True)
        except (UnicodeDecodeError, LookupError):
            raw = pd.read_csv(path, sep=delim, header=None, dtype=str, encoding='latin-1', engine='python',
                              keep_default_na=False)
        if vn == 'nonames':
            names = [None] * raw.shape[1]
            df = raw
        else:
            r = int(vn) - 1
            names = list(raw.iloc[r])
            df = raw.iloc[r + 1:].reset_index(drop=True)
        rr = o.get('rowrange')
        if rr:
            a_, _, b_ = rr.partition(':')
            df = df.iloc[(int(a_) - 2 if a_ else 0):(int(b_) - 1 if b_ else None)]
        df = df.replace({'': None, 'NA': None, '.': None})
        case = (o.get('case') or 'lower').strip()
        sc = (o.get('stringcols') or '').strip()
        strcols = ()
        if sc and sc != '_all':
            # stringcols(3) / stringcols(1 3/5): 1-based column numbers (previously ignored)
            strcols = {int(x) - 1 for x in parse_numlist(sc)}
        d = _frame_to_data(ip, df, names, case, allstring=sc == '_all', strcols=strcols,
                           realtype='double' if o.has('asdouble') else 'float')
    else:
        raise StataError(f'import {kind} not supported', 198)
    if ip.data.n and not o.has('clear') and False:
        raise StataError('no; dataset in memory has changed since last saved', 4)
    d.filename = os.path.basename(path)
    ip.data = d
    ip.txt(f'({len(d.vars)} var{"s" if len(d.vars) != 1 else ""}, {comma_int(d.n)} obs)\n')


def _excel_letter(k):
    s_ = ''
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        s_ = chr(65 + r) + s_
    return s_


def _excel_col(k):
    return _excel_letter(k)


@command('export', 'outsheet')
def cmd_export2(ip, cmd, rest, by):
    import pandas as pd
    p = parse_command(rest)
    body = p.body.split()
    if cmd == 'outsheet':
        kind, vlist = 'delimited', body
    else:
        kind, vlist = (body[0] if body else ''), body[1:]
    d = ip.data
    if p.using is None:
        # export excel/delimited filename (without using): exports all variables
        fn = p.body.split(None, 1)[1].strip() if cmd != 'outsheet' and len(p.body.split(None, 1)) > 1 else ''
        if not fn:
            raise StataError('using required', 100)
        p.using, vlist = unquote(fn), []
    vars_ = d.expand_varlist(vlist) if vlist else list(d.vars)
    m = ip.mark(p)
    path = ip.path(p.using)
    if os.path.exists(path) and not p.opts.has('replace') and not kind.startswith('exc'):
        raise StataError(f'file {p.using} already exists', 602)
    nolab = p.opts.has('nolabel')
    cols = {}
    for v in vars_:
        x = d.cols[v][m]
        if d.isstr(v):
            cols[v] = list(x)
        else:
            out = []
            for val in x:
                if np.isnan(val):
                    out.append(None)
                else:
                    t = None if nolab else d.value_text(v, val)
                    out.append(t if t is not None else (int(val) if val == int(val) else float(val)))
            cols[v] = out
    df = pd.DataFrame(cols)
    if kind.startswith('exc'):
        fr = (p.opts.get('firstrow') or '').strip()
        if fr.startswith('varl'):
            df.columns = [d.varlab.get(v) or v for v in vars_]
        sheet = unquote(p.opts.get('sheet') or 'Sheet1').split(',')[0].strip('"')
        header = bool(fr)
        mode = 'a' if (os.path.exists(path) and not p.opts.has('replace')) else 'w'
        kw = {'if_sheet_exists': 'replace'} if mode == 'a' else {}
        with pd.ExcelWriter(path, engine='openpyxl', mode=mode, **kw) as w:
            df.to_excel(w, sheet_name=sheet, index=False, header=header)
    elif kind.startswith('delim') or cmd == 'outsheet':
        delim = unquote(p.opts.get('delimiter') or ',')
        if delim == 'tab':
            delim = '\t'
        df.to_csv(path, index=False, sep=delim, header=not p.opts.has('novarnames'))
    else:
        raise StataError(f'export {kind} not supported', 198)
    ip.txt(f'file {p.using} saved\n')


# ------------------------------------------------------------------ merge / append
@command('merge')
def cmd_merge(ip, cmd, rest, by):
    p = parse_command(rest)
    m = re.match(r'^\s*(1:1|m:1|1:m|m:m)\s+(.*)$', p.body)
    if not m:
        raise StataError('merge syntax: merge 1:1 varlist using filename', 198)
    kind = m.group(1)
    d = ip.data
    keys = d.expand_varlist(m.group(2).split())
    u = _load_dataset(ip, p.using)
    for k in keys:
        if k not in u.cols:
            raise StataError(f'variable {k} not found in using data', 111)
    # key variables take the wider storage type of master and using, as Stata says
    rank = {'byte': 0, 'int': 1, 'long': 2, 'float': 3, 'double': 4}
    newtypes = {}
    for k in keys:
        tm, tu = d.types[k], u.types[k]
        if tm == tu:
            continue
        if tm in rank and tu in rank:
            if rank[tu] > rank[tm]:
                nt = 'double' if {tm, tu} == {'long', 'float'} else tu
            elif {tm, tu} == {'long', 'float'}:
                nt = 'double'
            else:
                continue
        elif tm.startswith('str') and tu.startswith('str'):
            wm = 2045 if tm == 'strL' else int(tm[3:])
            wu = 2045 if tu == 'strL' else int(tu[3:])
            if wu <= wm:
                continue
            nt = tu
        else:
            continue
        newtypes[k] = nt
        ip.txt(f"(variable {k} was {tm}, now {nt} to accommodate using data's values)\n")

    def keytuples(dd):
        return [tuple((dd.cols[k][i] if dd.isstr(k) else float(dd.cols[k][i])) for k in keys) for i in range(dd.n)]
    km = keytuples(d)
    ku = keytuples(u)
    if kind[2] == '1':
        if len(set(ku)) != len(ku):
            raise StataError('variable(s) ' + ' '.join(keys) + ' do not uniquely identify observations in the using data', 459)
    if kind[0] == '1':
        if len(set(km)) != len(km):
            raise StataError('variable(s) ' + ' '.join(keys) + ' do not uniquely identify observations in the master data', 459)
    umap = {}
    for i, t in enumerate(ku):
        umap.setdefault(t, []).append(i)
    rows_m, rows_u, merge = [], [], []
    used = set()
    for i, t in enumerate(km):
        js = umap.get(t)
        if js:
            for j in (js if kind == '1:m' else js[:1]):
                rows_m.append(i)
                rows_u.append(j)
                merge.append(3)
                used.add(j)
        else:
            rows_m.append(i)
            rows_u.append(-1)
            merge.append(1)
    for j in range(u.n):
        if j not in used:
            rows_m.append(-1)
            rows_u.append(j)
            merge.append(2)
    rows_m = np.array(rows_m, dtype=int)
    rows_u = np.array(rows_u, dtype=int)
    merge = np.array(merge, dtype=float)
    upd = p.opts.has('update')
    keep_opt = p.opts.get('keep')
    sel = np.ones(len(merge), dtype=bool)
    if keep_opt:
        allowed = set()
        for t in keep_opt.split():
            if t.startswith('mat') or t == '3':
                allowed.add(3)
            if t.startswith('mas') or t == '1':
                allowed.add(1)
            if t.startswith('us') or t == '2':
                allowed.add(2)
        sel = np.isin(merge, list(allowed))
    nd = Data()
    n = int(sel.sum())
    nd.n = n
    rm, ru, mg = rows_m[sel], rows_u[sel], merge[sel]
    for v in d.vars:
        col = d.cols[v]
        if d.isstr(v):
            vals = np.array([col[i] if i >= 0 else '' for i in rm], dtype=object)
        else:
            vals = np.array([col[i] if i >= 0 else np.nan for i in rm], dtype=float)
        if v in keys:
            ucol = u.cols[v]
            for k in range(n):
                if rm[k] < 0:
                    vals[k] = ucol[ru[k]]
        nd.vars.append(v)
        nd.cols[v] = vals
        nd.types[v] = newtypes.get(v, d.types[v])
        nd.formats[v] = d.formats[v]
        if v in d.varlab:
            nd.varlab[v] = d.varlab[v]
        if v in d.vallab:
            nd.vallab[v] = d.vallab[v]
    for v in u.vars:
        if v in keys:
            continue
        col = u.cols[v]
        if v in nd.cols:
            if upd:
                cur = nd.cols[v]
                for k in range(n):
                    if ru[k] >= 0 and (cur[k] == '' if u.isstr(v) else np.isnan(cur[k])):
                        cur[k] = col[ru[k]]
            continue
        if u.isstr(v):
            vals = np.array([col[i] if i >= 0 else '' for i in ru], dtype=object)
        else:
            vals = np.array([col[i] if i >= 0 else np.nan for i in ru], dtype=float)
        nd.vars.append(v)
        nd.cols[v] = vals
        nd.types[v] = u.types[v]
        nd.formats[v] = u.formats[v]
        if v in u.varlab:
            nd.varlab[v] = u.varlab[v]
        if v in u.vallab:
            nd.vallab[v] = u.vallab[v]
    nd.labels = dict(d.labels)
    for k, v in u.labels.items():
        nd.labels.setdefault(k, v)
    nd.label = d.label
    nd.ts = d.ts
    nd.filename = d.filename
    if not p.opts.has('nogenerate') and not p.opts.has('nogen'):
        gname = p.opts.get('generate', 3) or '_merge'
        nd.add_var(gname, mg, 'byte')
        nd.labels['_merge'] = {1.0: 'Master only (1)', 2.0: 'Using only (2)', 3.0: 'Matched (3)'}
        nd.vallab[gname] = '_merge'
    ip.data = nd
    # the report counts the observations kept (keep() applied), as Stata does
    n1, n2, n3 = int((mg == 1).sum()), int((mg == 2).sum()), int((mg == 3).sum())
    if not p.opts.has('noreport'):
        ip.txt('\n    Result                      Number of obs\n')
        ip.txt('    -----------------------------------------\n')
        nogen = p.opts.has('nogenerate') or p.opts.has('nogen')
        tag = (lambda k: '  ') if nogen else (lambda k: f'  (_merge=={k})')
        ip.txt(f'    Not matched              {comma_int(n1 + n2):>16}\n')
        if n1 + n2:
            # Stata: from master/using lines and a blank line only when some are not matched
            ip.txt(f'        from master          {comma_int(n1):>16}{tag(1)}\n')
            ip.txt(f'        from using           {comma_int(n2):>16}{tag(2)}\n')
            ip.txt('\n')
        ip.txt(f'    Matched                  {comma_int(n3):>16}{tag(3)}\n')
        ip.txt('    -----------------------------------------\n')


@command('append')
def cmd_append(ip, cmd, rest, by):
    p = parse_command(rest)
    files = split_top(p.using) if p.using else []
    d = ip.data
    for fn in files:
        u = _load_dataset(ip, unquote(fn))
        n0, n1 = d.n, u.n
        for v in d.vars:
            if v in u.cols:
                if d.isstr(v) != u.isstr(v):
                    raise StataError(f'variable {v} is str in one dataset and numeric in other', 106)
                d.cols[v] = np.concatenate([d.cols[v], u.cols[v]])
            else:
                fill = np.array([''] * n1, dtype=object) if d.isstr(v) else np.full(n1, np.nan)
                d.cols[v] = np.concatenate([d.cols[v], fill])
        for v in u.vars:
            if v not in d.cols:
                fill = np.array([''] * n0, dtype=object) if u.isstr(v) else np.full(n0, np.nan)
                d.vars.append(v)
                d.cols[v] = np.concatenate([fill, u.cols[v]])
                d.types[v] = u.types[v]
                d.formats[v] = u.formats[v]
                if v in u.varlab:
                    d.varlab[v] = u.varlab[v]
        for k, v in u.labels.items():
            d.labels.setdefault(k, v)
        d.n = n0 + n1
        d.sortedby = []


# ------------------------------------------------------------------ collapse
_STATS = ('mean', 'sd', 'sum', 'rawsum', 'count', 'min', 'max', 'median', 'first', 'last', 'firstnm',
          'lastnm', 'semean', 'sebinomial', 'iqr', 'p1', 'p5', 'p10', 'p25', 'p50', 'p75', 'p90', 'p95', 'p99')


@command('collapse')
def cmd_collapse(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    byv = d.expand_varlist(p.opts.get('by').split()) if p.opts.has('by') else []
    mask = ip.mark(p)
    w = None
    if p.weight:
        w = np.asarray(E.eval_expr(p.weight[1], E.Ctx(ip, d)), dtype=float) * np.ones(d.n)
    specs = []
    stat = 'mean'
    for tok in split_top(re.sub(r'\s*=\s*', '=', p.body)):
        m = re.match(r'^\((\w+)\)$', tok)
        if m:
            stat = m.group(1)
            continue
        if '=' in tok:
            nn, src = tok.split('=', 1)
            specs.append((stat, nn, d.resolve(src)))
        else:
            for v in d.expand_varlist([tok]):
                specs.append((stat, v, v))
    if byv:
        keys = list(zip(*[d.cols[v] if d.isstr(v) else d.cols[v].astype(float) for v in byv]))
    else:
        keys = [()] * d.n
    groups = {}
    for i, k in enumerate(keys):
        if mask[i]:
            kk = tuple((np.inf if (not isinstance(x, str) and np.isnan(x)) else x) for x in k)
            groups.setdefault(kk, []).append(i)
    gkeys = sorted(groups.keys(), key=lambda t: tuple((0, x) if isinstance(x, str) else (1, x) for x in t))
    nd = Data()
    nd.n = len(gkeys)
    for j, v in enumerate(byv):
        vals = [k[j] for k in gkeys]
        if d.isstr(v):
            nd.add_var(v, np.array(vals, dtype=object), d.types[v])
        else:
            nd.add_var(v, np.array([np.nan if x == np.inf else x for x in vals], dtype=float), d.types[v])
        if v in d.formats:
            nd.formats[v] = d.formats[v]
        if v in d.varlab:
            nd.varlab[v] = d.varlab[v]
        if v in d.vallab:
            nd.vallab[v] = d.vallab[v]
    for stat, nn, src in specs:
        x = d.cols[src].astype(float)
        out = np.full(nd.n, np.nan)
        for gi, k in enumerate(gkeys):
            idx = np.array(groups[k])
            xv = x[idx]
            ok = ~np.isnan(xv)
            ww = w[idx] if w is not None else np.ones(len(idx))
            ok &= ~np.isnan(ww)
            xs, wsel = xv[ok], ww[ok]
            if stat == 'mean':
                out[gi] = np.sum(xs * wsel) / np.sum(wsel) if xs.size and np.sum(wsel) > 0 else np.nan
            elif stat in ('sum', 'rawsum'):
                out[gi] = np.sum(xs * (wsel if stat == 'sum' and p.weight and p.weight[0] != 'aweight' else 1))
            elif stat == 'count':
                out[gi] = xs.size
            elif stat == 'sd':
                if xs.size > 1:
                    mu = np.sum(xs * wsel) / np.sum(wsel)
                    V = np.sum(wsel * (xs - mu) ** 2) / np.sum(wsel) * xs.size / (xs.size - 1)
                    out[gi] = np.sqrt(V)
            elif stat == 'semean':
                if xs.size > 1:
                    out[gi] = xs.std(ddof=1) / np.sqrt(xs.size)
            elif stat == 'min':
                out[gi] = xs.min() if xs.size else np.nan
            elif stat == 'max':
                out[gi] = xs.max() if xs.size else np.nan
            elif stat in ('median', 'p50'):
                out[gi] = _stata_pctile(xs, 50) if xs.size else np.nan
            elif re.match(r'^p\d+$', stat):
                out[gi] = _stata_pctile(xs, float(stat[1:])) if xs.size else np.nan
            elif stat == 'iqr':
                out[gi] = _stata_pctile(xs, 75) - _stata_pctile(xs, 25) if xs.size else np.nan
            elif stat in ('first', 'firstnm'):
                out[gi] = x[idx][0] if stat == 'first' else (xs[0] if xs.size else np.nan)
            elif stat in ('last', 'lastnm'):
                out[gi] = x[idx][-1] if stat == 'last' else (xs[-1] if xs.size else np.nan)
        t = 'double' if stat not in ('count',) else 'long'
        if stat in ('min', 'max', 'first', 'last', 'firstnm', 'lastnm', 'median', 'p50') and d.types.get(src) in ('byte', 'int', 'long', 'float'):
            t = d.types[src]
        if stat == 'mean' and d.types.get(src) != 'double':
            t = 'float'
        nd.add_var(nn, out, t)
        if stat not in ('count',) and src in d.formats and not d.isstr(src):
            nd.formats[nn] = d.formats[src]      # Stata's collapse keeps the display format
        lab = d.varlab.get(src, src)
        nd.varlab[nn] = f'({stat}) {lab}' if nn != src or stat != 'mean' else f'(mean) {lab}'
    nd.labels = dict(d.labels)
    ip.data = nd
    ip.data.sortedby = list(byv)


# ------------------------------------------------------------------ describe
def _desc_var_lines(ip, d, vars_):
    for v in vars_:
        name = abbrev(v, 15)
        ip.res(f'{name:<16}')
        lab = d.varlab.get(v, '')
        head = f'{d.types[v]:<8}{d.formats.get(v, ""):<11}{(d.vallab.get(v, "") or "")[:10]:<11}'
        vl = d.vallab.get(v, '') or ''
        if len(vl) > 10:
            # a long value-label name is shown in full; the variable label goes to the next line
            ip.txt(f'{d.types[v]:<8}{d.formats.get(v, ""):<11}{vl}\n')
            if lab:
                for q in _desc_wrap(lab, 33, 31):
                    ip.txt(' ' * 46 + q + '\n')
        elif len(lab) <= 79 - 46:
            ip.txt(head + lab + '\n')
        else:
            # Stata wraps long variable labels, continuation lines start at column 49
            lines = _desc_wrap(lab, 33, 31)
            ip.txt(head + lines[0] + '\n')
            for q in lines[1:]:
                ip.txt(' ' * 48 + q + '\n')


def _desc_wrap(text, w1, w2):
    """Word wrap with a first-line width w1 and continuation width w2."""
    if len(text) <= w1:
        return [text]
    lines, cur = [], ''
    for w in text.split():
        width = w1 if not lines else w2
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += ' ' + w
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _dta_width(d):
    w = 0
    for v in d.vars:
        t = d.types[v]
        if is_str_type(t):
            try:
                w += int(t[3:])
            except ValueError:
                w += 8
        else:
            w += {'byte': 1, 'int': 2, 'long': 4, 'float': 4, 'double': 8}.get(t, 8)
    return w


@command('describe')
def cmd_describe(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body)) if p.body.strip() else d.vars
    short = p.opts.has('short', 2)
    changed = d.changed()
    if not p.body.strip() or short:
        fn = d.filename or ''
        if fn:
            ip.txt(f'\nContains data from ')
            ip.res(fn + '\n')
        else:
            ip.txt('\nContains data\n')
        # the data label starts in column 47 and wraps (continuation lines in column 49)
        lab = _desc_wrap(d.label, 33, 31) if d.label else []
        # (Stata pads these two lines to column 46 even without data label or time stamp)
        ip.txt(f' Observations: {comma_int(d.n):>13}' + ' ' * 18 + (lab[0] if lab else '') + '\n')
        for q in lab[1:]:
            ip.txt(' ' * 48 + q + '\n')
        ts = (getattr(d, 'timestamp', '') or '').strip()
        ip.txt(f'    Variables: {len(d.vars):>13}' + ' ' * 18 + ts + '\n')
        if not short and ('note0' in d.chars.get('_dta', {}) or d.notes):
            ip.txt(' ' * 46 + '(_dta has notes)\n')
    if not short:
        if not p.body.strip():
            ip.txt('-' * 79 + '\n')
        else:
            ip.txt('\n')
        ip.txt('Variable      Storage   Display    Value\n')
        ip.txt('    name         type    format    label      Variable label\n')
        ip.txt('-' * 79 + '\n')
        _desc_var_lines(ip, d, vars_)
    if not p.body.strip() or short:
        if not short:
            ip.txt('-' * 79 + '\n')
        sb = '  '.join(d.sortedby)
        ip.txt(f'Sorted by: {sb}\n')
        if changed:
            ip.txt('     Note: Dataset has changed since last saved.\n')
    full = not p.body.strip() or short
    ip.set_r(scalars={'changed': 1 if changed else 0, 'width': _dta_width(d), 'k': len(d.vars), 'N': d.n},
             macros={'datalabel': d.label} if (d.label and full) else None)


@command('count')
def cmd_count(ip, cmd, rest, by):
    p = parse_command(rest)
    byc = _by_ctx(ip, by)
    m = ip.mark(p, ip.data, byc)
    if by:
        gid = byc[0]
        for g in range(int(gid.max()) + 1 if len(gid) else 0):
            sel = gid == g
            first = np.flatnonzero(sel)[0]
            hdr = ', '.join(f'{v} = {_valtxt(ip.data, v, ip.data.cols[v][first])}' for v in by)
            ip.txt(('\n' if g == 0 else '') + '-' * (ip.linesize or 80) + f'\n-> {hdr}\n')
            ip.res(f'  {comma_int(int(m[sel].sum()))}\n')
    n = int(m.sum())
    if not by:
        ip.res(f'  {comma_int(n)}\n')
    ip.set_r(scalars={'N': n})


def _valtxt(d, v, x):
    if d.isstr(v):
        return x
    t = d.value_text(v, x)
    return t if t is not None else g_fmt(x)


@command('list')
def cmd_list(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body)) if p.body.strip() else list(d.vars)
    m = ip.mark(p)
    idx = np.flatnonzero(m)
    nolab = p.opts.has('nolabel')
    sepby = p.opts.get('sepby')
    sepby = d.expand_varlist(sepby.split()) if sepby else None
    cols = []
    for v in vars_:
        vals = []
        for i in idx:
            x = d.cols[v][i]
            if d.isstr(v):
                vals.append(str(x))
            else:
                t = None if nolab else d.value_text(v, x)
                if t is not None:
                    vals.append(t)
                else:
                    f = d.formats.get(v, '%9.0g')
                    vals.append(fmt_num(x, f).strip())
        w = max([len(abbrev(v, 8))] + [len(s) for s in vals]) if vals else len(v)
        w = min(w, 32)
        cols.append((abbrev(v, max(8, min(w, 12))), vals, w,
                     d.isstr(v) and str(d.formats.get(v, '')).startswith('%-')))
    if not idx.size:
        return
    total = sum(c[2] + 3 for c in cols) - 1
    noobs = p.opts.has('noobs')
    width = max(len(str(idx[-1] + 1)), 3) + 1
    pad = '  ' if noobs else ' ' * (width + 1)
    if p.opts.has('clean'):
        # Stata: the boxed layout with the frame removed ("|" -> " ", no rules)
        def row(cells):
            return ''.join((' ' + (v[:c[2]].ljust(c[2]) if c[3] else v[:c[2]].rjust(c[2])) + ' '
                            + ('' if k == len(cols) - 1 else ' ')) for k, (v, c) in enumerate(zip(cells, cols))).rstrip().ljust(total)
        ip.txt('\n' + pad + ' ' + row([c[0] for c in cols]) + ' \n')
        for r, i in enumerate(idx):
            ip.txt(pad + ' ' if noobs else f'{str(i + 1) + ".":>{width}}  ')
            ip.res(row([c[1][r] for c in cols]))
            ip.txt(' \n')
        return
    ip.txt('\n' + pad + '+' + '-' * total + '+\n')
    ip.txt(pad + '|' + ''.join((' ' + (c[0][:c[2]].ljust(c[2]) if c[3] else c[0][:c[2]].rjust(c[2])) + ' ' + ('' if k == len(cols) - 1 else ' ')) for k, c in enumerate(cols)).rstrip().ljust(total) + '|\n')
    ip.txt(pad + '|' + '-' * total + '|\n')
    prevkey = None
    for r, i in enumerate(idx):
        if sepby:
            key = tuple(d.cols[v][i] for v in sepby)
            if prevkey is not None and key != prevkey:
                ip.txt(pad + '|' + '-' * total + '|\n')
            prevkey = key
        elif r and r % 5 == 0 and not p.opts.has('separator') and not p.opts.has('sep'):
            ip.txt(pad + '|' + '-' * total + '|\n')
        line = ''.join((' ' + (c[1][r][:c[2]].ljust(c[2]) if c[3] else c[1][r][:c[2]].rjust(c[2])) + ' ' + ('' if k == len(cols) - 1 else ' ')) for k, c in enumerate(cols))
        ip.txt(pad + '|' if noobs else f'{str(i + 1) + ".":>{width}} |')
        ip.res(line.rstrip().ljust(total))
        ip.txt('|\n')
    ip.txt(pad + '+' + '-' * total + '+\n')


@command('browse', 'edit')
def cmd_browse(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body)) if p.body.strip() else list(d.vars)
    m = ip.mark(p)
    ip.browse_request = (vars_, np.flatnonzero(m))
    ip.txt('(Data Browser opened in the "Data" tab)\n')


@command('codebook')
def cmd_codebook(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body)) if p.body.strip() else d.vars
    for v in vars_:
        ip.txt('-' * 79 + '\n')
        ip.res(f'{v}')
        ip.txt(f'{d.varlab.get(v, "(unlabeled)"):>{79 - len(v)}}\n')
        ip.txt('-' * 79 + '\n\n')
        x = d.cols[v]
        if d.isstr(v):
            uniq = len(set(x))
            miss = int(np.sum(x == ''))
            ip.txt(f'{"Type:":>20} String ({d.types[v]})\n\n')
            ip.txt(f'{"Unique values:":>20} {uniq:<12}Missing "": {miss}/{comma_int(d.n)}\n\n')
            continue
        ok = x[~np.isnan(x)]
        uniq = np.unique(ok)
        miss = int(np.isnan(x).sum())
        ip.txt(f'{"Type:":>20} Numeric ({d.types[v]})\n')
        if v in d.vallab:
            ip.txt(f'{"Label:":>20} {d.vallab[v]}\n')
        ip.txt('\n')
        if ok.size:
            ip.txt(f'{"Range:":>20} [{g_fmt(ok.min())},{g_fmt(ok.max())}]{"Units:":>20} {_units(ok)}\n')
        ip.txt(f'{"Unique values:":>20} {comma_int(len(uniq)):<16}Missing .: {comma_int(miss)}/{comma_int(d.n)}\n\n')
        if len(uniq) <= 9 or (p.opts.has('tab') and len(uniq) <= int(p.opts.get('tab') or 9)):
            ip.txt(f'{"Tabulation:":>20} Freq.   Value\n')
            for u in uniq:
                c = int(np.sum(ok == u))
                lab = d.value_text(v, u)
                ip.res(f'{comma_int(c):>27}  ')
                ip.txt(f'{g_fmt(u):>8}' + (f'  {lab}' if lab else '') + '\n')
            if miss:
                ip.res(f'{comma_int(miss):>27}  ')
                ip.txt(f'{".":>8}\n')
        elif ok.size:
            from .cmds_data import _stata_pctile as pc
            ip.txt(f'{"Mean:":>20} {g_fmt(ok.mean())}\n{"Std. dev.:":>20} {g_fmt(ok.std(ddof=1) if ok.size > 1 else np.nan)}\n\n')
            ip.txt(f'{"Percentiles:":>20}{"10%":>10}{"25%":>10}{"50%":>10}{"75%":>10}{"90%":>10}\n')
            ip.res(' ' * 20 + ''.join(f'{g_fmt(pc(ok, q)):>10}' for q in (10, 25, 50, 75, 90)) + '\n')
        ip.txt('\n')


def _units(ok):
    for u in (1, 0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6, 1e-7):
        if np.allclose(ok / u, np.round(ok / u), atol=1e-6):
            return g_fmt(u)
    return '1.000e-07'


@command('misstable')
def cmd_misstable(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    parts = p.body.split()
    sub = parts[0] if parts else 'summarize'
    vars_ = d.expand_varlist(parts[1:]) if len(parts) > 1 else [v for v in d.vars if not d.isstr(v)]
    if sub.startswith('sum'):
        ip.txt(f'{"Obs<.":>63}\n')
        ip.txt(f'{"+------------------------------":>79}\n')
        ip.txt(f'{"|":>48} | Unique\n')
        ip.txt('    Variable |     Obs=.     Obs>.     Obs<.  | values        Min         Max\n')
        ip.txt('-------------+--------------------------------+------------------------------\n')
        for v in vars_:
            x = d.cols[v]
            miss = int(np.isnan(x).sum())
            if not miss:
                continue
            ok = x[~np.isnan(x)]
            ip.txt(f'{abbrev(v):>12} |')
            ip.res(f'{comma_int(miss):>10}{"":>10}{comma_int(ok.size):>10}')
            ip.txt('  |')
            nu = len(np.unique(ok))
            ip.res(f'{(comma_int(nu) if nu <= 500 else ">500"):>7}{g_fmt(ok.min()):>11}{g_fmt(ok.max()):>12}\n')
        ip.txt('-' * 78 + '\n')
    elif sub.startswith('pat'):
        M = np.column_stack([np.isnan(d.cols[v]) for v in vars_])
        anym = [v for k, v in enumerate(vars_) if M[:, k].any()]
        cols = [vars_.index(v) for v in anym]
        from collections import Counter
        pats = Counter(tuple(int(not M[i, c]) for c in cols) for i in range(d.n))
        ip.txt('\n    Missing-value patterns\n      (1 means complete)\n\n')
        ip.txt('              |   Pattern\n    Percent   |  ' + '  '.join(str(k + 1) for k in range(len(cols))) + '\n')
        ip.txt('  ------------+-------------\n')
        for pat, c in sorted(pats.items(), key=lambda t: -t[1]):
            ip.res(f'  {100 * c / d.n:>8.0f}%   |  ' + '  '.join(str(x) for x in pat) + '\n')
        ip.txt('  ------------+-------------\n       100%\n\n  Variables are  ' +
               ' '.join(f'({k + 1}) {v}' for k, v in enumerate(anym)) + '\n')


# ------------------------------------------------------------------ xtset / tsset
@command('xtset', 'tsset')
def cmd_xtset(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    if p.opts.has('clear') or p.body.strip() == 'clear':
        d.ts = None
        return
    toks = p.body.split()
    if not toks:
        if not d.ts:
            if cmd == 'xtset':
                raise StataError('panel variable not set; use xtset varname ...', 459)
            raise StataError('time variable not set, use tsset varname ...', 111)
        toks = [x for x in (d.ts.get('panel'), d.ts.get('time')) if x]
    toks = d.expand_varlist(toks)
    if cmd == 'xtset' or len(toks) == 2:
        panel = toks[0]
        time = toks[1] if len(toks) > 1 else None
    else:
        panel, time = None, toks[0]
    delta = float(p.opts.get('delta') or 1)
    d.ts = {'panel': panel, 'time': time, 'delta': delta}
    keys = ([panel] if panel else []) + ([time] if time else [])
    d.sort(keys)
    sc, mc = {}, {}
    bal = None
    if panel:
        pv = d.cols[panel]
        groups = np.unique(pv[~np.isnan(pv)])
        bal = 'strongly balanced'
        if time:
            tv = d.cols[time]
            cnt = {g: np.sum(pv == g) for g in groups}
            ts = set(tv[~np.isnan(tv)])
            if len(set(cnt.values())) > 1:
                bal = 'unbalanced'
            elif len(ts) * len(groups) != d.n:
                bal = 'weakly balanced'
        ip.txt(f'\nPanel variable: ')
        ip.res(f'{panel} ({bal})\n')
    if time:
        tv = np.asarray(d.cols[time], dtype=float)
        ok = tv[~np.isnan(tv)]
        # gaps: consecutive observations (within a panel) more than delta apart
        same = np.ones(max(d.n - 1, 0), dtype=bool)
        if panel:
            pv = np.asarray(d.cols[panel], dtype=float)
            same = pv[1:] == pv[:-1]
        with np.errstate(invalid='ignore'):
            step = tv[1:] - tv[:-1]
        ngaps = int(np.sum(same & ~np.isnan(step) & (step > delta + 1e-9 * abs(delta))))
        ip.txt(f' Time variable: ' if panel else '\nTime variable: ')
        tf = str(d.formats.get(time, ''))
        if tf.startswith('%t') or tf.startswith('%-t'):
            tmins, tmaxs = fmt_num(ok.min(), tf).strip(), fmt_num(ok.max(), tf).strip()
        else:
            tmins, tmaxs = g_fmt(ok.min()), g_fmt(ok.max())
        ip.res(f'{time}, {tmins} to {tmaxs}')
        ip.res('\n' if ngaps == 0 else (', but with a gap\n' if ngaps == 1 else ', but with gaps\n'))
        ip.txt(f'         Delta: ' if panel else '        Delta: ')
        uc = tf.lstrip('%-0123456789')[1:2] if 't' in tf[:4] else ''
        unit_ = {'d': 'day', 'w': 'week', 'm': 'month', 'q': 'quarter', 'h': 'halfyear', 'y': 'year',
                 'c': 'millisecond'}.get(uc, 'unit')
        tds = f'{g_fmt(delta)} {unit_}{"s" if delta != 1 else ""}'
        ip.res(tds + '\n')
        sc = {'tdelta': delta, 'tmax': float(ok.max()), 'tmin': float(ok.min()), 'gaps': 1 if ngaps else 0}
        mc = {'timevar': time, 'unit1': uc or '.', 'tsfmt': tf, 'tdeltas': tds, 'tmaxs': tmaxs, 'tmins': tmins}
    if panel:
        pv = np.asarray(d.cols[panel], dtype=float)
        okp = pv[~np.isnan(pv)]
        sc.update({'imax': float(okp.max()), 'imin': float(okp.min())})
        mc = dict({'panelvar': panel}, **mc)
        mc['balanced'] = bal
    ip.set_r(scalars=sc, macros=mc)


@command('svmat')
def cmd_svmat(ip, cmd, rest, by):
    p = parse_command(rest)
    mname = p.body.split()[-1].strip()
    M = ip.get_matrix(mname)
    d = ip.data
    # Stata: without names() the variables are matname1, matname2, ...
    names_opt = p.opts.get('names') or mname
    r, c = M.a.shape
    if d.n < r:
        from .fmt import comma_int as _ci
        ip.txt('number of observations will be reset to %s\n' % _ci(r))
        ip.txt('Press any key to continue, or Break to abort\n')
        ip.txt('Number of observations (_N) was %s, now %s.\n' % (_ci(d.n), _ci(r)))
        d.set_obs(r)
    for j in range(c):
        if names_opt == 'col':
            nm = M.colnames[j] if re.match(r'^[A-Za-z_]\w*$', M.colnames[j]) else f'c{j+1}'
        elif names_opt == 'eqcol':
            nm = M.colnames[j]
        elif names_opt == 'matcol':
            nm = re.sub(r'\W', '_', mname + M.colnames[j])
        else:
            nm = f'{names_opt}{j+1}'
        vals = np.full(d.n, np.nan)
        vals[:r] = M.a[:, j]
        d.add_var(nm, vals, 'float')


@command('isid')
def cmd_isid(ip, cmd, rest, by):
    d = ip.data
    vars_ = d.expand_varlist(rest.split(',')[0].split())
    t = list(zip(*[d.cols[v] for v in vars_]))
    if len(set(t)) != len(t):
        raise StataError('variables ' + ' '.join(vars_) + ' do not uniquely identify the observations', 459)


@command('xtdescribe', 'xtdes')
def cmd_xtdescribe(ip, cmd, rest, by):
    d = ip.data
    if not d.ts or not d.ts.get('panel'):
        raise StataError('panel variable not set', 459)
    pv, tv = d.cols[d.ts['panel']], d.cols[d.ts['time']]
    ug = np.unique(pv[~np.isnan(pv)])
    ut = np.unique(tv[~np.isnan(tv)])
    from collections import Counter
    Ti = Counter(pv[~np.isnan(pv)])
    t = np.array(list(Ti.values()))
    ip.txt(f'\n{d.ts["panel"]:>8}:  {g_fmt(ug.min())}, ..., {g_fmt(ug.max())}{"n =":>40}{len(ug):>12}\n')
    ip.txt(f'{d.ts["time"]:>8}:  {g_fmt(ut.min())}, ..., {g_fmt(ut.max())}{"T =":>40}{len(ut):>12}\n')
    ip.txt(f'{"Delta(" + d.ts["time"] + ") = 1 unit":>30}\n\n')
    ip.txt('Distribution of T_i:   min      5%     25%       50%       75%     95%     max\n')
    q = [np.min(t)] + [np.quantile(t, x) for x in (0.05, 0.25, 0.5, 0.75, 0.95)] + [np.max(t)]
    ip.res(' ' * 21 + ''.join(f'{g_fmt(v):>8}' for v in q) + '\n')


@command('xtsum')
def cmd_xtsum(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    pv = d.cols[d.ts['panel']]
    ip.txt('\nVariable         |      Mean   Std. dev.       Min        Max |    Observations\n')
    ip.txt('-----------------+--------------------------------------------+----------------\n')
    for v in d.expand_varlist(split_top(p.body)):
        x = d.cols[v]
        ok = ~np.isnan(x) & ~np.isnan(pv)
        xs, gs = x[ok], pv[ok]
        ug, inv = np.unique(gs, return_inverse=True)
        gm = np.bincount(inv, weights=xs) / np.bincount(inv)
        within = xs - gm[inv] + xs.mean()
        Tbar = len(xs) / len(ug)
        rows = [('overall', xs.mean(), xs.std(ddof=1), xs.min(), xs.max(), f'N = {comma_int(len(xs))}'),
                ('between', None, gm.std(ddof=1), gm.min(), gm.max(), f'n = {comma_int(len(ug))}'),
                ('within', None, within.std(ddof=1), within.min(), within.max(), f'T-bar = {g_fmt(Tbar)}')]
        for k, (lab, mu, sd, mn, mx, obs) in enumerate(rows):
            ip.txt(f'{abbrev(v, 8) if k == 0 else "":<8} {lab:<8}|')
            ip.res(f'{g_fmt(mu, 9) if mu is not None else "":>10}{g_fmt(sd, 9):>12}{g_fmt(mn, 9):>11}{g_fmt(mx, 9):>11}')
            ip.txt(f' |{obs:>16}\n')
        ip.txt('                 |                                            |\n')


@command('reshape')
def cmd_reshape(ip, cmd, rest, by):
    p = parse_command(rest)
    words = p.body.split()
    if not words or words[0] not in ('long', 'wide'):
        raise StataError('reshape long|wide stubs, i(varlist) j(varname)', 198)
    mode, stubs = words[0], words[1:]
    d = ip.data
    ivars = d.expand_varlist(p.opts.get('i').split()) if p.opts.has('i') else []
    if not ivars:
        raise StataError('option i() required', 198)
    jspec = (p.opts.get('j') or '').split()
    if not jspec:
        raise StataError('option j() required', 198)
    jname, jstr = jspec[0], (p.opts.has('string') or 'string' in jspec[1:])
    keys = list(zip(*[d.cols[v] for v in ivars]))
    nd = Data()
    oldn, oldk = d.n, len(d.vars)
    if mode == 'long':
        stubmap, jvals = {}, []
        for s in stubs:
            pat = re.compile('^' + re.escape(s).replace('@', '(.+)') + ('' if '@' in s else '(.+)') + '$')
            for v in d.vars:
                m = pat.match(v)
                if m and v not in ivars:
                    suf = m.group(1)
                    if not jstr:
                        try:
                            float(suf)
                        except ValueError:
                            continue
                    stubmap.setdefault(s.replace('@', ''), {})[suf] = v
                    if suf not in jvals:
                        jvals.append(suf)
        if not stubmap:
            raise StataError('variable %s not found' % (stubs[0] + '*'), 111)
        jvals = sorted(jvals) if jstr else sorted(jvals, key=float)
        used = {v for m in stubmap.values() for v in m.values()}
        others = [v for v in d.vars if v not in used and v not in ivars]
        rows = [(r, jv) for r in sorted(range(d.n), key=lambda r: tuple((0, x) if isinstance(x, str) else (1, x) for x in keys[r])) for jv in jvals]
        nd.n = len(rows)
        ridx = np.array([r for r, _ in rows], dtype=int)

        def carry(v):
            nd.add_var(v, d.cols[v][ridx], d.types[v])
            for a in ('varlab', 'vallab', 'formats'):
                if v in getattr(d, a):
                    getattr(nd, a)[v] = getattr(d, a)[v]
        for v in ivars:
            carry(v)
        if jstr:
            jv = np.array([j for _, j in rows], dtype=object)
            nd.add_var(jname, jv, 'str%d' % max(len(x) for x in jvals))
        else:
            jv = np.array([float(j) for _, j in rows])
            nd.add_var(jname, jv, 'int' if np.all(jv == np.trunc(jv)) and np.abs(jv).max() < 32740 else 'double')
        for s, m in stubmap.items():
            src = list(m.values())
            isstr = d.isstr(src[0])
            vals = []
            for r, j in rows:
                v = m.get(j)
                vals.append(d.cols[v][r] if v else ('' if isstr else np.nan))
            typ = d.types[src[0]]
            if not isstr:
                for v2 in src:
                    typ = promote_type(typ, d.cols[v2]) if d.types[v2] != typ else typ
            nd.add_var(s, np.array(vals, dtype=object if isstr else float), typ)
        for v in others:
            carry(v)
        nd.labels = dict(d.labels)
        nd.sortedby = ivars + [jname]
        ip.data = nd
        ip.txt('(j = %s)\n' % ' '.join(jvals))
        lines = [('                     ' + ' '.join(m.values()), s) for s, m in stubmap.items()]
        _reshape_report(ip, 'Wide', 'Long', oldn, nd.n, oldk, len(nd.vars), len(jvals), jname, lines)
    else:
        if jname not in d.vars:
            raise StataError('variable %s not found' % jname, 111)
        jcol = d.cols[jname]
        isj_str = d.isstr(jname)
        jvals = sorted(set(jcol.tolist()), key=lambda x: (0, x) if isinstance(x, str) else (1, x))
        jtxt = [str(x) if isj_str else num_to_macro(x) for x in jvals]
        stubs = [s for s in stubs]
        for s in stubs:
            d.resolve(s.replace('@', ''))
        others = [v for v in d.vars if v not in ivars and v != jname and v not in [s.replace('@', '') for s in stubs]]
        groups = {}
        for r, k in enumerate(keys):
            groups.setdefault(k, []).append(r)
        gk = sorted(groups, key=lambda t: tuple((0, x) if isinstance(x, str) else (1, x) for x in t))
        for v in others:
            for k in gk:
                vv = d.cols[v][groups[k]]
                if len(set(map(str, vv.tolist()))) > 1:
                    raise StataError('variable %s not constant within %s\n    Type reshape error for a list of the problem variables.' % (v, ' '.join(ivars)), 9)
        nd.n = len(gk)
        first = np.array([groups[k][0] for k in gk], dtype=int)

        def carry(v):
            nd.add_var(v, d.cols[v][first], d.types[v])
            for a in ('varlab', 'vallab', 'formats'):
                if v in getattr(d, a):
                    getattr(nd, a)[v] = getattr(d, a)[v]
        for v in ivars:
            carry(v)
        lines = []
        for s in stubs:
            base = s.replace('@', '')
            isstr = d.isstr(base)
            newnames = []
            for jv, jt in zip(jvals, jtxt):
                nm = s.replace('@', jt) if '@' in s else base + jt
                vals = []
                for k in gk:
                    hit = [r for r in groups[k] if jcol[r] == jv]
                    if len(hit) > 1:
                        raise StataError('values of variable %s not unique within %s' % (jname, ' '.join(ivars)), 9)
                    vals.append(d.cols[base][hit[0]] if hit else ('' if isstr else np.nan))
                nd.add_var(nm, np.array(vals, dtype=object if isstr else float), d.types[base])
                if base in d.vallab:
                    nd.vallab[nm] = d.vallab[base]
                nd.varlab[nm] = '%s %s' % (jt, d.varlab.get(base, base))
                newnames.append(nm)
            lines.append((base, ' '.join(newnames)))
        for v in others:
            carry(v)
        nd.labels = dict(d.labels)
        nd.sortedby = list(ivars)
        ip.data = nd
        ip.txt('(j = %s)\n' % ' '.join(jtxt))
        _reshape_report(ip, 'Long', 'Wide', oldn, nd.n, oldk, len(nd.vars), len(jvals), jname, lines, wide=True)


def _reshape_abbrev(names):
    # Stata lists at most three names: a b ... z
    w = names.split()
    return ' '.join(w[:2] + ['...', w[-1]]) if len(w) > 3 else names


def _reshape_report(ip, a, b, n0, n1, k0, k1, nj, jname, lines, wide=False):
    lines = [(_reshape_abbrev(l), _reshape_abbrev(r)) for l, r in lines]
    bar = '-' * 77 + '\n'
    ip.txt('\nData%s%s   ->   %s\n' % (' ' * (35 - len(a)), a, b) + bar)
    ip.txt('Number of observations%s' % ''.rjust(0)); ip.res('%17s' % comma_int(n0)); ip.txt('   ->   '); ip.res('%-12s\n' % comma_int(n1))
    ip.txt('Number of variables   '); ip.res('%17s' % comma_int(k0)); ip.txt('   ->   '); ip.res('%-12s\n' % comma_int(k1))
    lab = 'j variable (%d values)' % nj
    if wide:
        ip.txt(lab.ljust(39 - len(jname))); ip.res(jname); ip.txt('   ->   (dropped)\n')
    else:
        ip.txt(lab.ljust(39) + '   ->   '); ip.res(jname + '\n')
    ip.txt('xij variables:\n')
    for l, r in lines:
        if wide:
            ip.res('%39s' % l); ip.txt('   ->   '); ip.res(r + '\n')
        else:
            ip.res('%39s' % l.strip()); ip.txt('   ->   '); ip.res(r + '\n')
    ip.txt(bar)


def do_input(ip, spec, rows):
    import shlex
    # type(v1 v2 ...) applies one storage type to a group: input int year double(a b c)
    spec = re.sub(r'\b(byte|int|long|float|double|str\d+|strL)\s*\(([^)]*)\)',
                  lambda m: ' '.join(f'{m.group(1)} {v}' for v in m.group(2).split()), spec)
    toks = spec.replace(',', ' ').split()
    specs, typ = [], 'float'
    for t in toks:
        if t in ('byte', 'int', 'long', 'float', 'double') or re.match(r'^str(\d+|L)$', t):
            typ = t
            continue
        if t in ('clear', 'automatic', 'auto'):
            continue
        specs.append((t, typ))
        typ = 'float'
    d = ip.data
    if d.vars and (d.n or not specs):
        # data in memory: new variables for the existing observations, or (no varlist) new observations
        from .cmds_datamgmt import input_existing
        return input_existing(ip, specs, rows)
    vals = [[] for _ in specs]
    for r in rows:
        if not r.strip():
            continue
        try:
            parts = shlex.split(r, posix=True)
        except ValueError:
            parts = r.split()
        for k, (nm, t) in enumerate(specs):
            x = parts[k] if k < len(parts) else ''
            if t.startswith('str'):
                vals[k].append(x)
            else:
                try:
                    vals[k].append(np.nan if x in ('', '.') or re.match(r'^\.[a-z]$', x) else float(x))
                except ValueError:
                    raise StataError("'%s' cannot be read as a number" % x, 198)
    nd = Data()
    nd.n = len(vals[0]) if vals else 0
    for (nm, t), v in zip(specs, vals):
        check_name(nm) if callable(check_name) else None
        if t.startswith('str'):
            w = max([len(s) for s in v] + [1])
            nd.add_var(nm, np.array(v, dtype=object), 'str%d' % w if t == 'strL' else t)
        else:
            nd.add_var(nm, store_cast(np.array(v, dtype=float), t), t)
    ip.data = nd


BC_WOOLDRIDGE = 'http://fmwww.bc.edu/ec-p/data/wooldridge/'


@command('bcuse')
def cmd_bcuse(ip, cmd, rest, by):
    """bcuse name [, clear nodesc]: Wooldridge datasets (bundled with Stata Web, no download)."""
    p = parse_command(rest)
    nm = unquote(p.body.strip())
    base = nm[:-4] if nm.lower().endswith('.dta') else nm
    fn = base + '.dta'
    ip.ensure_example(fn)
    for cand in (os.path.join(ip.workdir, fn), os.path.join(ip.workdir, 'data', fn), os.path.join('/examples/data', fn)):
        if os.path.exists(cand):
            d = read_dta(cand)
            d.filename = BC_WOOLDRIDGE + fn
            ip.data = d
            if not p.opts.has('nodesc', 5):
                from .interp import COMMANDS
                COMMANDS['describe'](ip, 'describe', '', None)
            return
    raise StataError(f'file {BC_WOOLDRIDGE}{fn} not found\n'
                     f'(Stata Web có sẵn khoảng 60 bộ dữ liệu Wooldridge thường dùng; bộ {base} chưa có. '
                     f'Hãy tải {BC_WOOLDRIDGE}{fn} về máy rồi kéo thả vào trang và dùng use {fn}.)', 601)
