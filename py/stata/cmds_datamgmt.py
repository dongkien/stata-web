"""Data management commands (Stata 19 behaviour checked against Stata MP 19):

joinby, cross, xpose, stack, separate, recast, move, aorder, mkspline, numlabel, labelbook,
char (and the macros `: char v[c]' and `v[c]'), infile (free format), infix, putexcel,
xttab, xttrans, plus input on a dataset already in memory (input_existing).
"""
import math
import os
import re
import shlex

import numpy as np

from . import expr as E
from .data import Data, is_str_type, check_name
from .errors import StataError
from .fmt import g_fmt, comma_int, abbrev, num_to_macro, display_num
from .interp import command, Interp
from .syntax import parse_command, split_top, unquote, find_top, Options

NUM_TYPES = ('byte', 'int', 'long', 'float', 'double')
_RANK = {'byte': 0, 'int': 1, 'long': 2, 'float': 3, 'double': 4}
_SIZE = {'byte': 1, 'int': 2, 'long': 4, 'float': 4, 'double': 8}
_IRANGE = {'byte': (-127, 100), 'int': (-32767, 32740), 'long': (-2147483647, 2147483620)}
HLINE = '-' * 79


# ====================================================================== helpers
def _strw(typ):
    try:
        return int(typ[3:])
    except ValueError:
        return 2045


def _strfmt(w):
    """Stata's default display format of a str# variable."""
    return '%' + str(max(9, w)) + 's'


def _deffmt(typ):
    if is_str_type(typ):
        return _strfmt(_strw(typ))
    return {'byte': '%8.0g', 'int': '%8.0g', 'long': '%12.0g', 'float': '%9.0g', 'double': '%10.0g'}[typ]


def _valid_type(t):
    return t in NUM_TYPES or bool(re.match(r'^str([1-9]\d*|L)$', t))


def _norm_type(t):
    if t == 'strL':
        return 'str2045'
    return t


def cast_num(a, typ):
    """Values as generate `typ' would store them: integers truncate, out of range -> missing."""
    a = np.array(a, dtype=float)
    if typ in _IRANGE:
        lo, hi = _IRANGE[typ]
        ok = ~np.isnan(a)
        a[ok] = np.trunc(a[ok])
        a[ok & ((a < lo) | (a > hi))] = np.nan
        return a
    if typ == 'float':
        with np.errstate(over='ignore', invalid='ignore'):
            b = a.astype(np.float32).astype(np.float64)
        b[np.isinf(b)] = np.nan
        return b
    return a


def compress_type(vals, typ):
    """Type that compress would give a variable."""
    if is_str_type(typ):
        mx = max((len(str(s)) for s in vals), default=1)
        return 'str%d' % max(1, mx)
    a = np.asarray(vals, dtype=float)
    ok = a[~np.isnan(a)]
    cur = _SIZE.get(typ, 8)
    if ok.size == 0:
        return 'byte' if cur > 1 else typ
    if np.all(ok == np.trunc(ok)):
        for t in ('byte', 'int', 'long'):
            lo, hi = _IRANGE[t]
            if _SIZE[t] < cur and ok.min() >= lo and ok.max() <= hi:
                return t
    if typ == 'double':
        with np.errstate(over='ignore', invalid='ignore'):
            f = ok.astype(np.float32).astype(np.float64)
        if np.all(f == ok):
            return 'float'
    return typ


def _promote(t1, t2):
    """Storage type after appending a variable of type t2 to one of type t1."""
    s1, s2 = is_str_type(t1), is_str_type(t2)
    if s1 or s2:
        return 'str%d' % max(_strw(t1) if s1 else 1, _strw(t2) if s2 else 1)
    if {t1, t2} == {'long', 'float'}:
        return 'double'
    return t1 if _RANK[t1] >= _RANK[t2] else t2


def _missing_col(typ, n):
    return np.array([''] * n, dtype=object) if is_str_type(typ) else np.full(n, np.nan)


def _put_var(nd, src, v, vals, typ=None, name=None):
    """Add variable v of src (with its attributes) to nd under `name' with values vals."""
    name = name or v
    nd.vars.append(name)
    nd.cols[name] = vals
    nd.types[name] = typ or src.types[v]
    nd.formats[name] = src.formats.get(v, _deffmt(nd.types[name]))
    if v in src.varlab:
        nd.varlab[name] = src.varlab[v]
    if v in src.vallab:
        nd.vallab[name] = src.vallab[v]


def _take(col, idx, typ):
    """col[idx] with -1 meaning missing."""
    idx = np.asarray(idx, dtype=int)
    if is_str_type(typ):
        return np.array([col[i] if i >= 0 else '' for i in idx], dtype=object)
    out = np.full(len(idx), np.nan)
    ok = idx >= 0
    out[ok] = np.asarray(col, dtype=float)[idx[ok]]
    return out


def _mac16(x):
    """A number as Stata stores it in a macro (local x = exp): up to 16 significant digits."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '.'
    x = float(x)
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    s = '%.16g' % x
    if 'e' in s:
        mant, ex = s.split('e')
        exn = int(ex)
        if -5 <= exn < 0:
            s = ('%.' + str(16 - exn - 1) + 'f') % x
            s = s.rstrip('0')
        else:
            return f'{mant}e{"+" if exn >= 0 else "-"}{abs(exn):02d}'
    if s.startswith('0.'):
        s = s[1:]
    elif s.startswith('-0.'):
        s = '-' + s[2:]
    return s


def _wrap(text, width):
    """Greedy word wrap."""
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
    if cur or not lines:
        lines.append(cur)
    return lines


def describe_vars(ip, d, vars_):
    """describe varlist (the short form Stata prints after separate)."""
    ip.txt('\nVariable      Storage   Display    Value\n')
    ip.txt('    name         type    format    label      Variable label\n')
    ip.txt(HLINE + '\n')
    for v in vars_:
        name = abbrev(v, 15)
        ip.res(f'{name:<16}')
        lab = d.varlab.get(v, '')
        head = f'{d.types[v]:<8}{d.formats.get(v, ""):<11}{(d.vallab.get(v, "") or "")[:10]:<11}'
        if len(lab) <= 79 - 46:
            ip.txt(head + lab + '\n')
        else:
            parts = _wrap(lab, 79 - 46)
            ip.txt(head + parts[0] + '\n')
            for q in parts[1:]:
                ip.txt(' ' * 48 + q + '\n')


def _load_using(ip, fn):
    from .cmds_data import _load_dataset
    return _load_dataset(ip, unquote(fn))


def _get_chars(d):
    ch = getattr(d, 'chars', None)
    if ch is None:
        d.chars = {}
    return d.chars


# ====================================================================== joinby
@command('joinby')
def cmd_joinby(ip, cmd, rest, by):
    p = parse_command(rest)
    if p.using is None:
        raise StataError('using required', 100)
    d = ip.data
    o = p.opts
    um = o.get('unmatched', 3)
    if um is None or um == '':
        unmatch = 'none'
    else:
        u = um.strip().lower()
        unmatch = None
        for full in ('both', 'master', 'using', 'none'):
            if u and full.startswith(u):
                unmatch = full
                break
        if unmatch is None:
            raise StataError(f'{um.strip()} is invalid value for unmatch()', 198)
    update = o.has('update')
    replace = o.has('replace')
    nolabel = o.has('nolabel', 3)
    mname = (o.get('_merge') or '').strip()
    if p.body.strip():
        keys = d.expand_varlist(split_top(p.body))
        u = _load_using(ip, p.using)
    else:
        u = _load_using(ip, p.using)
        keys = [v for v in d.vars if v in u.cols]
        if not keys:
            ip.err('no variables in common to master and using data\nthus a join is not possible\n')
            raise StataError('', 198)
        ip.txt('join on common variables: ')
        ip.res(' '.join(keys) + '\n')
    keep_merge = True
    if not mname:
        if unmatch != 'none':
            mname = '_merge'
            if mname in d.cols:
                raise StataError('variable _merge already defined', 110)
        else:
            keep_merge = False
            mname = '__joinby_merge'
    if mname in u.cols:
        raise StataError(f'variable {mname} already defined', 110)
    for k in keys:
        if k not in u.cols:
            raise StataError(f'variable {k} not found', 111)
    if keep_merge and mname in d.cols:
        raise StataError(f'{mname} invalid name', 198)
    for k in keys:
        if d.isstr(k) != u.isstr(k):
            ms = d.types[k] if not d.isstr(k) else 'str'
            raise StataError(f'variable {k} is {"str" if d.isstr(k) else ms} in master but '
                             f'{"str" if u.isstr(k) else u.types[k]} in using data', 106)
    if replace and not update:
        raise StataError(
            'option replace may not be specified without update\n'
            '    You must specify options update and replace.\n\n'
            "    merge's update option specifies that missing and \"\" values in the master\n"
            '    be updated with corresponding values from the using data when such\n'
            '    corresponding values exist.  They exist for variables that appear in both\n'
            '    the master and using data where the observations match.\n\n'
            '    Option replace removes the caveat that original values are changed only\n'
            '    when they contain missing or "".  The only values not replaced are when\n'
            '    the using data themselves contain missing or "".', 198)

    def keyof(dd, i):
        return tuple(dd.cols[k][i] if dd.isstr(k) else float(dd.cols[k][i]) for k in keys)
    umap = {}
    for j in range(u.n):
        umap.setdefault(keyof(u, j), []).append(j)
    rm, ru, mg = [], [], []
    used = set()
    for i in range(d.n):
        js = umap.get(keyof(d, i))
        if js:
            for j in js:
                rm.append(i)
                ru.append(j)
                mg.append(3)
            used.add(keyof(d, i))
        elif unmatch in ('master', 'both'):
            rm.append(i)
            ru.append(-1)
            mg.append(1)
    if unmatch in ('using', 'both'):
        rest_u = [j for j in range(u.n) if keyof(u, j) not in used]

        def skey(j):
            return tuple((0, x) if isinstance(x, str) else (1, x if x == x else math.inf) for x in keyof(u, j))
        rest_u.sort(key=skey)
        for j in rest_u:
            rm.append(-1)
            ru.append(j)
            mg.append(2)
    nd = Data()
    nd.n = len(rm)
    rm_a, ru_a = np.array(rm, dtype=int), np.array(ru, dtype=int)
    for v in d.vars:
        vals = _take(d.cols[v], rm_a, d.types[v])
        if v in keys or (v in u.cols and u.isstr(v) == d.isstr(v)):
            uv = _take(u.cols[v], ru_a, u.types[v]) if (v in keys or update) else None
            if v in keys:
                miss = rm_a < 0
                vals[miss] = uv[miss]
            elif update:
                ismiss = (vals == '') if d.isstr(v) else np.isnan(vals.astype(float))
                unon = (uv != '') if d.isstr(v) else ~np.isnan(uv.astype(float))
                take = (ru_a >= 0) & unon & (ismiss | replace)
                vals[take] = uv[take]
        _put_var(nd, d, v, vals)
        if d.isstr(v):
            nd.types[v] = 'str%d' % max(_strw(d.types[v]), max((len(s) for s in vals), default=1))
    if keep_merge:
        nd.vars.append(mname)
        nd.cols[mname] = np.array(mg, dtype=float)
        nd.types[mname] = 'byte'
        nd.formats[mname] = '%41.0g' if update else '%29.0g'
    for v in u.vars:
        if v in nd.cols:
            continue
        _put_var(nd, u, v, _take(u.cols[v], ru_a, u.types[v]))
    nd.labels = {k: dict(t) for k, t in d.labels.items()}
    if not nolabel:
        for k, t in u.labels.items():
            nd.labels.setdefault(k, dict(t))
    nd.label = d.label
    nd.notes = list(d.notes)
    nd.filename = ''          # joinby drops S_FN: describe shows "Contains data"
    nd.chars = {k: dict(v) for k, v in _get_chars(d).items() if k == '_dta' or k in nd.cols}
    nd.ts = d.ts
    # DefLabel: label __MERGE (only replaced when it was made by joinby)
    old = d.labels.get('__MERGE')
    if old is not None and old.get(9999.0) != 'signature':
        ip.out.write(f'value label __MERGE for {mname} already exists\n', 'txt')
    else:
        if update:
            nd.labels['__MERGE'] = {1.0: 'only in master data', 2.0: 'only in using data',
                                    3.0: 'in both, master agrees with using data',
                                    4.0: 'in both, missing in master data updated',
                                    5.0: 'in both, master disagrees with using data', 9999.0: 'signature'}
        else:
            nd.labels['__MERGE'] = {1.0: 'only in master data', 2.0: 'only in using data',
                                    3.0: 'both in master and using data', 9999.0: 'signature'}
        if keep_merge:
            nd.vallab[mname] = '__MERGE'
    ip.data = nd
    ip.r = type(ip.r)()
    if nd.n == 0:
        ip.txt(f'(joinby on {" ".join(keys)} is empty)\n')


# ====================================================================== cross
@command('cross')
def cmd_cross(ip, cmd, rest, by):
    p = parse_command(rest)
    if p.using is None or p.body.strip():
        raise StataError('invalid syntax', 198)
    d = ip.data
    u = _load_using(ip, p.using)
    nm, nu = d.n, u.n
    pairs = [(i, 0) for i in range(nm)] if nu else []
    for i in range(nm):
        for k in range(1, nu):
            pairs.append((i, k))
    rm = np.array([a for a, _ in pairs], dtype=int)
    ru = np.array([b for _, b in pairs], dtype=int)
    nd = Data()
    nd.n = len(pairs)
    for v in d.vars:
        _put_var(nd, d, v, _take(d.cols[v], rm, d.types[v]))
    for v in u.vars:
        if v not in nd.cols:
            _put_var(nd, u, v, _take(u.cols[v], ru, u.types[v]))
    nd.labels = {k: dict(t) for k, t in d.labels.items()}
    for k, t in u.labels.items():
        nd.labels.setdefault(k, dict(t))
    nd.label, nd.notes, nd.filename = d.label, list(d.notes), ''
    nd.chars = {k: dict(v) for k, v in _get_chars(d).items() if k == '_dta' or k in nd.cols}
    ip.data = nd


# ====================================================================== xpose
@command('xpose')
def cmd_xpose(ip, cmd, rest, by):
    p = parse_command(rest)
    o = p.opts
    if not o.has('clear'):
        raise StataError("you must specify ', clear'", 198)
    fmt_opt = None
    fmt1 = False
    for n, a in o.items:
        if 'format'.startswith(n) and len(n) >= 1:
            if a is None:
                fmt1 = True
            else:
                fmt_opt = a.strip()
    if fmt_opt and fmt1:
        raise StataError('format() and format are mutually exclusive', 198)
    promote = o.has('promote', 4)
    varname = o.has('varname', 1)
    d = ip.data
    if d.n == 0:
        raise StataError('no observations', 2000)
    if not d.vars:
        ip.txt('(no variables)\n')
        raise StataError('', 2000)
    vns = None
    if '_varname' in d.cols:
        vns = [str(d.cols['_varname'][i]) for i in range(d.n)]
    invars = [v for v in d.vars if v != '_varname']
    fmt = None
    if fmt1:
        fmax = 0
        for v in invars:
            fh = d.formats.get(v, '%9.0g')
            if any(c in fh for c in 'sdDmMyY'):
                continue
            fh2 = fh.replace('-', '')[1:3].replace('.', '')
            try:
                w = int(fh2)
            except ValueError:
                continue
            if fmax < w:
                fmax = w
                fmt = fh
    elif fmt_opt:
        fmt = fmt_opt
    if promote:
        nts = [d.types[v] for v in invars if not d.isstr(v)]
        if 'double' in nts or ('float' in nts and 'long' in nts):
            newtype = 'double'
        elif 'float' in nts:
            newtype = 'float'
        elif 'long' in nts:
            newtype = 'long'
        elif 'int' in nts:
            newtype = 'int'
        else:
            newtype = 'byte'
    else:
        newtype = 'float'
    c, r = len(invars), d.n
    M = np.full((c, r), np.nan)
    for k, v in enumerate(invars):
        if not d.isstr(v):
            M[k, :] = np.asarray(d.cols[v], dtype=float)
    nd = Data()
    nd.n = c
    names = []
    for i in range(r):
        nm = f'v{i + 1}'
        if vns is not None and i < len(vns) and vns[i] and vns[i] != nm:
            nm = vns[i]
        names.append(nm)
    for i, nm in enumerate(names):
        if nm in nd.cols:
            raise StataError(f'variable {nm} already defined', 110)
        nd.add_var(nm, cast_num(M[:, i], newtype), newtype)
        if fmt:
            nd.formats[nm] = fmt
    if varname:
        w = max([8] + [len(v) for v in invars])
        nd.add_var('_varname', np.array(invars, dtype=object), 'str%d' % w, fmt=_strfmt(w))
    nd.label = d.label
    nd.chars = {'_dta': dict(_get_chars(d).get('_dta', {}))} if _get_chars(d).get('_dta') else {}
    ip.data = nd
    ip.set_r(scalars={'eof': 1})


# ====================================================================== stack
def _fixinto(s):
    toks = re.split(r'\s+', re.sub(r'\s*-\s*', ' - ', s.strip()))
    out = []
    i = 0
    while i < len(toks):
        if i + 2 < len(toks) and toks[i + 1] == '-':
            a, b = toks[i], toks[i + 2]
            ma, mb = re.match(r'^(.*?)(\d+)$', a), re.match(r'^(.*?)(\d+)$', b)
            if not ma or not mb or ma.group(1) != mb.group(1) or int(ma.group(2)) > int(mb.group(2)):
                raise StataError(f'"{a} - {b}" invalid', 198)
            out.extend(f'{ma.group(1)}{k}' for k in range(int(ma.group(2)), int(mb.group(2)) + 1))
            i += 3
        else:
            if toks[i]:
                out.append(toks[i])
            i += 1
    return out


@command('stack')
def cmd_stack(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    vl = d.expand_varlist(split_top(p.body))
    if len(vl) < 2:
        raise StataError('too few variables specified', 102)
    o = p.opts
    into = o.get('into', 1)
    g = o.get('group', 1)
    try:
        group = int(g) if g not in (None, '') else 0
    except ValueError:
        raise StataError('option group() incorrectly specified', 198)
    if not into:
        if group == 0:
            raise StataError('invalid syntax', 198)
        if group <= 0:
            raise StataError(f'option group({group}) invalid', 198)
        nv = len(vl) / group
        if nv != int(nv) or nv == 0:
            raise StataError(f'{len(vl)} variables cannot be stacked into {group} groups;\n'
                             f'there would be {display_num(nv)} variables/group.', 198)
        into_l = vl[:int(nv)]
    else:
        if group != 0:
            raise StataError('options group() and into() may not be specified together', 198)
        into_l = _fixinto(into)
    icnt = len(into_l)
    grps = len(vl) / icnt
    if grps != int(grps) or grps <= 1:
        raise StataError('incorrect number of variables specified', 198)
    grps = int(grps)
    if not o.has('clear'):
        ip.out.write('Warning: data in memory will be lost.\n         Press any key to continue, '
                     'Ctrl-Break to abort.\n', 'txt')
    mask = ip.mark(p)
    for nm in into_l:
        check_name(nm)
    nd = Data()
    blocks = []
    for gi in range(grps):
        blocks.append(vl[gi * icnt:(gi + 1) * icnt])
    n0 = int(mask.sum())
    nd.n = n0 * grps
    nd.add_var('_stack', np.repeat(np.arange(1, grps + 1, dtype=float), n0), 'int')
    for i, nm in enumerate(into_l):
        typ = d.types[blocks[0][i]]
        parts = []
        for b in blocks:
            v = b[i]
            if d.isstr(v) != is_str_type(typ):
                ip.err('(memory cleared)\n')
                ip.data = Data()
                raise StataError(f'variable {nm} is {"str" if is_str_type(typ) else typ} in master but '
                                 f'{"str" if d.isstr(v) else d.types[v]} in using data', 106)
            typ = _promote(typ, d.types[v])
            parts.append(d.cols[v][mask])
        vals = np.concatenate(parts) if parts else _missing_col(typ, 0)
        if nm in nd.cols:
            raise StataError(f'variable {nm} already defined', 110)
        nd.vars.append(nm)
        nd.cols[nm] = np.array(vals, dtype=object) if is_str_type(typ) else np.asarray(vals, dtype=float)
        nd.types[nm] = typ
        nd.formats[nm] = _deffmt(d.types[blocks[0][i]])   # gen gives the default format of group 1's type
    if o.has('wide', 2):
        st = nd.cols['_stack']
        for gi, b in enumerate(blocks, 1):
            for i, v in enumerate(b):
                if v in nd.cols:
                    continue
                src = into_l[i]
                typ = nd.types[src]
                sel = st == gi
                if is_str_type(typ):
                    vals = np.where(sel, nd.cols[src], '').astype(object)
                else:
                    vals = np.where(sel, nd.cols[src], np.nan)
                nd.vars.append(v)
                nd.cols[v] = vals
                nd.types[v] = typ
                nd.formats[v] = _deffmt(typ)
    nd.label = d.label
    ip.data = nd


# ====================================================================== separate
@command('separate')
def cmd_separate(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    var = d.resolve(toks[0])
    o = p.opts
    byspec = o.get('by', 2)
    if byspec is None:
        raise StataError('option by() required', 198)
    byspec = byspec.strip()
    short = o.has('shortlabel', 5)
    vshort = o.has('veryshortlabel', 9)
    if short and vshort:
        raise StataError('options shortlabel and veryshortlabel may not be specified together', 198)
    gen = o.get('generate', 1)
    missing = o.has('missing', 4)
    sequential = o.has('sequential', 3)
    indicat = None
    byname = None
    try:
        byname = d.resolve(byspec) if re.match(r'^[A-Za-z_]\w*$', byspec) else None
    except StataError:
        byname = None
    if byname:
        byvals = d.cols[byname]
        bystr = d.isstr(byname)
    else:
        v = ip.eval(byspec, d)
        v = np.broadcast_to(np.asarray(v, dtype=float), (d.n,)).copy()
        okv = np.isnan(v) | (v == 0) | (v == 1)
        if not okv.all():
            raise StataError(f'by({byspec}) invalid', 9)
        indicat = byspec
        byvals = v
        bystr = False
    touse = ip.mark(p)
    if not missing:
        touse &= (byvals != '') if bystr else ~np.isnan(np.asarray(byvals, dtype=float))
    if touse.sum() == 0:
        raise StataError('no observations satisfy conditions', 2000)
    # groups in sort order (missing last)
    if bystr:
        vals_in = [byvals[i] for i in np.flatnonzero(touse)]
        levels = sorted(set(s for s in vals_in if s != '')) + ([''] if '' in vals_in else [])
    else:
        a = np.asarray(byvals, dtype=float)[touse]
        levels = sorted(set(a[~np.isnan(a)].tolist()))
        if np.isnan(a).any():
            levels.append(math.nan)
    if len(levels) > 1500:
        raise StataError('too many groups', 134)
    stub = gen.strip() if gen else var
    maytrim = not gen
    useorig = False
    maxv = len(levels)
    if not sequential and not bystr:
        nonm = [x for x in levels if not math.isnan(x)]
        if all(x >= 0 and x == int(x) and x < 9999 for x in nonm):
            useorig = True
            maxv = int(max(nonm)) if nonm else len(levels)
    if len(stub + str(maxv)) > 32:
        if maytrim:
            stub = stub[:32 - len(str(maxv))]
        else:
            raise StataError(f'{stub}:  name too long', 198)
    bylab = d.vallab.get(byname) if byname else None
    typ = d.types[var]
    fmt = d.formats.get(var, _deffmt(typ))
    vallab = d.vallab.get(var)
    newvars = []
    for i, lv in enumerate(levels, 1):
        ismiss = (lv == '') if bystr else math.isnan(lv)
        if ismiss:
            vname = stub + '_'          # `stub'_`=by' with the "." removed (only sysmiss in Stata Web)
        elif useorig:
            vname = stub + str(int(lv))
        else:
            vname = stub + str(i)
        if vname in d.cols or vname in [n for n, _, _ in newvars]:
            raise StataError(f'variable {vname} already defined', 110)
        check_name(vname)
        if bystr:
            sel = touse & np.array([s == lv for s in byvals], dtype=bool)
        elif ismiss:
            sel = touse & np.isnan(np.asarray(byvals, dtype=float))
        else:
            sel = touse & (np.asarray(byvals, dtype=float) == lv)
        if is_str_type(typ):
            vals = np.array([d.cols[var][k] if sel[k] else '' for k in range(d.n)], dtype=object)
        else:
            vals = np.where(sel, d.cols[var], np.nan)
        ntyp = compress_type(vals, typ)
        byval = lv if bystr else ('.' if ismiss else num_to_macro(lv))
        if indicat is not None:
            if ismiss:
                lab = None
            elif lv == 0:
                lab = f'!({indicat})' if (short or vshort) else f'{var}, !({indicat})'
            else:
                lab = indicat if (short or vshort) else f'{var}, {indicat}'
        else:
            if bylab and not ismiss and not bystr:
                t = d.value_text(byname, lv)
                if t is not None:
                    byval = t
            if vshort:
                lab = byval
            elif short:
                lab = f'{byname} == {byval}'
            else:
                lab = f'{var}, {byname} == {byval}'
        newvars.append((vname, (vals, ntyp, lab), None))
    for vname, (vals, ntyp, lab), _ in newvars:
        d.vars.append(vname)
        d.cols[vname] = vals
        d.types[vname] = ntyp
        d.formats[vname] = fmt
        if lab is not None:
            d.varlab[vname] = lab
        if vallab and not is_str_type(ntyp) and indicat is None:
            d.vallab[vname] = vallab
    names = [n for n, _, _ in newvars]
    ip.set_r(macros={'varlist': ' '.join(names)})
    ip.rc = 0       # the ado's internal capture commands leave _rc at 0
    describe_vars(ip, d, names)


# ====================================================================== recast
@command('recast')
def cmd_recast(ip, cmd, rest, by):
    rest = rest.strip()
    m = re.match(r'^(\S+)\s+(.*)$', rest, re.S)
    if not m:
        raise StataError('varlist required', 100)
    typ = m.group(1)
    p = parse_command(m.group(2))
    d = ip.data
    vl = d.expand_varlist(split_top(p.body))
    force = p.opts.has('force')
    dryrun = p.opts.has('dryrun')
    rc = 0
    pending = None

    def flush():
        nonlocal pending
        if pending:
            ip.err(pending + '\n')
            pending = None
    for v in vl:
        cur = d.types[v]
        if cur == typ:
            continue
        ntyp = _norm_type(typ)
        if not _valid_type(typ) or is_str_type(ntyp) != d.isstr(v):
            flush()
            pending = f'{v}:  {typ} invalid'
            rc = 109
            continue
        old = d.cols[v]
        if is_str_type(ntyp):
            w = _strw(ntyp)
            new = np.array([str(s)[:w] for s in old], dtype=object)
            nchg = int(sum(1 for a, b in zip(old, new) if a != b))
        else:
            new = cast_num(old, ntyp)
            oa = np.asarray(old, dtype=float)
            nchg = int(np.sum(~((oa == new) | (np.isnan(oa) & np.isnan(new)))))
        ip.set_r(scalars={'N': nchg})
        if dryrun:
            if nchg > 0:
                raise StataError('', 4)
            continue
        ok = True
        flush()
        if nchg > 0 and not force:
            ip.txt(f'{v}:  ')
            ip.res(str(nchg))
            ip.txt(f' value{"" if nchg == 1 else "s"} would be changed; not changed\n')
            ok = False
        elif nchg > 0:
            ip.txt(f'{v}:  ')
            ip.res(str(nchg))
            ip.txt(f' value{"" if nchg == 1 else "s"} changed\n')
        if ok:
            d.cols[v] = new
            d.types[v] = ntyp
            if is_str_type(ntyp):
                of = d.formats.get(v, '')
                nf = _strfmt(_strw(ntyp))
                if of[1:2] == '-':
                    nf = '%-' + nf[1:]
                d.formats[v] = nf
    if rc:
        msg = pending or ''
        raise StataError(msg, rc)
    flush()


# ====================================================================== move / aorder
@command('move')
def cmd_move(ip, cmd, rest, by):
    d = ip.data
    toks = split_top(rest)
    if len(toks) != 2:
        raise StataError('invalid syntax', 198)
    a, b = d.resolve(toks[0]), d.resolve(toks[1])
    if a == b:
        return
    d.vars.remove(a)
    d.vars.insert(d.vars.index(b), a)


def _aorder_key(name):
    m = re.search(r'\d', name)
    if not m:
        return ((name, -1),)
    stub = name[:m.start()]
    digits = int(re.match(r'\d+', name[m.start():]).group(0))
    nxt = name[len(stub) + len(str(digits)):]
    return ((stub, 0, digits),) + (_aorder_key(nxt) if nxt else ())


def _sort_key(name):
    # Stata sorts strings byte-wise; Python compares code points the same way for ASCII names
    return _aorder_key(name)


@command('aorder')
def cmd_aorder(ip, cmd, rest, by):
    d = ip.data
    toks = split_top(rest)
    vl = d.expand_varlist(toks) if toks else list(d.vars)
    if len(vl) <= 1:
        return
    srt = sorted(vl, key=_sort_key)
    others = [v for v in d.vars if v not in srt]
    d.vars = srt + others


# ====================================================================== mkspline
def _matlist_row(ip, M):
    r, c = M.a.shape
    ip.txt('\n' + ' ' * 13 + '|' + ''.join((' ' if j else '') + f'{M.colnames[j]:>10}' for j in range(c)) + ' \n')
    ip.txt('-' * 13 + '+' + '-' * (11 * c) + '\n')
    for i in range(r):
        ip.txt(f'{M.rownames[i][:12]:>12} |')
        ip.res(''.join((' ' if j else '') + f'{g_fmt(M.a[i, j], 9):>10}' for j in range(c)) + ' \n')


def _centile(x, p):
    x = np.sort(x[~np.isnan(x)])
    n = x.size
    if n == 0:
        return math.nan
    f1 = (n + 1) * p / 100
    i1 = int(f1)
    f1 -= i1
    if i1 >= n:
        return float(x[n - 1])
    if i1 < 1:
        return float(x[0])
    return float(x[i1 - 1] + f1 * (x[i1] - x[i1 - 1]))


@command('mkspline')
def cmd_mkspline(ip, cmd, rest, by):
    k = find_top(rest, '=')
    if k < 0:
        raise StataError('= expected', 198)
    left = split_top(rest[:k])
    p = parse_command(rest[k + 1:])
    d = ip.data
    if len(left) == 1:
        if not p.opts.has('cubic'):
            raise StataError('option cubic required', 198)
        return _mkspline_cubic(ip, left[0], p)
    toks = split_top(p.body)
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    var = d.resolve(toks[0])
    if d.isstr(var):
        raise StataError('string variables not allowed in varlist;\n' + var + ' is a string variable', 109)
    if p.weight:
        raise StataError('weights not allowed with mkspline in Stata Web', 101)
    marginal = p.opts.has('marginal', 1)
    disp = p.opts.has('displayknots', 2)
    touse = ip.mark(p) & ~np.isnan(np.asarray(d.cols[var], dtype=float))
    x = np.asarray(d.cols[var], dtype=float)
    if len(left) == 2:
        stub, ntxt = left
        try:
            n = int(ntxt)
            if float(ntxt) != n:
                raise ValueError
        except ValueError:
            raise StataError(f'{ntxt} found where integer expected', 7)
        if n < 2:
            raise StataError('invalid syntax', 198)
        knots = []
        if not p.opts.has('pctile', 1):
            xs = x[touse]
            mn, mx = (float(xs.min()), float(xs.max())) if xs.size else (math.nan, math.nan)
            base = mn
            incr = (mx - mn) / n
            for i in range(1, n):
                base = base + incr
                knots.append(base)
        else:
            base = 0.0
            incr = 100 / n
            for i in range(1, n):
                base = base + incr
                knots.append(_centile(x[touse], base))
        names = [f'{stub}{i}' for i in range(1, n + 1)]
        ktxt = [_mac16(v) for v in knots]
        Mout = E.Matrix(np.array([knots]), None, [f'knot{i}' for i in range(1, n)])
        _mkspline_knots(ip, d, var, names, ktxt, touse, marginal, disp)
        ip.set_r(scalars={'N_knots': n - 1}, matrices={'knots': Mout})
        return
    # newvar # newvar # ... newvar
    if len(left) % 2 == 0:
        raise StataError('invalid syntax', 198)
    names, ktxt = [], []
    for i in range(0, len(left) - 1, 2):
        nm, kt = left[i], left[i + 1]
        if nm in d.cols:
            raise StataError(f'variable {nm} already defined', 110)
        check_name(nm)
        try:
            float(kt)
        except ValueError:
            raise StataError(f"'{kt}' found where number expected", 7)
        names.append(nm)
        ktxt.append(kt)
    if left[-1] in d.cols:
        raise StataError(f'variable {left[-1]} already defined', 110)
    check_name(left[-1])
    names.append(left[-1])
    if p.opts.has('pctile', 1):
        raise StataError('option pctile not allowed', 198)
    _mkspline_knots(ip, d, var, names, ktxt, touse, marginal, disp, ret=True)


def _mkspline_knots(ip, d, var, names, ktxt, touse, marginal, disp, ret=True):
    x = np.asarray(d.cols[var], dtype=float)
    kn = [float(t) for t in ktxt]
    n = len(names)
    made = []
    if marginal:
        vals = np.where(touse, x, np.nan)
        made.append((vals, f'{var}: (.,.)'))
        last = kn[0]
        for i in range(2, n + 1):
            vals = np.where(touse, np.maximum(0, x - last), np.nan)
            made.append((vals, f'{var}: ({display_num(last)},.)'))
            last = kn[i - 1] if i - 1 < len(kn) else math.nan
    else:
        vals = np.where(touse, np.minimum(x, kn[0]), np.nan)
        made.append((vals, f'{var}: (.,{display_num(kn[0])})'))
        last_t, last = ktxt[0], kn[0]
        for i in range(2, n + 1):
            ki = kn[i - 1] if i - 1 < len(kn) else math.nan
            hi = x if math.isnan(ki) else np.minimum(x, ki)
            vals = np.where(touse, np.maximum(hi, last) - last, np.nan)
            made.append((vals, f'{var}: ({last_t},{"." if math.isnan(ki) else display_num(ki)})'))
            if i - 1 < len(kn):
                last_t, last = ktxt[i - 1], ki
    for nm, (vals, lab) in zip(names, made):
        vals = cast_num(vals, 'float')
        t = compress_type(vals, 'float')
        d.add_var(nm, vals, t, fmt='%9.0g', label=lab)
    M = E.Matrix(np.array([kn]), [var], [f'knot{i}' for i in range(1, len(kn) + 1)])
    if disp:
        _matlist_row(ip, M)
    if ret:
        ip.set_r(scalars={'N_knots': len(kn)}, matrices={'knots': M})


def _mkspline_cubic(ip, stub, p):
    d = ip.data
    toks = split_top(p.body)
    if len(toks) != 1:
        raise StataError('varlist required', 100)
    var = d.resolve(toks[0])
    x = np.asarray(d.cols[var], dtype=float)
    touse = ip.mark(p) & ~np.isnan(x)
    o = p.opts
    nk_t = o.get('nknots', 2)
    kn_t = o.get('knots', 1)
    from .syntax import parse_numlist
    if kn_t:
        t = [float(v) for v in parse_numlist(kn_t)]
        nk = len(t)
        if nk_t and int(nk_t) != nk:
            ip.err('Count in nknots must be the same as the number of knots specified.\n')
            raise StataError('', 498)
        if nk < 2:
            ip.err('Restricted cubic splines must have at least 2 knots.\n')
            raise StataError('', 498)
        for a, b in zip(t, t[1:]):
            if b <= a:
                ip.err('Knots must be in increasing order.\n')
                raise StataError('', 498)
    else:
        nk = int(nk_t) if nk_t else 5
        cents = {3: [10, 50, 90], 4: [5, 35, 65, 95], 5: [5, 27.5, 50, 72.5, 95], 6: [5, 23, 41, 59, 77, 95],
                 7: [2.5, 18.33, 34.17, 50, 65.83, 81.67, 97.5]}.get(nk)
        if cents is None:
            ip.err(f'Restricted cubic splines with {nk} knots at default values not implemented.\n'
                   'Number of knots specified in nknots() must be between 3 and 7.\n')
            raise StataError('', 498)
        xs = x[touse]
        t = [_centile(xs, c) for c in cents]
        N = int((~np.isnan(x)).sum())
        mn = _centile(xs, 5 / (N + 1) * 100)
        mx = _centile(xs, (N - 4) / (N + 1) * 100)
        if t[0] < mn:
            t[0] = mn
        if t[-1] > mx:
            t[-1] = mx
    if t[0] >= t[1] or t[-1] <= t[-2]:
        raise StataError('Sample size too small for this many knots.', 198)
    with np.errstate(invalid='ignore'):
        d.add_var(f'{stub}1', cast_num(np.where(touse, x, np.nan), 'float'), 'float')
        xp = [np.where(x - tj > 0, x - tj, 0.0) for tj in t]
        xp = [np.where(np.isnan(x), np.nan, a) for a in xp]
        for j in range(1, nk - 1):
            v = (xp[j - 1] ** 3 - xp[nk - 2] ** 3 * (t[nk - 1] - t[j - 1]) / (t[nk - 1] - t[nk - 2])
                 + xp[nk - 1] ** 3 * (t[nk - 2] - t[j - 1]) / (t[nk - 1] - t[nk - 2])) / (t[nk - 1] - t[0]) ** 2
            d.add_var(f'{stub}{j + 1}', cast_num(np.where(touse, v, np.nan), 'float'), 'float')
    M = E.Matrix(np.array([t]), [var], [f'knot{i}' for i in range(1, nk + 1)])
    if o.has('displayknots', 2):
        _matlist_row(ip, M)
    ip.set_r(scalars={'N_knots': nk}, matrices={'knots': M})


# ====================================================================== numlabel
@command('numlabel')
def cmd_numlabel(ip, cmd, rest, by):
    p = parse_command(rest)
    o = p.opts
    add, remove = o.has('add', 1), o.has('remove', 1)
    if add and remove:
        raise StataError('options add and remove must not be both specified', 198)
    if not add and not remove:
        raise StataError('option add or remove should be specified', 198)
    mask = o.get('mask', 1)
    if mask is not None and mask != '':
        mask = unquote(mask)
        if mask.count('#') != 1:
            raise StataError(f'mask {mask} should contain 1 substitution char #', 198)
    else:
        mask = '#. '
    force, detail = o.has('force'), o.has('detail', 1)
    d = ip.data
    names = split_top(p.body)
    if names:
        sel = []
        for nm in names:
            if nm not in d.labels:
                raise StataError(f'value label {nm} not found', 111)
            if nm not in sel:
                sel.append(nm)
    else:
        sel = list(d.labels)
    sel = sorted(sel)
    items = [(nm, k, t) for nm in sel for k, t in sorted(d.labels[nm].items())]
    if not items:
        return

    def prefix(k):
        return mask.replace('#', num_to_macro(k), 1)
    if not force:
        bad = []
        for nm in sel:
            flags = {prefix(k) == t[:len(prefix(k))] for k, t in d.labels[nm].items()}
            if len(flags) > 1:
                bad.append(nm)
                if detail:
                    if len(bad) == 1:
                        ip.txt('\nThe following value labels are only partially numlabel-ed\n')
                    ip.txt(HLINE + '\n' + f'-> lname = {nm}\n\n')
                    ip.txt(f'  {"value":<9}\tlabel\n')
                    for k, t in sorted(d.labels[nm].items()):
                        ip.res(f'  {k:9.0f}\t{t}\n')
                    ip.txt('\n')
                elif len(bad) == 1:
                    ip.txt('there are value labels that are only partially numlabel-ed\n'
                           'specify option detail for a list of these value labels\n')
        if bad:
            ip.txt('specify option force to modify value labels anyway\n')
            raise StataError('', 180)
    changed = 0
    newlabs = {}
    for nm in sel:
        nl = {}
        for k, t in d.labels[nm].items():
            pre = prefix(k)
            has = t[:len(pre)] == pre
            if add:
                nt = t if has else pre + t
            else:
                nt = t[len(pre):] if has else t
            if nt != t:
                changed += 1
            nl[k] = nt
        newlabs[nm] = nl
    if changed == 0:
        ip.txt('(no value label to be modified)\n')
        return
    for nm, nl in newlabs.items():
        d.labels[nm] = nl


# ====================================================================== labelbook
@command('labelbook')
def cmd_labelbook(ip, cmd, rest, by):
    p = parse_command(rest)
    o = p.opts
    sh = o.get('length', 2)
    sh = int(sh) if sh not in (None, '') else 12
    if not (1 <= sh <= 2045):
        raise StataError('length() should be in range [1,2045]', 198)
    lst = o.get('list', 2)
    lst = int(lst) if lst not in (None, '') else 32000
    if lst < 0:
        raise StataError('list() should be positive', 198)
    problems = o.has('problems', 1)
    detail = o.has('detail', 1) or not problems
    alpha = o.has('alpha', 1)
    d = ip.data
    if p.using:
        from .cmds_data import _load_dataset
        d = _load_dataset(ip, p.using)
    names = split_top(p.body)
    if names:
        for nm in names:
            if nm not in d.labels:
                raise StataError(f'value label {nm} not found', 111)
        sel = sorted(set(names))
    else:
        sel = sorted(d.labels)
    sel = [nm for nm in sel if d.labels.get(nm)]
    ip.r = type(ip.r)()
    if not sel:
        return
    res = {k: [] for k in ('gaps', 'numeric', 'blanks', 'null', 'nuniq', 'ntruniq', 'nuniq_sh')}
    notused = []
    for nm in sel:
        lab = d.labels[nm]
        items = sorted(lab.items(), key=(lambda kv: (kv[1], kv[0])) if alpha else (lambda kv: (kv[0], kv[1])))
        vals = [k for k, _ in items]
        texts = [t for _, t in items]
        nonm = [v for v in vals if not math.isnan(v)]
        nmiss = len(vals) - len(nonm)
        vmin, vmax = (min(nonm), max(nonm)) if nonm else (math.nan, math.nan)
        gap = (vmax - vmin + 1) - len(nonm) if nonm else 0
        lens = [len(t) for t in texts]
        uniq = len(set(texts)) == len(texts)
        shuniq = len(set(t[:sh] for t in texts)) == len(texts)
        null = any(t.strip() == '' for t in texts)
        ltb = any(t.strip() != t for t in texts)

        def isnum(t):
            try:
                float(t.strip())
                return t.strip() != ''
            except ValueError:
                return False
        numer = any(isnum(t) for t in texts)
        usedby = [v for v in d.vars if d.vallab.get(v) == nm]
        if not usedby:
            notused.append(nm)
        if gap > 0:
            res['gaps'].append(nm)
        if numer:
            res['numeric'].append(nm)
        if ltb:
            res['blanks'].append(nm)
        if null:
            res['null'].append(nm)
        if not uniq:
            res['nuniq'].append(nm)
        if not shuniq:
            res['nuniq_sh'].append(nm)
        if not detail:
            continue
        yn = lambda b: 'yes' if b else 'no'  # noqa: E731
        ip.txt('\n' + HLINE + '\nValue label ')
        ip.res(nm + ' \n')
        ip.txt(HLINE + '\n\n')
        ip.txt(' ' * 6 + 'Values' + ' ' * 36 + 'Labels\n')
        a = f'       Range:  [{display_num(vmin)},{display_num(vmax)}]'
        ip.txt(a.ljust(41) + f'String length:  [{min(lens)},{max(lens)}]\n')
        a = f'           N:  {len(vals)}'
        ip.txt(a.ljust(33) + f'Unique at full length:  {yn(uniq)}\n')
        a = f'        Gaps:  {yn(gap > 0)}'
        ip.txt(a.ljust(35) + f'{"Unique at length " + str(sh) + ":":>20}  {yn(shuniq)}\n')
        a = f'  Missing .*:  {nmiss}'
        ip.txt(a.ljust(43) + f'Null string:  {yn(null)}\n')
        ip.txt(' ' * 31 + f'Leading/trailing blanks:  {yn(ltb)}\n')
        ip.txt(' ' * 36 + f'Numeric -> numeric:  {yn(numer)}\n')
        if lst > 0:
            ip.txt('  Definition\n')
            nlab = len(items)
            show = set(range(nlab))
            if nlab > lst:
                ip.txt(' ' * 7 + f'{lst} random examples out of {nlab} labels\n\n')
                show = set(sorted(ip.rng.permutation(nlab)[:lst].tolist()))
            for i, (k, t) in enumerate(items):
                if i not in show:
                    continue
                vs = num_to_macro(k)
                if t.strip() == '':
                    ip.txt(f'{vs:>12}\n')
                    continue
                first = ' ' * (12 - len(vs)) + vs + '   '
                t = ' '.join(t.split())      # SMCL paragraph mode collapses blanks
                ip.txt(first)
                if len(first) + len(t) <= 77:
                    ip.res(t + '\n')
                else:
                    # {p 0 15 2}: continuation lines are indented 15 columns
                    words = _wrap(t, 77 - len(first))
                    ip.res(words[0] + '\n')
                    restt = t[len(words[0]):].strip()
                    for q in _wrap(restt, 77 - 15):
                        ip.res(' ' * 15 + q + '\n')
        vl = ' '.join(usedby)
        ip.txt('\n   Variables:  ')
        if len(vl) <= 79 - 15:
            ip.res(vl + '\n')
        else:
            parts = _wrap(vl, 79 - 15)
            ip.res(parts[0] + '\n')
            for q in parts[1:]:
                ip.res(' ' * 15 + q + '\n')
        ip.txt('\n')
    notused = sorted(notused)
    if problems:
        ds = d.filename or '[unnamed]'
        srcs = [('numeric', 'Numeric -> numeric'), ('gaps', 'Gaps in mapped values'),
                ('blanks', 'Leading or trailing blanks'), ('null', 'Numeric -> null str'),
                ('nuniq', 'Duplicate labels'), ('ntruniq', 'Duplicate lab. at length 2045'),
                ('nuniq_sh', f'Duplicate lab. at length {sh}'), ('notused', 'Not used by variables')]
        allm = dict(res)
        allm['notused'] = notused
        vlen = max(len(' '.join(allm[k])) for k, _ in srcs)
        ip.txt('\n')
        if vlen == 0:
            ip.txt('no potential problems in dataset ')
            ip.res(ds + '\n')
        else:
            ip.txt('   Potential problems in dataset   ')
            ip.res(ds + '\n\n')
            ip.txt(' ' * 15 + 'Potential problem   Value labels\n')
            hlen = min(max(35 + vlen, 50), 79)
            ip.txt('-' * hlen + '\n')
            for k, txt in srcs:
                mac = ' '.join(allm[k])
                if mac:
                    ip.txt(' ' * (32 - len(txt)) + txt + '   ')
                    ip.res(mac + '\n')
            ip.txt('-' * hlen + '\n')
    macros = {}
    order = [('notused', notused), ('nuniq_sh', res['nuniq_sh']), ('ntruniq', res['ntruniq']),
             ('nuniq', res['nuniq']), ('null', res['null']), ('blanks', res['blanks']),
             ('numeric', res['numeric']), ('gaps', res['gaps']), ('names', sel)]
    for k, v in order:
        if v:
            macros[k] = ' '.join(v)
    ip.set_r(macros=macros)


# ====================================================================== char
_CHAR_RE = re.compile(r'^([A-Za-z_]\w*)\[([A-Za-z_]\w*)?\]\s*(.*)$', re.S)


def _char_owner(d, name):
    if name == '_dta':
        return '_dta'
    return d.resolve(name)


def char_get(ip, var, name):
    d = ip.data
    try:
        owner = _char_owner(d, var)
    except StataError:
        return ''
    ch = _get_chars(d).get(owner, {})
    if not name:
        return ' '.join(reversed(list(ch)))
    return ch.get(name, '')


def _char_set(d, owner, name, text):
    ch = _get_chars(d)
    if text == '':
        if owner in ch:
            ch[owner].pop(name, None)
            if not ch[owner]:
                ch.pop(owner)
        return
    ch.setdefault(owner, {})[name] = text


def _char_list_line(ip, owner, name, val):
    head = f'  {owner}[{name}]:'
    head = head.ljust(30) if len(head) < 30 else head + ' '
    room = 78 - len(head)
    if len(val) > room:
        val = val[:room - 2] + '..'
    ip.txt(head)
    ip.res(val + '\n')


@command('char')
def cmd_char(ip, cmd, rest, by):
    d = ip.data
    s = rest.strip()
    m = re.match(r'^(list|lis|li|l)\b\s*(.*)$', s, re.S)
    if m and not re.match(r'^(list|lis|li|l)\[', s):
        arg = m.group(2).strip()
        ch = _get_chars(d)
        if not arg:
            owners = (['_dta'] if '_dta' in ch else []) + [v for v in d.vars if v in ch]
            for ow in owners:
                for nm in reversed(list(ch[ow])):
                    _char_list_line(ip, ow, nm, ch[ow][nm])
            return
        for tok in split_top(arg):
            mm = re.match(r'^([A-Za-z_]\w*)(?:\[([A-Za-z_]\w*)?\])?$', tok)
            if not mm:
                raise StataError('invalid syntax', 198)
            ow = _char_owner(d, mm.group(1))
            items = ch.get(ow, {})
            if mm.group(2):
                if mm.group(2) in items:
                    _char_list_line(ip, ow, mm.group(2), items[mm.group(2)])
            else:
                for nm in reversed(list(items)):
                    _char_list_line(ip, ow, nm, items[nm])
        return
    m = re.match(r'^(rename|renam|rena|ren)\s+(.*)$', s, re.S)
    if m:
        p = parse_command(m.group(2))
        toks = split_top(p.body)
        if len(toks) != 2:
            raise StataError('invalid syntax', 198)
        a, b = _char_owner(d, toks[0]), _char_owner(d, toks[1])
        ch = _get_chars(d)
        src = ch.get(a, {})
        dst = ch.get(b, {})
        if not p.opts.has('replace'):
            for nm in src:
                if nm in dst:
                    raise StataError(f'characteristic {b}[{nm}] already exists', 110)
        if a == b or not src:
            return
        dst = ch.setdefault(b, {})
        for nm in reversed(list(src)):
            dst.pop(nm, None)
            dst[nm] = src[nm]
        ch.pop(a, None)
        return
    m = re.match(r'^(define|defin|defi|def)\s+(.*)$', s, re.S)
    if m and _CHAR_RE.match(m.group(2).strip()):
        s = m.group(2).strip()
    m = _CHAR_RE.match(s)
    if not m or not m.group(2):
        raise StataError('invalid syntax', 198)
    owner = _char_owner(d, m.group(1))
    text = m.group(3).strip()
    if len(split_top(text)) == 1 and (text.startswith('"') or text.startswith('`"')):
        text = unquote(text)
    _char_set(d, owner, m.group(2), text)


# extended macro functions `: char v[c]' / `: char v[]' and the reference `v[c]'
if not getattr(Interp, '_datamgmt_patched', False):
    _orig_extended_fn = Interp.extended_fn
    _orig_local_ref = Interp._local_ref

    def _extended_fn(self, s):
        m = re.match(r'^char\s+([A-Za-z_]\w*)\[([A-Za-z_]\w*)?\]\s*$', s)
        if m:
            return char_get(self, m.group(1), m.group(2) or '')
        return _orig_extended_fn(self, s)

    def _local_ref(self, name):
        m = re.match(r'^([A-Za-z_]\w*)\[([A-Za-z_]\w*)\]$', name)
        if m:
            return char_get(self, m.group(1), m.group(2))
        return _orig_local_ref(self, name)
    Interp.extended_fn = _extended_fn
    Interp._local_ref = _local_ref
    Interp._datamgmt_patched = True


# ====================================================================== infile / infix
def _parse_newvarlist(spec):
    """[type] name [type] name ... -> [(name, type)]; supports stub1-stub5 ranges."""
    out = []
    typ = 'float'
    toks = split_top(spec)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in NUM_TYPES or re.match(r'^str(\d+|L)?$', t):
            typ = t
            i += 1
            continue
        m = re.match(r'^([A-Za-z_]\w*?)(\d+)-([A-Za-z_]\w*?)(\d+)$', t)
        if m and m.group(1) == m.group(3):
            for k in range(int(m.group(2)), int(m.group(4)) + 1):
                out.append((f'{m.group(1)}{k}', typ))
        else:
            out.append((t, typ))
        typ = 'float'
        i += 1
    return out


def _free_tokens(text):
    """Tokens of a free-format file: blanks and commas separate, quotes group."""
    toks = []
    i, n = 0, len(text)
    while True:
        while i < n and text[i] in ' \t\r\n':
            i += 1
        if i >= n:
            break
        c = text[i]
        if c == ',':
            # a comma where a value is expected: empty (missing) value
            toks.append(None)
            i += 1
            continue
        if c in '"\'':
            j = text.find(c, i + 1)
            j = n if j < 0 else j
            toks.append(text[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < n and text[j] not in ' \t\r\n,':
                j += 1
            toks.append(text[i:j])
            i = j
        k = i
        while k < n and text[k] in ' \t':
            k += 1
        if k < n and text[k] == ',':
            i = k + 1          # the comma right after a value only separates
    return toks


def _empty_check(ip, p):
    d = ip.data
    if (d.vars or d.n) and not p.opts.has('clear'):
        raise StataError('you must start with an empty dataset', 18)


def _numval(t):
    t = t.strip()
    if t in ('', '.') or re.match(r'^\.[a-z]?$', t):
        return math.nan, True
    try:
        return float(t), True
    except ValueError:
        return math.nan, False


def _finish_read(ip, specs, cols, p, nread):
    nd = Data()
    nd.n = nread
    for (nm, typ), vals in zip(specs, cols):
        if is_str_type(typ):
            w = max(_strw(typ) if typ not in ('str', 'strL') else 1, 1)
            nd.add_var(nm, np.array(vals, dtype=object), 'str%d' % w, fmt=_strfmt(w))
        else:
            nd.add_var(nm, cast_num(np.array(vals, dtype=float), typ), typ)
    ip.data = nd
    return nd


@command('infile')
def cmd_infile(ip, cmd, rest, by):
    p = parse_command(rest)
    if p.using is None:
        raise StataError('infile with a dictionary is not supported in Stata Web; use infix or import delimited', 198)
    if not p.body.strip():
        raise StataError('infile dictionary files are not supported in Stata Web; use infix using dictfile', 198)
    _empty_check(ip, p)
    specs = _parse_newvarlist(p.body)
    for nm, typ in specs:
        check_name(nm)
        if typ in ('str',):
            raise StataError('str invalid; use str#', 198)
    fn = ip.path(p.using, must_exist=True, ext='.raw')
    with open(fn, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    toks = _free_tokens(text)
    k = len(specs)
    cols = [[] for _ in specs]
    tmp = Data()
    nkeep = 0
    pos = 0
    eof_mid = False
    # obs pass: build each obs, then apply if
    rows = []
    while pos < len(toks):
        row = toks[pos:pos + k]
        if len(row) < k:
            eof_mid = True
        rows.append(row)
        pos += k
    keep_rows = []
    for row in rows:
        vals = []
        for j, (nm, typ) in enumerate(specs):
            t = row[j] if j < len(row) else None
            if is_str_type(typ):
                w = _strw(typ)
                vals.append('' if t is None else t[:w])
            else:
                if t is None:
                    vals.append(math.nan)
                    continue
                v, ok = _numval(t)
                if not ok:
                    ip.txt(f"'{t}' cannot be read as a number for {nm}[{nkeep + 1}]\n")
                vals.append(v)
        if p.if_exp:
            tmp = Data()
            tmp.n = 1
            for (nm, typ), v in zip(specs, vals):
                tmp.add_var(nm, [v], 'str%d' % max(1, len(v)) if is_str_type(typ) else 'double')
            old = ip.data
            ip.data = tmp
            try:
                c = ip.eval(p.if_exp, tmp)
            finally:
                ip.data = old
            c = c[0] if isinstance(c, np.ndarray) else c
            if not c:
                continue
        keep_rows.append(vals)
        nkeep += 1
    if p.in_range:
        tmp = Data()
        tmp.n = len(keep_rows)
        m = ip.in_mask(p.in_range, tmp)
        keep_rows = [r for r, ok in zip(keep_rows, m) if ok]
    for r in keep_rows:
        for j, v in enumerate(r):
            cols[j].append(v)
    if eof_mid:
        ip.txt('(eof not at end of obs)\n')
    _finish_read(ip, specs, cols, p, len(keep_rows))
    ip.txt(f'({comma_int(len(keep_rows))} observation{"" if len(keep_rows) == 1 else "s"} read)\n')


def _parse_infix_specs(text):
    """Column specs: [type] name [#:]a[-b] ...  and optional 'N lines'."""
    toks = split_top(text)
    specs = []
    nlines = 1
    curline = 1
    typ = 'float'
    i = 0
    while i < len(toks):
        t = toks[i]
        if i + 1 < len(toks) and re.match(r'^\d+$', t) and toks[i + 1] == 'lines':
            nlines = int(t)
            i += 2
            continue
        m = re.match(r'^(\d+):$', t)
        if m:
            curline = int(m.group(1))
            i += 1
            continue
        if t in NUM_TYPES or re.match(r'^str(\d+|L)?$', t):
            typ = t
            i += 1
            continue
        if i + 1 >= len(toks):
            raise StataError('invalid column specification', 198)
        name = t
        col = toks[i + 1]
        mm = re.match(r'^(?:(\d+):)?(\d+)(?:-(\d+))?$', col)
        if not mm:
            raise StataError(f'{col}:  invalid column specification', 198)
        ln = int(mm.group(1)) if mm.group(1) else curline
        a = int(mm.group(2))
        b = int(mm.group(3)) if mm.group(3) else a
        specs.append((name, typ, ln, a, b))
        typ = 'float'
        i += 2
    return specs, nlines


@command('infix')
def cmd_infix(ip, cmd, rest, by):
    p = parse_command(rest)
    if p.using is None:
        raise StataError('using required', 100)
    _empty_check(ip, p)
    datafile = None
    lines = None
    if not p.body.strip():
        # infix using dictionary
        dfn = ip.path(p.using, must_exist=True, ext='.dct')
        with open(dfn, encoding='utf-8', errors='replace') as fh:
            dtext = fh.read().split('\n')
        k0 = 0
        while k0 < len(dtext) and not dtext[k0].strip():
            k0 += 1
        head = dtext[k0] if k0 < len(dtext) else ''
        mh = re.match(r'^\s*infix\s+dictionary\s*(?:using\s+(\S+|"[^"]*"))?\s*\{\s*$', head)
        if not mh:
            raise StataError(f'{p.using} is not a dictionary file (it must begin with "infix dictionary")', 610)
        k1 = k0 + 1
        while k1 < len(dtext) and dtext[k1].strip() != '}':
            k1 += 1
        for x in dtext[k0:k1 + 1]:
            ip.txt(x.rstrip('\r') + '\n')
        body = []
        for x in dtext[k0 + 1:k1]:
            x = re.sub(r'(^|\s)//.*$', '', x)
            if x.strip().startswith('*'):
                continue
            body.append(x)
        specs, nlines = _parse_infix_specs(' '.join(body))
        uopt = p.opts.get('using', 1)
        if uopt:
            datafile = ip.path(unquote(uopt), must_exist=True, ext='.raw')
        elif mh.group(1):
            datafile = ip.path(unquote(mh.group(1)), must_exist=True, ext='.raw')
        else:
            lines = [x.rstrip('\r') for x in dtext[k1 + 1:]]
    else:
        specs, nlines = _parse_infix_specs(p.body)
        datafile = ip.path(p.using, must_exist=True, ext='.raw')
    if lines is None:
        with open(datafile, encoding='utf-8', errors='replace') as fh:
            lines = [x.rstrip('\r') for x in fh.read().split('\n')]
    while lines and lines[-1] == '':
        lines.pop()
    for nm, typ, *_ in specs:
        check_name(nm)
    nobs = (len(lines) + nlines - 1) // nlines
    vtypes = []
    for nm, typ, ln, a, b in specs:
        if is_str_type(typ):
            w = b - a + 1
            if typ not in ('str', 'strL'):
                w = max(w, _strw(typ))
            vtypes.append('str%d' % w)
        else:
            vtypes.append(typ)
    cols = [[] for _ in specs]
    for o in range(nobs):
        rec = lines[o * nlines:(o + 1) * nlines]
        for j, (nm, typ, ln, a, b) in enumerate(specs):
            src = rec[ln - 1] if ln - 1 < len(rec) else ''
            fld = src[a - 1:b]
            if is_str_type(vtypes[j]):
                cols[j].append(fld.strip())
            else:
                v, ok = _numval(fld)
                cols[j].append(v)
    nd = Data()
    nd.n = nobs
    for (nm, *_), typ, vals in zip(specs, vtypes, cols):
        if is_str_type(typ):
            nd.add_var(nm, np.array(vals, dtype=object), typ, fmt=_strfmt(_strw(typ)))
        else:
            nd.add_var(nm, cast_num(np.array(vals, dtype=float), typ), typ)
    old = ip.data
    ip.data = nd
    try:
        m = ip.mark(p, nd)
    finally:
        ip.data = old
    nd.keep_obs(m)
    ip.data = nd
    ip.txt(f'({comma_int(nd.n)} observation{"" if nd.n == 1 else "s"} read)\n')


# ====================================================================== input on existing data
def _split_input_row(r):
    try:
        return shlex.split(r, posix=True)
    except ValueError:
        return r.split()


def _input_value(x, typ, nm):
    if is_str_type(typ):
        return x
    if x in ('', '.') or re.match(r'^\.[a-z]$', x):
        return math.nan
    try:
        return float(x)
    except ValueError:
        raise StataError("'%s' cannot be read as a number" % x, 198)


def input_existing(ip, specs, rows):
    """input when a dataset is in memory (Stata 19 behaviour):
    - input (no varlist): adds observations to the existing variables;
    - input newvar ...: fills the new variables for observations 1..N; Stata reads at most N lines,
      the following lines (and the closing end) are then run as commands, which gives an error."""
    d = ip.data
    rows = [r for r in rows if r.strip()]
    if not specs:
        vars_ = list(d.vars)
        for r in rows:
            parts = _split_input_row(r)
            d.set_obs(d.n + 1)
            for k, v in enumerate(vars_):
                x = parts[k] if k < len(parts) else ''
                val = _input_value(x, d.types[v], v)
                if d.isstr(v):
                    d.cols[v][-1] = val
                    if len(val) > _strw(d.types[v]):
                        d.types[v] = 'str%d' % len(val)
                else:
                    d.cols[v][-1] = cast_num([val], d.types[v])[0]
        d.sortedby = []
        return
    for nm, _ in specs:
        if nm in d.cols:
            raise StataError(f'variable {nm} already defined', 110)
        check_name(nm)
    N = d.n
    use = rows[:N]
    vals = {nm: ([''] * N if is_str_type(t) else [math.nan] * N) for nm, t in specs}
    for i, r in enumerate(use):
        parts = _split_input_row(r)
        for k, (nm, t) in enumerate(specs):
            x = parts[k] if k < len(parts) else ''
            vals[nm][i] = _input_value(x, t, nm)
    for nm, t in specs:
        if is_str_type(t):
            w = max([len(s) for s in vals[nm]] + [1]) if t in ('str', 'strL') else _strw(t)
            v = [s[:w] for s in vals[nm]]
            d.add_var(nm, np.array(v, dtype=object), 'str%d' % w, fmt=_strfmt(w))
        else:
            d.add_var(nm, cast_num(np.array(vals[nm], dtype=float), t), t)
    if len(rows) >= N:
        # Stata stops reading after N lines: the rest is run as commands, then `end' fails
        for r in rows[N:]:
            tok = r.split()[0]
            if not re.match(r'^[A-Za-z_]', tok):
                raise StataError(f'{tok} is not a valid command name', 199)
            ip.dispatch(ip.expand(r))
        raise StataError('command end is unrecognized', 199)


def _input_specs(spec):
    spec = re.sub(r'\b(byte|int|long|float|double|str\d+|strL)\s*\(([^)]*)\)',
                  lambda m: ' '.join(f'{m.group(1)} {v}' for v in m.group(2).split()), spec)
    toks = spec.replace(',', ' ').split()
    specs, typ = [], 'float'
    for t in toks:
        if t in NUM_TYPES or re.match(r'^str(\d+|L)$', t):
            typ = t
            continue
        if t in ('clear', 'automatic', 'auto'):
            continue
        specs.append((t, typ))
        typ = 'float'
    return specs


def echo_input(ip, spec, lines):
    """Echo of an input block as Stata prints it: a header with the variable names (each right-aligned in
    its display-format width + 2, after 3 spaces) and the numbered data lines; when observations are
    added to existing variables the numbering continues from N+1.  `lines' are the stripped lines after
    `input', up to and including `end'.  For new variables on data in memory Stata reads only N lines:
    the next line is echoed as a command (and fails)."""
    d = ip.data
    specs = _input_specs(spec)
    if specs and any(nm in d.cols for nm, _ in specs):
        return                                  # "variable ... already defined" follows
    if specs:
        fmts = [(nm, _deffmt(_norm_type(t) if t != 'str' else 'str1')) for nm, t in specs]
        start, limit = 1, (d.n if (d.vars and d.n) else None)
    else:
        fmts = [(v, d.formats.get(v, _deffmt(d.types[v]))) for v in d.vars]
        start, limit = d.n + 1, None
    head = '   '
    for nm, f in fmts:
        m = re.match(r'^%-?0?(\d+)', f)
        w = int(m.group(1)) if m else 9
        head += f'{nm:>{w + 2}}'
    ip.out.write('\n' + head + '\n', 'txt')
    k = 0
    for idx, t in enumerate(lines):
        if limit is not None and k >= limit:
            ip.out.write('\n. ' + t + '\n', 'cmd')
            return
        ip.out.write(f'{start + idx:>3}. {t}\n', 'cmd')
        if t.strip() and t.strip() != 'end':
            k += 1


@command('input')
def cmd_input_line(ip, cmd, rest, by):
    """Reached only when input is not at the start of a do-file line (e.g. after capture), where the
    interpreter cannot hand it the data lines that follow."""
    d = ip.data
    toks = [t for t in rest.replace(',', ' ').split()
            if t not in NUM_TYPES and not re.match(r'^str(\d+|L)$', t) and t not in ('clear', 'automatic')]
    for t in toks:
        if t in d.cols:
            raise StataError(f'variable {t} already defined', 110)
    raise StataError('input must start the line, followed by its data lines and end', 198)


# ====================================================================== putexcel
_NFORMATS = {
    'number': '0', 'number_d2': '0.00', 'number_sep': '#,##0', 'number_sep_d2': '#,##0.00',
    'number_sep_negbra': '#,##0_);(#,##0)', 'number_sep_negbra_d2': '#,##0.00_);(#,##0.00)',
    'percent': '0%', 'percent_d2': '0.00%', 'scientific_d2': '0.00E+00', 'date': 'm/d/yyyy',
    'date_d_mon_yy': 'd-mmm-yy', 'date_d_mon': 'd-mmm', 'date_mon_yy': 'mmm-yy', 'time_hmm_AM': 'h:mm AM/PM',
    'time_HMMSS_AM': 'h:mm:ss AM/PM', 'time_HMM': 'h:mm', 'time_HMMSS': 'h:mm:ss', 'datetime': 'm/d/yyyy h:mm',
    'fraction_one_digit': '# ?/?', 'fraction_two_digits': '# ??/??', 'account': '_(* #,##0_);_(* (#,##0);_(* "-"_);_(@_)',
    'accountbra': '_(* #,##0_);_(* (#,##0);_(* "-"_);_(@_)',
    'account_d2': '_(* #,##0.00_);_(* (#,##0.00);_(* "-"??_);_(@_)',
    'currency': '$#,##0_);($#,##0)', 'currency_d2': '$#,##0.00_);($#,##0.00)', 'text': '@',
}


_FMT_OPTS = ('nformat', 'bold', 'nobold', 'italic', 'underline', 'font', 'halign', 'hcenter', 'valign',
             'vcenter', 'txtwrap', 'overwritefmt')


def _xl_state(ip):
    st = getattr(ip, '_putexcel', None)
    if st is None:
        st = {}
        ip._putexcel = st
    return st


def _cell_rc(ref):
    m = re.match(r'^\$?([A-Za-z]{1,3})\$?(\d+)$', ref)
    if not m:
        raise StataError(f'{ref.upper()}: invalid cell name', 198)
    col = 0
    for ch in m.group(1).upper():
        col = col * 26 + (ord(ch) - 64)
    return int(m.group(2)), col


def _open_wb(ip, st):
    try:
        import openpyxl
    except ImportError:
        raise StataError('putexcel needs the openpyxl package (not available)', 198)
    path = st['path']
    if st['mode'] == 'replace' or not os.path.exists(path):
        wb = openpyxl.Workbook()
        wb.active.title = st['sheet']
        st['sheet_replace'] = False
    else:
        wb = openpyxl.load_workbook(path)
    if st['sheet'] in wb.sheetnames:
        ws = wb[st['sheet']]
        if st.get('sheet_replace'):
            idx = wb.sheetnames.index(st['sheet'])
            wb.remove(ws)
            ws = wb.create_sheet(st['sheet'], idx)
    else:
        ws = wb.create_sheet(st['sheet'])
    st['sheet_replace'] = False
    st['mode'] = 'modify'
    return wb, ws


def _xl_number(v):
    if v is None or (isinstance(v, float) and (math.isnan(v) or v >= 8.988e307)):
        return None
    if isinstance(v, (float, np.floating)) and float(v) == int(v) and abs(v) < 1e15:
        return int(v)
    return float(v)


def _style_cells(ws, cells, o):
    from openpyxl.styles import Font, Alignment
    nf = o.get('nformat', 2)
    any_fmt = False
    for c in cells:
        if nf:
            f = unquote(nf)
            c.number_format = _NFORMATS.get(f, f)
            any_fmt = True
        b, it, ul = o.has('bold'), o.has('italic'), o.has('underline')
        if o.has('nobold'):
            b = False
        if b or it or ul or o.has('nobold') or o.has('font'):
            fnt = c.font
            kw = dict(name=fnt.name, size=fnt.size, bold=fnt.b, italic=fnt.i, underline=fnt.u, color=fnt.color)
            if b or o.has('nobold'):
                kw['bold'] = bool(b)
            if it:
                kw['italic'] = True
            if ul:
                kw['underline'] = 'single'
            fo = o.get('font')
            if fo:
                parts = [unquote(x) for x in split_top(fo.replace(',', ' '))]
                if parts:
                    kw['name'] = parts[0]
                if len(parts) > 1:
                    try:
                        kw['size'] = float(parts[1])
                    except ValueError:
                        pass
            c.font = Font(**kw)
            any_fmt = True
        ha = o.get('halign', 2)
        if o.has('hcenter'):
            ha = 'center'
        va = o.get('valign', 2)
        if o.has('vcenter'):
            va = 'center'
        if ha or va or o.has('txtwrap') or any_fmt:
            al = c.alignment
            c.alignment = Alignment(horizontal=(ha or al.horizontal or 'general'), vertical=(va or al.vertical),
                                    wrap_text=True if o.has('txtwrap') else al.wrap_text)


@command('putexcel')
def cmd_putexcel(ip, cmd, rest, by):
    s = rest.strip()
    st = _xl_state(ip)
    m = re.match(r'^set\s+(.*)$', s, re.S)
    if m:
        p = parse_command(m.group(1))
        fn = unquote(p.body.strip())
        if not os.path.splitext(fn)[1]:
            fn += '.xlsx'
        if fn.lower().endswith('.xls'):
            raise StataError('.xls files are not supported in Stata Web; use .xlsx', 198)
        path = ip.path(fn)
        o = p.opts
        sheet = 'Sheet1'
        sheet_replace = False
        sh = o.get('sheet', 2)
        if sh:
            parts = split_top(sh, ',')
            sheet = unquote(parts[0].strip())
            sheet_replace = len(parts) > 1 and parts[1].strip().startswith('replace')
        if o.has('replace'):
            mode = 'replace'
        elif o.has('modify', 3):
            mode = 'modify'
        else:
            if os.path.exists(path):
                raise StataError(f'file {fn} already exists; you must specify either option modify or option '
                                 'replace', 602)
            mode = 'replace'
        st.clear()
        st.update(file=fn, path=path, sheet=sheet, sheet_replace=sheet_replace, mode=mode)
        if o.has('replace'):
            ip.txt('note: file will be replaced when the first putexcel command is issued.\n')
        return
    if re.match(r'^(clear)\s*$', s):
        st.clear()
        return
    if re.match(r'^(save|close)\s*$', s):
        if not st:
            raise StataError('no Excel file specified', 198)
        return
    if re.match(r'^(describe|desc|des)\s*$', s):
        if not st:
            ip.txt('\n  no putexcel file is set\n')
            return
        ip.txt('\n  -----------------+--------------\n')
        for k, v in (('Filename', st['file']), ('Filetype', 'xlsx'), ('Write mode', st['mode']),
                     ('Sheetname', st['sheet']), ('Locale', 'UTF-8'), ('Open file handle', 'no')):
            ip.txt(f'  {k:<17}|  {v}\n')
        return
    if not st:
        raise StataError('no Excel file specified', 198)
    k = find_top(s, ',')
    body, o = (s, Options('')) if k < 0 else (s[:k], Options(s[k + 1:]))
    writes = []      # (r, c, value) value: ('num', x) | ('str', s) | ('formula', s)
    fmt_cells = []
    rr = {}
    b = body.strip()
    while b:
        mm = re.match(r'^(\$?[A-Za-z]{1,3}\$?\d+)(?::(\$?[A-Za-z]{1,3}\$?\d+))?\s*', b)
        if not mm:
            raise StataError(f'{split_top(b)[0]}: invalid cell name', 198)
        r0, c0 = _cell_rc(mm.group(1))
        rng = (r0, c0, *(_cell_rc(mm.group(2)) if mm.group(2) else (r0, c0)))
        b = b[mm.end():]
        if not b.startswith('='):
            fmt_cells.append(rng)
            b = b.strip()
            continue
        b = b[1:].lstrip()
        if b.startswith('"') or b.startswith('`"'):
            j = (b.find('"', 1) + 1) if b.startswith('"') else None
            if j is None:
                from .syntax import find_cq_end
                j = find_cq_end(b, 0)
            if j <= 0:
                raise StataError('invalid syntax', 198)
            writes.append((rng, ('str', unquote(b[:j]))))
            b = b[j:].lstrip()
            continue
        if b.startswith('('):
            depth, j = 0, 0
            while j < len(b):
                if b[j] == '(':
                    depth += 1
                elif b[j] == ')':
                    depth -= 1
                    if depth == 0:
                        break
                elif b[j] == '"':
                    j = b.find('"', j + 1)
                j += 1
            v = ip.eval_scalar(b[1:j])
            writes.append((rng, ('str', v) if isinstance(v, str) else ('num', v)))
            b = b[j + 1:].lstrip()
            continue
        mx = re.match(r'^(matrix|formula|image|picture)\s*\(', b)
        if mx:
            depth, j = 0, mx.end() - 1
            while j < len(b):
                if b[j] == '(':
                    depth += 1
                elif b[j] == ')':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            arg = b[mx.end():j].strip()
            kind = mx.group(1)
            if kind == 'matrix':
                writes.append((rng, ('matrix', arg)))
            elif kind == 'formula':
                f = unquote(arg)
                writes.append((rng, ('formula', f if f.startswith('=') else '=' + f)))
            else:
                raise StataError('putexcel image() is not supported in Stata Web', 198)
            b = b[j + 1:].lstrip()
            continue
        me = re.match(r'^etable\b(\s*\(([^)]*)\))?', b)
        if me:
            writes.append((rng, ('etable', me.group(2) or '')))
            b = b[me.end():].lstrip()
            continue
        mn = re.match(r'^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?(?=\s|$)', b)
        if mn:
            writes.append((rng, ('num', float(mn.group(0)))))
            b = b[mn.end():].lstrip()
            continue
        raise StataError(f'{split_top(b)[0].upper()}: invalid cell name', 198)
    wb, ws = _open_wb(ip, st)
    touched = []
    for (r0, c0, r1, c1), (kind, val) in writes:
        if kind == 'num':
            ws.cell(r0, c0).value = _xl_number(val)
            touched.append(ws.cell(r0, c0))
        elif kind in ('str', 'formula'):
            ws.cell(r0, c0).value = val
            touched.append(ws.cell(r0, c0))
        elif kind == 'matrix':
            M = ip.get_matrix(val)
            rown = o.has('rownames') or o.has('names')
            coln = o.has('colnames') or o.has('names')
            ro, co = r0 + (1 if coln else 0), c0 + (1 if rown else 0)
            if coln:
                for j, nm in enumerate(M.colnames):
                    ws.cell(r0, co + j).value = nm
                    touched.append(ws.cell(r0, co + j))
            if rown:
                for i, nm in enumerate(M.rownames):
                    ws.cell(ro + i, c0).value = nm
                    touched.append(ws.cell(ro + i, c0))
            for i in range(M.a.shape[0]):
                for j in range(M.a.shape[1]):
                    ws.cell(ro + i, co + j).value = _xl_number(M.a[i, j])
                    touched.append(ws.cell(ro + i, co + j))
        elif kind == 'etable':
            rr = _xl_etable(ip, ws, r0, c0, touched)
        if (r1, c1) != (r0, c0) and o.has('merge'):
            ws.merge_cells(start_row=r0, start_column=c0, end_row=r1, end_column=c1)
    for r0, c0, r1, c1 in fmt_cells:
        for r in range(min(r0, r1), max(r0, r1) + 1):
            for c in range(min(c0, c1), max(c0, c1) + 1):
                touched.append(ws.cell(r, c))
        if o.has('merge'):
            ws.merge_cells(start_row=r0, start_column=c0, end_row=r1, end_column=c1)
    if any(o.has(k) for k in _FMT_OPTS):
        _style_cells(ws, touched, o)
    wb.save(st['path'])
    ip.txt(f'file {st["file"]} saved\n')
    if rr:
        ip.set_r(scalars=rr)


def _xl_etable(ip, ws, r0, c0, touched):
    b = ip.e.matrices.get('b')
    V = ip.e.matrices.get('V')
    if b is None or V is None:
        raise StataError('last estimates not found', 301)
    from scipy import stats as sps
    names = list(b.colnames)
    bb = b.a[0]
    se = np.sqrt(np.maximum(np.diag(V.a), 0))
    dfr = ip.e.scalars.get('df_r')
    tz = 't' if dfr is not None and not (isinstance(dfr, float) and math.isnan(dfr)) else 'z'
    lvl = float(ip.globals.get('S_level', '95') or 95)
    head = [ip.e.macros.get('depvar', ''), 'Coefficient', 'Std. err.', tz, f'P>|{tz}|',
            f'[{display_num(lvl)}% conf. interval]', '']
    for j, h in enumerate(head):
        ws.cell(r0, c0 + j).value = h
        touched.append(ws.cell(r0, c0 + j))

    def r9(x):
        return None if x is None or math.isnan(x) else float(g_fmt(x, 9))
    for i, nm in enumerate(names):
        t = bb[i] / se[i] if se[i] > 0 else math.nan
        if tz == 't':
            pv = 2 * sps.t.sf(abs(t), dfr) if not math.isnan(t) else math.nan
            q = sps.t.ppf(1 - (1 - lvl / 100) / 2, dfr)
        else:
            pv = 2 * sps.norm.sf(abs(t)) if not math.isnan(t) else math.nan
            q = sps.norm.ppf(1 - (1 - lvl / 100) / 2)
        row = [nm.split(':')[-1], r9(bb[i]), r9(se[i]), None if math.isnan(t) else round(t, 2),
               None if math.isnan(pv) else round(pv, 3), r9(bb[i] - q * se[i]), r9(bb[i] + q * se[i])]
        for j, v in enumerate(row):
            ws.cell(r0 + 1 + i, c0 + j).value = v
            touched.append(ws.cell(r0 + 1 + i, c0 + j))
    from openpyxl.styles import Alignment
    for c in touched[-(7 * (len(names) + 1)):]:
        c.alignment = Alignment(horizontal='right')
    return {'tbl1_ul_col': c0, 'tbl1_ul_row': r0, 'tbl1_lr_col': c0 + 6, 'tbl1_lr_row': r0 + len(names)}


# ====================================================================== xttab / xttrans
def _panelvar(ip, p):
    d = ip.data
    iv = p.opts.get('i', 1)
    if iv:
        return d.resolve(iv.strip())
    if d.ts and d.ts.get('panel'):
        return d.ts['panel']
    raise StataError('must specify panelvar; use xtset', 459)


@command('xttab')
def cmd_xttab(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    var = d.resolve(toks[0])
    ivar = _panelvar(ip, p)
    if d.isstr(var):
        raise StataError(f'{var} must be numeric', 109)
    x = np.asarray(d.cols[var], dtype=float)
    iv = d.cols[ivar]
    ivn = np.asarray(iv, dtype=float) if not d.isstr(ivar) else None
    touse = ip.mark(p) & ~np.isnan(x)
    touse &= (~np.isnan(ivn)) if ivn is not None else np.array([s != '' for s in iv], dtype=bool)
    if touse.sum() == 0:
        raise StataError('no observations', 2000)
    xs = x[touse]
    ids = (ivn[touse] if ivn is not None else np.array(iv, dtype=object)[touse])
    panels = {}
    for a, b in zip(ids.tolist(), xs.tolist()):
        panels.setdefault(a, []).append(b)
    N = len(panels)
    levels = sorted(set(xs.tolist()))
    Nv = len(xs)
    rows = []
    for lv in levels:
        fo = int((xs == lv).sum())
        fb = 0
        fw = 0.0
        for pid, vals in panels.items():
            c = sum(1 for q in vals if q == lv)
            if c:
                fb += 1
                fw += c / len(vals)
        rows.append((lv, fo, fb, fw / fb))
    vlab = d.vallab.get(var)
    ip.txt('\n' + ' ' * 18 + 'Overall' + ' ' * 13 + 'Between' + ' ' * 12 + 'Within\n')
    ip.txt(f'{abbrev(var, 9):>9} |    Freq.  Percent' + ' ' * 6 + 'Freq.  Percent' + ' ' * 8 + 'Percent\n')
    ip.txt('-' * 10 + '+' + '-' * 53 + '\n')
    out = np.full((len(rows) + 1, 6), np.nan)
    sfb = sum(r[2] for r in rows)
    for i, (lv, fo, fb, fw) in enumerate(rows):
        if vlab:
            t = d.value_text(var, lv)
            stub = (t if t is not None else num_to_macro(lv))[:8]
            stub = f'{stub:>9}'
        else:
            stub = f'{g_fmt(lv, 9):>9}'
        out[i] = [lv, fo, 100 * fo / Nv, fb, 100 * fb / N, 100 * fw]
        ip.txt(stub + ' |')
        ip.res(f'{fo:8.0f}{100 * fo / Nv:10.2f}{fb:10.0f}{100 * fb / N:10.2f} {100 * fw:14.2f}\n')
    overp = sum((r[2] / sfb) * 100 * r[3] for r in rows)
    out[-1, 1:] = [Nv, 100, sfb, 100 * sfb / N, overp]
    ip.txt('-' * 10 + '+' + '-' * 53 + '\n')
    ip.txt('    Total |')
    ip.res(f'{Nv:8.0f}{100:10.2f}{sfb:10.0f}{100 * sfb / N:10.2f} {overp:14.2f}\n')
    base = f'(n = {N}'
    ip.txt(' ' * (40 - len(base) - 1) + '(n = ')
    ip.res(str(N))
    ip.txt(')\n')
    M = E.Matrix(out, None, ['value', 'Overall:Freq', 'Overall:Percent', 'Between:Freq', 'Between:Percent',
                             'Within:Percent'])
    ip.set_r(scalars={'n_panels': N}, matrices={'results': M})


def tab2_rowpct(ip, rowlab, collab, rvals, cvals, counts, freq):
    """Two-way tabulate with row percentages (Stata layout), used by xttrans."""
    kc = len(cvals)
    W = 11 * kc
    rlines = _wrap(rowlab, 10)
    clines = _wrap(collab, W - 1)
    nl = max(len(rlines), len(clines) + 1)
    rl = [''] * (nl - len(rlines)) + rlines
    cl = [''] * (nl - 1 - len(clines)) + clines
    for i in range(nl - 1):
        line = f'{rl[i]:>10} |'
        if cl[i]:
            line += ' ' * ((W - len(cl[i]) + 1) // 2) + cl[i]
        ip.txt(line + '\n')
    ip.txt(f'{rl[-1]:>10} |' + ''.join((' ' if j else '') + f'{g_fmt(v, 9):>10}' for j, v in enumerate(cvals))
           + ' |' + f'{"Total":>10}' + '\n')
    sep = '-' * 11 + '+' + '-' * W + '+' + '-' * 10 + '\n'
    ip.txt(sep)
    tot_c = counts.sum(axis=0)
    gt = counts.sum()

    def cells(vals, kind):
        out = []
        for j, v in enumerate(vals):
            s = comma_int(int(v)) if kind == 'f' else f'{v:.2f}'
            out.append((' ' if j else '') + f'{s:>10}')
        return ''.join(out)
    for i, rv in enumerate(rvals):
        rt = counts[i].sum()
        pct = 100 * counts[i] / rt if rt else np.zeros(kc)
        if freq:
            ip.txt(f'{g_fmt(rv, 9):>10} |')
            ip.res(cells(counts[i], 'f'))
            ip.txt(' |')
            ip.res(f'{comma_int(int(rt)):>10} \n')
            ip.txt(f'{"":>10} |')
        else:
            ip.txt(f'{g_fmt(rv, 9):>10} |')
        ip.res(cells(pct, 'p'))
        ip.txt(' |')
        ip.res(f'{"100.00":>10} \n')
        if freq:
            ip.txt(sep)
    if not freq:
        ip.txt(sep)
    ip.txt(f'{"Total":>10} |')
    if freq:
        ip.res(cells(tot_c, 'f'))
        ip.txt(' |')
        ip.res(f'{comma_int(int(gt)):>10} \n')
        ip.txt(f'{"":>10} |')
    ip.res(cells(100 * tot_c / gt if gt else tot_c, 'p'))
    ip.txt(' |')
    ip.res(f'{"100.00":>10} \n')


@command('xttrans')
def cmd_xttrans(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    if len(toks) != 1:
        raise StataError('too many variables specified' if toks else 'varlist required', 103 if toks else 100)
    var = d.resolve(toks[0])
    if d.isstr(var):
        raise StataError(f'{var} must be numeric', 109)
    ivar = _panelvar(ip, p)
    tv = p.opts.get('t', 1)
    if tv:
        tvar = d.resolve(tv.strip())
    elif d.ts and d.ts.get('time'):
        tvar = d.ts['time']
    else:
        raise StataError('time variable not set; use xtset idvar timevar', 459)
    freq = p.opts.has('freq', 1)
    x = np.asarray(d.cols[var], dtype=float)
    iv = np.asarray(d.cols[ivar], dtype=float)
    tt = np.asarray(d.cols[tvar], dtype=float)
    touse = ip.mark(p) & ~np.isnan(x) & ~np.isnan(iv) & ~np.isnan(tt)
    order = np.lexsort((np.arange(d.n), np.where(np.isnan(tt), np.inf, tt), np.where(np.isnan(iv), np.inf, iv)))
    xs, ivs, tu = x[order], iv[order], touse[order].copy()
    n = d.n
    nxt_same = np.zeros(n, dtype=bool)
    if n > 1:
        nxt_same[:-1] = (ivs[:-1] == ivs[1:]) | (np.isnan(ivs[:-1]) & np.isnan(ivs[1:]))
    was = np.where(nxt_same, xs, np.nan)
    isv = np.full(n, np.nan)
    isv[:-1] = np.where(nxt_same[:-1], xs[1:], np.nan)
    tu2 = tu.copy()
    for i in range(n - 1):
        if nxt_same[i] and not tu[i + 1]:
            tu2[i] = False
    sel = tu2 & ~np.isnan(was) & ~np.isnan(isv)
    a, b = was[sel], isv[sel]
    rvals = sorted(set(a.tolist()))
    cvals = sorted(set(b.tolist()))
    counts = np.zeros((len(rvals), len(cvals)))
    ri = {v: i for i, v in enumerate(rvals)}
    ci = {v: j for j, v in enumerate(cvals)}
    for u, w in zip(a.tolist(), b.tolist()):
        counts[ri[u], ci[w]] += 1
    if not rvals:
        raise StataError('no observations', 2000)
    lbl = d.varlab.get(var) or var
    ip.txt('\n')
    tab2_rowpct(ip, lbl, lbl, rvals, cvals, counts, freq)
    ip.set_r(scalars={'n_cols': len(cvals), 'n_rows': len(rvals), 'n_trans': int(sel.sum())})
