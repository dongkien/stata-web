"""Design matrix construction with Stata factor-variable notation and coefficient tables."""
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .errors import StataError
from .fmt import g_fmt, fmt_num, abbrev, num_to_macro, comma_int
from .syntax import parse_terms, split_top


class Col:
    __slots__ = ('name', 'values', 'base', 'omitted', 'term', 'group', 'level', 'kind', 'vars', 'compact', 'empty')

    def __init__(self, **kw):
        self.empty = False
        self.base = False
        self.omitted = False
        self.compact = False
        for k, v in kw.items():
            setattr(self, k, v)


def _comp_values(ip, d, comp, override=None):
    var = d.resolve(comp.var)
    if comp.tsop:
        op, k = comp.tsop
        return ip.ts_op(E.Ctx(ip, d), op, k, var), var
    if override and var in override:
        return np.asarray(override[var], dtype=float), var
    if d.isstr(var):
        raise StataError(f'{var}: string variables may not be used as factor variables or regressors', 109)
    return d.cols[var].astype(float), var


def _lvl(v):
    return num_to_macro(v)


_RANGE_RE = re.compile(r'^[A-Za-z_]\w*-[A-Za-z_]\w*$')


def expand_plain(d, tokens):
    """Expand plain variable ranges (x1-x5) and wildcards (x*) in a varlist; factor terms pass through."""
    out = []
    for tok in tokens:
        if '#' not in tok and '.' not in tok and (_RANGE_RE.match(tok) or '*' in tok or '?' in tok):
            out.extend(d.expand_varlist([tok]))
        else:
            out.append(tok)
    return out


def term_vars(ip, d, tokens):
    """All variables referenced by a varlist (for sample marking)."""
    terms = parse_terms(expand_plain(d, tokens))
    out = []
    for t in terms:
        for c in t:
            out.append(c)
    return terms, out


def build_design(ip, d, tokens, mask, override=None, levels_from=None, base_override=None):
    """Return (list[Col], mask) ; mask is updated for missing values."""
    terms = parse_terms(expand_plain(d, tokens))
    mask = mask.copy()
    compvals = {}
    for t in terms:
        for c in t:
            vals, var = _comp_values(ip, d, c, override)
            key = (c.kind, var, c.tsop)
            compvals[key] = vals
            mask &= ~np.isnan(vals)
            if c.kind == 'i':
                ok = vals[~np.isnan(vals)]
                if ok.size and (np.any(ok < 0) or np.any(ok != np.trunc(ok))):
                    raise StataError(f'{var}: factor variables may not contain noninteger or negative values', 452)
    # lower-order term keys present
    term_keys = set()
    for t in terms:
        term_keys.add(tuple(sorted((c.kind, c.var) for c in t)))
    cols = []
    for ti, t in enumerate(terms):
        parts = []    # list of list of (label, values, isbase, namepart)
        for c in t:
            var = d.resolve(c.var)
            vals = compvals[(c.kind, var, c.tsop)]
            if c.kind == 'c':
                nm = var if not c.tsop else f'{c.tsop[0]}{"" if c.tsop[1] == 1 else c.tsop[1]}.{var}'
                parts.append([('', vals, False, ('c.' + nm) if len(t) > 1 else nm, None)])
            else:
                if levels_from and var in levels_from:
                    lv = levels_from[var]
                else:
                    lv = sorted(np.unique(vals[mask]).tolist())
                base = None
                if c.base == 'none':
                    base = None
                elif c.base is None:
                    base = lv[0] if lv else None
                elif c.base == 'last':
                    base = lv[-1]
                elif c.base == 'first':
                    base = lv[0]
                elif c.base == 'freq':
                    cnt = [np.sum(vals[mask] == l) for l in lv]
                    base = lv[int(np.argmax(cnt))]
                else:
                    base = float(c.base)
                if base_override and var in base_override:
                    base = base_override[var]
                # does base apply? (lower-order term present)
                rest = tuple(sorted((cc.kind, cc.var) for cc in t if cc is not c))
                applies = (len(t) == 1) or (rest in term_keys)
                if c.base == 'none':
                    applies = False
                elif c.base is not None and len(t) > 1:
                    applies = True
                lst = []
                for l in lv:
                    isb = applies and base is not None and l == base
                    lst.append((l, (vals == l).astype(float), isb, None, var))
                parts.append(lst)
        # cartesian product
        combos = [[]]
        for plist in parts:
            combos = [cmb + [p] for cmb in combos for p in plist]
        factor_vars = [d.resolve(c.var) for c in t if c.kind == 'i']
        for cmb in combos:
            v = np.ones(d.n)
            namebits = []
            labbits = []
            isbase = False
            for (lab, vals, isb, nmpart, var), c in zip(cmb, t):
                v = v * np.nan_to_num(vals)
                if c.kind == 'c':
                    namebits.append(nmpart)
                else:
                    namebits.append(f'{_lvl(lab)}{"b" if isb else ""}.{var}')
                    labbits.append((var, lab))
                    isbase = isbase or isb
            name = '#'.join(namebits)
            if isbase and any(c.kind == 'c' for c in t):
                # continuous part of a base cell is marked "co." in Stata names
                name = '#'.join(('co.' + nb[2:]) if nb.startswith('c.') else nb for nb in namebits)
            group_parts = []
            for c in t:
                vv = d.resolve(c.var)
                group_parts.append(('c.' + vv) if (c.kind == 'c' and len(t) > 1 and factor_vars) else vv)
            group = '#'.join(group_parts)
            if factor_vars:
                if len(t) > 1 and any(c.kind == 'c' for c in t) and len(factor_vars) >= 1:
                    group = '#'.join((('c.' + d.resolve(c.var)) if c.kind == 'c' else d.resolve(c.var)) for c in t)
                # Stata joins the levels of an interaction with '#' when a value label is involved
                sep = '#' if (len(labbits) > 1 and any(var in d.vallab for var, _ in labbits)) else ' '
                lab = sep.join(_level_label(d, var, l) for var, l in labbits)
                kind = 'factor'
            else:
                lab = ''
                kind = 'cont' if len(t) == 1 else 'cinter'
                if len(t) > 1:
                    group = '#'.join('c.' + d.resolve(c.var) for c in t)
            cols.append(Col(name=name, values=v, base=isbase, term=ti, group=group, level=lab,
                            kind=kind, vars=factor_vars))
    # compact display for single-factor terms with 1 non-base level and no value label
    byterm = {}
    for c in cols:
        byterm.setdefault(c.term, []).append(c)
    for ti, cl in byterm.items():
        t = terms[ti]
        if len(t) == 1 and t[0].kind == 'i':
            nb = [c for c in cl if not c.base]
            var = d.resolve(t[0].var)
            if len(nb) == 1 and var not in d.vallab:
                nb[0].compact = True
    return cols, mask


def _level_label(d, var, l):
    t = d.value_text(var, l)
    return t if t is not None else _lvl(l)


def mark_collinear(X, names, keep_first=None, tol=1e-9):
    """Sequential collinearity detection. Returns boolean array of omitted columns."""
    n, k = X.shape
    omitted = np.zeros(k, dtype=bool)
    Q = np.zeros((n, 0))
    for j in range(k):
        x = X[:, j]
        nx = float(x @ x)
        if nx <= 1e-300:
            omitted[j] = True
            continue
        r = x - Q @ (Q.T @ x) if Q.shape[1] else x.copy()
        if Q.shape[1]:
            r = r - Q @ (Q.T @ r)
        nr = float(r @ r)
        if nr <= tol * nx:
            omitted[j] = True
            continue
        Q = np.column_stack([Q, r / math.sqrt(nr)])
    return omitted


def finalize_cols(cols, X_active_fn=None):
    pass


# ---------------------------------------------------------------- table printing
def _split_name(name, w=12):
    if len(name) <= w:
        return [name]
    if '#' in name:
        k = name.rfind('#', 0, w)
        if k > 0:
            first = name[:k + 1]
            second = name[k + 1:]
            return [abbrev(first, w), abbrev(second, w)]
    return [abbrev(name, w)]


def _disp_group(group):
    """Display name of an interaction term: factor parts first, continuous (c.) parts last, as Stata."""
    parts = group.split('#')
    if len(parts) < 2:
        return group
    return '#'.join([q for q in parts if not q.startswith('c.')] + [q for q in parts if q.startswith('c.')])


def _split_pieces(name, w):
    """Split a long term name over several label lines: after each '#', then after 'c.' if needed."""
    if len(name) <= w:
        return [name]
    out = []
    for part in re.findall(r'[^#]+#?', name):
        if len(part) > w and '.' in part:
            k = part.index('.') + 1
            out.append(part[:k])
            part = part[k:]
        out.append(abbrev(part, w) if len(part) > w else part)
    return out


def _name_need(name, maxw):
    if len(name) <= maxw:
        return len(name)
    return max(len(q) for q in _split_pieces(name, maxw))


def coef_table(ip, est, stat='t', robust=None, level=95, depvar=None, beta=None, show_base=False,
               extra_rows=None, eq_title=None, colhead=None, width=78, eform=False, aux=None,
               header=True, footer=True):
    """Print a standard Stata coefficient table.

    eform: show exp(b) (IRR/RRR/odds ratio); z and P stay those of b.
    aux: list of groups, each a list of (label, b, se, show_z, lo, hi) printed after a separator
         (ancillary parameters such as /cut1, /lnalpha, var(e.y)); lo/hi None -> b -/+ crit*se.
    header/footer: print the column header / the closing rule (for multi-equation tables)."""
    names = est['names']
    b = np.asarray(est['b'], float)
    V = np.asarray(est['V'], float)
    info = est.get('colinfo')
    df = est.get('df_r')
    depvar = depvar or est.get('depvar', '')
    se = np.sqrt(np.maximum(np.diag(V), 0))
    alpha = (100 - level) / 200
    if stat == 't' and df is not None and not (isinstance(df, float) and math.isnan(df)):
        crit = sps.t.ppf(1 - alpha, df)
    else:
        crit = sps.norm.ppf(1 - alpha)
    hdr2 = 'Coefficient  Std. err.' if not robust else 'Coefficient  std. err.'
    statlab = '      t    P>|t|' if stat == 't' else '      z    P>|z|'
    idx = list(range(len(names)))
    # _cons last
    order = [i for i in idx if names[i] != '_cons'] + [i for i in idx if names[i] == '_cons']

    def _hidden(i):
        ci_ = info[i] if info else None
        if ci_ is None:
            return False
        if ci_.kind == 'aux':
            return True
        # a base level is hidden, unless it identifies no observations (Stata shows it as "(empty)")
        return ci_.base and not show_base and not getattr(ci_, 'empty', False)
    shown = [i for i in order if not _hidden(i)]
    # label column: 12 wide, stretched (up to the line size) when a long term name fits, else split
    maxw = min(32, 12 + max(0, int(getattr(ip, 'linesize', 80) or 80) - 79))
    longnames = []
    for i in shown:
        ci_ = info[i] if info else None
        if ci_ is not None and ci_.kind == 'factor' and not ci_.compact:
            longnames.append(_disp_group(ci_.group))
        elif ci_ is not None and ci_.kind == 'cinter':
            longnames.append(names[i])
    W = 12
    for nm_ in longnames:
        W = max(W, _name_need(nm_, maxw))
    W = min(W, maxw)
    if header:
        ip.txt('-' * (W + 66) + '\n')
        if robust:
            # Stata centres the label over the std. err. column (Robust, Newey–West, Semirobust)
            ip.txt(f'{"":>{W}} |{" " * (18 - len(robust) // 2)}{robust}\n' if len(robust) < 14 else f'{"":>{W}} | {robust}\n')
        dv = _split_name(depvar, W)
        if len(dv) > 1:
            ip.txt(f'{dv[0]:>{W}} |\n')
        tail = '     [95% conf. interval]' if beta is None else ' ' * 21 + 'Beta'
        if level != 95 and beta is None:
            tail = f'     [{level}% conf. interval]'
        lab = colhead or hdr2
        ip.txt(f'{dv[-1]:>{W}} | {lab}{statlab}{tail}\n')
    ip.txt('-' * (W + 1) + '+' + '-' * 64 + '\n')
    if eq_title:
        ip.res(f'{eq_title:<{W}}')
        ip.txt(' |\n')
    # time-series operators: Stata groups unem, L.unem, L2.unem under one "unem" heading
    # with rows "--.", "L1.", "L2."; a lone L.inf also gets the heading "inf" and the row "L1."

    def _tsparts(nm_):
        m_ = re.match(r'^(?:o\.)?([LDFS])(\d*)\.([A-Za-z_]\w*)$', nm_)
        if m_:
            return m_.group(3), f'{m_.group(1)}{m_.group(2) or 1}.'
        if re.match(r'^[A-Za-z_]\w*$', nm_) and nm_ != '_cons':
            return nm_, '--.'
        return None, None
    ts_lab, ts_start, ts_end = {}, set(), set()
    k_ = 0
    while k_ < len(shown):
        base_, _ = _tsparts(names[shown[k_]])
        j_ = k_
        while j_ + 1 < len(shown) and base_ is not None and _tsparts(names[shown[j_ + 1]])[0] == base_:
            j_ += 1
        grp_ = shown[k_:j_ + 1]
        if base_ is not None and any(_tsparts(names[g])[1] != '--.' for g in grp_):
            for g in grp_:
                ts_lab[g] = _tsparts(names[g])[1]
            ts_start.add(grp_[0])
            ts_end.add(grp_[-1])
        k_ = j_ + 1
    printed = False
    need_blank = False
    lastgroup = None

    def _blank():
        ip.txt(f'{"":>{W}} |\n')
    for pos_, i in enumerate(shown):
        ci = info[i] if info else None
        nm = names[i]
        nxt = info[shown[pos_ + 1]] if (info and pos_ + 1 < len(shown)) else None
        if i in ts_lab:
            if i in ts_start:
                if printed or need_blank:
                    _blank()
                ip.txt(f'{abbrev(_tsparts(nm)[0], W):>{W}} |\n')
            elif need_blank:
                _blank()
            rowname = ts_lab[i]
            lastgroup = None
            need_blank = i in ts_end
        elif ci is not None and ci.kind == 'factor' and not ci.compact:
            if ci.group != lastgroup:
                if printed or need_blank:
                    _blank()
                gl = _split_pieces(_disp_group(ci.group), W)
                for g in gl[:-1]:
                    ip.txt(f'{g:>{W + 1}}|\n' if g.endswith('#') else f'{g:>{W}} |\n')
                ip.txt(f'{gl[-1]:>{W}} |\n')
                lastgroup = ci.group
                nrows = 1
                while pos_ + nrows < len(shown) and info[shown[pos_ + nrows]] is not None and \
                        info[shown[pos_ + nrows]].kind == 'factor' and info[shown[pos_ + nrows]].group == ci.group:
                    nrows += 1
                single = (nrows == 1 and len(ci.vars or []) == 1 and '#' not in ci.group)
            label = ci.level
            if len(label) > W - 2:
                label = label[:W - 2]
            rowname = f'{label:>{W - 1}} '
            last_in_block = not (nxt is not None and nxt.kind == 'factor' and not nxt.compact and nxt.group == ci.group)
            need_blank = last_in_block and not single
        elif ci is not None and ci.kind == 'cinter' and len(_split_pieces(nm, W)) > 1:
            if printed or need_blank:
                _blank()
            parts = _split_pieces(nm, W)
            for pp in parts[:-1]:
                ip.txt(f'{pp:>{W + 1}}|\n' if pp.endswith('#') else f'{pp:>{W}} |\n')
            rowname = parts[-1]
            lastgroup = None
            need_blank = True
        else:
            if need_blank:
                _blank()
            if ci is not None and ci.kind == 'factor' and ci.compact:
                rowname = abbrev(nm.replace('b.', '.'), W)
            else:
                rowname = nm if (ci is not None and ci.kind == 'cinter') else abbrev(nm.replace('o.', ''), W)
            lastgroup = None
            need_blank = False
        printed = True
        ip.txt(f'{rowname:>{W}} |')
        if ci is not None and getattr(ci, 'empty', False):
            ip.res(f'{"1" if eform else "0":>11}')
            ip.txt('  (empty)\n')
            continue
        if ci is not None and ci.base:
            ip.res(f'{"1" if eform else "0":>11}')
            ip.txt('  (base)\n')
            continue
        if (ci is not None and ci.omitted) or (se[i] == 0 and b[i] == 0 and nm != '_cons'):
            ip.res(f'{"1" if eform else "0":>11}')
            ip.txt('  (omitted)\n')
            continue
        t = b[i] / se[i] if se[i] > 0 else np.nan
        if stat == 't' and df is not None:
            p = 2 * sps.t.sf(abs(t), df) if not np.isnan(t) else np.nan
        else:
            p = 2 * sps.norm.sf(abs(t)) if not np.isnan(t) else np.nan
        tstr = f'{t:9.2f}' if not np.isnan(t) else f'{".":>9}'
        if not np.isnan(t) and abs(t) >= 1e5:
            tstr = f'{g_fmt(t, 8):>9}'
        pstr = f'{p:8.3f}' if not np.isnan(p) else f'{".":>8}'
        bshow, seshow = b[i], se[i]
        if beta is None:
            lo, hi = b[i] - crit * se[i], b[i] + crit * se[i]
            if eform:
                bshow, seshow, lo, hi = (math.exp(min(b[i], 709.0)), math.exp(min(b[i], 709.0)) * se[i],
                                         math.exp(min(lo, 709.0)), math.exp(min(hi, 709.0)))
            tail = f'{g_fmt(lo, 9):>13}{g_fmt(hi, 9):>12}'
        else:
            bv = beta[i] if nm != '_cons' else np.nan
            tail = f'{g_fmt(bv, 9) if not np.isnan(bv) else ".":>25}'
        ip.res(f'{g_fmt(bshow, 9):>11}{g_fmt(seshow, 9):>11}{tstr}{pstr}{tail}\n')
    for grp in (aux or []):
        ip.txt('-' * (W + 1) + '+' + '-' * 64 + '\n')
        for lab_, bb, ss, showz, lo, hi in grp:
            if lo is None:
                lo, hi = bb - crit * ss, bb + crit * ss
            if lab_.startswith('var('):
                ip.txt(f'{lab_:>{W + 1}}|')
            else:
                ip.txt(f'{abbrev(lab_, W):>{W}} |')
            zp = ''
            if showz:
                z = bb / ss if ss > 0 else np.nan
                pz = 2 * sps.norm.sf(abs(z)) if not np.isnan(z) else np.nan
                zp = (f'{z:9.2f}' if not np.isnan(z) else f'{".":>9}') + (f'{pz:8.3f}' if not np.isnan(pz) else f'{".":>8}')
            else:
                zp = ' ' * 17
            ip.res(f'{g_fmt(bb, 9):>11}{g_fmt(ss, 9):>11}{zp}{g_fmt(lo, 9):>13}{g_fmt(hi, 9):>12}\n')
    if extra_rows:
        ip.txt('-' * (W + 1) + '+' + '-' * 64 + '\n')
        for nm, val, note in extra_rows:
            ip.txt(f'{nm:>{W}} |')
            ip.res(f'{g_fmt(val, 9):>11}')
            ip.txt((f'   {note}' if note else '') + '\n')
    if footer:
        ip.txt('-' * (W + 66) + '\n')


def header_line(ip, left, key, val, valfmt=None, left_style='txt'):
    """Right-hand header 'key = value' aligned like Stata (col 49)."""
    if isinstance(val, str):
        v = val
    elif valfmt:
        v = fmt_num(val, valfmt).strip()
    else:
        v = g_fmt(val)
    ip.txt(f'{left:<48}')
    ip.txt(f'{key:<18}= ')
    ip.res(f'{v:>10}\n')


def right_lines(ip, left_lines, right):
    """Print a header block: left_lines (list of str) and right (list of (key,val_str))."""
    n = max(len(left_lines), len(right))
    for i in range(n):
        lft = left_lines[i] if i < len(left_lines) else ''
        if i < len(right) and right[i] is not None:
            k, v = right[i]
            ip.txt(f'{lft:<48}{k:<17} = ')
            ip.res(f'{v:>10}\n')
        else:
            ip.txt(f'{lft}\n')


def right_lines_compact(ip, left_lines, right):
    """Stata 19 header of ML estimators: labels padded to 13, values to a common width, flush at col 78."""
    vals = [r[1] for r in right if r is not None]
    W = max([len(v) for v in vals] + [1])
    n = max(len(left_lines), len(right))
    for i in range(n):
        lft = left_lines[i] if i < len(left_lines) else ''
        if i < len(right) and right[i] is not None:
            k, v = right[i]
            line = f'{k:<13} = {v:>{W}}'
            ip.txt(lft + ' ' * max(1, 78 - len(lft) - len(line)) + line[:16])
            ip.res(line[16:] + '\n')
        else:
            ip.txt(f'{lft}\n')
