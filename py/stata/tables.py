"""Regression tables: estimates table, esttab/estout, eststo, estpost, outreg2."""
import math
import os
import re

import numpy as np
from scipy import stats as sps

from .errors import StataError
from .fmt import fmt_num, g_fmt, comma_int, abbrev
from .interp import command, canon_coef
from .syntax import parse_command, split_top, unquote, Options, quoted_strings, find_top


def _pvals(est):
    b = est['b']
    se = np.sqrt(np.maximum(np.diag(est['V']), 0))
    with np.errstate(all='ignore'):
        t = b / se
    df = est.get('df_r')
    if est.get('stat') == 't' and df:
        p = 2 * sps.t.sf(np.abs(t), df)
    else:
        p = 2 * sps.norm.sf(np.abs(t))
    return se, t, p


def _stars(p, levels):
    s = ''
    for sym, lv in levels:
        if p < lv:
            s = sym
    return s


def _parse_star_levels(raw, default):
    if raw is None:
        return default
    toks = split_top(raw)
    out = []
    for i in range(0, len(toks) - 1, 2):
        try:
            out.append((toks[i], float(toks[i + 1])))
        except ValueError:
            pass
    out.sort(key=lambda t: -t[1])
    return out or default


def _models(ip, names):
    if not names:
        names = list(ip.eststo_order) or ['.']
    out = []
    for nm in names:
        if nm in ('.', ''):
            if ip.est is None:
                raise StataError('no estimates', 301)
            out.append(('.', ip.est))
        elif '*' in nm:
            import fnmatch
            for k in ip.stored:
                if fnmatch.fnmatchcase(k, nm):
                    out.append((k, ip.stored[k]))
        else:
            if nm not in ip.stored:
                raise StataError(f'estimation result {nm} not found', 111)
            out.append((nm, ip.stored[nm]))
    return out


def _coef_rows(models, keep, drop, order):
    import fnmatch
    rows = []
    for _, est in models:
        info = est.get('colinfo')
        for j, n in enumerate(est['names']):
            if info and (info[j].base or info[j].omitted):
                continue
            if n not in rows:
                rows.append(n)
    if '_cons' in rows:
        rows.remove('_cons')
        rows.append('_cons')

    def m(n, pats):
        c = canon_coef(n)
        return any(fnmatch.fnmatchcase(c, canon_coef(pt)) or fnmatch.fnmatchcase(n, pt) for pt in pats)
    if keep:
        rows = [r for r in rows if m(r, keep)]
        rows.sort(key=lambda r: next(i for i, pt in enumerate(keep) if m(r, [pt])))
    if drop:
        rows = [r for r in rows if not m(r, drop)]
    if order:
        first = [r for pt in order for r in rows if m(r, [pt])]
        first = list(dict.fromkeys(first))
        rows = first + [r for r in rows if r not in first]
    return rows


def _lookup(est, name):
    c = canon_coef(name)
    for j, n in enumerate(est['names']):
        if canon_coef(n) == c:
            info = est.get('colinfo')
            if info and (info[j].base or info[j].omitted):
                return None
            return j
    return None


def _stat_value(est, key):
    sc = dict(est.get('scalars', {}))
    sc.update(est.get('e_scalars', {}))
    return sc.get(key, np.nan)


def _fmt_dec(x, d):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ''
    return f'{x:.{d}f}'


def build_table(ip, models, o, varlabels=None, uselabels=False):
    """Return dict with header, rows (list of (label, cells)), stats rows, notes."""
    keep = split_top(o.get('keep')) if o.get('keep') else None
    drop = split_top(o.get('drop')) if o.get('drop') else None
    order = split_top(o.get('order')) if o.get('order') else None
    rows = _coef_rows(models, keep, drop, order)
    cells_raw = o.get('cells')
    bdec, sedec = 3, 3
    show = 't'
    if o.get('b') is not None:
        bdec = _dec_of(o.get('b'), 3)
    if o.has('se'):
        show = 'se'
        sedec = _dec_of(o.get('se'), bdec)
    if o.has('t') and o.get('t'):
        sedec = _dec_of(o.get('t'), 2)
    if o.has('p'):
        show = 'p'
    if o.has('ci'):
        show = 'ci'
    if cells_raw:
        mm = re.search(r'\bb\(([^)]*)\)', cells_raw)
        if mm:
            f = re.search(r'fmt\((\d+)', mm.group(1))
            bdec = int(f.group(1)) if f else 3
        mm = re.search(r'\bse\(([^)]*)\)', cells_raw)
        if mm:
            show = 'se'
            f = re.search(r'fmt\((\d+)', mm.group(1))
            sedec = int(f.group(1)) if f else 3
    default_star = [('*', 0.05), ('**', 0.01), ('***', 0.001)]
    if o.has('star'):
        levels = _parse_star_levels(o.get('star'), default_star) if o.get('star') else default_star
    elif o.has('starlevels'):
        levels = _parse_star_levels(o.get('starlevels'), default_star)
    elif cells_raw and 'star' in cells_raw:
        levels = default_star
    else:
        levels = default_star
    nostar = o.has('nostar')
    vl = dict(varlabels or {})
    if o.get('varlabels'):
        toks = split_top(o.get('varlabels'))
        for i in range(0, len(toks) - 1, 2):
            vl[canon_coef(toks[i])] = unquote(toks[i + 1])
            vl[toks[i]] = unquote(toks[i + 1])
    out_rows = []
    for r in rows:
        lab = vl.get(r) or vl.get(canon_coef(r))
        if not lab and uselabels and r in ip.data.cols:
            lab = ip.data.varlab.get(r)
        lab = lab or r
        bc, sc = [], []
        for _, est in models:
            j = _lookup(est, r)
            if j is None:
                bc.append('')
                sc.append('')
                continue
            se, t, p = _pvals(est)
            st = '' if nostar else _stars(p[j], levels)
            bc.append(_fmt_dec(est['b'][j], bdec) + st)
            if show == 'se':
                sc.append(f'({_fmt_dec(se[j], sedec)})')
            elif show == 'p':
                sc.append(f'({p[j]:.3f})')
            elif show == 'ci':
                cr = 1.96
                sc.append(f'[{_fmt_dec(est["b"][j] - cr * se[j], bdec)},{_fmt_dec(est["b"][j] + cr * se[j], bdec)}]')
            else:
                sc.append(f'({_fmt_dec(t[j], 2)})')
        out_rows.append((lab, bc, sc))
    # stats
    stats = []
    st_raw = o.get('stats')
    keys = []
    labels = {}
    fmts = {}
    if st_raw:
        k = find_top(st_raw, ',')
        keys = split_top(st_raw if k < 0 else st_raw[:k])
        so = Options(st_raw[k + 1:] if k >= 0 else '')
        if so.get('labels'):
            ls = [unquote(x) for x in split_top(so.get('labels'))]
            labels = dict(zip(keys, ls))
        if so.get('fmt'):
            fs = split_top(so.get('fmt'))
            for kk, f in zip(keys, fs + [fs[-1]] * len(keys)):
                fmts[kk] = f
    else:
        keys = ['N']
        if o.has('r2'):
            keys.append('r2')
        if o.has('ar2'):
            keys.append('r2_a')
        sc_raw = o.get('scalars')
        if sc_raw:
            for tok in split_top(sc_raw):
                q = unquote(tok).split(None, 1)
                if q[0] not in keys:
                    keys.append(q[0])
                if len(q) > 1:
                    labels[q[0]] = q[1]
    for kk in keys:
        vals = []
        for _, est in models:
            v = _stat_value(est, kk)
            if kk == 'r2' and (isinstance(v, float) and math.isnan(v)):
                v = _stat_value(est, 'r2_w')
            f = fmts.get(kk)
            if isinstance(v, float) and math.isnan(v):
                vals.append('')
            elif kk in ('N', 'N_clust', 'N_g') or (f is not None and str(f) == '0'):
                vals.append(f'{int(v)}')
            else:
                d = int(f) if f and str(f).isdigit() else 3
                vals.append(f'{v:.{d}f}')
        default_lab = {'N': 'N', 'r2': 'R-sq', 'r2_a': 'adj. R-sq', 'F': 'F', 'N_clust': 'N_clust'}.get(kk, kk)
        stats.append((labels.get(kk, default_lab), vals))
    if show == 't':
        note1 = 't statistics in parentheses'
    elif show == 'se':
        note1 = 'Standard errors in parentheses'
    elif show == 'p':
        note1 = 'p-values in parentheses'
    else:
        note1 = '95% confidence intervals in brackets'
    note2 = ', '.join(f'{s} p<{g_fmt(l)}' for s, l in sorted(levels, key=lambda t: -t[1]))
    notes = [] if o.has('nonotes') else [note1, note2]
    for raw in (o.get('addnotes'), o.get('note')):
        if raw:
            notes += quoted_strings(raw) or [raw]
    return {'rows': out_rows, 'stats': stats, 'notes': notes}


def _dec_of(s, default):
    if s is None or s == '':
        return default
    m = re.search(r'(\d+)', s)
    if m:
        return int(m.group(1)) if '.' not in s else int(s.split('.')[-1][0]) if s.split('.')[-1][0].isdigit() else default
    return default


def _titles(ip, models, o):
    mt = o.get('mtitles')
    if mt is not None and mt != '':
        q = quoted_strings(mt)
        return q + [''] * (len(models) - len(q))
    if o.has('mtitles') or o.has('mtitle'):
        return [nm for nm, _ in models]
    if o.has('nomtitles'):
        return [''] * len(models)
    return [est.get('depvar', '') for _, est in models]


def render_text(T, models, titles, title=None, width=None):
    ncol = len(models)
    labw = max([len(r[0]) for r in T['rows']] + [len(s[0]) for s in T['stats']] + [12])
    labw = min(labw, 30)
    cw = max([len(c) for r in T['rows'] for c in r[1] + r[2]] + [len(t) for t in titles] + [10]) + 2
    line = '-' * (labw + cw * ncol)
    out = []
    if title:
        out.append(title)
    out.append(line)
    out.append(' ' * labw + ''.join(f'({k + 1})'.center(cw) for k in range(ncol)).rstrip())
    if any(titles):
        out.append(' ' * labw + ''.join(t[:cw - 1].center(cw) for t in titles).rstrip())
    out.append(line)
    for lab, bc, sc in T['rows']:
        out.append(f'{lab[:labw]:<{labw}}' + ''.join(c.center(cw) for c in bc).rstrip())
        out.append(' ' * labw + ''.join(c.center(cw) for c in sc).rstrip())
    out.append(line)
    for lab, vals in T['stats']:
        out.append(f'{lab[:labw]:<{labw}}' + ''.join(v.center(cw) for v in vals).rstrip())
    out.append(line)
    out.extend(T['notes'])
    return '\n'.join(out)


def render_rtf(T, models, titles, title=None):
    def esc(s):
        s = s.replace('\\', '\\\\').replace('{', '\\{').replace('}', '\\}')
        return ''.join(c if ord(c) < 128 else f'\\u{ord(c) if ord(c) < 32768 else ord(c) - 65536}?' for c in s)
    ncol = len(models)
    cw = 1600
    lw = 3200

    def row(cells, bold=False, top=False, bottom=False):
        b = ''
        x = lw
        defs = ''
        for k in range(ncol + 1):
            bd = ('\\clbrdrt\\brdrs' if top else '') + ('\\clbrdrb\\brdrs' if bottom else '')
            defs += f'{bd}\\cellx{lw + k * cw if k else lw}'
        s = '\\trowd\\trgaph60' + defs
        for k, c in enumerate(cells):
            al = '\\ql' if k == 0 else '\\qc'
            s += f'\\pard\\intbl{al} {"\\b " if bold else ""}{esc(c)}\\cell'
        return s + '\\row\n'
    out = ['{\\rtf1\\ansi\\deff0 {\\fonttbl{\\f0 Times New Roman;}}\\fs20\n']
    if title:
        out.append(f'\\pard\\qc\\b {esc(title)}\\b0\\par\n')
    out.append(row([''] + [f'({k + 1})' for k in range(ncol)], top=True))
    if any(titles):
        out.append(row([''] + titles, bottom=True))
    for lab, bc, sc in T['rows']:
        out.append(row([lab] + bc))
        out.append(row([''] + sc))
    for i, (lab, vals) in enumerate(T['stats']):
        out.append(row([lab] + vals, top=(i == 0), bottom=(i == len(T['stats']) - 1)))
    for n in T['notes']:
        out.append(f'\\pard\\ql\\fs16 {esc(n)}\\par\n')
    out.append('}')
    return ''.join(out)


def render_tex(T, models, titles, title=None, booktabs=False):
    def esc(s):
        return s.replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('#', '\\#')
    ncol = len(models)
    top, mid, bot = ('\\toprule', '\\midrule', '\\bottomrule') if booktabs else ('\\hline\\hline', '\\hline', '\\hline\\hline')
    out = ['{', '\\def\\sym#1{\\ifmmode^{#1}\\else\\(^{#1}\\)\\fi}']
    out.append('\\begin{tabular}{l*{' + str(ncol) + '}{c}}')
    out.append(top)
    out.append(' & ' + ' & '.join(f'\\multicolumn{{1}}{{c}}{{({k + 1})}}' for k in range(ncol)) + '\\\\')
    if any(titles):
        out.append(' & ' + ' & '.join(f'\\multicolumn{{1}}{{c}}{{{esc(t)}}}' for t in titles) + '\\\\')
    out.append(mid)
    for lab, bc, sc in T['rows']:
        bcx = [re.sub(r'(\*+)$', r'\\sym{\1}', c) for c in bc]
        out.append(esc(lab) + ' & ' + ' & '.join(bcx) + '\\\\')
        out.append(' & ' + ' & '.join(sc) + '\\\\[1em]')
    out.append(mid)
    for lab, vals in T['stats']:
        out.append(esc(lab) + ' & ' + ' & '.join(vals) + '\\\\')
    out.append(bot)
    out.append('\\multicolumn{' + str(ncol + 1) + '}{l}{\\footnotesize ' + ' \\\\ '.join(esc(n) for n in T['notes']) + '}\\\\')
    out.append('\\end{tabular}')
    out.append('}')
    s = '\n'.join(out)
    if title:
        s = f'\\begin{{table}}[htbp]\\centering\n\\caption{{{esc(title)}}}\n{s}\n\\end{{table}}'
    return s


def _write_out(ip, p, T, models, titles, title):
    fn = p.using
    path = ip.path(fn)
    ext = os.path.splitext(path)[1].lower()
    if os.path.exists(path) and not (p.opts.has('replace') or p.opts.has('append')):
        raise StataError(f'file {fn} already exists', 602)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    if ext == '.rtf' or p.opts.has('rtf'):
        txt = render_rtf(T, models, titles, title)
    elif ext == '.tex' or p.opts.has('tex') or p.opts.has('booktabs'):
        txt = render_tex(T, models, titles, title, booktabs=p.opts.has('booktabs'))
    elif ext == '.csv':
        txt = render_text(T, models, titles, title).replace('  ', ',')
    else:
        txt = render_text(T, models, titles, title)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(txt)
    ip.txt(f'(output written to {fn})\n')


# ---------------------------------------------------------------- commands
@command('esttab', 'estout')
def cmd_esttab(ip, cmd, rest, by):
    p = parse_command(rest)
    if getattr(ip, 'estpost', None) and ('cells' in (p.opts.raw or '') and 'mean' in (p.opts.get('cells') or '')):
        return _esttab_summary(ip, p)
    models = _models(ip, split_top(p.body))
    titles = _titles(ip, models, p.opts)
    T = build_table(ip, models, p.opts, uselabels=p.opts.has('label'))
    tl = quoted_strings(p.opts.get('title') or '')
    title = ' '.join(tl) if tl else None
    if p.using:
        _write_out(ip, p, T, models, titles, title)
        return
    ip.txt('\n' + render_text(T, models, titles, title) + '\n')


@command('eststo')
def cmd_eststo(ip, cmd, rest, by):
    r = rest.strip()
    if r.startswith('clear'):
        for nm in ip.eststo_order:
            ip.stored.pop(nm, None)
        ip.eststo_order = []
        ip.estpost = None
        return
    nm = r.split(',')[0].strip() or f'est{len(ip.eststo_order) + 1}'
    ip.store_estimates(nm, eststo=True)


@command('estpost')
def cmd_estpost(ip, cmd, rest, by):
    sub = rest.strip().split()[0]
    p = parse_command(rest.strip()[len(sub):])
    d = ip.data
    vars_ = d.expand_varlist(split_top(p.body))
    stats = {}
    from .cmds_data import _stata_pctile
    for v in vars_:
        x = d.cols[v][ip.mark(p)]
        x = x[~np.isnan(x)]
        stats[v] = {'mean': x.mean(), 'sd': x.std(ddof=1), 'min': x.min(), 'max': x.max(), 'count': x.size,
                    'p50': _stata_pctile(x, 50)}
    ip.estpost = stats
    ip.txt(f'(estpost {sub}: results stored for {len(vars_)} variables)\n')


def _esttab_summary(ip, p):
    stats = ip.estpost
    cells = unquote(p.opts.get('cells'))
    spec = re.findall(r'(\w+)(?:\(fmt\((\d+)\)\))?', cells)
    heads = quoted_strings(p.opts.get('collabels') or '') or [s for s, _ in spec]
    lines = ['-' * (14 + 12 * len(spec)), f'{"":<14}' + ''.join(f'{h:>12}' for h in heads),
             '-' * (14 + 12 * len(spec))]
    for v, st in stats.items():
        lines.append(f'{v:<14}' + ''.join(f'{st.get(s, np.nan):>12.{int(f) if f else 3}f}' for s, f in spec))
    lines.append('-' * (14 + 12 * len(spec)))
    txt = '\n'.join(lines)
    if p.using:
        path = ip.path(p.using)
        if path.lower().endswith('.rtf'):
            body = txt.replace('\n', '\\par\n')
            txt = '{\\rtf1\\ansi{\\fonttbl{\\f0 Courier New;}}\\f0\\fs18 ' + body + '}'
        with open(path, 'w', encoding='utf-8') as f:
            f.write(txt)
        ip.txt(f'(output written to {p.using})\n')
    else:
        ip.txt('\n' + txt + '\n')


def _est_eqnames(ip, nm, est):
    """[(eq, name)] of a model's coefficients, aligned with est['names'] (eq '_' when e(b) has none)."""
    if nm in ('.', ''):
        M = ip.e.matrices.get('b') if ip.est is est else None
    else:
        M = (est.get('e_matrices') or {}).get('b')
    names = list(est['names'])
    cols = list(M.colnames) if M is not None else []
    out = []
    if len(cols) == len(names):
        for c in cols:
            if ':' in c:
                e_, n_ = c.split(':', 1)
                out.append((e_, n_))
            else:
                out.append(('_', c))
    else:
        out = [('_', n) for n in names]
    return out


def _disp_fmt(fmt, v):
    """Stata's display %fmt of v (with its padding), '.' for missing."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        w = re.match(r'%-?0?(\d+)', fmt)
        return '.'.rjust(int(w.group(1)) if w else 1)
    return fmt_num(v, fmt)


def estimates_table(ip, arg):
    """estimates table, laid out as est_table.ado (style oneline): a first column of width 12,
    model columns of width cw (10 with the default %10.0g, else the width of the formats) plus 3."""
    p = parse_command(arg)
    models = _models(ip, split_top(p.body))
    o = p.opts
    keep = split_top(o.get('keep')) if o.get('keep') else None
    drop = split_top(o.get('drop')) if o.get('drop') else None
    star = o.has('star')
    # widths and formats
    bfmt = o.get('b')
    if bfmt:
        bfmt = bfmt.strip()
        cw = max(7, len(_disp_fmt(bfmt, 1.0)))
    else:
        cw, bfmt = 10, '%10.0g'
    show_se = o.has('se')
    sefmt = (o.get('se') or '').strip()
    if show_se:
        if sefmt:
            cw = max(cw, len(_disp_fmt(sefmt, 1.0)))
        else:
            sefmt = bfmt
    show_t = o.has('t')
    tfmt = (o.get('t') or '').strip() if show_t else ''
    if show_t:
        if tfmt:
            cw = max(cw, len(_disp_fmt(tfmt, -123.45)))
        else:
            tfmt = '%7.2f'
    show_p = o.has('p')
    pfmt = (o.get('p') or '').strip() if show_p else ''
    if show_p:
        if pfmt:
            cw = max(cw, len(_disp_fmt(pfmt, 1.0)))
        else:
            pfmt = '%7.4f'
    st = o.get('stats')
    stfmt = (o.get('stfmt') or '').strip()
    if st:
        if stfmt:
            cw = max(cw, len(_disp_fmt(stfmt, 1.0)))
        else:
            stfmt = bfmt
    if o.get('modelwidth'):
        cw = max(cw, int(o.get('modelwidth')))
    lsym = 3 if star else 0
    tcw = cw + lsym
    vw = 12
    # rows: (eq, name) in order of first appearance, grouped by equation; _cons last in its equation
    eqn = [(nm, est, _est_eqnames(ip, nm, est)) for nm, est in models]
    order_eq, rows_by_eq = [], {}
    for nm, est, en in eqn:
        info = est.get('colinfo')
        for k, (e_, n_) in enumerate(en):
            if info and k < len(info) and (info[k].base or info[k].omitted):
                continue
            if e_ not in rows_by_eq:
                rows_by_eq[e_] = []
                order_eq.append(e_)
            if n_ not in rows_by_eq[e_]:
                rows_by_eq[e_].append(n_)
    for e_ in order_eq:
        r_ = rows_by_eq[e_]
        if '_cons' in r_:
            r_.remove('_cons')
            r_.append('_cons')

    def m(n, pats):
        c = canon_coef(n)
        return any(fnmatch.fnmatchcase(c, canon_coef(pt)) or fnmatch.fnmatchcase(n, pt) for pt in pats)
    import fnmatch
    for e_ in order_eq:
        r_ = rows_by_eq[e_]
        if keep:
            r_ = [r for r in r_ if m(r, keep) or m(f'{e_}:{r}', keep)]
        if drop:
            r_ = [r for r in r_ if not (m(r, drop) or m(f'{e_}:{r}', drop))]
        rows_by_eq[e_] = r_
    order_eq = [e_ for e_ in order_eq if rows_by_eq[e_]]
    numeq = len(order_eq)

    def lookup(en, e_, n_):
        for k, (a_, b_) in enumerate(en):
            if a_ == e_ and canon_coef(b_) == canon_coef(n_):
                return k
        return None

    def hline(c1, c2, nc):
        return '-' * vw + '-' + c1 + '-' + '-' * tcw + ''.join('-' + c2 + '-' + '-' * tcw for _ in range(nc - 1)) + '--'

    def rowlab(e_, n_):
        if e_ == '/' and '(' in n_:
            ip.txt(f'{abbrev(n_, vw + 1):>{vw + 1}}|')
        elif e_ == '/':
            ip.txt(f'{abbrev("/" + n_, vw):>{vw}} |')
        else:
            ip.txt(f'{abbrev(n_, vw):>{vw}} |')

    def cell(txt, stars=None):
        if star:
            return ' ' + f'{txt:>{cw}}' + f'{(stars or ""):<{lsym}}' + '  '
        return ' ' + f'{txt:>{tcw}}' + '  '

    ttl = quoted_strings(o.get('title') or '')
    if ttl:
        ip.txt('\n' + ttl[0] + '\n')
    linesize = int(getattr(ip, 'linesize', 80) or 80)
    if not getattr(ip, 'linesize_set', False):
        linesize -= 1
    hcol1 = vw + 1
    hcolr = tcw + 3
    nblock = max(1, (linesize - 1 - hcol1) // hcolr)
    m1 = 0
    while m1 < len(models):
        blk = eqn[m1:m1 + nblock]
        nc = len(blk)
        ip.txt('\n' + hline('-', '-', nc) + '\n')
        ip.txt(f'{"Variable":>{vw}} |' + ''.join(' ' + f'{abbrev(nm if nm != "." else "Active", tcw):^{tcw}}' + '  '
                                                 for nm, _, _ in blk) + '\n')
        ip.txt(hline('+', '-', nc) + '\n')
        for ie, e_ in enumerate(order_eq):
            if numeq > 1:
                if ie:
                    ip.txt(hline('+', '-', nc) + '\n')
                if e_ != '/':
                    ip.res(f'{abbrev(e_, vw):<{vw}}')
                    ip.txt(' |\n')
            for n_ in rows_by_eq[e_]:
                rowlab(e_, n_)
                line, lse, lt, lp = '', '', '', ''
                for nm, est, en in blk:
                    k = lookup(en, e_, n_)
                    if k is None:
                        line += cell('', '')
                        lse += cell('')
                        lt += cell('')
                        lp += cell('')
                        continue
                    se, tt, pv = _pvals(est)
                    bt = _disp_fmt(bfmt, float(est['b'][k])).strip()
                    stars = _stars(pv[k], [('*', 0.05), ('**', 0.01), ('***', 0.001)]) if star else None
                    line += cell(bt, stars)
                    if show_se:
                        lse += cell(_disp_fmt(sefmt, float(se[k])).strip())
                    if show_t:
                        lt += cell(_disp_fmt(tfmt, float(tt[k])).strip())
                    if show_p:
                        lp += cell(_disp_fmt(pfmt, float(pv[k])).strip())
                ip.res(line + '\n')
                for flag, ln in ((show_se, lse), (show_t, lt), (show_p, lp)):
                    if flag:
                        ip.txt(f'{"":>{vw}} |')
                        ip.res(ln + '\n')
        if st:
            ip.txt(hline('+', '-', nc) + '\n')
            if numeq > 1:
                ip.txt(f'{"Statistics":<{vw}} |' + ''.join(cell('') for _ in blk) + '\n')
            for kk in split_top(st):
                ip.txt(f'{abbrev(kk, vw):>{vw}} |')
                vals = ''
                for nm, est, en in blk:
                    v = _stat_value(est, kk)
                    f_ = f'%{cw}.0f' if kk == 'N' else stfmt
                    vals += cell(_disp_fmt(f_, float(v)).strip() if v == v else '.')
                ip.res(vals + '\n')
        ip.txt(hline('-', '-', nc) + '\n')
        tw = 1 + hcol1 + nc * hcolr
        if star:
            ip.txt(f'{"Legend: * p<0.05; ** p<0.01; *** p<0.001":>{tw}}\n')
        elif show_se or show_t or show_p:
            lg = 'b' + ('/se' if show_se else '') + ('/t' if show_t else '') + ('/p' if show_p else '')
            ip.txt(f'{"Legend: " + lg:>{tw}}\n')
        m1 += nblock
        if m1 < len(models):
            ip.txt('\n')


# ---------------------------------------------------------------- outreg2
@command('outreg2')
def cmd_outreg2(ip, cmd, rest, by):
    p = parse_command(rest)
    if ip.est is None:
        raise StataError('no estimates', 301)
    fn = p.using
    path = ip.path(fn)
    if not hasattr(ip, 'outreg'):
        ip.outreg = {}
    est = ip.est
    if p.opts.has('replace') or path not in ip.outreg:
        ip.outreg[path] = []
    ip.outreg[path].append((unquote(p.opts.get('ctitle') or est.get('depvar', '')), dict(est)))
    cols = ip.outreg[path]
    models = [(f'({k + 1})', e) for k, (_, e) in enumerate(cols)]
    titles = [t for t, _ in cols]
    dec = int(p.opts.get('dec') or 3)
    o = Options(f'b({dec}) se({dec}) star(*** 0.01 ** 0.05 * 0.1) r2')
    T = build_table(ip, models, o, uselabels=p.opts.has('label'))
    T['notes'] = ['Standard errors in parentheses', '*** p<0.01, ** p<0.05, * p<0.1']
    if p.opts.get('addnote'):
        T['notes'] += quoted_strings(p.opts.get('addnote'))
    tl = quoted_strings(p.opts.get('title') or '')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    rtf = render_rtf(T, models, titles, tl[0] if tl else None)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(rtf)
    if p.opts.has('word') and not path.lower().endswith(('.doc', '.rtf')):
        with open(os.path.splitext(path)[0] + '.rtf', 'w', encoding='utf-8') as f:
            f.write(rtf)
    ip.txt(f'{fn}\ndir : seeout\n')
