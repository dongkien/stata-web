"""Programming commands and replication prefixes.

program define ... end, args, syntax, marksample, markout, gettoken, tokenize, return, ereturn,
and the prefix commands simulate, bootstrap, jackknife, statsby (with estat bootstrap).
Output layouts follow Stata 19 logs (linesize 80)."""
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .design import coef_table
from .errors import StataError, ExitDo
from .fmt import fmt_num, num_to_macro, comma_int, g_fmt, abbrev
from .interp import command, alias, Results, COMMANDS
from .syntax import parse_command, split_top, unquote, find_top, Options, Parsed

MATA_MSG = ('mata is not available in Stata Web\n'
            '(Stata Web không chạy mã mata. Hãy chạy đoạn này trên Stata.)')


# ================================================================ program define / call
def define_program(ip, name, opts, body):
    o = Options(opts or '')
    ip.programs[name] = {'lines': list(body), 'rclass': o.has('rclass'), 'eclass': o.has('eclass'),
                         'sclass': o.has('sclass')}


def call_program(ip, name, rest, by=None):
    prog = ip.programs[name]
    args = rest.strip()
    frame = {'0': args}
    for k, t in enumerate(split_top(args), 1):
        frame[str(k)] = unquote(t)
    before = set(ip.data.vars)
    pend = Results() if prog['rclass'] else None
    ip.frames.append(frame)
    ip.ret_stack.append(pend)
    ip.prog_depth += 1
    old_echo = ip.echo
    try:
        ip.exec_block(prog['lines'], 0, len(prog['lines']))
    except ExitDo as e:
        if getattr(e, 'rc', 0):
            raise StataError('', e.rc)
    finally:
        ip.prog_depth -= 1
        ip.frames.pop()
        ip.ret_stack.pop()
        ip.echo = old_echo
        tmp = [v for v in ip.data.vars if v.startswith('__') and v not in before]
        if tmp:
            ip.data.drop_vars(tmp)
    if pend is not None:
        # Stata lists returned results newest first
        out = Results()
        for nm in reversed(list(pend.scalars)):
            out.scalars[nm] = pend.scalars[nm]
        for nm in reversed(list(pend.macros)):
            out.macros[nm] = pend.macros[nm]
        for nm in reversed(list(pend.matrices)):
            out.matrices[nm] = pend.matrices[nm]
        ip.r = out


@command('program')
def cmd_program(ip, cmd, rest, by):
    """program drop/dir/list (definitions are captured by the interpreter, see exec_block)."""
    toks = rest.split()
    if not toks:
        return
    sub = toks[0]
    if sub == 'drop':
        for nm in toks[1:]:
            if nm in ('_all', '_allado'):
                ip.programs.clear()
            elif nm in ip.programs:
                del ip.programs[nm]
            else:
                raise StataError(f'program {nm} not found', 111)
        return
    if sub in ('dir', 'di'):
        for nm in sorted(ip.programs):
            ip.txt(f'  {nm}\n')
        return
    if sub in ('list', 'li', 'l'):
        names = toks[1:] or sorted(ip.programs)
        for nm in names:
            if nm not in ip.programs:
                raise StataError(f'program {nm} not found', 111)
            ip.txt(f'\n{nm}:\n')
            for k, ln in enumerate(ip.programs[nm]['lines'], 1):
                ip.txt(f'{k:>3}.   {ln.text}\n')
        return
    raise StataError('program definition must end with "end"', 198)


@command('mata')
def cmd_mata(ip, cmd, rest, by):
    r = rest.strip()
    if r.startswith(':'):
        r = r[1:].strip()
    elif r:
        r = 'mata ' + r          # mata clear, mata describe, ...
    if not r:
        return
    from .mata import run_line
    run_line(ip, r)


@command('exit')
def cmd_exit(ip, cmd, rest, by):
    r = rest.split(',')[0].strip()
    e = ExitDo()
    e.rc = int(float(r)) if r and re.match(r'^-?\d+(\.\d*)?$', r) else 0
    if e.rc and ip.prog_depth == 0:
        raise StataError('', e.rc)
    raise e


# ================================================================ args / syntax
@command('args')
def cmd_args(ip, cmd, rest, by):
    names = rest.split()
    for k, nm in enumerate(names, 1):
        ip.locals[nm] = ip.locals.get(str(k), '')


_OPT_TYPES = ('integer', 'real', 'string', 'varlist', 'varname', 'numlist', 'passthru', 'namelist',
              'name', 'cilevel', 'asis', 'numeric', 'str')


def _parse_spec(spec):
    """Split a syntax spec into (main_items, option_items). Each item: (text, optional)."""
    k = find_top(spec, ',')
    if k < 0:
        # comma may sit inside an optional bracket: [, opts]
        m = re.search(r'\[\s*,', spec)
        if m:
            main, opts = spec[:m.start()], spec[m.start():]
        else:
            main, opts = spec, ''
    else:
        main, opts = spec[:k], spec[k + 1:]
    return main, opts


def _spec_tokens(s):
    """Tokens of a syntax spec with their optional flag; brackets mark optional pieces."""
    out = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace() or c == ',':
            i += 1
            continue
        if c == '[':
            depth, j = 1, i + 1
            while j < n and depth:
                if s[j] == '[':
                    depth += 1
                elif s[j] == ']':
                    depth -= 1
                j += 1
            inner = s[i + 1:j - 1]
            for t, _ in _spec_tokens(inner):
                out.append((t, True))
            i = j
            continue
        j = i
        depth = 0
        while j < n and (depth or not (s[j].isspace() or s[j] in '[,')):
            if s[j] == '(':
                depth += 1
            elif s[j] == ')':
                depth -= 1
            j += 1
        out.append((s[i:j], False))
        i = j
    return out


def _minabbrev(name):
    """Stata option spec: leading capitals give the minimal abbreviation."""
    k = 0
    for ch in name:
        if ch.isupper():
            k += 1
        else:
            break
    return name.lower(), (k if k else len(name))


@command('syntax')
def cmd_syntax(ip, cmd, rest, by):
    spec = rest.strip()
    user = ip.locals.get('0', '')
    smain, sopts = _parse_spec(spec)
    p = parse_command(user)
    d = ip.data
    L = ip.locals
    # ---- main part
    body = p.body.strip()
    for tok, opt in _spec_tokens(smain):
        m = re.match(r'^(varlist|varname|newvarlist|newvarname|namelist|name|anything)(\((.*)\))?$', tok)
        if m:
            kind, mods = m.group(1), (m.group(3) or '')
            if not body:
                if opt:
                    if kind in ('varlist',) and 'default=none' not in mods:
                        L['varlist'] = ' '.join(d.vars)
                    else:
                        L[kind if kind not in ('varname', 'newvarlist', 'newvarname') else
                          {'varname': 'varlist', 'newvarlist': 'varlist', 'newvarname': 'varlist'}[kind]] = ''
                    continue
                raise StataError('varlist required' if kind.startswith('var') else 'nothing found where name expected',
                                 100)
            if kind in ('varlist', 'varname'):
                vl = d.expand_varlist(split_top(body))
                mn = re.search(r'min=(\d+)', mods)
                mx = re.search(r'max=(\d+)', mods)
                if kind == 'varname' and len(vl) != 1:
                    raise StataError('too many variables specified', 103)
                if mn and len(vl) < int(mn.group(1)):
                    raise StataError('too few variables specified', 102)
                if mx and len(vl) > int(mx.group(1)):
                    raise StataError('too many variables specified', 103)
                if 'numeric' in mods:
                    for v in vl:
                        if d.isstr(v):
                            raise StataError(f'{v}:  string variable not allowed', 109)
                L['varlist'] = ' '.join(vl)
            elif kind in ('newvarlist', 'newvarname'):
                for v in split_top(body):
                    if d.has(v):
                        raise StataError(f'variable {v} already defined', 110)
                L['varlist'] = body
            elif kind in ('namelist', 'name'):
                L['namelist'] = body
            else:
                L['anything'] = body
            body = ''
            continue
        if tok == 'if':
            L['if'] = f'if {p.if_exp}' if p.if_exp else ''
            continue
        if tok == 'in':
            L['in'] = f'in {p.in_range}' if p.in_range else ''
            continue
        if tok.startswith('using'):
            L['using'] = p.using or ''
            if not p.using and not opt:
                raise StataError('using required', 100)
            continue
        if tok.startswith('=') or tok.startswith('/='):
            L['exp'] = ''
            continue
        if tok.startswith('fweight') or tok.startswith('aweight') or tok.startswith('pweight') or \
                tok.startswith('iweight') or tok.endswith('weight'):
            if p.weight:
                L['weight'] = p.weight[0]
                L['exp'] = '= ' + p.weight[1]
            else:
                L['weight'] = ''
                L['exp'] = ''
            continue
    if body:
        raise StataError(f'{body.split()[0]} not allowed', 101)
    if p.if_exp and 'if' not in [t for t, _ in _spec_tokens(smain)]:
        raise StataError('if not allowed', 101)
    if p.in_range and 'in' not in [t for t, _ in _spec_tokens(smain)]:
        raise StataError('in not allowed', 101)
    # ---- options
    specs = []
    star = False
    for tok, _ in _spec_tokens(sopts):
        if tok == '*':
            star = True
            continue
        m = re.match(r'^(no)?([A-Za-z_]\w*)(\((.*)\))?$', tok, re.S)
        if not m:
            continue
        neg = m.group(1) is not None and m.group(2)[:1].isupper()
        nm = m.group(2) if neg else (m.group(1) or '') + m.group(2)
        lname, minl = _minabbrev(nm)
        argspec = m.group(4)
        specs.append({'neg': neg, 'name': lname, 'min': minl, 'arg': argspec})
        # defaults
        if argspec is None:
            L[lname] = ''
        else:
            parts = argspec.split(None, 1)
            typ = parts[0].lower() if parts else 'string'
            dflt = parts[1] if len(parts) > 1 else ''
            if typ in ('integer', 'real', 'cilevel'):
                L[lname] = dflt if typ != 'cilevel' else ip.globals.get('S_level', '95')
            else:
                L[lname] = ''
    extra = []
    for uname, uarg in p.opts.items:
        un = uname.lower()
        hit = None
        for s in specs:
            full = ('no' + s['name']) if s['neg'] else s['name']
            minl = s['min'] + (2 if s['neg'] else 0)
            if full.startswith(un) and len(un) >= minl:
                hit = s
                break
            if s['neg'] and s['name'].startswith(un) and len(un) >= s['min']:
                hit = dict(s, neg=False, positive=True)
                break
        if hit is None:
            if star:
                extra.append(uname + (f'({uarg})' if uarg is not None else ''))
                continue
            raise StataError(f'option {uname} not allowed', 198)
        if hit['arg'] is None:
            if uarg is not None:
                raise StataError(f'option {uname} does not allow arguments', 198)
            L[hit['name']] = ('no' + hit['name']) if hit['neg'] else hit['name']
            continue
        typ = hit['arg'].split(None, 1)[0].lower()
        if uarg is None:
            raise StataError(f'option {hit["name"]}() requires an argument', 198)
        if typ == 'integer':
            try:
                v = float(ip.eval_scalar(uarg))
            except Exception:  # noqa: BLE001
                raise StataError(f'option {hit["name"]}() incorrectly specified', 198)
            if v != int(v):
                raise StataError(f'option {hit["name"]}() incorrectly specified', 198)
            L[hit['name']] = str(int(v))
        elif typ in ('real', 'cilevel'):
            v = ip.eval_scalar(uarg)
            L[hit['name']] = num_to_macro(float(v))
        elif typ in ('varlist', 'varname'):
            vl = d.expand_varlist(split_top(uarg))
            L[hit['name']] = ' '.join(vl)
        elif typ == 'passthru':
            L[hit['name']] = f'{uname}({uarg})'
        elif typ == 'string' and 'asis' not in hit['arg'].lower():
            # Stata strips one layer of enclosing quotes from a string() option (unless asis)
            a_ = uarg.strip()
            if len(a_) >= 2 and a_[0] == '"' and a_[-1] == '"' and a_.count('"') == 2:
                a_ = a_[1:-1]
            elif a_.startswith('`"') and a_.endswith('"\''):
                a_ = a_[2:-2]
            L[hit['name']] = a_
        else:
            L[hit['name']] = uarg
    if star:
        L['options'] = ' '.join(extra)


def _local_parsed(ip):
    pp = Parsed()
    ifs = ip.locals.get('if', '').strip()
    ins = ip.locals.get('in', '').strip()
    pp.if_exp = re.sub(r'^if\s+', '', ifs) if ifs else None
    pp.in_range = re.sub(r'^in\s+', '', ins) if ins else None
    return pp


@command('marksample')
def cmd_marksample(ip, cmd, rest, by):
    p = parse_command(rest)
    name = p.body.split()[0]
    d = ip.data
    mask = ip.mark(_local_parsed(ip))
    if not p.opts.has('novarlist', 5):
        vl = ip.locals.get('varlist', '').split()
        for v in vl:
            v = d.resolve(v)
            if d.isstr(v):
                if not p.opts.has('strok'):
                    mask &= np.array([x != '' for x in d.cols[v]], dtype=bool)
            else:
                mask &= ~np.isnan(d.cols[v])
    w = ip.locals.get('exp', '')
    if w.startswith('='):
        wv = np.asarray(E.eval_expr(w[1:].strip(), E.Ctx(ip, d)), dtype=float) * np.ones(d.n)
        mask &= ~np.isnan(wv) & (wv != 0 if not p.opts.has('zeroweight', 4) else True)
    tv = ip.tempname('__')
    d.add_var(tv, mask.astype(float), 'byte')
    ip.locals[name] = tv


@command('markout')
def cmd_markout(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = p.body.split()
    d = ip.data
    tv = d.resolve(toks[0])
    m = d.cols[tv] != 0
    for v in d.expand_varlist(toks[1:]):
        if d.isstr(v):
            if not p.opts.has('strok'):
                m &= np.array([x != '' for x in d.cols[v]], dtype=bool)
        else:
            m &= ~np.isnan(d.cols[v])
    d.cols[tv] = m.astype(float)


# ================================================================ gettoken / tokenize
def _next_token(s, pchars, quotes=False, bind=False):
    """Return (token, rest) Stata style: skip leading blanks, stop at a blank or a parse char."""
    blank = ' ' in pchars
    i = 0
    if blank:
        while i < len(s) and s[i] == ' ':
            i += 1
    if i >= len(s):
        return '', ''
    if s.startswith('`"', i):
        from .syntax import find_cq_end
        j = find_cq_end(s, i)
        tok = s[i:j]
        return (tok if quotes else tok[2:-2]), s[j:]
    if s[i] == '"':
        j = s.find('"', i + 1)
        j = len(s) if j < 0 else j + 1
        tok = s[i:j]
        return (tok if quotes else tok[1:-1]), s[j:]
    if s[i] in pchars and s[i] != ' ':
        return s[i], s[i + 1:]
    j = i
    depth = 0
    while j < len(s):
        c = s[j]
        if bind and c == '(':
            depth += 1
        elif bind and c == ')':
            depth -= 1
        elif depth == 0 and (c in pchars or (blank and c == ' ')):
            break
        j += 1
    return s[i:j], s[j:]


def _pchars(opts):
    v = opts.get('parse')
    return unquote(v) if v is not None else ' '


@command('gettoken')
def cmd_gettoken(ip, cmd, rest, by):
    k = find_top(rest, ':')
    if k < 0:
        raise StataError('invalid syntax', 198)
    left = rest[:k].split()
    right = rest[k + 1:]
    kc = find_top(right, ',')
    src = (right if kc < 0 else right[:kc]).strip()
    opts = Options(right[kc + 1:] if kc >= 0 else '')
    gm = re.match(r'^\((global|local)\)\s*(\w+)$', src)
    if gm:
        scope, src = gm.group(1), gm.group(2)
    else:
        scope = 'local'
    store = ip.globals if scope == 'global' else ip.locals
    s = store.get(src, '')
    tok, rem = _next_token(s, _pchars(opts), quotes=opts.has('quotes'), bind=opts.has('bind'))

    def put(spec, val):
        m2 = re.match(r'^\((global|local)\)\s*(\w+)$', spec)
        if m2:
            (ip.globals if m2.group(1) == 'global' else ip.locals)[m2.group(2)] = val
        else:
            ip.locals[spec] = val
    # allow "(local) name" forms split over two tokens
    left = re.findall(r'\((?:global|local)\)\s*\w+|\w+', ' '.join(left))
    put(left[0], tok)
    if len(left) > 1:
        put(left[1], rem)
    else:
        store[src] = rem


@command('tokenize')
def cmd_tokenize(ip, cmd, rest, by):
    k = find_top(rest, ',')
    s = (rest if k < 0 else rest[:k]).strip()
    opts = Options(rest[k + 1:] if k >= 0 else '')
    if s.startswith('`"') and s.endswith('"\''):
        s = s[2:-2]
    elif len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    for key in [x for x in list(ip.locals) if x.isdigit() and x != '0']:
        del ip.locals[key]
    pc = _pchars(opts)
    n = 0
    while True:
        tok, s = _next_token(s, pc)
        if tok == '' and s.strip() == '':
            break
        n += 1
        ip.locals[str(n)] = tok


# ================================================================ return / ereturn
def _ret_target(ip):
    if ip.ret_stack:
        t = ip.ret_stack[-1]
        if t is None:
            raise StataError('non r-class program may not set r()', 151)
        return t
    return ip.r


@command('return')
def cmd_return(ip, cmd, rest, by):
    from .cmds_core import _list_results
    r = rest.strip()
    if r.startswith('li'):
        return _list_results(ip, ip.r, 'r')
    if r.startswith('clear'):
        if ip.ret_stack and ip.ret_stack[-1] is not None:
            ip.ret_stack[-1].clear()
            ip.ret_stack[-1].matrices.clear()
        else:
            ip.r = Results()
        return
    m = re.match(r'^(scalar|sca|local|loc|matrix|mat)\s+(\w+)\s*(.*)$', r, re.S)
    if m:
        kind, nm, val = m.group(1), m.group(2), m.group(3).strip()
        tgt = _ret_target(ip)
        if kind.startswith('sca'):
            v = ip.eval_scalar(val.lstrip('=').strip())
            tgt.scalars[nm] = v if isinstance(v, str) else float(v)
        elif kind.startswith('loc'):
            if val.startswith('='):
                v = ip.eval_scalar(val[1:].strip())
                tgt.macros[nm] = v if isinstance(v, str) else num_to_macro(v)
            else:
                tgt.macros[nm] = unquote(val) if val.startswith('"') or val.startswith('`"') else val
        else:
            k = find_top(val, ',')
            src = (val if k < 0 else val[:k]).lstrip('=').strip()
            M = ip.get_matrix(src)
            tgt.matrices[nm] = E.Matrix(M.a.copy(), M.rownames, M.colnames)
            if k < 0 or 'copy' not in val[k:]:
                ip.matrices.pop(src, None)
        return
    if r.startswith('add'):
        tgt = _ret_target(ip)
        for k_, v in ip.r.scalars.items():
            tgt.scalars.setdefault(k_, v)
        for k_, v in ip.r.macros.items():
            tgt.macros.setdefault(k_, v)
        for k_, v in ip.r.matrices.items():
            tgt.matrices.setdefault(k_, v)
        return
    raise StataError('invalid syntax', 198)


@command('ereturn')
def cmd_ereturn(ip, cmd, rest, by):
    from .cmds_core import _list_results
    r = rest.strip()
    if r.startswith('li'):
        return _list_results(ip, ip.e, 'e')
    if r.startswith('clear'):
        ip.e = Results()
        ip.est = None
        return
    m = re.match(r'^post\b\s*(.*)$', r, re.S)
    if m:
        return _ereturn_post(ip, m.group(1))
    m = re.match(r'^(display|di|dis|disp)\b\s*(.*)$', r)
    if m:
        if ip.est is None:
            raise StataError('last estimates not found', 301)
        o = Options(m.group(2).lstrip(','))
        lev = float(o.get('level') or ip.globals.get('S_level', 95))
        est = ip.est
        coef_table(ip, est, est.get('stat', 'z'), level=lev)
        return
    m = re.match(r'^(scalar|sca|local|loc|matrix|mat)\s+(\w+)\s*(.*)$', r, re.S)
    if m:
        kind, nm, val = m.group(1), m.group(2), m.group(3).strip()
        if kind.startswith('sca'):
            v = ip.eval_scalar(val.lstrip('=').strip())
            ip.e.scalars[nm] = float(v)
            if ip.est is not None:
                ip.est.setdefault('scalars', {})[nm] = float(v)
        elif kind.startswith('loc'):
            v = unquote(val) if not val.startswith('=') else str(ip.eval_scalar(val[1:]))
            ip.e.macros[nm] = v
            if ip.est is not None:
                ip.est.setdefault('macros', {})[nm] = v
                if nm == 'cmd':
                    ip.est['cmd'] = v
        else:
            k = find_top(val, ',')
            src = (val if k < 0 else val[:k]).lstrip('=').strip()
            M = ip.get_matrix(src)
            ip.e.matrices[nm] = E.Matrix(M.a.copy(), M.rownames, M.colnames)
            if k < 0 or 'copy' not in val[k:]:
                ip.matrices.pop(src, None)
        return
    if r.startswith('repost'):
        return
    raise StataError('invalid syntax', 198)


def _ereturn_post(ip, s):
    k = find_top(s, ',')
    toks = (s if k < 0 else s[:k]).split()
    o = Options(s[k + 1:] if k >= 0 else '')
    if not toks:
        ip.est = None
        ip.e = Results()
        return
    B = ip.get_matrix(toks[0])
    names = list(B.colnames)
    b = B.a.ravel().astype(float)
    if len(toks) > 1:
        V = ip.get_matrix(toks[1]).a.astype(float)
    else:
        V = np.zeros((len(b), len(b)))
    d = ip.data
    sample = np.zeros(d.n, dtype=bool)
    es = o.get('esample')
    if es:
        v = d.resolve(es)
        sample = d.cols[v] != 0
        d.drop_vars([v])
    dof = o.get('dof')
    obs = o.get('obs')
    est = {'names': names, 'b': b, 'V': V, 'colinfo': None,
           'df_r': float(dof) if dof else None, 'depvar': o.get('depname') or '',
           'sample': sample, 'cmd': '', 'stat': 't' if dof else 'z', 'vce': 'ols',
           'scalars': {}, 'macros': {}}
    if obs:
        est['scalars']['N'] = float(obs)
    if dof:
        est['scalars']['df_r'] = float(dof)
    if es:
        est['scalars']['N'] = float(sample.sum())
    est['replay'] = lambda ip_: coef_table(ip_, est, est['stat'])
    ip.set_estimation(est)
    for nm in toks[:2]:
        ip.matrices.pop(nm, None)


# ================================================================ replication helpers
def _wrap_log(s, first=79, cont=77):
    """Wrap a long line the way Stata's log does at linesize 80."""
    if len(s) <= first:
        return s + '\n'
    out = [s[:first]]
    s = s[first:]
    while s:
        out.append('> ' + s[:cont])
        s = s[cont:]
    return '\n'.join(out) + '\n'


def _dots(label, marks, done=True):
    body = ''.join(marks)
    return _wrap_log(f'{label}: {body}' + (' done' if done else ''))


def _mark(i, ok):
    if not ok:
        return 'x'
    return str(i) if i % 10 == 0 else '.'


def _norm_explist(s):
    s = re.sub(r'\s*=\s*', '=', s.strip())
    return split_top(s)


def _expand_explist(ip, items, prefix):
    """Return list of (name, expression) pairs; _b/_se expand over the current estimates."""
    out = []
    k = 0
    for it in items:
        it = it.strip()
        if it.startswith('(') and it.endswith(')'):
            it = it[1:-1].strip()
        m = re.match(r'^([A-Za-z_]\w*)=(.+)$', it, re.S)
        if m and not it.startswith('_b[') and not it.startswith('_se['):
            out.append((m.group(1), m.group(2)))
            continue
        if it in ('_b', '_se'):
            if ip.est is None:
                raise StataError('last estimates not found', 301)
            for nm in ip.est['names']:
                info = ip.est.get('colinfo')
                j = ip.est['names'].index(nm)
                if info and (info[j].base or getattr(info[j], 'omitted', False)):
                    continue
                if nm.startswith('o.'):
                    continue
                vn = re.sub(r'[^A-Za-z0-9_]', '_', nm.replace('_cons', 'cons'))
                out.append((f'{it}_{vn}', f'{it}[{nm}]', nm))
            continue
        k += 1
        out.append((f'{prefix}_{k}', it))
    return [o if len(o) == 3 else (o[0], o[1], None) for o in out]


def _eval_list(ip, pairs):
    vals = []
    for nm, ex, coef in pairs:
        try:
            v = ip.eval_scalar(ex)
            v = float(v) if not isinstance(v, str) else np.nan
        except StataError:
            v = np.nan
        vals.append(np.nan if v is None or (isinstance(v, float) and v >= 8.988e307) else v)
    return np.array(vals, dtype=float)


def _run_quiet(ip, inner):
    ip.quiet += 1
    try:
        ip.dispatch(inner)
        return True
    except StataError:
        return False
    finally:
        ip.quiet -= 1


def _subset(d, idx):
    nd = d.copy()
    for v in nd.vars:
        nd.cols[v] = d.cols[v][idx]
    nd.n = len(idx)
    nd.sortedby = []
    return nd


def _set_seed(ip, p):
    s = p.opts.get('seed')
    if s:
        COMMANDS['set'](ip, 'set', ' seed ' + s, None)


def _header_lines(ip, inner, pairs, extra=None):
    ip.txt('\n')
    ip.txt(f'{"Command":>13}: {inner}\n')
    for nm, ex, _ in pairs:
        ip.txt(f'{abbrev(nm, 13):>13}: {ex}\n')
    for a, b in (extra or []):
        ip.txt(f'{a:>13}: {b}\n')


def _right_block(ip, left, rows):
    """Stata's compact right-hand header: labels padded to 13, values to a common width, flush at 78."""
    W = max(len(v) for _, v in rows)
    for i, (k, v) in enumerate(rows):
        line = f'{k:<13} = {v:>{W}}'
        lft = left if i == 0 else ''
        ip.txt(lft + ' ' * max(1, 78 - len(lft) - len(line)) + line[:16])
        ip.res(line[16:] + '\n')


def _eclass_run(ip, inner):
    """Run command once noisily-quiet; report whether it set new estimation results."""
    before = ip.est
    ok = _run_quiet(ip, inner)
    if not ok:
        raise StataError(f'{inner.split()[0]} returned error', ip.rc or 198)
    return ip.est is not None and ip.est is not before


_EST_TITLES = {'regress': 'Linear regression', 'logit': 'Logistic regression', 'probit': 'Probit regression',
               'poisson': 'Poisson regression', 'ivregress': 'Instrumental variables regression'}


# ================================================================ simulate
@command('simulate')
def cmd_simulate(ip, cmd, rest, by, inner=None):
    if inner is None:
        raise StataError('simulate requires a command after the colon', 198)
    p = parse_command(rest)
    reps = p.opts.get('reps', 1)
    if not reps:
        raise StataError('option reps() required', 198)
    reps = int(float(reps))
    _set_seed(ip, p)
    items = _norm_explist(p.body)
    pairs = None
    rows = []
    marks = []
    for i in range(1, reps + 1):
        ok = _run_quiet(ip, inner)
        if pairs is None:
            if not ok:
                raise StataError(f'{inner.split()[0]} returned error', ip.rc or 198)
            if not items:
                items = ['_b'] if ip.est is not None else []
                if not items:
                    raise StataError('expression list required', 198)
            pairs = _expand_explist(ip, items, '_sim')
        rows.append(_eval_list(ip, pairs) if ok else np.full(len(pairs), np.nan))
        marks.append(_mark(i, ok))
    _header_lines(ip, inner, pairs)
    ip.txt('\n')
    if not p.opts.has('nodots', 4):
        ip.txt(_dots(f'Simulations ({comma_int(reps)})', marks))
    from .data import Data
    nd = Data()
    nd.set_obs(reps)
    R = np.array(rows)
    for j, (nm, ex, _) in enumerate(pairs):
        nd.add_var(nm, R[:, j], 'float')
        nd.varlab[nm] = ex
    sv = p.opts.get('saving')
    ip.data = nd
    if sv:
        COMMANDS['save'](ip, 'save', ' ' + sv.replace(',', ', '), None) if ',' in sv else \
            COMMANDS['save'](ip, 'save', ' ' + sv, None)


alias('simulate', 'simul', 'simula', 'simulat')


# ================================================================ bootstrap / jackknife
def _rep_loop(ip, base, inner, pairs, draws, cluster=None):
    rows, marks = [], []
    orig = ip.data
    try:
        for i, idx in enumerate(draws, 1):
            ip.data = _subset(base, idx)
            ok = _run_quiet(ip, inner)
            rows.append(_eval_list(ip, pairs) if ok else np.full(len(pairs), np.nan))
            marks.append(_mark(i, ok))
    finally:
        ip.data = orig
    # Stata keeps replicates in a float dataset
    return np.array(rows, dtype=np.float32).astype(float), marks


def _resample_setup(ip, p, inner, prefix):
    """Run the command once, find the estimation sample and the statistics to collect."""
    items = _norm_explist(p.body)
    d0 = ip.data
    est_before = ip.est
    eclass = _eclass_run(ip, inner)
    cmdname = inner.split()[0]
    if not p.opts.has('nodots', 4):
        ip.txt(f'(running {cmdname} on estimation sample)\n')
    warn = False
    if eclass and ip.est.get('sample') is not None and len(ip.est['sample']) == d0.n:
        smp = np.asarray(ip.est['sample'], dtype=bool)
    else:
        smp = np.ones(d0.n, dtype=bool)
        warn = not eclass
    if not items:
        if not eclass:
            raise StataError('expression list required', 198)
        items = ['_b']
    pairs = _expand_explist(ip, items, prefix)
    obs = _eval_list(ip, pairs)
    full_est = ip.est if eclass else None
    full_r = Results()
    full_r.scalars.update(ip.r.scalars)
    full_r.macros.update(ip.r.macros)
    return d0, smp, eclass, pairs, obs, full_est, full_r, warn, est_before


_WARN = ('\nwarning: {c} does not set e(sample), so no observations will be\n'
         '         excluded from the resampling because of missing values or other\n'
         '         reasons. To exclude observations, press Break, save the data, drop\n'
         '         any observations that are to be excluded, and rerun {pfx}.\n')


def _is_b_only(pairs):
    return all(nm.startswith('_b_') and coef is not None for nm, ex, coef in pairs)


@command('bootstrap')
def cmd_bootstrap(ip, cmd, rest, by, inner=None):
    if inner is None:
        raise StataError('bootstrap requires a command after the colon', 198)
    p = parse_command(rest)
    reps = int(float(p.opts.get('reps', 1) or 50)) if p.opts.has('reps', 1) else 50
    lev = float(p.opts.get('level', 1) or ip.globals.get('S_level', 95))
    _set_seed(ip, p)
    d0, smp, eclass, pairs, obs, full_est, full_r, warn, _ = _resample_setup(ip, p, inner, '_bs')
    if warn:
        ip.txt(_WARN.format(c=inner.split()[0], pfx='bootstrap'))
    base = _subset(d0, np.flatnonzero(smp))
    n = base.n
    clv = p.opts.get('cluster', 2)
    draws = []
    if clv:
        cv = base.resolve(clv.split()[0])
        cx = base.cols[cv]
        keys = np.array([str(x) for x in cx]) if base.isstr(cv) else cx
        ug, inv = np.unique(keys, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(ug))]
        G = len(ug)
        from .srng import stata_bsample_index
        for _ in range(reps):
            # bsample, cluster(): int(uniform()*G+1) per cluster (clusters in sorted order), then G
            # more uniforms that only order ties
            pick = stata_bsample_index(ip.rng, G)
            draws.append(np.concatenate([members[g] for g in pick]))
    else:
        from .srng import stata_bsample_index
        for _ in range(reps):
            draws.append(stata_bsample_index(ip.rng, n))
    R, marks = _rep_loop(ip, base, inner, pairs, draws)
    if not p.opts.has('nodots', 4):
        ip.txt('\n' + _dots(f'Bootstrap replications ({comma_int(reps)})', marks))
    good = ~np.isnan(R).any(axis=1)
    Rg = R[good]
    V = np.cov(Rg, rowvar=False, ddof=1) if len(Rg) > 1 else np.full((len(pairs), len(pairs)), np.nan)
    V = np.atleast_2d(V)
    _post_rep(ip, 'bootstrap', inner, pairs, obs, V, R, full_est, full_r, n, int(good.sum()), lev,
              stat='z', df=None)


alias('bootstrap', 'bs', 'bstrap', 'bootstr', 'bootst')


@command('jackknife')
def cmd_jackknife(ip, cmd, rest, by, inner=None):
    if inner is None:
        raise StataError('jackknife requires a command after the colon', 198)
    p = parse_command(rest)
    lev = float(p.opts.get('level', 1) or ip.globals.get('S_level', 95))
    d0, smp, eclass, pairs, obs, full_est, full_r, warn, _ = _resample_setup(ip, p, inner, '_jk')
    if warn:
        pass
    base = _subset(d0, np.flatnonzero(smp))
    n = base.n
    clv = p.opts.get('cluster', 2)
    if clv:
        cv = base.resolve(clv.split()[0])
        cx = base.cols[cv]
        keys = np.array([str(x) for x in cx]) if base.isstr(cv) else cx
        ug, inv = np.unique(keys, return_inverse=True)
        draws = [np.flatnonzero(inv != g) for g in range(len(ug))]
    else:
        allidx = np.arange(n)
        draws = [np.delete(allidx, i) for i in range(n)]
    R, marks = _rep_loop(ip, base, inner, pairs, draws)
    if not p.opts.has('nodots', 4):
        ip.txt('\n' + _dots(f'Jackknife replications ({comma_int(len(draws))})', marks))
    good = ~np.isnan(R).any(axis=1)
    Rg = R[good]
    m = len(Rg)
    D = Rg - Rg.mean(axis=0)
    V = (m - 1) / m * (D.T @ D)
    extra = []
    if not eclass and 'N' in full_r.scalars:
        extra = [('n()', 'r(N)')]
    _post_rep(ip, 'jackknife', inner, pairs, obs, V, R, full_est, full_r, n, m, lev, stat='t', df=m - 1,
              extra=extra)


alias('jackknife', 'jknife', 'jack', 'jackknif')


def _post_rep(ip, kind, inner, pairs, obs, V, R, full_est, full_r, n, reps_ok, lev, stat, df, extra=None):
    bonly = full_est is not None and _is_b_only(pairs)
    names = [coef for _, _, coef in pairs] if bonly else [nm for nm, _, _ in pairs]
    est = {'names': names, 'b': obs.copy(), 'V': V, 'colinfo': None, 'df_r': df,
           'depvar': full_est.get('depvar', '') if bonly else '', 'sample': None, 'cmd': kind, 'stat': stat,
           'vce': kind, 'scalars': {'N': n, 'N_reps': reps_ok}, 'macros': {'cmd': kind, 'command': inner,
                                                                          'vce': kind}}
    if df is not None:
        est['scalars']['df_r'] = df
    est['rep_values'] = R
    est['rep_pairs'] = pairs
    est['rep_inner'] = inner
    est['rep_bonly'] = bonly
    est['rep_title'] = ((full_est.get('macros') or {}).get('title') or _EST_TITLES.get(full_est.get('cmd', ''), '')) if bonly else ''
    title_cmd = (full_est or {}).get('cmd', '')
    if bonly:
        est['rhs_tokens'] = full_est.get('rhs_tokens')
        est['levels'] = full_est.get('levels')
        est['predict'] = full_est.get('predict')
        est['sample'] = full_est.get('sample')
    se = np.sqrt(np.maximum(np.diag(V), 0))

    def replay(ip_):
        ip_.txt('\n')
        if bonly:
            title = (full_est.get('macros') or {}).get('title') or _EST_TITLES.get(title_cmd, 'Results')
            sc = full_est.get('scalars', {})
            rows = [('Number of obs', comma_int(n)), ('Replications', comma_int(reps_ok))]
            slopes = [j for j, nm in enumerate(names) if nm != '_cons']
            if slopes:
                bb = obs[slopes]
                VV = V[np.ix_(slopes, slopes)]
                try:
                    W = float(bb @ np.linalg.pinv(VV) @ bb)
                    q = int(np.linalg.matrix_rank(VV))
                except Exception:  # noqa: BLE001
                    W, q = np.nan, len(slopes)
                if stat == 'z':
                    rows += [(f'Wald chi2({q})', f'{W:.2f}'), ('Prob > chi2', f'{sps.chi2.sf(W, q):.4f}')]
                else:
                    F = W / q if q else np.nan
                    rows += [(f'F({q}, {df})', f'{F:.2f}'), ('Prob > F', f'{sps.f.sf(F, q, df):.4f}')]
            for key, lab in (('r2', 'R-squared'), ('r2_a', 'Adj R-squared'), ('rmse', 'Root MSE'),
                             ('r2_p', 'Pseudo R2')):
                v = sc.get(key)
                if v is not None and v == v:
                    rows.append((lab, f'{v:.4f}'))
            _right_block(ip_, title, rows)
        else:
            title = 'Bootstrap results' if kind == 'bootstrap' else 'Jackknife results'
            _right_block(ip_, title, [('Number of obs', comma_int(n)), ('Replications', comma_int(reps_ok))])
            _header_lines(ip_, inner, pairs, extra)
        ip_.txt('\n')
        ip_.txt('-' * 78 + '\n')
        dv = est['depvar'] if bonly else ''
        tail = '     [95% conf. interval]' if lev == 95 else f'     [{lev:g}% conf. interval]'
        if kind == 'bootstrap':
            ip_.txt(f'{"":>12} |   Observed   Bootstrap                         Normal-based\n')
            ip_.txt(f'{abbrev(dv, 12):>12} | coefficient  std. err.      z    P>|z|{tail}\n')
        else:
            ip_.txt(f'{"":>12} |              Jackknife\n')
            ip_.txt(f'{abbrev(dv, 12):>12} | Coefficient  std. err.      t    P>|t|{tail}\n')
        coef_table(ip_, est, stat, level=lev, header=False)
    est['replay'] = replay
    ip.set_estimation(est)
    replay(ip)


def _pctile(x, pct):
    """Stata's default (_pctile) percentile definition."""
    x = np.sort(x[~np.isnan(x)])
    n = len(x)
    if n == 0:
        return np.nan
    P = n * pct / 100.0
    i = int(math.floor(P))
    if abs(P - i) < 1e-12:
        if i <= 0:
            return x[0]
        if i >= n:
            return x[-1]
        return (x[i - 1] + x[i]) / 2
    return x[min(i, n - 1)]


def estat_bootstrap(ip, opts):
    est = ip.est
    if not est or est.get('cmd') != 'bootstrap':
        raise StataError('estat bootstrap requires bootstrap results', 321)
    o = Options(opts)
    want = [k for k in ('percentile', 'bc', 'normal', 'bca') if o.has(k, 1 if k != 'bc' else 2)]
    if o.has('all'):
        want = ['normal', 'percentile', 'bc']
    if not want:
        want = ['bc']
    R = est['rep_values']
    good = ~np.isnan(R).any(axis=1)
    R = R[good]
    obs = est['b']
    se = np.sqrt(np.maximum(np.diag(est['V']), 0))
    bias = R.mean(axis=0) - obs
    lev = 95
    a = (100 - lev) / 2
    z = sps.norm.ppf(1 - a / 100)
    ip.txt('\n')
    pairs = est['rep_pairs']
    if est.get('rep_bonly'):
        pass
    _right_block2(ip, est.get('rep_title') or 'Bootstrap results', [('Number of obs', comma_int(est['scalars']['N'])),
                                            ('Replications', comma_int(len(R)))])
    if not est.get('rep_bonly'):
        _header_lines(ip, est['rep_inner'], pairs)
    ip.txt('\n' + '-' * 78 + '\n')
    ip.txt(f'{"":>12} |    Observed               Bootstrap\n')
    ip.txt(f'{abbrev(est.get("depvar", ""), 12):>12} | coefficient       Bias    std. err.  [95% conf. interval]\n')
    ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
    keys = []
    for j, nm in enumerate(est['names']):
        first = True
        for w in want:
            if w == 'normal':
                lo, hi, tag = obs[j] - z * se[j], obs[j] + z * se[j], '(N)'
            elif w == 'percentile':
                lo, hi, tag = _pctile(R[:, j], a), _pctile(R[:, j], 100 - a), '(P)'
            else:
                p0 = np.mean(R[:, j] < obs[j])
                z0 = sps.norm.ppf(p0) if 0 < p0 < 1 else np.nan
                p1, p2 = sps.norm.cdf(2 * z0 - z) * 100, sps.norm.cdf(2 * z0 + z) * 100
                lo, hi, tag = _pctile(R[:, j], p1), _pctile(R[:, j], p2), '(BC)'
            if tag not in keys:
                keys.append(tag)
            if first:
                ip.txt(f'{abbrev(nm, 12):>12} |')
                ip.res(f'{g_fmt(obs[j], 10):>12}{g_fmt(bias[j], 9):>11}'
                       f'{g_fmt(se[j], 10):>12}{g_fmt(lo, 9):>12}{g_fmt(hi, 9):>11}')
                first = False
            else:
                ip.txt(f'{"":>12} |')
                ip.res(f'{"":>35}{g_fmt(lo, 9):>12}{g_fmt(hi, 9):>11}')
            ip.txt(f'   {tag}\n')
    ip.txt('-' * 78 + '\n')
    lab = {'(N)': 'N: Normal', '(P)': 'P: Percentile', '(BC)': 'BC: Bias-corrected'}
    ip.txt('Key: ' + '\n     '.join(lab[k] for k in keys) + '\n')


def _right_block2(ip, left, rows):
    """estat bootstrap header: labels padded to 17, values width 10 (Stata's wide layout)."""
    for i, (k, v) in enumerate(rows):
        lft = left if i == 0 else ''
        ip.txt(f'{lft:<48}{k:<17} = ')
        ip.res(f'{v:>10}\n')


# ================================================================ statsby
@command('statsby')
def cmd_statsby(ip, cmd, rest, by, inner=None):
    if inner is None:
        raise StataError('statsby requires a command after the colon', 198)
    p = parse_command(rest)
    byv = p.opts.get('by')
    if not byv:
        raise StataError('option by() required', 198)
    d0 = ip.data
    byvars = d0.expand_varlist(byv.split())
    items = _norm_explist(p.body)
    eclass = _eclass_run(ip, inner)
    ip.txt(f'(running {inner.split()[0]} on estimation sample)\n')
    if not items:
        items = ['_b'] if eclass else []
        if not items:
            raise StataError('expression list required', 198)
    pairs = _expand_explist(ip, items, '_stat')
    _header_lines(ip, inner, pairs if p.body.strip() and '_b' not in items and '_se' not in items else [],
                  [('By', ' '.join(byvars))])
    ip.txt('\n')
    ds = d0.copy()
    order = np.lexsort([np.where(np.isnan(ds.cols[v]), np.inf, ds.cols[v]) if not ds.isstr(v)
                        else np.array([str(x) for x in ds.cols[v]]) for v in reversed(byvars)])
    ds = _subset(ds, order)
    gid, start, size, pos = ip.by_groups(byvars, ds)
    G = int(gid.max()) + 1 if ds.n else 0
    rows, marks, keys = [], [], []
    orig = ip.data
    try:
        for g in range(G):
            idx = np.flatnonzero(gid == g)
            ip.data = _subset(ds, idx)
            ok = _run_quiet(ip, inner)
            rows.append(_eval_list(ip, pairs) if ok else np.full(len(pairs), np.nan))
            marks.append('.' if ok else 'x')
            keys.append(idx[0])
    finally:
        ip.data = orig
    ip.txt('Statsby groups:\n' if not p.opts.has('nodots', 4) else '')
    if not p.opts.has('nodots', 4):
        s = ''.join(marks)
        for k in range(0, len(s), 50):
            ip.txt(s[k:k + 50] + '\n')
    from .data import Data
    nd = Data()
    nd.set_obs(G)
    for v in byvars:
        nd.add_var(v, ds.cols[v][keys], ds.types[v])
        nd.varlab[v] = ds.varlab.get(v, '')
        if v in ds.vallab:
            nd.vallab[v] = ds.vallab[v]
            nd.labels[ds.vallab[v]] = ds.labels.get(ds.vallab[v], {})
    Rm = np.array(rows) if rows else np.zeros((0, len(pairs)))
    for j, (nm, ex, _) in enumerate(pairs):
        nd.add_var(nm, Rm[:, j], 'float')
        nd.varlab[nm] = ex
    if p.opts.has('clear') or True:
        ip.data = nd


alias('statsby', 'statsb')
