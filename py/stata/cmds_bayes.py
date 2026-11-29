"""bayes: prefix for dsge, dsgenl and regress; bayesstats, bayesgraph, bayestest interval.

Follows [BAYES] bayesmh Methods and formulas:
  * adaptive random-walk Metropolis-Hastings, one block for all dsge/dsgenl parameters, one block for
    the regression coefficients and one for {sigma2} with bayes: regress;
  * adaptation every 100 iterations, at most max(25, burnin/100) and at least 5 adaptations;
    AR_k = (1-0.75) AR_{k-1} + 0.75 * (mean acceptance probability since the last adaptation),
    rho_k = rho_{k-1} exp(beta_k (invnormal(AR_k/2) - invnormal(TAR/2))),
    Sigma_k = (1-beta_k) Sigma_{k-1} + beta_k * empirical covariance, beta_k = 0.8 / k^0;
    TAR = 0.44 for one parameter, 0.234 for a block of several; adaptation stops for a block once
    |AR_k - TAR| < 0.01; initial scale 2.38/sqrt(d), initial covariance the identity;
  * posterior summaries: sd with T-1, MCSE = sd/sqrt(ESS), ESS from autocorrelations summed until
    |rho_k| < corrtol (0.01) or lag corrlag (min(500, T/2)), percentiles with Stata's rule
    (average of two order statistics when T*q is an integer), HPD as the shortest interval;
  * log marginal likelihood by the Laplace-Metropolis approximation
    p/2 log(2 pi) + 1/2 log|Cov| + max log posterior over the sample; DIC = 2*mean(D) - D(mean).
The random-number generator differs from Stata's, so posterior summaries agree with Stata only up to
Monte Carlo error."""
import math
import os
import re

import numpy as np
import scipy.linalg as sla
import scipy.special as ssp
import scipy.stats as sps

from .errors import StataError
from .fmt import g_fmt, comma_int, abbrev
from .interp import command
from .syntax import find_top
from . import expr as E

LOG2PI = math.log(2 * math.pi)
METHOD = 'Random-walk Metropolis–Hastings sampling'


# ====================================================================== option parsing
def _tokens(s):
    """Top-level option tokens: [(name, arg-or-None)], arguments kept verbatim."""
    out = []
    i, n = 0, len(s)
    while i < n:
        while i < n and (s[i].isspace() or s[i] == ','):
            i += 1
        if i >= n:
            break
        m = re.match(r'[A-Za-z_][A-Za-z0-9_]*', s[i:])
        if not m:
            raise StataError(f'invalid option {s[i:].split()[0]}', 198)
        name = m.group(0)
        i += len(name)
        arg = None
        if i < n and s[i] == '(':
            depth, j = 0, i
            while j < n:
                c = s[j]
                if c == '"':
                    k = s.find('"', j + 1)
                    j = n if k < 0 else k
                elif c in '({[':
                    depth += 1
                elif c in ')}]':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            arg = s[i + 1:j]
            i = j + 1
        out.append((name, arg))
    return out


_OPT_ABBR = [('mcmcsize', 5), ('burnin', 5), ('thinning', 4), ('rseed', 5), ('initial', 4), ('prior', 5),
             ('block', 5), ('nodots', 6), ('dots', 4), ('saving', 4), ('clevel', 4), ('hpd', 3),
             ('nomodelsummary', 9), ('notable', 5), ('noheader', 5), ('igammaprior', 11),
             ('normalprior', 11), ('adaptation', 5), ('scale', 5), ('covariance', 5), ('corrlag', 7),
             ('corrtol', 7), ('batch', 5), ('noblocking', 7), ('dryrun', 6), ('title', 2),
             ('initsummary', 8), ('blocksummary', 8), ('nomleinitial', 12), ('level', 1),
             ('noshow', 6), ('show', 4), ('exclude', 7), ('noisily', 3), ('nchains', 7),
             ('initrandom', 10), ('search', 6), ('chainsdetail', 12)]


def _canon(name):
    for full, k in _OPT_ABBR:
        if full.startswith(name) and len(name) >= k:
            return full
    return name


# ====================================================================== priors
class Prior:
    def __init__(self, dist, args, text):
        self.dist, self.args, self.text = dist, args, text
        a = args
        need = {'uniform': 2, 'normal': 2, 'lognormal': 2, 'beta': 2, 'gamma': 2, 'igamma': 2,
                'exponential': 1, 'chi2': 1, 'tdistribution': 3, 'cauchy': 2, 'laplace': 2, 'pareto': 2,
                'flat': 0, 'jeffreys': 0, 'logistic': 2}
        if dist not in need:
            raise StataError(f'prior distribution {dist}() not supported by Stata Web', 198)
        if len(a) != need[dist]:
            raise StataError(f'invalid prior {text}', 198)
        if dist == 'uniform' and not a[0] < a[1]:
            raise StataError(f'invalid prior {text}: lower bound must be less than upper bound', 198)
        if dist in ('beta', 'gamma', 'igamma', 'pareto') and not (a[0] > 0 and a[1] > 0):
            raise StataError(f'invalid prior {text}', 198)
        if dist in ('normal', 'lognormal') and not a[1] > 0:
            raise StataError(f'invalid prior {text}: variance must be positive', 198)
        self.f = getattr(self, '_' + dist)
        if dist == 'uniform':
            self._c = -math.log(a[1] - a[0])
        elif dist in ('normal', 'lognormal'):
            self._c = -0.5 * (LOG2PI + math.log(a[1]))
        elif dist == 'beta':
            self._c = -ssp.betaln(a[0], a[1])
        elif dist == 'gamma':
            self._c = -a[0] * math.log(a[1]) - math.lgamma(a[0])
        elif dist == 'igamma':
            self._c = a[0] * math.log(a[1]) - math.lgamma(a[0])

    # log densities (Stata parameterisations)
    def _uniform(self, x):
        return self._c if self.args[0] <= x <= self.args[1] else -math.inf

    def _normal(self, x):
        m, v = self.args
        return self._c - (x - m) ** 2 / (2 * v)

    def _lognormal(self, x):
        m, v = self.args
        return self._c - math.log(x) - (math.log(x) - m) ** 2 / (2 * v) if x > 0 else -math.inf

    def _beta(self, x):
        a, b = self.args
        return self._c + (a - 1) * math.log(x) + (b - 1) * math.log1p(-x) if 0 < x < 1 else -math.inf

    def _gamma(self, x):
        a, b = self.args
        return self._c + (a - 1) * math.log(x) - x / b if x > 0 else -math.inf

    def _igamma(self, x):
        a, b = self.args
        return self._c - (a + 1) * math.log(x) - b / x if x > 0 else -math.inf

    def _exponential(self, x):
        b = self.args[0]
        return -math.log(b) - x / b if x >= 0 else -math.inf

    def _chi2(self, x):
        k = self.args[0]
        return (k / 2 - 1) * math.log(x) - x / 2 - k / 2 * math.log(2) - math.lgamma(k / 2) if x > 0 else -math.inf

    def _tdistribution(self, x):
        mu, s2, df = self.args
        return float(sps.t.logpdf(x, df, mu, math.sqrt(s2)))

    def _cauchy(self, x):
        return float(sps.cauchy.logpdf(x, self.args[0], self.args[1]))

    def _laplace(self, x):
        return float(sps.laplace.logpdf(x, self.args[0], self.args[1]))

    def _logistic(self, x):
        return float(sps.logistic.logpdf(x, self.args[0], self.args[1]))

    def _pareto(self, x):
        a, b = self.args
        return math.log(a) + a * math.log(b) - (a + 1) * math.log(x) if x >= b else -math.inf

    def _flat(self, x):
        return 0.0

    def _jeffreys(self, x):
        return -math.log(x) if x > 0 else -math.inf

    def logpdf(self, x):
        try:
            v = self.f(float(x))
        except (ValueError, OverflowError, ZeroDivisionError):
            return -math.inf
        return v if v == v else -math.inf

    def mean(self):
        """Stata's _dsgebayes: prior means used as starting values (igamma: 1, others 0.2)."""
        d, a = self.dist, self.args
        if d == 'beta':
            return a[0] / (a[0] + a[1])
        if d == 'gamma':
            return a[0] * a[1]
        if d == 'igamma':
            return 1.0
        if d == 'uniform':
            return a[0] + (a[1] - a[0]) / 2
        return 0.2

    def draw(self, rng):
        d, a = self.dist, self.args
        if d == 'uniform':
            return rng.uniform(a[0], a[1])
        if d == 'normal':
            return rng.normal(a[0], math.sqrt(a[1]))
        if d == 'lognormal':
            return math.exp(rng.normal(a[0], math.sqrt(a[1])))
        if d == 'beta':
            return rng.beta(a[0], a[1])
        if d == 'gamma':
            return rng.gamma(a[0], a[1])
        if d == 'igamma':
            return 1.0 / rng.gamma(a[0], 1.0 / a[1])
        if d == 'exponential':
            return rng.exponential(a[0])
        if d == 'chi2':
            return rng.chisquare(a[0])
        return None


def _num(ip, s):
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        v = ip.eval_scalar(s)
        return float(v)


def _parse_dist(ip, spec):
    spec = spec.strip()
    m = re.match(r'^([A-Za-z]\w*)\s*(?:\((.*)\))?\s*$', spec, re.S)
    if not m:
        raise StataError(f'invalid prior specification {spec}', 198)
    nm = m.group(1).lower()
    full = None
    for cand, k in (('uniform', 4), ('normal', 4), ('lognormal', 7), ('beta', 4), ('gamma', 5),
                    ('igamma', 6), ('exponential', 3), ('chi2', 4), ('tdistribution', 5), ('cauchy', 6),
                    ('laplace', 7), ('pareto', 6), ('flat', 4), ('jeffreys', 8), ('logistic', 8)):
        if cand.startswith(nm) and len(nm) >= min(k, len(cand)):
            full = cand
            break
    if full is None:
        raise StataError(f'unknown prior distribution {nm}()', 198)
    args = []
    if m.group(2) is not None and m.group(2).strip():
        args = [_num(ip, a) for a in _split_commas(m.group(2))]
    text = re.sub(r'\s+', '', spec)
    if full != nm:
        text = full + text[len(nm):]
    return Prior(full, args, text)


def _split_commas(s):
    out, depth, cur = [], 0, ''
    for c in s:
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        if c == ',' and depth == 0:
            out.append(cur)
            cur = ''
        else:
            cur += c
    out.append(cur)
    return out


# ====================================================================== parameter references
def _brace_groups(s):
    """'{a} {b c} {eq:x y}' -> list of inner strings."""
    out = []
    i = 0
    while i < len(s):
        if s[i] == '{':
            depth, j = 0, i
            while j < len(s):
                if s[j] == '{':
                    depth += 1
                elif s[j] == '}':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            out.append(s[i + 1:j].strip())
            i = j + 1
        else:
            i += 1
    return out


def _resolve_refs(bm, s, allow_all=True):
    """Parameter references -> list of indices into bm.names (Stata order kept as written)."""
    s = s.strip()
    if allow_all and s in ('_all', ''):
        return list(range(len(bm.names)))
    idx = []
    groups = _brace_groups(s)
    if not groups:
        raise StataError(f'invalid parameter specification {s}', 198)
    for g in groups:
        if ':' in g and '(' not in g.split(':')[0]:
            eq, rest = g.split(':', 1)
            eq = eq.strip()
            items = rest.split()
            if not items:
                cand = [j for j, nm in enumerate(bm.names) if bm.eqs[j] == eq]
                if not cand:
                    raise StataError(f'parameter {{{g}}} not found', 198)
                idx += cand
                continue
            for it in items:
                full = f'{eq}:{it}'
                if full not in bm.names:
                    raise StataError(f'parameter {{{full}}} not found', 198)
                idx.append(bm.names.index(full))
        else:
            for it in _split_names(g):
                if it in bm.names:
                    idx.append(bm.names.index(it))
                    continue
                alt = [j for j, nm in enumerate(bm.names) if bm.disp[j] == it and bm.eqs[j] is None]
                if not alt:
                    raise StataError(f'parameter {{{it}}} not found', 198)
                idx.append(alt[0])
    out = []
    for j in idx:
        if j not in out:
            out.append(j)
    return out


def _split_names(g):
    """'rho phi' or 'sd(e.z)' -> names (parentheses kept together)."""
    out, cur, depth = [], '', 0
    for c in g:
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        if c.isspace() and depth == 0:
            if cur:
                out.append(cur)
            cur = ''
        else:
            cur += c
    if cur:
        out.append(cur)
    return out


# ====================================================================== model definitions
class BModel:
    """names: canonical parameter names; eqs: equation (or None); disp: label in tables."""
    kind = ''


def _dsge_model(ip, kind, inner_rest, priors_given):
    """Set up bayes: dsge / dsgenl as Stata's _dsgebayes does: solve the model once at the prior means
    (dsge ..., solve noidencheck from(means)) and use its parameter vector as the initial state."""
    from . import cmds_dsge as D
    s = inner_rest.strip()
    k = find_top(s, ',')
    main = s if k < 0 else s[:k]
    dopts = s[k + 1:] if k >= 0 else ''
    toks = _tokens(dopts)
    for nm, arg in toks:
        cn = D._canon_opt(nm)
        if cn == 'constraints':
            raise StataError('constraints() not allowed', 198)
    has_from = any(D._canon_opt(nm) == 'from' for nm, _ in toks)
    keep = [nm + (f'({a})' if a is not None else '') for nm, a in toks
            if D._canon_opt(nm) not in ('solve', 'noidencheck', 'nolog', 'log', 'from', 'level')]
    fromtxt = ''
    if has_from:
        fromtxt = [f'from({a})' for nm, a in toks if D._canon_opt(nm) == 'from'][0]
    return main, keep, fromtxt, has_from


def _build_dsge(ip, kind, inner_rest, user_priors, igam, initial_given):
    from . import cmds_dsge as D
    main, keep, fromtxt, has_from = _dsge_model(ip, kind, inner_rest, user_priors)
    # means of the user priors as from() values (names as written in prior())
    if not has_from:
        vals = []
        for refs, pr in user_priors:
            for g in _brace_groups(refs):
                for it in _split_names(g):
                    vals.append(f'{it}={repr(float(pr.mean()))}')
        fromtxt = f'from({" ".join(vals)})' if vals else ''
    opts = ' '.join(keep + ['solve', 'noidencheck'] + ([fromtxt] if fromtxt else []))
    if not has_from and not initial_given:
        ip.txt('note: initial parameter vector set to means of priors.\n')
    q, nz = ip.quiet, ip.noisy
    ip.quiet, ip.noisy = q + 1, 0
    try:
        D._run(ip, kind, f'{main}, {opts}')
    finally:
        ip.quiet, ip.noisy = q, nz
    est = ip.est
    fit = est['_fit']
    bm = BModel()
    bm.kind = kind
    bm.fit = fit
    bm.names = list(fit.pnames)
    bm.eqs = [None] * len(bm.names)
    bm.disp = list(bm.names)
    bm.init = np.asarray(fit.theta, float).copy()
    bm.N = fit.N
    bm.mask = fit.mask.copy()
    bm.title = 'Bayesian linear DSGE model' if kind == 'dsge' else 'Bayesian first-order DSGE model'
    m = fit.m
    # several observed variables: one per line, right-aligned, the last carries "~ dsgell(...)";
    # Stata's 78-column paragraph puts a space at column 79 of a longer line
    obs = list(m.observed)
    w = max(len(v) for v in obs)
    last = f'  {obs[-1]:>{w}} ~ dsgell({",".join("{" + n + "}" for n in bm.names)})'
    if len(last) > 78:
        last = last[:78] + ' ' + last[78:]
    bm.lik = '\n'.join([f'{v:>{w}}' for v in obs[:-1]] + [last[2:]]) if len(obs) > 1 else last[2:]
    if len(obs) > 1:
        bm.lik = bm.lik.replace('\n', '\n  ')
    bm.lik_footnotes = []
    bm.default_prior = lambda j: (Prior('igamma', list(igam), f'igamma({g_fmt(igam[0], 9).strip()},'
                                                         f'{g_fmt(igam[1], 9).strip()})')
                                  if bm.names[j].startswith('sd(e.') else None)
    bm.blocks = [list(range(len(bm.names)))]
    bm.sample_macros = (est['macros'].get('tmins'), est['macros'].get('tmaxs'))
    bm.tmin = est['scalars']['tmin']
    bm.tmax = est['scalars']['tmax']
    bm.dsge_macros = {'dsge_shock': ' ' + ' '.join('e.' + v for v in m.shocked),
                      'dsge_state': ' '.join(m.states), 'dsge_observed': ' '.join(m.observed),
                      'dsge_control': ' '.join(m.controls), 'tsfmt': est['macros'].get('tsfmt', '%9.0g')}
    bm.loglik = _dsge_fast_ll(m, fit.Y, len(m.params))
    bm.postvars = [f'eq0_p{j + 1}' for j in range(len(bm.names))]
    bm.saving_before = False
    bm.cmdname = kind
    bm.depvar = ' '.join(m.observed)
    return bm


def _build_regress(ip, inner_rest, user_priors, normsd, igam):
    from .syntax import parse_command
    p = parse_command(inner_rest)
    if p.weight:
        raise StataError('weights not allowed', 101)
    for nm in p.opts.names():
        if nm.startswith('vce') or nm in ('robust', 'cluster'):
            raise StataError(f'option {nm}() not allowed', 198)
    q, nz = ip.quiet, ip.noisy
    ip.quiet, ip.noisy = q + 1, 0
    try:
        ip.dispatch('regress ' + inner_rest)
    finally:
        ip.quiet, ip.noisy = q, nz
    est = ip.est
    f = est['fit']
    dep = f.depvar
    act = list(f.active)
    X = np.asarray(f.Xfull, float)[:, act]
    y = np.asarray(f.y, float)
    cn = [f.info[j].name for j in act]
    bm = BModel()
    bm.kind = 'regress'
    bm.names = [f'{dep}:{c}' for c in cn] + ['sigma2']
    bm.eqs = [dep] * len(cn) + [None]
    bm.disp = cn + ['sigma2']
    b = np.asarray(f.b, float)
    names_all = list(f.names)
    binit = [b[names_all.index(c)] if c in names_all else b[j] for j, c in zip(act, cn)]
    bm.init = np.array(binit + [float(f.s2)], float)
    bm.N = int(f.N)
    bm.mask = np.asarray(f.mask).copy()
    bm.title = 'Bayesian linear regression'
    bm.lik = f'{dep} ~ regress(xb_{dep},{{sigma2}})'
    bm.lin_form = f'xb_{dep}'
    ncoef = len(cn)
    bm.ncoef = ncoef
    bm.nocons = bool(f.nocons)
    nvar = normsd ** 2
    bm.default_prior = lambda j: (Prior('normal', [0.0, nvar], f'normal(0,{g_fmt(nvar, 9).strip()})')
                                  if j < ncoef else
                                  Prior('igamma', list(igam), f'igamma({g_fmt(igam[0], 9).strip()},'
                                                              f'{g_fmt(igam[1], 9).strip()})'))
    bm.blocks = [list(range(ncoef)), [ncoef]]
    n = len(y)

    def loglik(th):
        s2 = th[ncoef]
        if not s2 > 0:
            return -math.inf
        e = y - X @ th[:ncoef]
        return -0.5 * (n * (LOG2PI + math.log(s2)) + float(e @ e) / s2)
    bm.loglik = loglik
    bm.postvars = [f'eq1_p{j + 1}' for j in range(ncoef)] + ['eq0_p1']
    bm.saving_before = True
    bm.cmdname = 'regress'
    bm.depvar = dep
    bm.command = 'regress ' + inner_rest.strip()
    bm.normsd, bm.igam = normsd, igam
    return bm


# ====================================================================== fast DSGE likelihood
def _vec_funcs(m):
    """One function per equation that always returns an array over the perturbation columns."""
    key = tuple(m.src)
    if getattr(m, '_vec_key', None) != key:
        from .cmds_dsge import _ENV
        env = dict(_ENV)
        m._vec_funcs = [eval('lambda V, VF, P, Z0: (' + c + ') + Z0', env) for c in m.src]
        m._vec_key = key
    return m._vec_funcs


def _linearize_vec(m, P, ss):
    """Complex-step Jacobians of all equations at once: columns 0..n-1 perturb the current variables,
    n..2n-1 the leads (same arithmetic as cmds_dsge.linearize, one evaluation per equation)."""
    n = len(m.vars)
    h = 1e-30
    if m.loglin and m.kind == 'dsgenl':
        sc = np.asarray(ss, float)
    else:
        sc = np.ones(n)
    hh = h * np.where(sc != 0, np.abs(sc), 1.0)
    base = np.asarray(ss, complex)
    Bm = np.repeat(base[:, None], n, axis=1)
    Vp = Bm + np.diag(1j * hh)
    V = np.concatenate([Vp, Bm], axis=1)
    VF = np.concatenate([Bm, Vp], axis=1)
    Z0 = np.zeros(2 * n, complex)
    with np.errstate(all='ignore'):
        J = np.array([f(V, VF, P, Z0) for f in _vec_funcs(m)]).imag
    with np.errstate(all='ignore'):
        J = J / np.concatenate([hh, hh]) * np.concatenate([sc, sc])
    return J[:, n:], -J[:, :n]


class _NonLin(Exception):
    pass


class _Sc:
    """Scalar code fragment in the parameters P (num is set for numeric constants)."""
    __slots__ = ('code', 'num')

    def __init__(self, code, num=None):
        self.code, self.num = code, num


def _sc_num(v):
    return _Sc(repr(float(v)), float(v))


def _sc_bin(a, b, op):
    if a.num is not None and b.num is not None:
        try:
            return _sc_num({'+': a.num + b.num, '-': a.num - b.num, '*': a.num * b.num,
                            '/': a.num / b.num, '**': a.num ** b.num}[op])
        except (ZeroDivisionError, OverflowError, ValueError):
            pass
    if op == '*':
        if a.num == 0 or b.num == 0:
            return _sc_num(0.0)
        if a.num == 1:
            return b
        if b.num == 1:
            return a
    if op in '+-':
        if b.num == 0:
            return a
        if a.num == 0 and op == '+':
            return b
    return _Sc(f'({a.code}{op}{b.code})')


class _Lf:
    """Linear form sum_k c_k * var_k + c0 with coefficients in P; products of two non-constant forms
    (a nonlinear model) raise _NonLin."""
    __slots__ = ('t', 'c')

    def __init__(self, t=None, c=None):
        self.t = t or {}
        self.c = c if c is not None else _sc_num(0.0)

    @staticmethod
    def w(o):
        if isinstance(o, _Lf):
            return o
        return _Lf(None, _sc_num(o))

    def _add(self, o, sign):
        o = _Lf.w(o)
        t = dict(self.t)
        for k, v in o.t.items():
            t[k] = _sc_bin(t[k], v, sign) if k in t else (v if sign == '+' else _sc_bin(_sc_num(0.0), v, '-'))
        return _Lf(t, _sc_bin(self.c, o.c, sign))

    def __add__(self, o):
        return self._add(o, '+')

    def __radd__(self, o):
        return _Lf.w(o)._add(self, '+')

    def __sub__(self, o):
        return self._add(o, '-')

    def __rsub__(self, o):
        return _Lf.w(o)._add(self, '-')

    def __neg__(self):
        return _Lf.w(0.0)._add(self, '-')

    def __pos__(self):
        return self

    def _scale(self, k, op):
        return _Lf({kk: _sc_bin(v, k, op) for kk, v in self.t.items()}, _sc_bin(self.c, k, op))

    def __mul__(self, o):
        o = _Lf.w(o)
        if not o.t:
            return self._scale(o.c, '*')
        if not self.t:
            return o._scale(self.c, '*')
        raise _NonLin()

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _Lf.w(o)
        if o.t:
            raise _NonLin()
        return self._scale(o.c, '/')

    def __rtruediv__(self, o):
        return _Lf.w(o).__truediv__(self)

    def __pow__(self, o):
        o = _Lf.w(o)
        if self.t or o.t:
            if not self.t and False:
                pass
            if o.t or o.c.num != 1:
                raise _NonLin()
            return self
        return _Lf(None, _sc_bin(self.c, o.c, '**'))

    def __rpow__(self, o):
        return _Lf.w(o).__pow__(self)


def _lf_func(name):
    def f(x):
        x = _Lf.w(x)
        if x.t:
            raise _NonLin()
        if x.c.num is not None:
            import math as _m
            try:
                return _Lf(None, _sc_num({'log': _m.log, 'exp': _m.exp, 'sqrt': _m.sqrt, 'fabs': abs,
                                          'log10': _m.log10}[name](x.c.num)))
            except (ValueError, OverflowError):
                pass
        return _Lf(None, _Sc(f'_m.{name}({x.c.code})'))
    return f


def _linear_jac_fn(m):
    """For a linear dsge model: one compiled function P -> (A, B) with the structural coefficients
    written out in the parameters (float arithmetic, no differentiation at run time).  None when an
    equation is not linear in the variables."""
    key = ('lin',) + tuple(m.src)
    if getattr(m, '_lin_key', None) == key:
        return m._lin_fn
    m._lin_key = key
    m._lin_fn = None
    if m.kind != 'dsge':
        return None
    n = len(m.vars)
    env = {'_ln': _lf_func('log'), '_exp': _lf_func('exp'), '_sqrt': _lf_func('sqrt'),
           '_abs': _lf_func('fabs'), '_log10': _lf_func('log10'), 'np': None}
    V = [_Lf({('V', j): _sc_num(1.0)}) for j in range(n)]
    VF = [_Lf({('F', j): _sc_num(1.0)}) for j in range(n)]
    Pp = [_Lf(None, _Sc(f'P[{k}]')) for k in range(max(1, len(m.params)))]
    lines = ['def _jac(P):', '    A = _z((%d, %d))' % (n, n), '    B = _z((%d, %d))' % (n, n)]
    try:
        for i, code in enumerate(m.src):
            fn = eval('lambda V, VF, P: ' + code, dict(env))
            r = _Lf.w(fn(V, VF, Pp))
            for (kind, j), c in r.t.items():
                if c.num == 0:
                    continue
                if kind == 'F':
                    lines.append(f'    A[{i}, {j}] = {c.code}')
                else:
                    lines.append(f'    B[{i}, {j}] = -({c.code})')
    except (_NonLin, TypeError, ZeroDivisionError):
        return None
    lines.append('    return A, B')
    import math as _m
    g = {'_z': np.zeros, '_m': _m}
    try:
        exec('\n'.join(lines), g)
    except SyntaxError:
        return None
    m._lin_fn = g['_jac']
    return m._lin_fn


def _dlyap(H, Q):
    from scipy.linalg import lapack
    n = H.shape[0]
    K = (H[:, None, :, None] * H[None, :, None, :]).reshape(n * n, n * n)
    lu, piv, x, info = lapack.dgesv(np.eye(n * n) - K, Q.reshape(-1, 1))
    if info != 0:
        return None
    return x.reshape(n, n)


class _Acov:
    """Exact Gaussian log likelihood from the stationary autocovariances (same value as the Kalman
    filter started at the stationary distribution); fast for short samples."""

    def __init__(self, Y):
        self.Y = Y
        T, k = Y.shape
        self.T, self.k = T, k
        ii = np.arange(T)
        self.lag = np.abs(ii[:, None] - ii[None, :])
        self.low = ii[:, None] < ii[None, :]
        self.y = np.ascontiguousarray(Y.reshape(-1, 1))
        self.const = T * k * LOG2PI

    def __call__(self, Z, H, M, maxeig=None):
        from scipy.linalg import lapack
        nx = H.shape[0]
        T, k = self.T, self.k
        try:
            if maxeig is None and nx:
                maxeig = float(np.max(np.abs(np.linalg.eigvals(H))))
            if nx and maxeig >= 1 - 1e-9:
                return -math.inf
        except np.linalg.LinAlgError:
            return -math.inf
        P0 = _dlyap(H, M @ M.T)
        if P0 is None or not np.isfinite(P0).all():
            return -math.inf
        P0 = (P0 + P0.T) / 2
        # autocovariances Z H^h P0 Z' for h = 0..T-1 by doubling: [b, Hb], then H^2 [b, Hb], ...
        cols = P0 @ Z.T                     # nx x k
        Hp = H
        while cols.shape[1] < T * k:
            cols = np.concatenate([cols, Hp @ cols], axis=1)
            Hp = Hp @ Hp
        C = Z @ cols[:, :T * k]             # k x (T*k): block h = Z H^h P0 Z'
        if k == 1:
            S = C[0][self.lag]
        else:
            G = C.reshape(k, T, k).transpose(1, 0, 2)
            B4 = G[self.lag]
            B4[self.low] = np.swapaxes(B4[self.low], -1, -2)
            S = B4.transpose(0, 2, 1, 3).reshape(T * k, T * k)
        L, info = lapack.dpotrf(S, lower=1, clean=1)
        if info != 0:
            return -math.inf
        d = np.diagonal(L)
        if not (d > 0).all():
            return -math.inf
        w, info = lapack.dtrtrs(L, self.y, lower=1)
        if info != 0:
            return -math.inf
        v = -0.5 * (self.const + 2.0 * float(np.log(d).sum()) + float((w * w).sum()))
        return v if v == v and v != math.inf else -math.inf


_KS_TOL = 1e-13


class _KalmanSS:
    """Exact Kalman-filter log likelihood (stationary start) for long samples: the covariance
    recursion runs until it has converged, after which the filter is time invariant,
    x' = A x + B y with A = H (I - K Z), B = H K, so the remaining innovations
    v_t = y_t - Z A^s x_t0 - sum_m Z A^(m-1) B y_(t-m) are computed at once by convolution."""

    def __init__(self, Y):
        self.Y = Y
        self.T, self.k = Y.shape

    def __call__(self, Z, H, M, maxeig=None):
        T, k = self.T, self.k
        Y = self.Y
        nx = H.shape[0]
        if nx and maxeig is not None and maxeig >= 1 - 1e-9:
            return -math.inf
        Q = M @ M.T
        P = _dlyap(H, Q)
        if P is None or not np.isfinite(P).all():
            return -math.inf
        P = (P + P.T) / 2
        x = np.zeros(nx)
        ll = 0.0
        t = 0
        c0 = k * LOG2PI
        if k == 1:
            # one observable: scalar innovation variance, fewer array operations per period
            z = Z[0]
            y = Y[:, 0]
            Ht = H.T
            tol = _KS_TOL * max(1.0, float(np.abs(P).max()))
            while t < T:
                PZ = P @ z
                f = float(z @ PZ)
                if not f > 0:
                    return -math.inf
                Kv = PZ / f
                Pn = H @ (P - np.outer(Kv, PZ)) @ Ht + Q
                if np.abs(Pn - P).max() <= tol:
                    break
                v = y[t] - float(z @ x)
                ll -= 0.5 * (c0 + math.log(f) + v * v / f)
                x = H @ (x + Kv * v)
                P = (Pn + Pn.T) * 0.5
                t += 1
            ld = math.log(f)
            iF = np.array([[1.0 / f]])
            Kg = Kv[:, None]
        while t < T and k > 1:
            PZ = P @ Z.T
            F = Z @ PZ
            F = (F + F.T) / 2
            if k == 1:
                f = F[0, 0]
                if not f > 0:
                    return -math.inf
                ld = math.log(f)
                iF = np.array([[1.0 / f]])
            else:
                sg, ld = np.linalg.slogdet(F)
                if not sg > 0:
                    return -math.inf
                iF = np.linalg.inv(F)
            Kg = PZ @ iF
            Pn = H @ (P - Kg @ PZ.T) @ H.T + Q
            Pn = (Pn + Pn.T) / 2
            conv = np.abs(Pn - P).max() <= _KS_TOL * max(1.0, np.abs(P).max())
            if conv:
                break
            v = Y[t] - Z @ x
            ll += -0.5 * (c0 + ld + float(v @ iF @ v))
            x = H @ (x + Kg @ v)
            P = Pn
            t += 1
        if t < T:
            n = T - t
            A = H - H @ Kg @ Z
            B = H @ Kg
            R = Z.copy()                     # rows: Z A^s, s = 0..n-1 (blocks of k rows)
            Ap = A
            while R.shape[0] < n * k:
                R = np.concatenate([R, R @ Ap], axis=0)
                Ap = Ap @ Ap
            R = R[:n * k].reshape(n, k, nx)
            rem = Y[t:]
            pred = R @ x                     # n x k: Z A^s x_t0
            if n > 1:
                h = R[:n - 1] @ B            # lag m = 1..n-1: Z A^(m-1) B (k x k)
                if n <= 64:
                    for a in range(k):
                        for b in range(k):
                            pred[1:, a] += np.convolve(h[:, a, b], rem[:, b])[:n - 1]
                else:
                    L2 = 1 << int(math.ceil(math.log2(2 * n)))
                    Fh = np.fft.rfft(h, L2, axis=0)          # (f, k, k)
                    Fy = np.fft.rfft(rem, L2, axis=0)        # (f, k)
                    cv = np.fft.irfft(np.einsum('fab,fb->fa', Fh, Fy), L2, axis=0)[:n - 1]
                    pred[1:] += cv
            V = rem - pred
            if k == 1:
                q = float((V[:, 0] ** 2).sum()) * iF[0, 0]
            else:
                q = float(np.einsum('ti,ij,tj->', V, iF, V))
            ll += -0.5 * (n * (c0 + ld) + q)
        return ll if ll == ll and ll != math.inf else -math.inf


class _KSol:
    pass


def _ouc(alpha, beta):
    return abs(alpha) > abs(beta)


def _klein_fast(A, B, nx):
    """Klein (2000) solution of A E w' = B w by the ordered complex QZ (LAPACK zgges with the stable
    generalized eigenvalues |beta/alpha| < 1 first), as cmds_dsge.klein, with less overhead."""
    from scipy.linalg import lapack
    sol = _KSol()
    sol.ok = False
    try:
        r = lapack.zgges(_ouc, A, B, jobvsl=0, jobvsr=1, sort_t=1)
    except Exception:  # noqa: BLE001
        return None
    AA, BB, sdim, alpha, beta, vsl, Zm, work, info = r[:9]
    if info != 0:
        return sol
    aa = np.abs(alpha)
    bb = np.abs(beta)
    nst = int(np.count_nonzero(bb < aa))
    sol.nstable = nst
    sol.maxeig = float(np.max(bb[:nst] / aa[:nst])) if nst else 0.0
    if nst != nx or sdim != nx:
        return sol
    Zx = Zm[:nx, :nx]
    Zy = Zm[nx:, :nx]
    try:
        # H = Zx S11^-1 T11 Zx^-1 with S11 upper triangular; G = Zy Zx^-1
        W, inf1 = lapack.ztrtrs(AA[:nx, :nx], BB[:nx, :nx])[:2]
        lu, piv, iZ, inf2 = lapack.zgesv(Zx, np.eye(nx, dtype=complex))
    except Exception:  # noqa: BLE001
        return sol
    if inf1 != 0 or inf2 != 0:
        return sol
    G = (Zy @ iZ).real
    H = (Zx @ W @ iZ).real
    if not (np.isfinite(G).all() and np.isfinite(H).all()) or np.abs(iZ).max() > 1e12:
        return sol
    sol.G, sol.H, sol.ok = G, H, True
    return sol


_PIV = {}


def _klein_reduced(A, B, nx):
    """Klein solution after eliminating the static equations (rows of A that are zero).
    A static row b_s w = 0 holds at every date, so r controls w_s = S w_d can be substituted in the
    other rows, leads included; the reduced pencil has the same finite generalized eigenvalues and
    the same saddle-path solution, with a much smaller QZ problem."""
    n = A.shape[0]
    zr = ~A.any(axis=1)
    key = (n, nx, zr.tobytes())
    c = _PIV.get(key)
    if c is None:
        rs = np.flatnonzero(zr)
        r = len(rs)
        if r == 0 or r >= n - nx:
            _PIV[key] = c = False
        else:
            ctrl = np.arange(nx, n)
            try:
                _, _, piv = sla.qr(B[rs][:, ctrl], pivoting=True, mode='economic')
            except (ValueError, np.linalg.LinAlgError):
                piv = None
            if piv is None:
                _PIV[key] = c = False
            else:
                sel = np.sort(ctrl[piv[:r]])
                keep = np.setdiff1d(np.arange(n), sel)
                rd = np.setdiff1d(np.arange(n), rs)
                kc = keep[keep >= nx] - nx
                c = (rs, sel, keep, rd, np.ix_(rd, keep), np.ix_(rd, sel), np.ix_(rs, sel), np.ix_(rs, keep),
                     kc, sel - nx)
                _PIV[key] = c
    if c is False:
        return _klein_fast(A.astype(complex), B.astype(complex), nx)
    rs, sel, keep, rd, ik, isl, ss_, sk, kc, sc = c
    Bss = B[ss_]
    try:
        S = -np.linalg.solve(Bss, B[sk])
    except np.linalg.LinAlgError:
        return _klein_fast(A.astype(complex), B.astype(complex), nx)
    if not np.isfinite(S).all() or np.abs(S).max() > 1e10:
        return _klein_fast(A.astype(complex), B.astype(complex), nx)
    Ar = A[ik] + A[isl] @ S
    Br = B[ik] + B[isl] @ S
    sol = _klein_fast(Ar.astype(complex), Br.astype(complex), nx)
    if sol is None or not sol.ok:
        return sol
    ny = n - nx
    G = np.empty((ny, nx))
    G[kc] = sol.G
    G[sc] = S[:, :nx] + S[:, nx:] @ sol.G
    sol.G = G
    return sol


def _dsge_fast_ll(m, Y, npar):
    from . import cmds_dsge as D
    idx = [m.controls.index(v) for v in m.observed]
    nx = len(m.states)
    T, k = Y.shape
    # the autocovariance form needs a (T*k)-square Cholesky factor: cheaper than the Kalman loop in
    # Python up to several hundred observations
    acov = _Acov(Y) if T * k <= 40 else _KalmanSS(Y)
    shock_rows = [m.states.index(v) for v in m.shocked]
    m.ss_init = None
    jac = _linear_jac_fn(m)

    def ll(theta):
        P = np.asarray(theta[:npar], float)
        sd = np.asarray(theta[npar:], float)
        try:
            ss = D.steady_state(m, P, m.ss_init)
            if ss is None:
                return -math.inf
            if jac is not None:
                try:
                    A, B = jac(P)
                except (ZeroDivisionError, OverflowError, ValueError):
                    return -math.inf
            else:
                A, B = _linearize_vec(m, P, ss)
            if not (np.isfinite(A).all() and np.isfinite(B).all()):
                return -math.inf
            sol = _klein_reduced(A, B, nx)
            if sol is None or not sol.ok:
                return -math.inf
        except (StataError, ValueError, FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError):
            return -math.inf
        if m.kind == 'dsgenl':
            m.ss_init = ss
        Mx = np.zeros((nx, len(sd)))
        for j, r in enumerate(shock_rows):
            Mx[r, j] = sd[j]
        Z = sol.G[idx]
        if acov is not None:
            return acov(Z, sol.H, Mx, sol.maxeig)
        v = D.kalman_ll(Z, sol.H, Mx, Y)
        return float(v) if np.isfinite(v) else -math.inf
    return ll


# ====================================================================== the sampler
class _Blk:
    pass


def _chol(S):
    S = (S + S.T) / 2
    for j in range(8):
        try:
            L = np.linalg.cholesky(S + (0 if j == 0 else 10.0 ** (j - 12) * np.trace(S)) * np.eye(len(S)))
            if np.all(np.isfinite(L)):
                return L
        except np.linalg.LinAlgError:
            pass
    return None


def _mh(ip, bm, cfg, priors):
    p = len(bm.names)
    T0, T, thin = cfg['burnin'], cfg['mcmcsize'], cfg['thin']
    Ttot = T0 + (T - 1) * thin + 1
    every = cfg['every']
    maxiter, miniter = cfg['maxiter'], cfg['miniter']
    alpha, beta0, gamma, tol = cfg['alpha'], cfg['beta'], cfg['gamma'], cfg['tolerance']
    rng = ip.rng
    theta = np.asarray(cfg['init'], float).copy()
    lpv = np.array([priors[j].logpdf(theta[j]) for j in range(p)])
    llc = bm.loglik(theta) if np.all(np.isfinite(lpv)) else -math.inf
    if not (np.all(np.isfinite(lpv)) and np.isfinite(llc)):
        theta, lpv, llc = _search_feasible(ip, bm, priors, theta)
    blocks = []
    for bi, idx in enumerate(cfg['blocks']):
        b = _Blk()
        b.idx = np.asarray(idx, int)
        b.d = len(idx)
        b.tar = cfg['tarate'] if cfg['tarate'] is not None else (0.44 if b.d == 1 else 0.234)
        b.rho = cfg['scale'] / math.sqrt(b.d)
        b.Sig = np.eye(b.d)
        cov = cfg.get('covariance')
        if cov is not None:
            for a_, ia in enumerate(idx):
                for c_, ic in enumerate(idx):
                    if (ia, ic) in cov:
                        b.Sig[a_, c_] = cov[(ia, ic)]
        b.L = _chol(b.Sig)
        b.AR = b.tar
        b.k = 1
        b.done = maxiter <= 0
        b.mu = None
        b.sa = 0.0
        b.na = 0
        b.tlast = 0
        b.acc = 0
        b.ntry = 0
        blocks.append(b)
    nb = len(blocks)
    Zs = rng.standard_normal((Ttot, p))
    Us = rng.random((Ttot, nb))
    hist = np.empty((Ttot, p))
    keep = np.empty((T, p))
    keep_ll = np.empty(T)
    keep_lp = np.empty(T)
    kpos = 0
    dots = cfg['dots']
    dot_line = []
    cont_note = False
    lpsum = float(np.sum(lpv))
    ppf_tar = {}
    for t in range(1, Ttot + 1):
        for bi, b in enumerate(blocks):
            z = Zs[t - 1, b.idx]
            if b.L is None:
                step = b.rho * z
            else:
                step = b.rho * (b.L @ z)
            prop = theta.copy()
            prop[b.idx] = theta[b.idx] + step
            new_lp = np.array([priors[j].logpdf(prop[j]) for j in b.idx])
            if np.all(np.isfinite(new_lp)):
                lpsum_p = lpsum - float(np.sum(lpv[b.idx])) + float(np.sum(new_lp))
                llp = bm.loglik(prop)
                if np.isfinite(llp):
                    diff = (llp + lpsum_p) - (llc + lpsum)
                    a = 1.0 if diff >= 0 else math.exp(diff)
                else:
                    a = 0.0
            else:
                a = 0.0
            if a > 0 and Us[t - 1, bi] < a:
                theta = prop
                lpv[b.idx] = new_lp
                lpsum = lpsum_p
                llc = llp
                acc = True
            else:
                acc = False
            b.sa += a
            b.na += 1
            if t >= max(T0, 1):
                b.ntry += 1
                b.acc += int(acc)
        hist[t - 1] = theta
        if t > T0 and (t - T0 - 1) % thin == 0 and kpos < T:
            keep[kpos] = theta
            keep_ll[kpos] = llc
            keep_lp[kpos] = llc + lpsum
            kpos += 1
        adapted = False
        if t % every == 0 and not blocks[0].done and blocks[0].k <= maxiter:
            # the tolerance criterion is applied to all blocks together: adaptation stops once every
            # block's acceptance rate is within tolerance of its target (after miniter adaptations)
            for b in blocks:
                arh = b.sa / b.na if b.na else 0.0
                b.AR = (1 - alpha) * b.AR + alpha * arh
                b.sa, b.na = 0.0, 0
            if blocks[0].k > miniter and all(abs(b.AR - b.tar) < tol for b in blocks):
                for b in blocks:
                    b.done = True
            for b in blocks:
                if b.done:
                    continue
                bk = beta0 / b.k ** gamma
                if b.tar not in ppf_tar:
                    ppf_tar[b.tar] = sps.norm.ppf(b.tar / 2)
                arc = min(max(b.AR, 1e-6), 1.0)
                b.rho *= math.exp(bk * (sps.norm.ppf(arc / 2) - ppf_tar[b.tar]))
                if b.d > 1:
                    Th = hist[b.tlast:t][:, b.idx]
                    mbar = Th.mean(axis=0)
                    mu_prev = mbar if b.mu is None else b.mu
                    Dv = Th - mu_prev
                    Sh = Dv.T @ Dv / len(Th)
                    newS = (1 - bk) * b.Sig + bk * Sh
                    Ln = _chol(newS)
                    if Ln is not None:
                        b.Sig, b.L = newS, Ln
                    b.mu = mbar if b.mu is None else mu_prev + bk * (mbar - mu_prev)
                b.tlast = t
                b.k += 1
                adapted = True
        if t == T0:
            cont_note = any((not b.done) and b.k <= maxiter for b in blocks)
        if dots:
            _dot(ip, dot_line, t, T0, Ttot, adapted, dots)
    res = _Res()
    res.chain = keep[:kpos]
    res.ll = keep_ll[:kpos]
    res.lp = keep_lp[:kpos]
    res.arate = sum(b.acc for b in blocks) / max(1, sum(b.ntry for b in blocks))
    res.blocks = blocks
    res.cont_note = cont_note and T0 > 0
    res.tol_note = any(not b.done for b in blocks)
    res.mcmciter = Ttot
    res.init = np.asarray(cfg['init'], float).copy()
    return res


def _dot(ip, line, t, T0, Ttot, adapted, dots):
    every = dots
    if t == 1 and T0 > 0:
        ip.txt(f'Burn-in {T0} ')
    if t == T0 + 1:
        ip.txt(f'Simulation {Ttot - T0} ')
    loc = t if t <= T0 else t - T0
    if loc % every == 0:
        if loc % (every * 10) == 0:
            ip.txt(str(loc))
        else:
            ip.txt('a' if adapted else '.')
    if t == T0 or t == Ttot:
        ip.txt(' done\n')


def _search_feasible(ip, bm, priors, theta):
    rng = ip.rng
    p = len(theta)
    for _ in range(500):
        cand = theta.copy()
        for j in range(p):
            if not np.isfinite(priors[j].logpdf(cand[j])):
                v = priors[j].draw(rng)
                cand[j] = v if v is not None else cand[j] + rng.normal()
        lpv = np.array([priors[j].logpdf(cand[j]) for j in range(p)])
        if np.all(np.isfinite(lpv)):
            ll = bm.loglik(cand)
            if np.isfinite(ll):
                return cand, lpv, ll
        for j in range(p):
            v = priors[j].draw(rng)
            if v is not None:
                theta = theta.copy()
                theta[j] = v
    raise StataError('could not find feasible initial state', 498)


class _Res:
    pass


# ====================================================================== summaries
def _pctl(xs, q):
    """Stata percentile of sorted xs: average of two order statistics when T*q is an integer."""
    T = len(xs)
    P = T * q
    r = round(P)
    if abs(P - r) < 1e-7 * max(1.0, P):
        i = int(r)
        if i <= 0:
            return xs[0]
        if i >= T:
            return xs[-1]
        return (xs[i - 1] + xs[i]) / 2
    i = int(math.ceil(P))
    return xs[min(max(i, 1), T) - 1]


def _hpd(xs, level):
    T = len(xs)
    m = int(math.floor(T * level / 100 + 1e-9))
    if m >= T:
        return xs[0], xs[-1]
    w = xs[m:] - xs[:T - m]
    j = int(np.argmin(w))
    return xs[j], xs[j + m]


def _ess(x, corrlag, corrtol, flag=None):
    """ESS = T/(1 + 2 sum of autocorrelations up to the first one below corrtol); flag (a list)
    receives True when no autocorrelation up to corrlag fell below corrtol (Stata's note)."""
    T = len(x)
    xc = x - x.mean()
    g0 = float(xc @ xc) / T
    if not g0 > 0:
        return float(T)
    L = min(corrlag, T - 1)
    nfft = 1 << int(math.ceil(math.log2(2 * T)))
    f = np.fft.rfft(xc, nfft)
    ac = np.fft.irfft(f * np.conj(f), nfft)[:L + 1] / T / g0
    s = 0.0
    hit = False
    for k in range(1, L + 1):
        if abs(ac[k]) < corrtol:
            hit = True
            break
        s += ac[k]
    if flag is not None and not hit and L >= 1:
        flag.append(True)
    return T / (1 + 2 * s)


def summarize_chain(X, level=95, hpd=False, corrlag=None, corrtol=0.01, nchains=1):
    """Posterior summaries; with nchains > 1, X stacks equal-length chains and the summaries pool
    them as Stata does: mean, median and interval of the pooled draws, standard deviation
    sqrt(mean within-chain variance (divisor T) + variance of the chain means), ESS summed over
    chains and MCSE = sd/sqrt(ESS)."""
    if nchains > 1:
        return _summarize_chains(np.split(X, nchains), level, hpd, corrlag, corrtol)
    T, p = X.shape
    cl = corrlag if corrlag is not None else min(500, T // 2)
    out = {k: np.empty(p) for k in ('mean', 'sd', 'mcse', 'median', 'lo', 'hi', 'ess')}
    a = (100 - level) / 100
    flag = []
    for j in range(p):
        x = X[:, j]
        xs = np.sort(x)
        out['mean'][j] = x.mean()
        out['sd'][j] = x.std(ddof=1) if T > 1 else np.nan
        e = _ess(x, cl, corrtol, flag)
        out['ess'][j] = e
        out['mcse'][j] = out['sd'][j] / math.sqrt(e) if e > 0 else np.nan
        out['median'][j] = _pctl(xs, 0.5)
        if hpd:
            out['lo'][j], out['hi'][j] = _hpd(xs, level)
        else:
            out['lo'][j] = _pctl(xs, a / 2)
            out['hi'][j] = _pctl(xs, 1 - a / 2)
    out['corrlag'] = cl
    out['highac'] = bool(flag)
    return out


def _summarize_chains(Xs, level=95, hpd=False, corrlag=None, corrtol=0.01):
    T = len(Xs[0])
    M = len(Xs)
    X = np.vstack(Xs)
    p = X.shape[1]
    cl = corrlag if corrlag is not None else min(500, T // 2)
    out = {k: np.empty(p) for k in ('mean', 'sd', 'mcse', 'median', 'lo', 'hi', 'ess')}
    a = (100 - level) / 100
    flag = []
    for j in range(p):
        x = X[:, j]
        xs = np.sort(x)
        out['mean'][j] = x.mean()
        means = np.array([c[:, j].mean() for c in Xs])
        wv = np.mean([c[:, j].var() for c in Xs])
        out['sd'][j] = math.sqrt(wv + (means.var(ddof=1) if M > 1 else 0.0))
        e = sum(_ess(c[:, j], cl, corrtol, flag) for c in Xs)
        out['ess'][j] = e
        out['mcse'][j] = out['sd'][j] / math.sqrt(e) if e > 0 else np.nan
        out['median'][j] = _pctl(xs, 0.5)
        if hpd:
            out['lo'][j], out['hi'][j] = _hpd(xs, level)
        else:
            out['lo'][j] = _pctl(xs, a / 2)
            out['hi'][j] = _pctl(xs, 1 - a / 2)
    out['corrlag'] = cl
    out['highac'] = bool(flag)
    return out


def _grubin(Xs):
    """Gelman-Rubin Rc for each column (Gelman and Rubin 1992 with the degrees-of-freedom
    correction (d+3)/(d+1), as bayesstats grubin)."""
    M = len(Xs)
    T = len(Xs[0])
    p = Xs[0].shape[1]
    out = np.full(p, np.nan)
    for j in range(p):
        means = np.array([c[:, j].mean() for c in Xs])
        vars_ = np.array([c[:, j].var(ddof=1) for c in Xs])
        mbar = means.mean()
        B = T / (M - 1) * np.sum((means - mbar) ** 2)
        W = vars_.mean()
        if not W > 0:
            continue
        V = (T - 1) / T * W + (M + 1) / (M * T) * B
        cv2 = np.cov(vars_, means ** 2)[0, 1]
        cv1 = np.cov(vars_, means)[0, 1]
        varV = ((T - 1) / T) ** 2 / M * np.var(vars_, ddof=1) + ((M + 1) / (M * T)) ** 2 * 2 / (M - 1) * B ** 2 \
            + 2 * (M + 1) * (T - 1) / (M * T * T) * T / M * (cv2 - 2 * mbar * cv1)
        d = 2 * V * V / varV if varV > 0 else np.inf
        r = (d + 3) / (d + 1) if np.isfinite(d) else 1.0
        out[j] = math.sqrt(r * V / W)
    return out


def _lml(res):
    X = res.chain
    p = X.shape[1]
    if X.shape[0] < 2:
        return np.nan
    C = np.atleast_2d(np.cov(X.T, ddof=1))
    sgn, ld = np.linalg.slogdet(C)
    if not sgn > 0:
        return np.nan
    return p / 2 * LOG2PI + 0.5 * ld + float(np.max(res.lp))


# ====================================================================== the prefix
def _parse_initial(bm, s):
    """'{rho} 0.9 {sd(e.z)} 1.1' -> {index: value}."""
    out = {}
    i = 0
    s = s.strip()
    pend = []
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        if s[i] == '{':
            depth, j = 0, i
            while j < len(s):
                if s[j] == '{':
                    depth += 1
                elif s[j] == '}':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            pend += _resolve_refs(bm, s[i:j + 1], allow_all=False)
            i = j + 1
            continue
        m = re.match(r'[-+.\deE]+', s[i:])
        if not m:
            raise StataError(f'invalid initial() specification {s}', 198)
        v = float(m.group(0))
        if not pend:
            raise StataError(f'invalid initial() specification {s}', 198)
        for j in pend:
            out[j] = v
        pend = []
        i += len(m.group(0))
    if pend:
        raise StataError(f'invalid initial() specification {s}', 198)
    return out


@command('bayes')
def cmd_bayes(ip, cmd, rest, by, inner=None):
    if inner is None:
        return _replay(ip, rest)
    if by:
        raise StataError('by is not allowed with bayes', 190)
    raw = rest.strip()
    if raw.startswith(','):
        raw = raw[1:]
    toks = [(_canon(n), a) for n, a in _tokens(raw)]
    allowed = {o for o, _ in _OPT_ABBR}
    unsupported = {'batch', 'show', 'noshow', 'exclude', 'covariance'} - {'covariance'}
    for n, a in toks:
        if n in unsupported:
            raise StataError(f'Stata Web: option {n}() of bayes is not supported', 198)
        if n not in allowed and not re.match(r'^init\d+$', n) and n != 'initall':
            raise StataError(f'option {n} not allowed', 198)
    opts = {}
    priors_raw, blocks_raw = [], []
    for n, a in toks:
        if n == 'prior':
            priors_raw.append(a)
        elif n == 'block':
            blocks_raw.append(a)
        else:
            opts[n] = a if a is not None else True
    # inner command
    s = inner.strip()
    mcm = re.match(r'^([A-Za-z_]\w*)\b(.*)$', s, re.S)
    if not mcm:
        raise StataError('invalid syntax', 198)
    icmd, irest = mcm.group(1), mcm.group(2)
    if icmd in ('reg', 'regr', 'regre', 'regres', 'regress'):
        icmd = 'regress'
    if icmd not in ('dsge', 'dsgenl', 'regress'):
        raise StataError(f'Stata Web: bayes: {icmd} is not supported (available: dsge, dsgenl, regress)', 199)
    if 'rseed' in opts:
        from .interp import COMMANDS
        COMMANDS['set'](ip, 'set', ' seed ' + str(opts['rseed']).strip(), None)
    igam = (0.01, 0.01)
    if isinstance(opts.get('igammaprior'), str):
        vv = opts['igammaprior'].replace(',', ' ').split()
        igam = (float(vv[0]), float(vv[1]))
    normsd = float(opts['normalprior']) if isinstance(opts.get('normalprior'), str) else 100.0
    # user priors: (refs text, Prior)
    uprior = []
    for a in priors_raw:
        k = find_top(a, ',')
        if k < 0:
            raise StataError('prior() requires a distribution', 198)
        uprior.append((a[:k], _parse_dist(ip, a[k + 1:])))
    if icmd in ('dsge', 'dsgenl'):
        if not uprior:
            raise StataError('prior for model parameters must be specified', 198)
        bm = _build_dsge(ip, icmd, irest, uprior, igam, 'initial' in opts)
    else:
        bm = _build_regress(ip, irest, uprior, normsd, igam)
    p = len(bm.names)
    priors = [None] * p
    user_set = set()
    for refs, pr in uprior:
        try:
            jj = _resolve_refs(bm, refs, allow_all=False)
        except StataError as e:
            mm = re.search(r'\{([^}]*)\}', e.msg or '')
            nm_ = mm.group(1) if mm else refs.strip('{} ')
            raise StataError(f'extra parameter {nm_} found\nspecify skip option if necessary', 198)
        for j in jj:
            priors[j] = pr
            user_set.add(j)
    for j in range(p):
        if priors[j] is None:
            dp = bm.default_prior(j)
            if dp is None:
                raise StataError(f'prior for {{{bm.names[j]}}} must be specified', 198)
            priors[j] = dp
    # configuration
    cfg = {}
    cfg['mcmcsize'] = int(float(opts.get('mcmcsize', 10000)))
    cfg['burnin'] = int(float(opts.get('burnin', 2500)))
    cfg['thin'] = int(float(opts.get('thinning', 1)))
    if cfg['mcmcsize'] < 1 or cfg['burnin'] < 0 or cfg['thin'] < 1:
        raise StataError('invalid simulation options', 198)
    ad = {}
    if isinstance(opts.get('adaptation'), str):
        for n, a in _tokens(opts['adaptation']):
            ad[n.lower()] = float(a) if a is not None else True
    cfg['every'] = int(ad.get('every', 100))
    Ttot = cfg['burnin'] + (cfg['mcmcsize'] - 1) * cfg['thin'] + 1
    maxiter = int(ad.get('maxiter', max(25, cfg['burnin'] // cfg['every'])))
    if 'maxiter' not in ad and maxiter * cfg['every'] > Ttot:
        maxiter = Ttot // cfg['every']
        ip.txt(f'note: option adaptation(maxiter()) changed to {maxiter}.\n')
    cfg['maxiter'] = maxiter
    cfg['miniter'] = min(int(ad.get('miniter', 5)), maxiter)
    cfg['alpha'] = float(ad.get('alpha', 0.75))
    cfg['beta'] = float(ad.get('beta', 0.8))
    cfg['gamma'] = float(ad.get('gamma', 0))
    cfg['tolerance'] = float(ad.get('tolerance', 0.01))
    cfg['tarate'] = float(ad['tarate']) if 'tarate' in ad else None
    cfg['scale'] = float(opts['scale']) if isinstance(opts.get('scale'), str) else 2.38
    cfg['covariance'] = None
    if isinstance(opts.get('covariance'), str):
        M = ip.get_matrix(opts['covariance'].strip())
        cov = {}
        for r_, rn in enumerate(M.rownames):
            for c_, cn in enumerate(M.colnames):
                try:
                    ir = _resolve_refs(bm, '{' + rn + '}', False)[0]
                    ic = _resolve_refs(bm, '{' + cn + '}', False)[0]
                except StataError:
                    continue
                cov[(ir, ic)] = float(M.a[r_, c_])
        cfg['covariance'] = cov
    dots = 0
    if opts.get('dots') is True:
        dots = 100
    elif isinstance(opts.get('dots'), str):
        dots = int(float(opts['dots'].split(',')[0]))
    if opts.get('nodots'):
        dots = 0
    cfg['dots'] = dots
    # blocks
    if blocks_raw:
        used = set()
        bl = []
        for a in blocks_raw:
            k = find_top(a, ',')
            refs = a if k < 0 else a[:k]
            sub = a[k + 1:] if k >= 0 else ''
            ix = _resolve_refs(bm, refs, allow_all=False)
            if 'split' in sub:
                bl += [[j] for j in ix]
            else:
                bl.append(ix)
            used |= set(ix)
        rest_ = [j for j in range(p) if j not in used]
        if bm.kind == 'regress':
            rc = [j for j in rest_ if j < bm.ncoef]
            rs = [j for j in rest_ if j >= bm.ncoef]
            bl = bl + ([rc] if rc else []) + ([rs] if rs else [])
        elif rest_:
            bl.append(rest_)
        cfg['blocks'] = bl
    elif opts.get('noblocking') and bm.kind == 'regress':
        cfg['blocks'] = [list(range(p))]
    else:
        cfg['blocks'] = bm.blocks
    # initial values
    init = bm.init.copy()
    if opts.get('initrandom'):
        for j in range(p):
            v = priors[j].draw(ip.rng)
            if v is None:
                raise StataError(f'option initrandom: cannot draw initial value of {{{bm.names[j]}}} from '
                                 f'its prior; specify initial()', 198)
            init[j] = v
    if isinstance(opts.get('initial'), str):
        for j, v in _parse_initial(bm, opts['initial']).items():
            init[j] = v
    if isinstance(opts.get('initall'), str):
        for j, v in _parse_initial(bm, opts['initall']).items():
            init[j] = v
    cfg['init'] = init
    nch = int(float(opts['nchains'])) if isinstance(opts.get('nchains'), str) else 1
    if nch < 1:
        raise StataError('nchains() must be a positive integer', 198)
    inits = []
    default_multi = False
    for c in range(1, nch + 1):
        ic = init.copy()
        if isinstance(opts.get(f'init{c}'), str):
            for j, v in _parse_initial(bm, opts[f'init{c}']).items():
                ic[j] = v
        elif c > 1:
            # default for the other chains: random values dispersed around the first chain's
            # initial vector (an approximation of Stata's default), kept inside the prior support
            default_multi = True
            for j in range(p):
                for _ in range(50):
                    v = init[j] + 0.1 * (abs(init[j]) + 0.1) * ip.rng.standard_normal()
                    if np.isfinite(priors[j].logpdf(v)):
                        ic[j] = v
                        break
        inits.append(ic)
    level = float(opts.get('clevel') or opts.get('level') or ip.globals.get('S_level', 95))
    if cfg['thin'] > 1:
        seq = ','.join(str(1 + i * cfg['thin']) for i in range(3))
        how = 'every other' if cfg['thin'] == 2 else f'{cfg["thin"] - 1} of every {cfg["thin"]}'
        ip.txt(f'note: discarding {how} sample observation{"" if cfg["thin"] == 2 else "s"}; '
               f'using observations\n      {seq},....\n')
    if opts.get('dryrun'):
        _model_summary(ip, bm, priors)
        return
    if nch == 1:
        if not dots:
            ip.txt('\nBurn-in ...\nSimulation ...\n')
        else:
            ip.txt('\n')
        res = _mh(ip, bm, cfg, priors)
        res.nchains = 1
    else:
        runs = []
        for c in range(nch):
            ip.txt(f'\nChain {c + 1}\n')
            if not dots:
                ip.txt('  Burn-in ...\n  Simulation ...\n')
            cfg_c = dict(cfg)
            cfg_c['init'] = inits[c]
            runs.append(_mh(ip, bm, cfg_c, priors))
        res = _Res()
        res.runs = runs
        res.nchains = nch
        res.chain = np.vstack([r.chain for r in runs])
        res.ll = np.concatenate([r.ll for r in runs])
        res.lp = np.concatenate([r.lp for r in runs])
        res.arate = float(np.mean([r.arate for r in runs]))
        res.blocks = runs[0].blocks
        res.cont_note = any(r.cont_note for r in runs)
        res.tol_note = any(r.tol_note for r in runs)
        res.mcmciter = runs[0].mcmciter
        res.init = np.vstack(inits)
    res.default_multi = default_multi
    res.level = level
    res.hpd = bool(opts.get('hpd'))
    res.priors = priors
    res.user_set = user_set
    res.cfg = cfg
    res.bm = bm
    res.cmdline = 'bayes' + rest + ': ' + inner.strip()
    res.saved = None
    res.summ = summarize_chain(res.chain, level, res.hpd,
                               int(float(opts['corrlag'])) if isinstance(opts.get('corrlag'), str) else None,
                               float(opts['corrtol']) if isinstance(opts.get('corrtol'), str) else 0.01,
                               nchains=res.nchains)

    def _dic(r):
        llm = bm.loglik(r.chain.mean(axis=0))
        if bm.kind == 'dsgenl':
            bm.fit.m.ss_init = None
        Dbar = -2 * float(np.mean(r.ll))
        return 2 * Dbar - (-2 * llm) if np.isfinite(llm) else np.nan
    if res.nchains == 1:
        res.lml = _lml(res)
        res.dic = _dic(res)
    else:
        for r in res.runs:
            r.lml = _lml(r)
            r.dic = _dic(r)
            r.summ = summarize_chain(r.chain, level, res.hpd, res.summ['corrlag'])
        res.lml = float(np.mean([r.lml for r in res.runs]))
        res.dic = float(np.mean([r.dic for r in res.runs]))
        res.Rc = _grubin([r.chain for r in res.runs])
    sav_msg = None
    if isinstance(opts.get('saving'), str):
        sav_msg = _save_chain(ip, res, opts['saving'])
    _post(ip, res)
    if sav_msg and bm.saving_before:
        ip.txt('\n' + sav_msg)
    if not opts.get('nomodelsummary'):
        _model_summary(ip, bm, priors)
    _display(ip, res, show_header=not opts.get('noheader'), show_table=not opts.get('notable'))
    if sav_msg and not bm.saving_before:
        ip.txt('\n' + sav_msg)


# ====================================================================== output
def _fmt_g(v, w=9):
    if v is None or not np.isfinite(v):
        return '.'
    return g_fmt(v, w).strip()


def _model_summary(ip, bm, priors):
    ip.txt('\nModel summary\n' + '-' * 78 + '\n')
    ip.txt('Likelihood: \n')
    ip.txt(f'  {bm.lik}\n\n')
    ip.txt('Priors: \n')
    # group consecutive parameters with identical priors (within the same equation)
    groups = []
    for j, nm in enumerate(bm.names):
        pr = priors[j]
        eq = bm.eqs[j]
        if groups and groups[-1]['text'] == pr.text and groups[-1]['eq'] == eq:
            groups[-1]['idx'].append(j)
        else:
            groups.append({'text': pr.text, 'eq': eq, 'idx': [j]})
    labs = []
    for g in groups:
        if g['eq'] is not None:
            lab = '{' + g['eq'] + ':' + ' '.join(bm.disp[j] for j in g['idx']) + '}'
        else:
            lab = '{' + ' '.join(bm.names[j] for j in g['idx']) + '}'
        labs.append(lab)
    w = max(len(x) for x in labs)
    nlin = sum(1 for j in range(len(bm.names)) if bm.eqs[j] is not None)
    for g, lab in zip(groups, labs):
        line = f'  {lab:>{w}} ~ {g["text"]}'
        if g['eq'] is not None:
            line = line + ' ' * max(1, 75 - len(line)) + '(1)'
        ip.txt(line + '\n')
    ip.txt('-' * 78 + '\n')
    if nlin:
        lf = getattr(bm, 'lin_form', 'xb')
        if nlin == 1:
            ip.txt(f'(1) Parameter is an element of the linear form {lf}.\n')
        else:
            ip.txt(f'(1) Parameters are elements of the linear form {lf}.\n')


def _rline(ip, left, label, val):
    """Right half of the header: label at column 49, value right-aligned to column 78."""
    pad = 49 - len(left)
    ip.txt(' ' * max(pad, 1) + label)
    ip.res(f'{val:>{78 - 49 - len(label)}}\n')


def _header_chains(ip, res):
    bm = res.bm
    s = res.summ
    eff = s['ess'] / len(res.chain)
    T = len(res.chain) // res.nchains

    def row(left, label, val, style=True):
        ip.txt(f'{left:<46}' + label)
        ip.res(f'{val:>11}\n')
    ip.txt('\n')
    row(bm.title, 'Number of chains    =', str(res.nchains))
    ip.txt(f'{METHOD:<46}Per MCMC chain:\n')
    row('', '    Iterations      =', comma_int(res.mcmciter))
    row('', '    Burn-in         =', comma_int(res.cfg['burnin']))
    row('', '    Sample size     =', comma_int(T))
    if bm.kind in ('dsge', 'dsgenl'):
        tmins, tmaxs = bm.sample_macros
        left = f'Sample: {tmins} thru {tmaxs}'
        ip.txt('Sample: ')
        ip.res(tmins)
        ip.txt(' thru ')
        ip.res(tmaxs)
        ip.txt(' ' * max(1, 46 - len(left)) + 'Number of obs       =')
        ip.res(f'{comma_int(bm.N):>11}\n')
    else:
        row('', 'Number of obs       =', comma_int(bm.N))
    row('', 'Avg acceptance rate =', _fmt_g4(res.arate))
    row('', 'Avg efficiency: min =', _fmt_g4(float(np.min(eff))))
    row('', '                avg =', _fmt_g4(float(np.mean(eff))))
    row('', '                max =', _fmt_g4(float(np.max(eff))))
    lml = res.lml
    lt = g_fmt(lml, 10).strip() if np.isfinite(lml) else '.'
    left = 'Avg log marginal-likelihood = '
    ip.txt(left)
    ip.res(f'{lt:>10}')
    ip.txt(' ' * (46 - len(left) - 10) + 'Max Gelman\u2013Rubin Rc =')
    rc = float(np.nanmax(res.Rc)) if np.any(np.isfinite(res.Rc)) else np.nan
    ip.res(f'{_fmt_g4(rc):>11}\n')


def _header(ip, res):
    if getattr(res, 'nchains', 1) > 1:
        return _header_chains(ip, res)
    bm = res.bm
    s = res.summ
    eff = s['ess'] / len(res.chain)
    ip.txt('\n')
    ip.txt(f'{bm.title:<49}')
    ip.txt('MCMC iterations  = ')
    ip.res(f'{comma_int(res.mcmciter):>10}\n')
    ip.txt(f'{METHOD:<49}Burn-in          = ')
    ip.res(f'{comma_int(res.cfg["burnin"]):>10}\n')
    ip.txt(' ' * 49 + 'MCMC sample size = ')
    ip.res(f'{comma_int(len(res.chain)):>10}\n')
    if bm.kind in ('dsge', 'dsgenl'):
        tmins, tmaxs = bm.sample_macros
        left = f'Sample: {tmins} thru {tmaxs}'
        ip.txt('Sample: ')
        ip.res(tmins)
        ip.txt(' thru ')
        ip.res(tmaxs)
        ip.txt(' ' * max(1, 49 - len(left)) + 'Number of obs    = ')
    else:
        ip.txt(' ' * 49 + 'Number of obs    = ')
    ip.res(f'{comma_int(bm.N):>10}\n')
    ip.txt(' ' * 49 + 'Acceptance rate  = ')
    ip.res(f'{_fmt_g4(res.arate):>10}\n')
    ip.txt(' ' * 49 + 'Efficiency:  min = ')
    ip.res(f'{_fmt_g4(float(np.min(eff))):>10}\n')
    ip.txt(' ' * 62 + 'avg = ')
    ip.res(f'{_fmt_g4(float(np.mean(eff))):>10}\n')
    lml = res.lml
    lt = g_fmt(lml, 10).strip() if np.isfinite(lml) else '.'
    ip.txt('Log marginal-likelihood = ')
    ip.res(f'{lt:>10}')
    ip.txt(' ' * (62 - 26 - 10) + 'max = ')
    ip.res(f'{_fmt_g4(float(np.max(eff))):>10}\n')


def _fmt_g4(v):
    """Stata's %10.4g in the Bayesian headers (.294, .09384, .1064)."""
    if v is None or not np.isfinite(v):
        return '.'
    s = f'{v:.4g}'
    if 'e' in s:
        mant, ex = s.split('e')
        ex = int(ex)
        if -5 <= ex < 0:
            s = f'{v:.{4 - 1 - ex}f}'
            if '.' in s:
                s = s.rstrip('0').rstrip('.')
        else:
            s = f'{float(mant):g}e{ex:+03d}'
    if s.startswith('0.'):
        s = s[1:]
    elif s.startswith('-0.'):
        s = '-' + s[2:]
    return s


def _rowlab(ip, name, w=12):
    if '(' in name:
        ip.txt(f'{abbrev(name, 13):>13}|')
    else:
        ip.txt(f'{abbrev(name, w):>12} |')


def _ci_head(level, hpd):
    lv = g_fmt(level, 9).strip()
    if hpd:
        t1 = ' ' * 13 + '|' + ' ' * 53 + 'HPD'
    else:
        t1 = ' ' * 13 + '|' + ' ' * 48 + 'Equal-tailed'
    t2 = f'             |      Mean   Std. dev.     MCSE     Median  [{lv}% cred. interval]'
    return t1, t2


def _summary_table(ip, labels, eqs, s, level, hpd):
    t1, t2 = _ci_head(level, hpd)
    ip.txt('-' * 78 + '\n' + t1 + '\n' + t2 + '\n' + '-' * 13 + '+' + '-' * 64 + '\n')
    cur = None
    first = True
    prev_free = False
    for j, lab in enumerate(labels):
        eq = eqs[j]
        free = eq is None and lab.startswith('sd(e.')
        if eq != cur:
            if not first:
                ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
            if eq is not None:
                ip.res(f'{abbrev(eq, 12):<12}')
                ip.txt(' |\n')
            cur = eq
        elif prev_free and not free:
            # Stata separates the shock standard deviations from a following model parameter
            ip.txt(' ' * 13 + '|\n')
        first = False
        prev_free = free
        _rowlab(ip, lab)
        ip.res(f'{_g(s["mean"][j], 9):>10}{_g(s["sd"][j], 9):>11}{_g(s["mcse"][j], 8):>10}'
               f'{_g(s["median"][j], 9):>11}{_g(s["lo"][j], 9):>11}{_g(s["hi"][j], 9):>11}\n')
    ip.txt('-' * 78 + '\n')


def _g(v, w):
    if v is None or not np.isfinite(v):
        return '.'
    return g_fmt(v, w).strip()


def _display(ip, res, show_header=True, show_table=True, level=None, hpd=None, notes=True):
    bm = res.bm
    if level is not None or hpd is not None:
        lv = level if level is not None else res.level
        hp = hpd if hpd is not None else res.hpd
        s = summarize_chain(res.chain, lv, hp, res.summ['corrlag'], nchains=getattr(res, 'nchains', 1))
    else:
        lv, hp, s = res.level, res.hpd, res.summ
    if show_header:
        _header(ip, res)
    if show_table:
        ip.txt('\n')
        _summary_table(ip, bm.disp, bm.eqs, s, lv, hp)
    if bm.kind == 'regress':
        dflt = _default_note(res)
        if dflt:
            ip.txt(dflt + '\n')
    if notes and getattr(res, 'default_multi', False):
        ip.txt('Note: Default initial values are used for multiple chains.\n')
    if notes and s.get('highac'):
        cl = s['corrlag']
        if getattr(res, 'nchains', 1) > 1:
            ip.txt(f'Note: There is a high autocorrelation after {cl} lags in at least one of the\n      chains.\n')
        else:
            ip.txt(f'Note: There is a high autocorrelation after {cl} lags.\n')
    if res.cont_note and notes:
        ip.txt('Note: Adaptation continues during simulation.\n')
    if res.tol_note and notes:
        if getattr(res, 'nchains', 1) > 1:
            ip.txt('Note: Adaptation tolerance is not met in at least one of the blocks in at\n'
                   '      least one of the chains.\n')
        else:
            ip.txt('Note: Adaptation tolerance is not met in at least one of the blocks.\n')


def _default_note(res):
    bm = res.bm
    p = len(bm.names)
    nuser = len(res.user_set)
    total = p + (1 if bm.nocons else 0)     # Stata counts the omitted constant among the defaults
    if nuser == 0:
        return 'Note: Default priors are used for model parameters.'
    if nuser < total:
        return 'Note: Default priors are used for some model parameters.'
    return ''


def _replay(ip, rest):
    est = ip.est
    if est is None or '_bayes' not in est:
        raise StataError('last estimates not found', 301)
    res = est['_bayes']
    raw = rest.strip()
    if raw.startswith(','):
        raw = raw[1:]
    opts = {_canon(n): (a if a is not None else True) for n, a in _tokens(raw)}
    lv = opts.get('clevel') or opts.get('level')
    level = float(lv) if isinstance(lv, str) else None
    hpd = True if opts.get('hpd') else None
    if not opts.get('nomodelsummary'):
        _model_summary(ip, res.bm, res.priors)
    _display(ip, res, show_header=not opts.get('noheader'), show_table=not opts.get('notable'),
             level=level, hpd=hpd, notes=False)


# ====================================================================== e() and saving
def _post(ip, res):
    bm = res.bm
    s = res.summ
    p = len(bm.names)
    T = len(res.chain)
    eff = s['ess'] / T
    names = bm.names
    nch = getattr(res, 'nchains', 1)
    sc = {'N': bm.N, 'k': p, 'k_sc': p, 'k_mat': 0, 'n_eq': 1, 'nchains': nch, 'mcmcsize': T,
          'burnin': res.cfg['burnin'], 'mcmciter': res.mcmciter * nch, 'thinning': res.cfg['thin']}
    if bm.kind != 'regress':
        sc['tmax'] = bm.tmax
        sc['tmin'] = bm.tmin
    sc.update({'hpd': int(res.hpd), 'clevel': res.level, 'lml_lm': res.lml if np.isfinite(res.lml) else None,
               'dic': res.dic if np.isfinite(res.dic) else None, 'eff_avg': float(np.mean(eff)),
               'eff_max': float(np.max(eff)), 'eff_min': float(np.min(eff))})
    if nch > 1:
        sc['Rc_max'] = float(np.nanmax(res.Rc))
    sc.update({'corrtol': 0.01, 'corrlag': s['corrlag'], 'batch': 0})
    if bm.kind == 'regress':
        sc.update({'priorsigma': bm.normsd, 'priorshape': bm.igam[0], 'priorscale': bm.igam[1],
                   'blocksize': 50})
    nb = len(res.blocks)
    for bi in range(nb, 0, -1):
        b = res.blocks[bi - 1]
        sc[f'block{bi}_scale'] = res.cfg['scale']
        sc[f'block{bi}_reffects'] = 0
        sc[f'block{bi}_gibbs'] = 0
        sc[f'block{bi}_tarate'] = b.tar
        sc[f'block{bi}_tolerance'] = res.cfg['tolerance']
    sc.update({'repeat': 0, 'arate': res.arate, 'adapt_tolerance': res.cfg['tolerance'],
               'adapt_gamma': res.cfg['gamma'], 'adapt_beta': res.cfg['beta'], 'adapt_alpha': res.cfg['alpha'],
               'adapt_maxiter': res.cfg['maxiter'], 'adapt_miniter': res.cfg['miniter'],
               'adapt_every': res.cfg['every'], 'scale': res.cfg['scale']})
    mac = {'cmdline': res.cmdline}
    if bm.kind == 'regress':
        mac.update({'title': bm.title, 'prefix': 'bayes', 'cmdname': 'regress', 'cmd': 'regress',
                    'command': bm.command, 'depvar': bm.depvar, 'method': METHOD})
    else:
        mac.update({'cmd': bm.kind, 'cmdname': bm.kind, 'prefix': 'bayes', 'tsfmt': bm.dsge_macros['tsfmt'],
                    'dsge_shock': bm.dsge_macros['dsge_shock'], 'dsge_state': bm.dsge_macros['dsge_state'],
                    'dsge_observed': bm.dsge_macros['dsge_observed'],
                    'dsge_control': bm.dsge_macros['dsge_control'], 'title': bm.title, 'method': METHOD})
    for bi in range(nb, 0, -1):
        mac[f'block{bi}_names'] = ' '.join(names[j] for j in res.blocks[bi - 1].idx)
    # priors grouped as Stata lists them
    k = 0
    last = None
    for j in range(p):
        pr = res.priors[j]
        if last is not None and pr.text == last:
            mac[f'priorparams{k}'] += ' ' + names[j]
            continue
        k += 1
        mac[f'prior{k}'] = pr.dist
        mac[f'priorparams{k}'] = names[j]
        last = pr.text
    if bm.kind == 'regress':
        mac['likelihood'] = 'regress'
    else:
        mac.update({'evalparams': ','.join('{' + n + '}' for n in names), 'evaluator': 'dsgell'})
    mac.update({'depvars': bm.depvar, 'eqnames': bm.depvar, 'scparams': ' '.join(names),
                'postvars': ' '.join(bm.postvars), 'parnames': ' '.join(names), 'pareqmap': ' '.join(names),
                'search': 'on'})
    if res.saved:
        mac['filename'] = res.saved
    mats = {}
    mats['mean'] = E.Matrix(s['mean'][None, :], ['Mean'], names)
    mats['sd'] = E.Matrix(s['sd'][None, :], ['SD'], names)
    mats['mcse'] = E.Matrix(s['mcse'][None, :], ['MCSE'], names)
    mats['median'] = E.Matrix(s['median'][None, :], ['Median'], names)
    mats['cri'] = E.Matrix(np.vstack([s['lo'], s['hi']]), ['Lower', 'Upper'], names)
    C = np.atleast_2d(np.cov(res.chain.T, ddof=1)) if T > 1 else np.full((p, p), np.nan)
    mats['Cov'] = E.Matrix(C, names, names)
    mats['ess'] = E.Matrix(s['ess'][None, :], ['ESS'], names)
    if nch > 1:
        mats['init'] = E.Matrix(np.atleast_2d(res.init), [f'chain{c + 1}' for c in range(nch)], names)
        cn = [f'chain{c + 1}' for c in range(nch)]
        runs = res.runs
        effs = [r.summ['ess'] / len(r.chain) for r in runs]
        mats['dic_chains'] = E.Matrix(np.array([[r.dic for r in runs]]), ['dic'], cn)
        mats['arate_chains'] = E.Matrix(np.array([[r.arate for r in runs]]), ['arate'], cn)
        mats['eff_min_chains'] = E.Matrix(np.array([[float(np.min(e_)) for e_ in effs]]), ['eff_min'], cn)
        mats['eff_avg_chains'] = E.Matrix(np.array([[float(np.mean(e_)) for e_ in effs]]), ['eff_avg'], cn)
        mats['eff_max_chains'] = E.Matrix(np.array([[float(np.max(e_)) for e_ in effs]]), ['eff_max'], cn)
        mats['lml_lm_chains'] = E.Matrix(np.array([[r.lml for r in runs]]), ['lml_lm'], cn)
    else:
        mats['init'] = E.Matrix(res.init[None, :], ['initial'], names)
    est = {'names': [], 'b': np.zeros(0), 'V': np.zeros((0, 0)), 'cmd': 'bayes_' + bm.kind,
           'sample': bm.mask.copy(), 'scalars': sc, 'macros': mac, 'matrices': mats, 'stat': 'z',
           'depvar': bm.depvar, 'colinfo': None, 'df_r': None, '_bayes': res,
           '_no_sample_fn': bm.kind == 'regress'}
    est['replay'] = lambda ip_: _display(ip_, res, notes=False)
    ip.set_estimation(est)


def _save_chain(ip, res, spec):
    from .data import Data, write_dta
    k = find_top(spec, ',')
    fn = (spec if k < 0 else spec[:k]).strip().strip('"')
    sub = spec[k + 1:] if k >= 0 else ''
    shown = fn if os.path.splitext(fn)[1] else fn + '.dta'
    path = ip.path(shown)
    existed = os.path.exists(path)
    if existed and 'replace' not in sub:
        raise StataError(f'file {shown} already exists', 602)
    X = res.chain
    ll, lp = res.ll, res.lp
    T = len(X)
    nch = getattr(res, 'nchains', 1)
    Tc = T // nch if nch else T
    # consecutive identical draws are stored once with a frequency weight, as Stata does
    # (runs never cross chains; _index counts within its chain)
    if T:
        same = np.all(X[1:] == X[:-1], axis=1)
        newc = (np.arange(1, T) % Tc) == 0
        starts = np.flatnonzero(np.concatenate([[True], ~same | newc]))
    else:
        starts = np.zeros(0, int)
    freq = np.diff(np.concatenate([starts, [T]]))
    d = Data()
    cols = [('_chain', starts // Tc + 1.0, 'int', '%8.0g', 'Chain identifier'),
            ('_index', starts % Tc + 1.0, 'long', '%12.0g', 'Iteration number'),
            ('_loglikelihood', ll[starts], 'double', '%10.0g', 'Log likelihood'),
            ('_logposterior', lp[starts], 'double', '%10.0g', 'Log posterior')]
    bm = res.bm
    for j, pv in enumerate(bm.postvars):
        cols.append((pv, X[starts, j], 'double', '%10.0g', '{' + bm.names[j] + '}'))
    cols.append(('_frequency', freq.astype(float), 'long', '%12.0g', 'Frequency weight'))
    for nm, v, typ, fmt, lab in cols:
        d.vars.append(nm)
        d.cols[nm] = np.asarray(v, float)
        d.types[nm] = typ
        d.formats[nm] = fmt
        d.varlab[nm] = lab
    d.n = len(starts)
    dd = os.path.dirname(path)
    if dd:
        os.makedirs(dd, exist_ok=True)
    write_dta(d, path)
    res.saved = shown
    if existed:
        return f'file {shown} saved.\n'
    return f'file {shown} not found; file saved.\n'


# ====================================================================== postestimation helpers
def _need(ip):
    est = ip.est
    if est is None or '_bayes' not in est:
        raise StataError('last estimates not found', 301)
    return est['_bayes']


_FN = {'exp': 'np.exp', 'ln': 'np.log', 'log': 'np.log', 'sqrt': 'np.sqrt', 'abs': 'np.abs',
       'invlogit': '_invlogit', 'logit': '_logit', 'normal': '_normal', 'log10': 'np.log10'}


def _invlogit(x):
    return 1 / (1 + np.exp(-x))


def _logit(x):
    return np.log(x / (1 - x))


def _normal(x):
    return sps.norm.cdf(x)


def _items(ip, res, spec):
    """Parameters and (label: expr) items -> list of (label, eq, column vector, exprtext or None)."""
    bm = res.bm
    spec = spec.strip()
    out = []
    if not spec or spec == '_all':
        return [(bm.disp[j], bm.eqs[j], res.chain[:, j], None, j) for j in range(len(bm.names))]
    i = 0
    nexpr = 0
    while i < len(spec):
        c = spec[i]
        if c.isspace():
            i += 1
            continue
        if c == '{':
            depth, j = 0, i
            while j < len(spec):
                if spec[j] == '{':
                    depth += 1
                elif spec[j] == '}':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            for k in _resolve_refs(bm, spec[i:j + 1], allow_all=False):
                out.append((bm.disp[k], bm.eqs[k], res.chain[:, k], None, k))
            i = j + 1
            continue
        if c == '(':
            depth, j = 0, i
            while j < len(spec):
                if spec[j] in '({':
                    depth += 1
                elif spec[j] in ')}':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            body = spec[i + 1:j].strip()
            i = j + 1
            m = re.match(r'^([A-Za-z_]\w*)\s*:(.*)$', body, re.S)
            if m and '{' not in m.group(1):
                lab, ex = m.group(1), m.group(2).strip()
            else:
                nexpr += 1
                lab, ex = f'expr{nexpr}', body
            out.append((lab, None, _eval_expr(bm, res.chain, ex), ex, None))
            continue
        if spec.startswith('_all', i):
            out += [(bm.disp[j], bm.eqs[j], res.chain[:, j], None, j) for j in range(len(bm.names))]
            i += 4
            continue
        raise StataError(f'invalid parameter specification {spec[i:]}', 198)
    return out


def _eval_expr(bm, X, ex):
    code = []
    i = 0
    while i < len(ex):
        c = ex[i]
        if c == '{':
            j = ex.index('}', i)
            ref = ex[i:j + 1]
            inner = ref[1:-1]
            if '(' in inner:
                raise StataError(f'invalid expression {ex}', 198)
            k = _resolve_refs(bm, ref, allow_all=False)
            if len(k) != 1:
                raise StataError(f'invalid expression {ex}', 198)
            code.append(f'X[:, {k[0]}]')
            i = j + 1
            continue
        m = re.match(r'[A-Za-z_]\w*', ex[i:])
        if m:
            w = m.group(0)
            if w in _FN:
                code.append(_FN[w])
            else:
                raise StataError(f'invalid expression {ex}', 198)
            i += len(w)
            continue
        if c == '^':
            code.append('**')
        elif c in '+-*/().0123456789eE ,<>=!&|':
            code.append(c)
        else:
            raise StataError(f'invalid expression {ex}', 198)
        i += 1
    src = ''.join(code).replace('!=', ' != ').replace('&', ' & ').replace('|', ' | ')
    env = {'np': np, 'X': X, '_invlogit': _invlogit, '_logit': _logit, '_normal': _normal}
    with np.errstate(all='ignore'):
        try:
            v = eval(src, env)
        except Exception:  # noqa: BLE001
            raise StataError(f'invalid expression {ex}', 198)
    v = np.asarray(v, float)
    if v.ndim == 0:
        v = np.full(X.shape[0], float(v))
    return v


def _opt_dict(s):
    return {_canon(n): (a if a is not None else True) for n, a in _tokens(s)}


def _split_spec_opts(rest):
    k = find_top(rest, ',')
    return (rest, '') if k < 0 else (rest[:k], rest[k + 1:])


@command('bayesstats')
def cmd_bayesstats(ip, cmd, rest, by):
    parts = rest.strip().split(None, 1)
    if not parts:
        raise StataError('subcommand required', 198)
    sub = parts[0].rstrip(',')
    body = parts[1] if len(parts) > 1 else ''
    if rest.strip().startswith(sub + ','):
        body = rest.strip()[len(sub):]
    if 'summary'.startswith(sub) and len(sub) >= 4:
        return _stats_summary(ip, body)
    if sub == 'ess':
        return _stats_ess(ip, body)
    if sub == 'ic':
        return _stats_ic(ip, body)
    if sub in ('grubin', 'grub', 'grubi'):
        return _stats_grubin(ip, body)
    raise StataError(f'Stata Web: bayesstats {sub} is not supported (available: summary, ess, ic, grubin)', 199)


def _expr_header(ip, items):
    shown = False
    for lab, eq, v, ex, j in items:
        if ex is not None:
            if not shown:
                ip.txt('\n')
                shown = True
            ip.txt(f'{abbrev(lab, 12):>12} : {ex}\n')


def _stats_summary(ip, body):
    res = _need(ip)
    spec, os_ = _split_spec_opts(body)
    o = _opt_dict(os_)
    lv = o.get('clevel') or o.get('level')
    level = float(lv) if isinstance(lv, str) else res.level
    hpd = bool(o.get('hpd'))
    items = _items(ip, res, spec)
    X = np.column_stack([it[2] for it in items])
    nch = getattr(res, 'nchains', 1)
    T = len(X)
    labs, eqs = [it[0] for it in items], [it[1] for it in items]
    rn = [(_full_name(res, it)) for it in items]
    cols = ['Mean', 'Std dev', 'MCSE', 'Median', 'CrI lower', 'CrI upper']
    if nch > 1 and o.get('sepchains'):
        ip.txt('\nPosterior summary statistics\n')
        _expr_header(ip, items)
        mats = {}
        for c, Xc in enumerate(np.split(X, nch)):
            s = summarize_chain(Xc, level, hpd, res.summ['corrlag'])
            ip.txt(f'\n{"Chain " + str(c + 1):<50}MCMC sample size = ')
            ip.res(f'{comma_int(len(Xc)):>9}\n\n')
            _summary_table(ip, labs, eqs, s, level, hpd)
            mats[f'summary_chain{c + 1}'] = E.Matrix(
                np.column_stack([s['mean'], s['sd'], s['mcse'], s['median'], s['lo'], s['hi']]), rn, cols)
        ip.set_r(scalars={'nchains': nch, 'mcmcsize': T // nch, 'clevel': level, 'hpd': int(hpd), 'batch': 0,
                          'skip': 0, 'corrlag': s['corrlag'], 'corrtol': 0.01},
                 macros={'names': ' '.join(f'"{n}"' for n in rn)}, matrices=mats)
        return
    s = summarize_chain(X, level, hpd, res.summ['corrlag'], nchains=nch)
    if nch > 1:
        ip.txt('\nPosterior summary statistics' + ' ' * 22 + 'Number of chains = ')
        ip.res(f'{nch:>9}\n')
        ip.txt(' ' * 50 + 'MCMC sample size = ')
    else:
        ip.txt('\nPosterior summary statistics' + ' ' * 22 + 'MCMC sample size = ')
    ip.res(f'{comma_int(T):>9}\n')
    _expr_header(ip, items)
    ip.txt('\n')
    _summary_table(ip, labs, eqs, s, level, hpd)
    M = np.column_stack([s['mean'], s['sd'], s['mcse'], s['median'], s['lo'], s['hi']])
    ip.set_r(scalars={'nchains': nch, 'mcmcsize': T, 'clevel': level, 'hpd': int(hpd), 'batch': 0, 'skip': 0,
                      'corrlag': s['corrlag'], 'corrtol': 0.01},
             macros={'names': ' '.join(f'"{n}"' for n in rn)},
             matrices={'summary': E.Matrix(M, rn, cols)})


def _full_name(res, it):
    lab, eq, v, ex, j = it
    if j is not None:
        return res.bm.names[j]
    return lab


def _stats_ess(ip, body):
    res = _need(ip)
    spec, os_ = _split_spec_opts(body)
    items = _items(ip, res, spec)
    X = np.column_stack([it[2] for it in items])
    T = len(X)
    nch = getattr(res, 'nchains', 1)
    cl = min(500, T // nch // 2)
    # several chains: ESS summed over the chains
    ess = np.array([sum(_ess(Xc[:, j], cl, 0.01) for Xc in np.split(X, nch)) for j in range(X.shape[1])])
    eff = ess / T
    if nch > 1:
        ip.txt('\nEfficiency summaries    Number of chains = ')
        ip.res(f'{nch:>9}\n')
        ip.txt(' ' * 24 + 'MCMC sample size = ')
    else:
        ip.txt('\nEfficiency summaries    MCMC sample size = ')
    ip.res(f'{comma_int(T):>9}\n')
    if not spec.strip() or spec.strip() == '_all':
        ip.txt(' ' * 24 + 'Efficiency:  min = ')
        ip.res(f'{_fmt_g4(float(eff.min())):>9}\n')
        ip.txt(' ' * 37 + 'avg = ')
        ip.res(f'{_fmt_g4(float(eff.mean())):>9}\n')
        ip.txt(' ' * 37 + 'max = ')
        ip.res(f'{_fmt_g4(float(eff.max())):>9}\n')
    _expr_header(ip, items)
    ip.txt('\n' + '-' * 52 + '\n')
    ip.txt('             |        ESS   Corr. time    Efficiency\n')
    ip.txt('-' * 13 + '+' + '-' * 38 + '\n')
    cur = None
    first = True
    for j, it in enumerate(items):
        eq = it[1]
        if eq != cur:
            if not first:
                ip.txt('-' * 13 + '+' + '-' * 38 + '\n')
            if eq is not None:
                ip.res(f'{abbrev(eq, 12):<12}')
                ip.txt(' |\n')
            cur = eq
        first = False
        _rowlab(ip, it[0])
        ip.res(f'{ess[j]:11.2f}{T / ess[j]:13.2f}{eff[j]:14.4f}\n')
    ip.txt('-' * 52 + '\n')
    rn = [_full_name(res, it) for it in items]
    ip.set_r(scalars={'nchains': nch, 'mcmcsize': T, 'skip': 0, 'corrlag': cl, 'corrtol': 0.01},
             macros={'names': ' '.join(f'"{n}"' for n in rn)},
             matrices={'ess': E.Matrix(np.column_stack([ess, T / ess, eff]), rn,
                                       ['ESS', 'Corr time', 'Efficiency'])})


def _stats_grubin(ip, body):
    res = _need(ip)
    nch = getattr(res, 'nchains', 1)
    if nch < 2:
        raise StataError('Gelman\u2013Rubin diagnostic requires multiple chains\n'
                         'Use option nchains() with bayes or bayesmh to simulate multiple chains.', 198)
    spec, os_ = _split_spec_opts(body)
    items = _items(ip, res, spec)
    X = np.column_stack([it[2] for it in items])
    Rc = _grubin(np.split(X, nch))
    T = len(X) // nch
    rmax = float(np.nanmax(Rc))
    ip.txt('\nGelman\u2013Rubin convergence diagnostic\n\n')
    ip.txt('Number of chains     = ')
    ip.res(f'{nch:>12}\n')
    ip.txt('MCMC size, per chain = ')
    ip.res(f'{comma_int(T):>12}\n')
    ip.txt('Max Gelman\u2013Rubin Rc  = ')
    ip.res(f'{_g(rmax, 9):>12}\n')
    _expr_header(ip, items)
    ip.txt('\n' + '-' * 24 + '\n')
    ip.txt('             |        Rc\n')
    ip.txt('-' * 13 + '+' + '-' * 10 + '\n')
    cur = None
    first = True
    prev_free = False
    for j, it in enumerate(items):
        eq = it[1]
        free = eq is None and it[0].startswith('sd(e.')
        if eq != cur:
            if not first:
                ip.txt('-' * 13 + '+' + '-' * 10 + '\n')
            if eq is not None:
                ip.res(f'{abbrev(eq, 12):<12}')
                ip.txt(' |\n')
            cur = eq
        elif prev_free and not free:
            ip.txt(' ' * 13 + '|\n')
        first = False
        prev_free = free
        _rowlab(ip, it[0])
        ip.res(f'{_g(Rc[j], 9):>10}\n')
    ip.txt('-' * 24 + '\n')
    ip.txt('Convergence rule: Rc < 1.1\n')
    rn = [_full_name(res, it) for it in items]
    ip.set_r(scalars={'nchains': nch, 'mcmcsize': T, 'skip': 0, 'Rc_max': rmax},
             macros={'names': ' '.join(f'"{n}"' for n in rn)},
             matrices={'Rc': E.Matrix(Rc[None, :], ['Rc'], rn)})


def _stats_ic(ip, body):
    spec, os_ = _split_spec_opts(body)
    o = _opt_dict(os_)
    names = spec.split()
    if not names:
        res_list = [('active', _need(ip))]
    else:
        res_list = []
        for nm in names:
            if nm == '.':
                res_list.append(('active', _need(ip)))
                continue
            st = ip.stored.get(nm)
            if st is None or '_bayes' not in st:
                raise StataError(f'estimation result {nm} not found', 111)
            res_list.append((nm, st['_bayes']))
    base = o.get('basemodel')
    base = base.strip() if isinstance(base, str) else res_list[0][0]
    bf = bool(o.get('bayesfactor'))
    lmls = {nm: r.lml for nm, r in res_list}
    if base not in lmls:
        raise StataError(f'model {base} not found', 111)
    rows = []
    for nm, r in res_list:
        lb = np.nan if nm == base else r.lml - lmls[base]
        rows.append((nm, r.dic, r.lml, (math.exp(lb) if np.isfinite(lb) else np.nan) if bf else lb))
    ip.txt('\nBayesian information criteria\n\n')
    ip.txt('-' * 46 + '\n')
    ip.txt(f'             |       DIC    log(ML)    {"BF" if bf else "log(BF)":>7}\n')
    ip.txt('-' * 13 + '+' + '-' * 32 + '\n')
    for nm, dic, lml, b in rows:
        ip.txt(f'{abbrev(nm, 12):>12} |')
        ip.res(f'{_g(dic, 9):>10}{_g(lml, 9):>11}{_g(b, 9):>11}\n')
    ip.txt('-' * 46 + '\n')
    ip.txt('Note: Marginal likelihood (ML) is computed\n      using Laplace–Metropolis approximation.\n')
    M = np.array([[r[1], r[2], r[3]] for r in rows], float)
    ip.set_r(scalars={'nchains': 1, 'bayesfactor': int(bf)},
             macros={'names': ' '.join(names) if names else '.', 'basemodel': base if names else '.',
                     'marglmethod': 'lmetropolis'},
             matrices={'ic': E.Matrix(M, [r[0] for r in rows], ['DIC', 'log(ML)', 'BF' if bf else 'log(BF)'])})


@command('bayestest')
def cmd_bayestest(ip, cmd, rest, by):
    parts = rest.strip().split(None, 1)
    if not parts or not 'interval'.startswith(parts[0]) or len(parts[0]) < 3:
        raise StataError('Stata Web: only bayestest interval is supported', 199)
    res = _need(ip)
    body = parts[1] if len(parts) > 1 else ''
    tests = []
    b = body.strip()
    if b.startswith('('):
        i = 0
        while i < len(b):
            if b[i] == '(':
                depth, j = 0, i
                while j < len(b):
                    if b[j] in '({':
                        depth += 1
                    elif b[j] in ')}':
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                tests.append(b[i + 1:j])
                i = j + 1
            else:
                i += 1
    else:
        tests.append(b)
    rows = []
    for tx in tests:
        k = find_top(tx, ',')
        spec, os_ = (tx, '') if k < 0 else (tx[:k], tx[k + 1:])
        o = {n.lower(): a for n, a in _tokens(os_)}
        items = _items(ip, res, spec)
        if len(items) != 1:
            raise StataError('one parameter or expression per interval test', 198)
        lab, eq, v, ex, j = items[0]
        ref = spec.strip()
        lo = o.get('lower')
        hi = o.get('upper')
        if lo is None and hi is None:
            raise StataError('lower() or upper() required', 198)
        ind = np.ones(len(v), bool)
        if lo is not None:
            ind &= v > float(lo)
        if hi is not None:
            ind &= v < float(hi)
        if lo is not None and hi is not None:
            txt = f'{lo.strip()} < {ref} < {hi.strip()}'
        elif lo is not None:
            txt = f'{ref} > {lo.strip()}'
        else:
            txt = f'{ref} < {hi.strip()}'
        rows.append((txt, ind.astype(float)))
    T = len(res.chain)
    ip.txt('\nInterval tests     MCMC sample size = ')
    ip.res(f'{comma_int(T):>9}\n\n')
    for i, (txt, _) in enumerate(rows):
        ip.txt(f'{"prob" + str(i + 1):>12} : {txt}\n')
    ip.txt('\n' + '-' * 47 + '\n')
    ip.txt('             |      Mean    Std. dev.      MCSE\n')
    ip.txt('-' * 13 + '+' + '-' * 33 + '\n')
    M = []
    cl = min(500, T // 2)
    for i, (txt, v) in enumerate(rows):
        mval = v.mean()
        sdv = v.std(ddof=1) if T > 1 else np.nan
        e = _ess(v, cl, 0.01)
        mc = sdv / math.sqrt(e) if sdv > 0 else 0.0
        ip.txt(f'{"prob" + str(i + 1):>12} |')
        ip.res(f'{_g(mval, 9):>10}{sdv:12.5f}{_g(mc, 9):>11}\n')
        M.append([mval, sdv, mc])
    ip.txt('-' * 47 + '\n')
    mac = {'names': ' '.join(f'"prob{i + 1}"' for i in range(len(rows)))}
    for i in range(len(rows), 0, -1):
        mac[f'expr_{i}'] = rows[i - 1][0]
    ip.set_r(scalars={'nchains': 1, 'mcmcsize': T, 'skip': 0, 'corrlag': cl, 'corrtol': 0.01}, macros=mac,
             matrices={'summary': E.Matrix(np.array(M), [f'prob{i + 1}' for i in range(len(rows))],
                                           ['Mean', 'Std dev', 'MCSE'])})


# ====================================================================== bayesgraph
@command('bayesgraph')
def cmd_bayesgraph(ip, cmd, rest, by):
    from .graphs import Figure, finish_graph, apply_global_options, kdensity, stata_color
    from .syntax import Options
    parts = rest.strip().split(None, 1)
    if not parts:
        raise StataError('subcommand required', 198)
    sub = parts[0]
    subs = {'diagnostics': 4, 'trace': 2, 'histogram': 4, 'kdensity': 4, 'ac': 2, 'cusum': 5}
    full = None
    for nm, k in subs.items():
        if nm.startswith(sub) and len(sub) >= k:
            full = nm
    if full is None:
        raise StataError(f'Stata Web: bayesgraph {sub} is not supported', 199)
    res = _need(ip)
    body = parts[1] if len(parts) > 1 else ''
    spec, os_ = _split_spec_opts(body)
    items = _items(ip, res, spec)
    gopts = Options(os_)
    navy = stata_color('navy')
    for lab, eq, v, ex, j in items:
        nm = (f'{eq}:{lab}' if eq else lab)
        T = len(v)
        if full == 'diagnostics':
            fig = Figure(ip, 2, 2, figsize=(8.5, 6.2))
            a1, a2, a3, a4 = fig.axes
            a1.plot(np.arange(1, T + 1), v, color=navy, lw=0.5)
            a1.set_title('Trace', fontsize=10)
            a1.set_xlabel('Iteration number', fontsize=8.5)
            a2.hist(v, bins=_nbins(T), density=True, color=(0.60, 0.70, 0.82), edgecolor=(0.45, 0.55, 0.7), lw=0.4)
            a2.set_title('Histogram', fontsize=10)
            lags = 40
            ac = _acf(v, lags)
            a3.vlines(np.arange(0, lags + 1), 0, ac, color=navy, lw=1.2)
            a3.plot(np.arange(0, lags + 1), ac, 'o', color=navy, ms=2.5)
            # Bartlett's formula for MA(q) 95% bands at lags 1..lags
            band = 1.96 * np.sqrt((1 + 2 * np.concatenate([[0.0], np.cumsum(ac[1:lags] ** 2)])) / T)
            a3.fill_between(np.arange(1, lags + 1), -band, band, color=(0.85, 0.87, 0.9), lw=0, zorder=0)
            a3.axhline(0, color='black', lw=0.5)
            a3.set_title('Autocorrelation', fontsize=10)
            a3.set_xlabel('Lag', fontsize=8.5)
            gx, gy = kdensity(v)
            h = T // 2
            g1x, g1y = kdensity(v[:h])
            g2x, g2y = kdensity(v[h:])
            a4.plot(gx, gy, color=navy, lw=1.4, label='all')
            a4.plot(g1x, g1y, color=stata_color('maroon'), lw=1.0, ls='--', label='1-half')
            a4.plot(g2x, g2y, color=stata_color('forest_green'), lw=1.0, ls=':', label='2-half')
            a4.legend(fontsize=7.5, frameon=False)
            a4.set_title('Density', fontsize=10)
            fig.set_default_titles(title=nm)
        else:
            fig = Figure(ip)
            ax = fig.ax
            if full == 'trace':
                ax.plot(np.arange(1, T + 1), v, color=navy, lw=0.5)
                fig.set_default_titles(title=f'Trace of {nm}', xtitle='Iteration number')
            elif full == 'histogram':
                ax.hist(v, bins=_nbins(T), density=True, color=(0.60, 0.70, 0.82), edgecolor=(0.45, 0.55, 0.7),
                        lw=0.4)
                fig.set_default_titles(title=f'Histogram of {nm}', ytitle='Density')
            elif full == 'kdensity':
                gx, gy = kdensity(v)
                ax.plot(gx, gy, color=navy, lw=1.6)
                fig.set_default_titles(title=f'Density of {nm}', ytitle='Density')
            elif full == 'ac':
                lags = 40
                ac = _acf(v, lags)
                ax.vlines(np.arange(0, lags + 1), 0, ac, color=navy, lw=1.2)
                ax.plot(np.arange(0, lags + 1), ac, 'o', color=navy, ms=3)
                ax.axhline(0, color='black', lw=0.5)
                fig.set_default_titles(title=f'Autocorrelation of {nm}', xtitle='Lag', ytitle='Autocorrelation')
            elif full == 'cusum':
                cs = np.cumsum(v - v.mean())
                ax.plot(np.arange(1, T + 1), cs, color=navy, lw=0.8)
                ax.axhline(0, color='black', lw=0.5)
                fig.set_default_titles(title=f'Cusum of {nm}', xtitle='Iteration number')
        apply_global_options(fig, gopts)
        finish_graph(ip, fig, gopts)


def _nbins(T):
    return int(min(math.sqrt(T), 10 * math.log10(T))) if T > 1 else 1


def _acf(v, lags):
    x = v - v.mean()
    T = len(x)
    g0 = float(x @ x) / T
    out = np.ones(lags + 1)
    for k in range(1, lags + 1):
        out[k] = float(x[:-k] @ x[k:]) / T / g0 if g0 > 0 and k < T else 0.0
    return out
