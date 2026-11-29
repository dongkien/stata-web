"""dsge / dsgenl: linear and nonlinear (first-order) DSGE models, Stata 19 style.

Model handling follows [DSGE] dsge and dsgenl Methods and formulas:
  * dsgenl: steady state f(x,y,x,y)=0 (solved in logs, so all variables stay positive), then a
    first-order (log-linear by default, linear with `linearapprox`) approximation
    F1 E x' + F2 E y' + F3 x + F4 y = 0 obtained by complex-step differentiation (exact to rounding);
  * dsge: the equations are linear in the variables; the same Jacobian gives the structural matrices;
  * Klein (2000) solution by the ordered generalized Schur (QZ) decomposition:
    y = G x, x' = H x + M e (M = diag of the shock standard deviations on the shocked states);
  * log likelihood by the Kalman filter on the demeaned observed controls, stationary initial state;
  * ML: technique bfgs (5 steps for dsge, 10 for dsgenl) then nr; OIM variance from the numerical
    Hessian; linear constraints through the null-space parametrisation; delta-method standard errors
    for estat policy / transition and irf.
Default initial values follow Stata: the j-th parameter in order of appearance starts at 0.2 + 0.01*j,
shock standard deviations at 1."""
import math
import re

import numpy as np
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.stats as sps

from .errors import StataError
from .fmt import g_fmt
from .interp import command
from .syntax import find_top, Options
from . import expr as E

LOG2PI = math.log(2 * math.pi)


# ====================================================================== expression translation
_FUNCS = {'ln': '_ln', 'log': '_ln', 'exp': '_exp', 'sqrt': '_sqrt', 'abs': '_abs', 'log10': '_log10'}


def _ln(x):
    return np.log(x)


def _exp(x):
    return np.exp(x)


def _sqrt(x):
    return np.sqrt(x)


def _abs(x):
    return np.abs(x)


def _log10(x):
    return np.log10(x)


_ENV = {'_ln': _ln, '_exp': _exp, '_sqrt': _sqrt, '_abs': _abs, '_log10': _log10, 'np': np}

_TOK = re.compile(r"""\s*(?:
    (?P<par>\{[^}]*\})|
    (?P<lead>[Ff]1?\.\s*[A-Za-z_]\w*)|
    (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|
    (?P<id>[A-Za-z_]\w*)|
    (?P<op>\^|\*|/|\+|-|\(|\)|,))""", re.X)


class _Tr:
    """Translate a Stata substitutable expression into Python, recording params and variables."""

    def __init__(self, model):
        self.m = model

    def __call__(self, s, scalars=None):
        out = []
        toks = []
        i = 0
        s = s.strip()
        while i < len(s):
            mt = _TOK.match(s, i)
            if not mt or mt.end() == i:
                if s[i:].strip() == '':
                    break
                raise StataError(f'invalid expression: {s}', 198)
            toks.append((mt.lastgroup, mt.group(mt.lastgroup)))
            i = mt.end()
        k = 0
        while k < len(toks):
            kind, v = toks[k]
            nxt = toks[k + 1] if k + 1 < len(toks) else (None, None)
            if kind == 'par':
                out.append(f'P[{self.m.param_index(v)}]')
            elif kind == 'lead':
                nm = re.sub(r'^[Ff]1?\.\s*', '', v)
                out.append(f'VF[{self.m.var_index(nm)}]')
                self.m.leads.add(nm)
            elif kind == 'num':
                out.append(repr(float(v)))
            elif kind == 'id':
                if nxt == ('op', '('):
                    if v == 'E':
                        out.append('')          # E(...) -> (...)
                    elif v.lower() in _FUNCS:
                        out.append(_FUNCS[v.lower()])
                    else:
                        raise StataError(f'unknown function {v}()', 133)
                elif scalars is not None and v in scalars and not self.m.is_var(v):
                    out.append(repr(float(scalars[v])))
                else:
                    out.append(f'V[{self.m.var_index(v)}]')
                    self.m.currents.add(v)
            else:
                out.append({'^': '**'}.get(v, v))
            k += 1
        return ' '.join(out)


# ====================================================================== the model
class Model:
    def __init__(self, kind):
        self.kind = kind            # 'dsge' or 'dsgenl'
        self.params = []
        self.init = {}
        self.vars = []
        self.leads = set()
        self.currents = set()
        self.declared = None
        self.funcs = []
        self.loglin = kind == 'dsgenl'

    def param_index(self, tok):
        body = tok[1:-1].strip()
        if '=' in body:
            nm, val = body.split('=', 1)
            nm = nm.strip()
            try:
                v = float(val.strip())
            except ValueError:
                raise StataError(f'invalid initial value in {tok}', 198)
            if nm not in self.init:
                self.init[nm] = v
        else:
            nm = body
        if nm.startswith('/'):
            nm = nm[1:]
        if ':' in nm:
            nm = nm.split(':')[-1]
        if not re.match(r'^[A-Za-z_]\w*$', nm):
            raise StataError(f'invalid parameter name {tok}', 198)
        if nm not in self.params:
            self.params.append(nm)
        return self.params.index(nm)

    def is_var(self, nm):
        return nm in self.vars or (self.declared is not None and nm in self.declared)

    def var_index(self, nm):
        if self.declared is not None and nm not in self.declared:
            raise StataError(f'variable {nm} not specified in observed(), unobserved(), exostate(), or '
                             f'endostate()', 198)
        if nm not in self.vars:
            self.vars.append(nm)
        return self.vars.index(nm)

    # ---------------------------------------------------------------- compile
    def compile(self, eq_strings):
        self.funcs = []
        self.src = []
        for lhs, rhs in eq_strings:
            code = f'({lhs}) - ({rhs})'
            self.src.append(code)
            self.funcs.append(eval('lambda V, VF, P: ' + code, dict(_ENV)))

    def resid(self, V, VF, P):
        with np.errstate(all='ignore'):
            return np.array([f(V, VF, P) for f in self.funcs])

    def order_vars(self, order):
        """Reindex the variables to the given order (states then controls)."""
        mp = {nm: i for i, nm in enumerate(order)}
        old = list(self.vars)
        perm = [mp[nm] for nm in old]
        new_src = []
        for code in self.src:
            code = re.sub(r'\bV\[(\d+)\]', lambda m_: f'V[{perm[int(m_.group(1))]}]', code)
            code = re.sub(r'\bVF\[(\d+)\]', lambda m_: f'VF[{perm[int(m_.group(1))]}]', code)
            new_src.append(code)
        self.vars = list(order)
        self.src = new_src
        self.funcs = [eval('lambda V, VF, P: ' + c, dict(_ENV)) for c in new_src]


# ====================================================================== parsing
def _split_eqs(body):
    """'(eq) (eq) ...' -> list of inner strings."""
    eqs = []
    s = body.strip()
    i = 0
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        if s[i] != '(':
            raise StataError('equation must be enclosed in parentheses', 198)
        depth = 0
        j = i
        while j < len(s):
            if s[j] == '(':
                depth += 1
            elif s[j] == ')':
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            raise StataError('unbalanced parentheses', 132)
        eqs.append(s[i + 1:j])
        i = j + 1
    return eqs


def _split_eq(eq):
    """'lhs = rhs [, opts]' -> lhs, rhs, opts."""
    k = find_top(eq, ',')
    opts = ''
    if k >= 0:
        opts = eq[k + 1:]
        eq = eq[:k]
    depth = 0
    pos = -1
    for i, c in enumerate(eq):
        if c in '({[':
            depth += 1
        elif c in ')}]':
            depth -= 1
        elif c == '=' and depth == 0:
            pos = i
            break
    if pos < 0:
        raise StataError('equation must contain an equal sign', 198)
    return eq[:pos].strip(), eq[pos + 1:].strip(), opts.strip()


def _lhs_var(lhs):
    """Variable named on the left-hand side of a dsge equation (with F. for states)."""
    t = re.sub(r'\{[^}]*\}', ' ', lhs)
    leads = re.findall(r'(?<![\w.])[Ff]1?\.\s*([A-Za-z_]\w*)', t)
    t2 = re.sub(r'(?<![\w.])[Ff]1?\.\s*[A-Za-z_]\w*', ' ', t)
    ids = [x for x in re.findall(r'(?<![\w.])([A-Za-z_]\w*)(?!\s*\()', t2)]
    return leads, ids


def parse_dsgenl(ip, body, opts):
    m = Model('dsgenl')
    obs = opts.get('observed', 3)
    exo = opts.get('exostate', 3)
    if obs is None:
        raise StataError('option observed() required', 198)
    if exo is None:
        raise StataError('option exostate() required', 198)
    obs = obs.split()
    exo = exo.split()
    unobs = (opts.get('unobserved', 5) or '').split()
    endo = (opts.get('endostate', 4) or '').split()
    m.observed, m.unobserved, m.exo, m.endo = obs, unobs, exo, endo
    if len(exo) != len(obs):
        raise StataError('number of observed variables must equal the number of exogenous state variables',
                         198)
    m.states = endo + exo
    m.controls = unobs + obs
    m.shocked = list(exo)
    m.declared = set(m.states + m.controls)
    eqs = _split_eqs(body)
    if len(eqs) != len(m.declared):
        raise StataError(f'model has {len(eqs)} equations but {len(m.declared)} variables', 198)
    tr = _Tr(m)
    sc = {k: v for k, v in getattr(ip, 'scalars', {}).items()} if hasattr(ip, 'scalars') else None
    strs = []
    for e in eqs:
        lhs, rhs, eo = _split_eq(e)
        if eo:
            raise StataError(f'options not allowed in dsgenl equation: {eo}', 198)
        strs.append((tr(lhs, sc), tr(rhs, sc)))
    m.compile(strs)
    for v in m.declared:
        if v not in m.vars:
            m.vars.append(v)
    m.order_vars(m.states + m.controls)
    m.loglin = not opts.has('linearapprox', 4)
    return m


def parse_dsge(ip, body, opts):
    m = Model('dsge')
    m.loglin = False
    eqs = _split_eqs(body)
    states, controls, observed, unobs, shocked = [], [], [], [], []
    strs = []
    tr = _Tr(m)
    sc = {k: v for k, v in getattr(ip, 'scalars', {}).items()} if hasattr(ip, 'scalars') else None
    for e in eqs:
        lhs, rhs, eo = _split_eq(e)
        o = Options(eo)
        leads, ids = _lhs_var(lhs)
        if o.has('state'):
            if len(leads) != 1:
                raise StataError('state equations must have F.statevar on the left-hand side', 198)
            v = leads[0]
            states.append(v)
            if not o.has('noshock'):
                shocked.append(v)
        else:
            if len(ids) != 1 or leads:
                raise StataError(f'invalid left-hand side in equation ({e})', 198)
            v = ids[0]
            controls.append(v)
            if o.has('unobserved', 5):
                unobs.append(v)
            else:
                observed.append(v)
        rhs = rhs if rhs.strip() else '0'
        strs.append((lhs, rhs))
    m.states, m.controls, m.observed, m.unobserved, m.shocked = states, controls, observed, unobs, shocked
    m.exo, m.endo = shocked, [s for s in states if s not in shocked]
    m.declared = set(states + controls)
    for v in observed:
        if ip.data.resolve(v, required=False) is None:
            raise StataError(f'variable {v} not found', 111)
    cstrs = [(tr(a, sc), tr(b, sc)) for a, b in strs]
    m.compile(cstrs)
    for v in m.declared:
        if v not in m.vars:
            m.vars.append(v)
    m.order_vars(states + controls)
    return m


# ====================================================================== solution
class Sol:
    pass


def steady_state(m, P, init=None):
    n = len(m.vars)
    if m.kind == 'dsge':
        return np.zeros(n)

    def f(u):
        with np.errstate(all='ignore'):
            v = np.exp(u)
        return m.resid(v, v, P)

    u0 = np.zeros(n) if init is None else np.log(np.maximum(init, 1e-300))
    best = None
    # starting points: the given one, then (when it fails, e.g. a strongly curved labour-supply
    # equation n^16) shifted and deterministic random starts in logs
    starts = [u0] + [u0 + s for s in (-1.0, 1.0, -2.0, 2.0)]
    rs_ = np.random.default_rng(12345)
    starts += [u0 + rs_.normal(0, 1.5, n) for _ in range(12)]
    for ust in starts:
        for meth in ('hybr', 'lm'):
            try:
                with np.errstate(all='ignore'):
                    r = sopt.root(f, ust, method=meth, options={'xtol': 1e-15} if meth == 'hybr' else
                                  {'xtol': 1e-15, 'ftol': 1e-15})
            except Exception:  # noqa: BLE001
                continue
            with np.errstate(all='ignore'):
                fr = f(r.x)
            if np.all(np.isfinite(r.x)) and np.all(np.isfinite(fr)) and np.max(np.abs(fr)) < 1e-8:
                best = r.x
                break
        if best is not None:
            break
    if best is None:
        if m.loglin:
            return None
        # linear approximation: variables may be zero or negative in the steady state -> solve in levels
        def fl(v):
            return m.resid(v, v, P)
        v0 = np.ones(n) if init is None else np.asarray(init, float)
        for meth in ('hybr', 'lm'):
            try:
                r = sopt.root(fl, v0, method=meth)
            except Exception:  # noqa: BLE001
                continue
            if np.all(np.isfinite(r.x)) and np.max(np.abs(fl(r.x))) < 1e-10:
                return r.x
        return None
    u = best
    # Newton polish with complex-step Jacobian
    for _ in range(5):
        fv = f(u)
        J = np.empty((n, n))
        h = 1e-30
        for j in range(n):
            uc = u.astype(complex)
            uc[j] += 1j * h
            vc = np.exp(uc)
            J[:, j] = m.resid(vc, vc, P).imag / h
        try:
            du = np.linalg.solve(J, -fv)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(du)):       # Pyodide: singular solves may give inf/nan silently
            break
        u = u + du
        if np.max(np.abs(du)) < 1e-16:
            break
    return np.exp(u)


def linearize(m, P, ss):
    """Return A, B with A E w' = B w, w = (x, y) hatted."""
    n = len(m.vars)
    h = 1e-30
    J0 = np.empty((n, n))
    J1 = np.empty((n, n))
    base = ss.astype(complex)
    for j in range(n):
        sc = ss[j] if (m.loglin and m.kind == 'dsgenl') else 1.0
        hh = h * (abs(sc) if sc != 0 else 1.0)
        vc = base.copy()
        vc[j] += 1j * hh
        J0[:, j] = m.resid(vc, base, P).imag / hh * sc
        J1[:, j] = m.resid(base, vc, P).imag / hh * sc
    return J1, -J0


def klein(A, B, nx, ctrl_first=False):
    """Solve A E w' = B w, w = (x, y) (Klein 2000).  The pencil is ordered as Stata does it (dsgenl:
    states first; dsge: controls first), so the unstable generalized eigenvalues come out in Stata's
    order.  Returns Sol with G, H, lam (stable first), nstable, ok."""
    n = A.shape[0]
    ny = n - nx
    if ctrl_first:
        pr = list(range(nx, n)) + list(range(nx))
        A, B = A[:, pr], B[:, pr]
    with np.errstate(all='ignore'):
        try:
            AA, BB, alpha, beta, Q, Z = sla.ordqz(A, B, sort='ouc', output='complex')
        except Exception:  # noqa: BLE001
            return None
        lam = np.where(np.abs(alpha) > 0, beta / np.where(alpha == 0, 1, alpha), np.inf)
    sol = Sol()
    sol.lam = lam
    nst = int(np.sum(np.abs(lam) < 1))
    sol.nstable = nst
    sol.ok = False
    if nst != nx:
        sol.reason = 'unstable' if nst < nx else 'indeterminate'
        return sol
    if ctrl_first:
        Zx, Zy = Z[ny:, :nx], Z[:ny, :nx]
    else:
        Zx, Zy = Z[:nx, :nx], Z[nx:, :nx]
    try:
        if np.linalg.cond(Zx) > 1e14:
            sol.reason = 'singular'
            return sol
        iZ = np.linalg.inv(Zx)
        G = (Zy @ iZ).real
        H = (Zx @ np.linalg.solve(AA[:nx, :nx], BB[:nx, :nx]) @ iZ).real
    except np.linalg.LinAlgError:
        sol.reason = 'singular'
        return sol
    if not (np.all(np.isfinite(G)) and np.all(np.isfinite(H))):
        sol.reason = 'singular'
        return sol
    sol.G, sol.H = G, H
    sol.ok = True
    return sol


def solve_model(m, theta):
    """theta = structural params then shock sds. Returns Sol with G, H, M, ss or ok=False."""
    npar = len(m.params)
    P = np.asarray(theta[:npar], float)
    sd = np.asarray(theta[npar:], float)
    ss = steady_state(m, P, getattr(m, 'ss_init', None))
    s = Sol()
    s.ok = False
    s.reason = 'steady'
    if ss is None:
        return s
    A, B = linearize(m, P, ss)
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return s
    nx = len(m.states)
    k = klein(A, B, nx)
    if k is None:
        return s
    k.ss = ss
    k.A, k.B = A, B
    M = np.zeros((nx, len(m.shocked)))
    for j, v in enumerate(m.shocked):
        M[m.states.index(v), j] = sd[j]
    k.M = M
    return k




def kalman_llv(Z, H, M, Y):
    """Per-observation log-likelihood contributions (None when not computable)."""
    r = kalman_ll(Z, H, M, Y, want_v=True)
    return r


def kalman_ll(Z, H, M, Y, want_pred=False, want_v=False):
    """Exact Gaussian log likelihood of Y (T, k, demeaned) for y_t = Z x_t, x' = H x + M e,
    started from the stationary distribution of x.  With want_pred also returns the one-step
    predicted states (T, nx)."""
    nx = H.shape[0]
    Q = M @ M.T
    # a unit (or explosive) root in the state transition: no stationary distribution to start from
    try:
        if nx and np.max(np.abs(np.linalg.eigvals(H))) >= 1 - 1e-9:
            return None if want_v else ((-np.inf, None) if want_pred else -np.inf)
    except np.linalg.LinAlgError:
        return None if want_v else ((-np.inf, None) if want_pred else -np.inf)
    with np.errstate(all='ignore'):
        try:
            P = sla.solve_discrete_lyapunov(H, Q)
        except Exception:  # noqa: BLE001
            return None if want_v else ((-np.inf, None) if want_pred else -np.inf)
    if not np.all(np.isfinite(P)):
        return None if want_v else ((-np.inf, None) if want_pred else -np.inf)
    P = (P + P.T) / 2
    x = np.zeros(nx)
    ll = 0.0
    T, kk = Y.shape
    xs = np.zeros((T, nx)) if want_pred else None
    llv = np.zeros(T) if want_v else None
    frozen = False
    Kg = iF = None
    ld = 0.0
    for t in range(T):
        if want_pred:
            xs[t] = x
        v = Y[t] - Z @ x
        if not frozen:
            PZ = P @ Z.T
            F = Z @ PZ
            F = (F + F.T) / 2
            if kk == 1:
                f11 = F[0, 0]
                if not f11 > 0:
                    return None if want_v else ((-np.inf, None) if want_pred else -np.inf)
                ld = math.log(f11)
                iF = np.array([[1.0 / f11]])
            else:
                sgn, ld = np.linalg.slogdet(F)
                if not sgn > 0:
                    return None if want_v else ((-np.inf, None) if want_pred else -np.inf)
                iF = np.linalg.inv(F)
            Kg = PZ @ iF
        lt = -0.5 * (kk * LOG2PI + ld + v @ iF @ v)
        ll += lt
        if want_v:
            llv[t] = lt
        x = H @ (x + Kg @ v)
        if not frozen:
            Pn = H @ (P - Kg @ PZ.T) @ H.T + Q
            Pn = (Pn + Pn.T) / 2
            if np.max(np.abs(Pn - P)) <= 1e-15 * max(1.0, np.max(np.abs(P))):
                frozen = True
            P = Pn
    if not np.isfinite(ll):
        ll = -np.inf
        if want_v:
            return None
    if want_v:
        return llv
    return (ll, xs) if want_pred else ll


# ====================================================================== constraints
def _cns_store(ip):
    st = getattr(ip, 'constraints', None)
    if st is None:
        st = {}
        ip.constraints = st
    return st


def _numlist(s):
    out = []
    for tok in s.replace(',', ' ').split():
        m = re.match(r'^(\d+)\s*/\s*(\d+)$', tok)
        if m:
            out += list(range(int(m.group(1)), int(m.group(2)) + 1))
        elif tok.isdigit():
            out.append(int(tok))
        else:
            raise StataError(f'invalid numlist: {s}', 121)
    return out


@command('constraint')
def cmd_constraint(ip, cmd, rest, by):
    s = rest.strip()
    st = _cns_store(ip)
    sub = s.split(None, 1)[0] if s else ''
    tail = s[len(sub):].strip()
    if sub in ('define', 'def', 'defi', 'defin'):
        s = tail
        sub = s.split(None, 1)[0] if s else ''
        tail = s[len(sub):].strip()
    if sub in ('list', 'l', 'li', 'lis', 'dir'):
        nums = _numlist(tail) if tail and tail != '_all' else sorted(st)
        for k in nums:
            if k in st:
                ip.txt(f'{k:>6}:  {st[k]}\n')
        return
    if sub in ('drop', 'drp'):
        if tail in ('_all', '_a', ''):
            st.clear()
            return
        for k in _numlist(tail):
            st.pop(k, None)
        return
    if sub == 'free':
        k = 1
        while k in st:
            k += 1
        ip.set_r(scalars={'free': k})
        return
    if sub == 'get':
        k = int(tail)
        ip.set_r(scalars={'defined': 1.0 if k in st else 0.0}, macros={'contents': st.get(k, '')})
        return
    if sub.isdigit():
        k = int(sub)
        if k < 1 or k > 1999:
            raise StataError('constraint number must be between 1 and 1,999', 198)
        if not tail:
            raise StataError('nothing found where constraint expected', 198)
        st[k] = tail
        return
    raise StataError('invalid syntax', 198)


class _Lin:
    def __init__(self, c=None, k=0.0):
        self.c = dict(c or {})
        self.k = float(k)

    @staticmethod
    def _w(o):
        return o if isinstance(o, _Lin) else _Lin(k=float(o))

    def __add__(self, o):
        o = self._w(o)
        c = dict(self.c)
        for n, v in o.c.items():
            c[n] = c.get(n, 0.0) + v
        return _Lin(c, self.k + o.k)

    __radd__ = __add__

    def __neg__(self):
        return _Lin({n: -v for n, v in self.c.items()}, -self.k)

    def __sub__(self, o):
        return self + (-self._w(o))

    def __rsub__(self, o):
        return self._w(o) - self

    def __mul__(self, o):
        o = self._w(o)
        if self.c and o.c:
            raise StataError('constraint is not linear', 130)
        if o.c:
            return o * self.k
        return _Lin({n: v * o.k for n, v in self.c.items()}, self.k * o.k)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._w(o)
        if o.c:
            raise StataError('constraint is not linear', 130)
        return self * (1.0 / o.k)


def _cns_matrix(ip, spec, pnames):
    """constraints(numlist) -> R, r, display lines.  pnames: full parameter names."""
    st = _cns_store(ip)
    nums = _numlist(spec)
    rows, rhs, txt = [], [], []

    def L(nm):
        nm = nm.strip()
        nm = re.sub(r'^/structural:', '', nm)
        nm = re.sub(r'^/:', '', nm)
        nm = nm.lstrip('/')
        if nm not in pnames:
            raise StataError(f'[{nm}] not found', 111)
        return _Lin({nm: 1.0})

    for k in nums:
        if k not in st:
            raise StataError(f'constraint ({k}) not found', 111)
        t = st[k]
        t2 = re.sub(r'_b\s*\[\s*([^\]]+?)\s*\]', lambda m_: f'_L({m_.group(1)!r})', t)
        t2 = re.sub(r'\[\s*([^\]]*?)\s*\]\s*([A-Za-z_][\w]*(?:\([\w.]+\))?)',
                    lambda m_: f'_L({(m_.group(1) + ":" + m_.group(2))!r})', t2)
        if '=' not in t2:
            raise StataError('constraint must contain an equal sign', 198)
        a, b = t2.split('=', 1)
        try:
            lin = eval(f'({a}) - ({b})', {'_L': L, '__builtins__': {}})
        except StataError:
            raise
        except Exception:  # noqa: BLE001
            raise StataError(f'invalid constraint: {t}', 198)
        lin = _Lin._w(lin)
        row = np.array([lin.c.get(n, 0.0) for n in pnames])
        rows.append(row)
        rhs.append(-lin.k)
        terms = []
        for j, n in enumerate(pnames):
            if row[j] == 0:
                continue
            lab = f'[/structural]{n}' if not n.startswith('sd(') else f'[/]{n}'
            c = row[j]
            if not terms:
                s_ = lab if c == 1 else ('- ' + lab if c == -1 else f'{g_fmt(c, 10)}*{lab}')
            else:
                s_ = ('+ ' + lab if c == 1 else ('- ' + lab if c == -1 else
                                                (f'+ {g_fmt(c, 10)}*{lab}' if c > 0 else f'- {g_fmt(-c, 10)}*{lab}')))
            terms.append(s_)
        txt.append(f' ({len(txt) + 1:>2})  ' + ' '.join(terms) + f' = {g_fmt(-lin.k, 10)}')
    R = np.array(rows) if rows else np.zeros((0, len(pnames)))
    return R, np.array(rhs), txt


def _free_param(R, r, p):
    """theta = a + T gamma spanning {R theta = r}."""
    if R.shape[0] == 0:
        return np.zeros(p), np.eye(p)
    single = all(np.count_nonzero(R[i]) == 1 for i in range(R.shape[0]))
    if single:
        a = np.zeros(p)
        fixed = []
        for i in range(R.shape[0]):
            j = int(np.flatnonzero(R[i])[0])
            a[j] = r[i] / R[i, j]
            fixed.append(j)
        free = [j for j in range(p) if j not in fixed]
        T = np.zeros((p, len(free)))
        for c, j in enumerate(free):
            T[j, c] = 1.0
        return a, T
    a = np.linalg.lstsq(R, r, rcond=None)[0]
    T = sla.null_space(R)
    return a, T


# ====================================================================== likelihood and optimizer
class Fit:
    pass


def _ll_factory(m, Y):
    idx = [m.controls.index(v) for v in m.observed]

    def ll(theta):
        s = solve_model(m, theta)
        if not s.ok:
            return -np.inf, s
        m.ss_init = s.ss
        v = kalman_ll(s.G[idx], s.H, s.M, Y)
        return v, s
    return ll


def _llv_factory(m, Y):
    idx = [m.controls.index(v) for v in m.observed]

    def llv(theta):
        s = solve_model(m, theta)
        if not s.ok:
            if m.kind == 'dsgenl' and getattr(s, 'reason', '') == 'steady':
                # Stata's dsgenl stops when the steady state cannot be found during the search
                raise StataError('could not find steady-state of model under initial parameter vector', 498)
            return None
        m.ss_init = s.ss
        return kalman_llv(s.G[idx], s.H, s.M, Y)
    return llv


def _polish(fv, x, fx, maxit=8):
    """Newton steps to the maximum with moderate-step central differences."""
    def f(z):
        v = fv(z)
        return _fsum(v) if v is not None and np.all(np.isfinite(v)) else -np.inf
    x = np.array(x, float)
    fx = f(x)
    D, g = _num_hess(f, x, fx, 1e-4)
    for _ in range(maxit):
        try:
            d = np.linalg.solve(-D, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(d)):
            break
        xn = x + d
        fn = f(xn)
        if not (np.isfinite(fn) and fn >= fx - 1e-9 * (abs(fx) + 1)):
            break
        x, fx = xn, fn
        D, g = _num_hess(f, x, fx, 1e-4)
        if np.max(np.abs(d) / (np.abs(x) + 1e-3)) < 1e-10:
            break
    return x, fx, D, g


def _num_hess(f, x, f0, rel=1e-4):
    k = len(x)
    h = rel * (np.abs(x) + 1e-2)
    D = np.zeros((k, k))
    fp = np.zeros(k)
    fm = np.zeros(k)
    for i in range(k):
        xp, xm = x.copy(), x.copy()
        xp[i] += h[i]
        xm[i] -= h[i]
        fp[i], fm[i] = f(xp), f(xm)
        D[i, i] = (fp[i] - 2 * f0 + fm[i]) / h[i] ** 2
    for i in range(k):
        for j in range(i):
            xpp = x.copy()
            xpp[i] += h[i]
            xpp[j] += h[j]
            xmm = x.copy()
            xmm[i] -= h[i]
            xmm[j] -= h[j]
            fpp, fmm = f(xpp), f(xmm)
            D[i, j] = D[j, i] = (fpp + fmm + 2 * f0 - fp[i] - fm[i] - fp[j] - fm[j]) / (2 * h[i] * h[j])
    g = (fp - fm) / (2 * h)
    return D, g


# ====================================================================== Stata's optimize() (port)
# A faithful port of the parts of Mata's optimize() (optimize_utilities.mata) and deriv() (deriv.mata)
# that dsge/dsgenl use: evaluator type gf0 (v0: per-observation log likelihood, numerical scores and
# Hessian with deriv's step-size search), technique "bfgs N nr", stepping with forward/backward
# searches, the Marquardt-type step for non-concave Hessians, and the ptol/vtol/nrtol convergence rule.
# Reproducing the algorithm (not only the optimum) lets the iteration log and the reported estimates
# agree with Stata to the displayed digits.

def _floatround(x):
    return float(np.float32(x))


def _fsum(v):
    return math.fsum(v.tolist())


def _invsym_neg(H):
    """invsym(-H); returns (inverse, concave flag).  A non positive-definite -H is treated as
    rank deficient (invsym zeroes the corresponding columns), which optimize() reports as
    'not concave'."""
    A = -np.asarray(H, float)
    A = (A + A.T) / 2
    if not np.all(np.isfinite(A)):
        return None, False
    # NOTE: numpy's cholesky under Pyodide (wasm) returns NaN instead of raising LinAlgError for a
    # matrix that is not positive definite, so test the factor (and scipy's checked version).
    try:
        L = sla.cholesky(A, lower=True, check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return None, False
    if not np.all(np.isfinite(L)) or np.min(np.abs(np.diag(L))) <= 0:
        return None, False
    try:
        inv = sla.cho_solve((L, True), np.eye(A.shape[0]), check_finite=False)
    except (np.linalg.LinAlgError, ValueError):
        return None, False
    if not np.all(np.isfinite(inv)):
        return None, False
    return (inv + inv.T) / 2, True


class _Deriv:
    """deriv() for evaluator type 'v' with the default 'interpol' step search."""

    def __init__(self, fv, k):
        self.fv = fv
        self.k = k
        self.scale = np.ones(k)
        self.h = np.ones(k)
        self.weak = True
        self.goals = (1e-8, 1e-7)
        self.params = None
        self.value = np.nan
        self.value_v = None

    def call(self, p, i, delta):
        q = np.array(p, float)
        if i is not None:
            q[i] = p[i] + _floatround(delta)
        vv = self.fv(q)
        if vv is None or not np.all(np.isfinite(vv)):
            return np.nan, None
        return _fsum(vv), vv

    def call2(self, p, i, hi, j, hj):
        q = np.array(p, float)
        q[i] = p[i] + _floatround(hi)
        q[j] = p[j] + _floatround(hj)
        vv = self.fv(q)
        if vv is None or not np.all(np.isfinite(vv)):
            return np.nan
        return _fsum(vv)

    def set_params(self, p):
        self.params = np.array(p, float)
        self.value, self.value_v = self.call(self.params, None, 0.0)
        return self.value

    # ---------------------------------------------------------------- step search
    def _h(self, i):
        p = self.params
        h = 1e-3
        h = (abs(p[i]) + h) * h
        self.h[i] = h
        scale = self.scale[i]
        if not scale:
            scale = 1.0
        r = self._search_interpol(i, h, scale)
        if r is None:
            return None
        scale, fph, fmh, fpv, fmv = r
        self.scale[i] = scale
        return _floatround(h * scale), fph, fmh, fpv, fmv

    def _search_interpol(self, i, h, scale):
        if self.weak:
            goal0, goal1 = 1e-4, 1e-3
        else:
            goal0, goal1 = self.goals
        mingoal = min(goal0 * 1e-2, 1e-10)
        itmax = 20
        value = self.value
        goal0 = (abs(value) + goal0) * goal0
        goal1 = (abs(value) + goal1) * goal1
        mgoal = (goal0 + goal1) / 2
        mingoal = (abs(value) + mingoal) * mingoal
        p = self.params
        fmh, fmv = self.call(p, i, -h * scale)
        if not np.isfinite(fmh):
            return self._h_missing(i, h, scale, np.nan, fmh)
        scale0, fm0, fm0v = scale, fmh, fmv
        dv = abs(value - fmh)
        scale1 = 0.0
        dv1 = 0.0
        scale2 = dv2 = np.nan
        it = 1
        while it <= itmax and (dv < goal0 or dv > goal1):
            if dv < mingoal:
                newscale = 2 * scale
            elif it == 1:
                newscale = _ipol_lin(mgoal, scale, dv, scale1, dv1)
            else:
                newscale = _ipol_quad(mgoal, scale, dv, scale1, dv1, scale2, dv2)
            if (not np.isfinite(newscale) or newscale <= 0 or (dv > goal1 and newscale > scale)
                    or (dv < goal0 and newscale < scale)):
                newscale = 2 * scale if dv < goal0 else scale / 2
            scale2, dv2 = scale1, dv1
            scale1, dv1 = scale, dv
            scale = newscale
            fmh, fmv = self.call(p, i, -h * scale)
            if not np.isfinite(fmh):
                return self._h_missing(i, h, scale, np.nan, fmh)
            dv = abs(value - fmh)
            it += 1
        met = not (dv < goal0 or dv > goal1)
        if not met:
            scale, fmh, fmv = scale0, fm0, fm0v
        fph, fpv = self.call(p, i, h * scale)
        if not np.isfinite(fph):
            return self._h_missing(i, h, scale, fph, fmh)
        if not met:
            return self._h_2(i, h, scale, fph, fmh, fpv, fmv)
        return scale, fph, fmh, fpv, fmv

    def _h_missing(self, i, h, scale, fph, fmh):
        p = self.params
        fp, fm = fph, fmh
        fpv = fmv = None
        it = 1
        while it <= 50 and (not np.isfinite(fm) or not np.isfinite(fp)):
            scale = scale / 2
            fm, fmv = self.call(p, i, -h * scale)
            if np.isfinite(fm):
                fp, fpv = self.call(p, i, h * scale)
            it += 1
        if not (np.isfinite(fm) and np.isfinite(fp)):
            return self._one_sided(i, h, scale * 2.0 ** (it - 1))
        return self._h_2(i, h, scale, fp, fm, fpv, fmv)

    def _one_sided(self, i, h, scale):
        """Safety net (not in Stata's deriv): at the edge of the region where the model can be solved
        one side of the central difference stays missing (and the other may be flat at the step the
        search reached). Take the feasible side alone with the step grown until the change reaches
        the goal, mirrored into a central difference (zero second derivative), so that the
        optimizer can move back into the interior instead of stopping."""
        goal0 = (abs(self.value) + self.goals[0]) * self.goals[0]
        p = self.params
        for side in (1.0, -1.0):
            sc = scale
            last = None
            for _ in range(80):
                f1, v1 = self.call(p, i, side * h * sc)
                if not np.isfinite(f1):
                    break
                last = (sc, f1, v1)
                if abs(f1 - self.value) >= goal0:
                    break
                sc *= 2
            if last is None or not abs(last[1] - self.value) > 0:
                continue
            sc, f1, v1 = last
            v2 = (2 * np.asarray(self.value_v) - np.asarray(v1)) if (v1 is not None and self.value_v is not None) \
                else None
            f2 = 2 * self.value - f1
            if side > 0:
                return sc, f1, f2, v1, v2
            return sc, f2, f1, v2, v1
        return None

    def _h_2(self, i, h, scale, fph, fmh, fpv, fmv):
        goal0, goal1 = self.goals
        mingoal = min(goal0 * 1e-4, 1e-12)
        itmax = 40
        value = self.value
        goal0 = (abs(value) + goal0) * goal0
        goal1 = (abs(value) + goal1) * goal1
        mgoal = (goal0 + goal1) / 2
        mingoal = (abs(value) + mingoal) * mingoal
        p = self.params
        dv = (abs(value - fph) + abs(value - fmh)) / 2
        bestdv, bestscale = dv, scale
        scale1 = 0.0
        dv1 = 0.0
        scale2 = dv2 = np.nan
        it = 1
        while it <= itmax and (dv < goal0 or dv > goal1):
            if dv < mingoal:
                newscale = 2 * scale
            elif it == 1:
                newscale = _ipol_lin(mgoal, scale, dv, scale1, dv1)
            else:
                newscale = _ipol_quad(mgoal, scale, dv, scale1, dv1, scale2, dv2)
            if (not np.isfinite(newscale) or newscale <= 0 or (dv > goal1 and newscale > scale)
                    or (dv < goal0 and newscale < scale)):
                newscale = 2 * scale if dv < goal0 else scale / 2
            scale2, dv2 = scale1, dv1
            scale1, dv1 = scale, dv
            scale = newscale
            fmh, fmv = self.call(p, i, -h * scale)
            if np.isfinite(fmh):
                fph, fpv = self.call(p, i, h * scale)
            if not (np.isfinite(fmh) and np.isfinite(fph)):
                if bestdv >= mingoal:
                    scale = bestscale
                    fmh, fmv = self.call(p, i, -h * scale)
                    fph, fpv = self.call(p, i, h * scale)
                    return scale, fph, fmh, fpv, fmv
                return self._one_sided(i, h, bestscale)
            dv = (abs(value - fph) + abs(value - fmh)) / 2
            if dv > 1.1 * bestdv or (dv >= 0.9 * bestdv and scale < bestscale):
                bestdv, bestscale = dv, scale
            it += 1
        if dv < goal0 or dv > goal1:
            if bestdv >= mingoal:
                scale = bestscale
                fmh, fmv = self.call(p, i, -h * scale)
                fph, fpv = self.call(p, i, h * scale)
            else:
                return self._one_sided(i, h, bestscale)
        return scale, fph, fmh, fpv, fmv

    # ---------------------------------------------------------------- results
    def gradient(self):
        k = self.k
        g = np.zeros(k)
        for i in range(k):
            r = self._h(i)
            if r is None:
                return None
            hi, fph, fmh, fpv, fmv = r
            if hi:
                g[i] = _fsum((fpv - fmv) / (2 * hi))
        return g

    def hessian(self):
        k = self.k
        v0 = self.value
        g = np.zeros(k)
        Hs = np.zeros((k, k))
        hs = np.zeros(k)
        fphs = np.zeros(k)
        fmhs = np.zeros(k)
        p = self.params
        for i in range(k):
            r = self._h(i)
            if r is None:
                return None, None
            hi, fph, fmh, fpv, fmv = r
            # deriv.mata passes (fm, fp) in swapped positions here; the sums are symmetric
            fm_, fp_ = fph, fmh
            g[i] = _fsum((fpv - fmv) / (2 * hi))
            hs[i] = hi
            fmhs[i] = fm_
            fphs[i] = fp_
            Hs[i, i] = (fp_ - 2 * v0 + fm_) / (hi ** 2)
            for j in range(i):
                fpp = self.call2(p, i, hi, j, hs[j])
                fmm = self.call2(p, i, -hi, j, -hs[j])
                Hs[i, j] = Hs[j, i] = (fpp + fmm + 2 * v0 - fp_ - fm_ - fphs[j] - fmhs[j]) / (2 * hi * hs[j])
        return g, Hs


def _ipol_lin(x, y0, x0, y1, x1):
    with np.errstate(all='ignore'):
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else np.nan


def _ipol_quad(x, y0, x0, y1, x1, y2, x2):
    with np.errstate(all='ignore'):
        try:
            return (y0 * (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2)) +
                    y1 * (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2)) +
                    y2 * (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1)))
        except ZeroDivisionError:
            return np.nan


def _mreldif(a, b):
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1))) if len(a) else 0.0


def _reldif(a, b):
    return abs(a - b) / (abs(b) + 1)


class _StataOptimize:
    """optimize() with technique 'bfgs nb nr' (nr unlimited) and a v0 evaluator."""

    def __init__(self, ip, fv, g0, show, nbfgs, maxiter=300, cycle=None):
        self.ip = ip
        self.show = show
        self.k = len(g0)
        self.D = _Deriv(fv, self.k)
        self.params = np.array(g0, float)
        self.cycle = cycle or [('bfgs', nbfgs), ('nr', 0)]
        self.cycle_idx = 0
        self.cycle_iter = 1
        self.maxiter = maxiter
        self.ptol, self.vtol, self.nrtol = 1e-6, 1e-7, 1e-5
        self.log = [np.nan] * 20
        self.iter = 0
        self.backup = 0
        self.concave = True
        self.converged = False
        self.invert = False
        self.reset = 0
        self.H = None
        self.gradient = None
        self.value = np.nan
        self.k_notconcave = 0

    # ---------------------------------------------------------------- evaluation
    def tech(self):
        return self.cycle[self.cycle_idx][0]

    def eval(self, todo):
        """opt__eval_cycle."""
        if todo and self.cycle_iter == 1 and self.iter:
            if self.show:
                self.ip.txt(f'(switching technique to {self.tech()})\n')
            if self.tech() == 'nr':
                self.invert = True
            else:
                if self.H is not None:
                    inv, ok = _invsym_neg(self.H)
                    self.H = inv if ok else np.eye(self.k)
                self.invert = False
        tech = self.tech()
        v = self.D.set_params(self.params)
        self.value = v
        if todo and np.isfinite(v):
            if tech == 'bfgs':
                g = self.D.gradient()
                if g is None:
                    raise StataError('could not calculate numerical derivatives -- flat or discontinuous region '
                                     'encountered', 430)
                self.gradient = g
                self._bfgs()
            else:
                g, Hs = self.D.hessian()
                if g is None:
                    raise StataError('could not calculate numerical derivatives -- flat or discontinuous region '
                                     'encountered', 430)
                self.gradient, self.H = g, Hs
        if todo:
            ki = self.cycle[self.cycle_idx][1]
            self.cycle_iter = (self.cycle_iter % ki) + 1 if ki else np.nan
            if self.cycle_iter == 1:
                self.cycle_idx = (self.cycle_idx + 1) % len(self.cycle)
                self.cycle_iter = 1
            if self.invert and np.isfinite(self.value):
                self.oldparams = self.params.copy()
                self.oldgrad = self.gradient.copy()

    def _bfgs(self):
        k = self.k
        if self.iter == 0:
            self.oldparams = self.params.copy()
            self.oldgrad = self.gradient.copy()
            self.H = np.eye(k)
            return
        V = self.H
        eps = 1e-8
        db = self.params - self.oldparams
        dg = self.gradient - self.oldgrad
        dbdgp = float(db @ dg)
        dgHdgp = float(dg @ V @ dg)
        bPb = float(db @ db)
        gPg = float(dg @ dg)
        if abs(dbdgp * dgHdgp) > eps * gPg * bPb:
            d = db / dbdgp - V @ dg / dgHdgp
            V = V - np.outer(db, db) / dbdgp + dgHdgp * np.outer(d, d) - np.outer(V @ dg, dg @ V.T) / dgHdgp
            V = (V + V.T) / 2
            if not np.all(np.isfinite(V)):
                raise StataError('Hessian is unstable', 430)
            self.H = V
        else:
            if self.reset < 10:
                if self.show:
                    self.ip.txt('BFGS stepping has contracted, resetting BFGS Hessian\n')
                self.H = np.eye(k)
                self.reset += 1
            else:
                raise StataError('cannot compute an improvement -- flat region encountered', 430)
        self.oldparams = self.params.copy()
        self.oldgrad = self.gradient.copy()

    def value_only(self):
        self.value = self.D.set_params(self.params)
        return self.value

    # ---------------------------------------------------------------- iteration
    def log_value(self):
        self.log[self.iter % 20] = 0.0 if not np.isfinite(self.value) else self.value
        self.iter += 1

    def print_log(self):
        if not self.show:
            return
        from .fmt import fmt_num
        if not self.concave:
            msg = '  (not concave)'
        elif self.backup >= 6:
            msg = '  (backed up)'
        else:
            msg = '  '
        it = self.iter - 1
        self.ip.txt(f'Iteration {it}:{"  " if it < 10 else " "}Log likelihood = ')
        self.ip.res(fmt_num(self.value, '%10.8g'))
        self.ip.txt(msg + '\n')

    def concave_of(self, H):
        if self.invert:
            inv, ok = _invsym_neg(H)
            return inv, ok
        return H, bool(np.all(np.diag(H) != 0))

    def run(self):
        # iteration 0
        self.eval(2)
        if not np.isfinite(self.value):
            raise StataError('initial values not feasible', 1400)
        self.log_value()
        self.D.weak = False
        self.v0 = self.value
        self.invert = False
        if self.show and len(self.cycle) > 1:
            # Stata names the first technique only when technique() cycles through several
            self.ip.txt(f'(setting technique to {self.cycle[0][0]})\n')
        it = 1
        self.stalled = 0
        while not self.converged and it <= self.maxiter:
            self.step()
            it += 1
            # safeguard: a step that could not improve the likelihood at all (backward search exhausted)
            # leaves the parameters unchanged; after 3 such steps in a row stop instead of looping to maxiter
            if self.stalled >= 3:
                break
        if self.H is not None:
            _, self.concave = self.concave_of(self.H)
        self.print_log()
        if not self.converged and self.show:
            # Stata: the last iteration line, then the note
            self.ip.txt('convergence not achieved\n')
        return self.params, self.value, self.iter - 1, self.converged, list(self.log)

    def step(self):
        v0 = self.value
        p0 = self.params.copy()
        invH, self.concave = self.concave_of(self.H)
        if self.concave:
            delta = self.gradient @ invH
        self.print_log()
        if self.concave:
            self._step(p0, v0, delta, 60, 1 / 8, 2)
        else:
            self._marquardt(p0, v0)
        if np.array_equal(self.params, p0):
            self.stalled += 1
            if self.stalled == 1 and self.tech() == 'nr' and np.any(self.gradient):
                # second chance: steepest-ascent step of the Marquardt size
                self.H = -np.eye(self.k) * max(1.0, float(np.max(np.abs(np.diag(self.H)))))
        else:
            self.stalled = 0
        self._check_conv(p0, v0)
        self.log_value()

    def _step(self, p0, v0, delta, maxback, start, inc):
        self.params = p0 + delta
        self.value_only()
        if not np.isfinite(self.value) or self.value < v0:
            self._backward(v0, p0, maxback)
        else:
            self._forward(delta, start, inc)
            self.backup = 0
        self.eval(2)
        if not np.isfinite(self.value):
            raise StataError('discontinuous region encountered\ncannot compute an improvement', 430)

    def _backward(self, v0, p0, maxback):
        iback = 1
        while iback <= maxback and (not np.isfinite(self.value) or self.value < v0):
            self.params = (self.params + p0) / 2
            self.value_only()
            iback += 1
        if iback > maxback:
            self.params = p0
            self.value_only()
        self.backup = iback - 1

    def _forward(self, delta, start, inc):
        delta = start * delta
        while True:
            v1 = self.value
            p1 = self.params.copy()
            self.params = p1 + delta
            self.value_only()
            delta = inc * delta
            if not (np.isfinite(self.value) and self.value > v1):
                break
        self.value = v1
        self.params = p1
        self.backup = 0

    def _marquardt(self, p0, v0):
        H = self.H.copy()
        adj = 1.1
        ok = False
        tries = 0
        while not ok and tries < 60:
            H = H - adj * np.diag(np.abs(np.diag(H)))
            invH, ok = self.concave_of(H)
            adj = 2 * adj
            tries += 1
        if not ok:
            # safeguard (zero or non-finite diagonal): fall back to a steepest-ascent direction
            H = -np.eye(self.k) if self.invert else np.eye(self.k)
            invH, ok = self.concave_of(H)
        self.H = H
        delta = self.gradient @ invH
        # opt__singularHutil_size
        upper, lower = 1e-2, 1e-8
        if self.iter <= 2:
            eps = upper
        else:
            va = self.log[(self.iter - 2) % 20]
            vb = self.log[(self.iter - 1) % 20]
            eps = min(upper, max(lower, 0.1 * (vb - va) / abs(va)))
        den = float(self.gradient @ delta)
        c = eps * abs(self.value) / den if den else 2.0
        if not np.isfinite(c):
            c = 2.0
        delta = c * delta
        self._step(p0, v0, delta, 60, 1, 2)

    def _check_conv(self, p0, v0):
        self.converged = False
        pconv = _mreldif(self.params, p0)
        vconv = _reldif(self.value, v0)
        if self.concave:
            self.k_notconcave = 0
        elif vconv <= self.vtol:
            self.k_notconcave += 1
        conv = pconv <= self.ptol or vconv <= self.vtol
        if conv:
            tech = self.tech()
            invH, ok = self.concave_of(self.H)
            self.concave = ok
            if ok:
                conv = abs(float(self.gradient @ invH @ self.gradient)) < self.nrtol
            else:
                conv = False
            if conv and tech == 'bfgs':
                Hkeep, gkeep = self.H, self.gradient
                g, Hs = self.D.hessian()
                inv, ok2 = _invsym_neg(Hs)
                conv = ok2 and abs(float(g @ inv @ g)) < self.nrtol
                if conv:
                    self.hessian = Hs
                self.H, self.gradient = Hkeep, gkeep
        self.converged = conv


# ====================================================================== identification
def _idcheck(m, theta, free_idx, tol=1e-6):
    """Local identification at theta: rank of d(autocovariances of the observed controls)/d(theta_free).
    Returns None when identified, else the list of likely-unidentified parameter names."""
    idx = [m.controls.index(v) for v in m.observed]
    L = max(4, 2 * len(m.states) + 2)

    def moments(th):
        s = solve_model(m, th)
        if not s.ok:
            return None
        Z = s.G[idx]
        with np.errstate(all='ignore'):
            P = sla.solve_discrete_lyapunov(s.H, s.M @ s.M.T)
        out = []
        Hk = np.eye(len(m.states))
        for _ in range(L + 1):
            out.append((Z @ Hk @ P @ Z.T).ravel())
            Hk = s.H @ Hk
        return np.concatenate(out)

    m0 = moments(theta)
    if m0 is None:
        return None
    J = np.zeros((len(m0), len(free_idx)))
    for c, j in enumerate(free_idx):
        h = 1e-6 * max(1.0, abs(theta[j]))
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        a, b = moments(tp), moments(tm)
        if a is None or b is None:
            return None
        J[:, c] = (a - b) / (2 * h)
    nrm = np.linalg.norm(J, axis=0)
    names = m.params + [f'sd(e.{s})' for s in m.shocked]
    bad = [names[free_idx[c]] for c in range(len(free_idx)) if nrm[c] <= tol * max(1.0, np.max(nrm))]
    if bad:
        return bad
    Js = J / np.where(nrm > 0, nrm, 1)
    if not np.all(np.isfinite(Js)):
        return None
    try:
        U, S, Vt = np.linalg.svd(Js)
    except np.linalg.LinAlgError:
        return None
    if S[-1] <= tol * S[0]:
        v = Vt[-1]
        k = int(np.argmax(np.abs(v)))
        return [names[free_idx[k]]]
    return None


# ====================================================================== display helpers
def _g9(v):
    return g_fmt(v, 9)


def _crit(level):
    return sps.norm.ppf(1 - (100 - level) / 200)


def _coef_row(ip, lab, b, se, kind, crit, aux=False):
    if aux:
        ip.txt(f'{lab:>13}|')
    else:
        ip.txt(f'{lab[:12]:>12} |')
    if kind == 'constrained':
        ip.res(f'{_g9(b):>11}')
        ip.txt('  (constrained)\n')
        return
    if kind == 'omitted':
        ip.res(f'{"0":>11}')
        ip.txt('  (omitted)\n')
        return
    miss = se is None or not np.isfinite(se) or se <= 0
    if miss:
        if aux:
            ip.res(f'{_g9(b):>11}{".":>11}' + ' ' * 17 + f'{".":>13}{".":>12}\n')
        else:
            ip.res(f'{_g9(b):>11}{".":>11}{".":>9}{".":>8}{".":>13}{".":>12}\n')
        return
    lo, hi = b - crit * se, b + crit * se
    if aux:
        ip.res(f'{_g9(b):>11}{_g9(se):>11}' + ' ' * 17 + f'{_g9(lo):>13}{_g9(hi):>12}\n')
        return
    z = b / se
    p = 2 * sps.norm.sf(abs(z))
    zs = f'{z:9.2f}' if abs(z) < 1e5 else f'{g_fmt(z, 8):>9}'
    ip.res(f'{_g9(b):>11}{_g9(se):>11}{zs}{p:8.3f}{_g9(lo):>13}{_g9(hi):>12}\n')


def _table_head(ip, depvar='', delta=False, level=95, lw=12):
    ip.txt('-' * (lw + 66) + '\n')
    se = 'Std. err.'
    if delta:
        ip.txt(f'{"":>{lw}} |{"":>12}Delta-method\n')
        se = 'std. err.'
    ci = f'[{g_fmt(level, 9)}% conf. interval]'
    ip.txt(f'{depvar[:lw]:>{lw}} | Coefficient  {se}      z    P>|z|{ci:>25}\n')
    ip.txt('-' * (lw + 1) + '+' + '-' * 64 + '\n')


def _sep(ip, lw=12):
    ip.txt('-' * (lw + 1) + '+' + '-' * 64 + '\n')


def _eqhead(ip, name, lw=12):
    ip.res(f'{name[:lw]:<{lw}}')
    ip.txt(' |\n')


def _label_width(ip, labels):
    """Width of the first column: 12, widened for longer names when the line size allows
    (Stata's lstretch, active above the default line size), at most 32."""
    ls = int(getattr(ip, 'linesize', 80) or 80)
    if not getattr(ip, 'linesize_set', False) or ls <= 80:
        return 12
    mx = max([len(x) for x in labels] + [12])
    return min(mx, 32, max(12, ls - 67))


def _header(ip, fit):
    from .cmds_var import _sample_line
    from .fmt import comma_int
    ip.txt('\n' + fit.title + '\n\n')
    d = ip.data
    used = _sample_line(ip, d, fit.mask)
    right = f'Number of obs = {comma_int(fit.N)}'
    ip.txt(' ' * max(1, 78 - used - len(right)) + 'Number of obs = ')
    ip.res(f'{comma_int(fit.N)}\n')
    ip.txt('Log likelihood = ')
    ip.res((g_fmt(fit.ll, 10).strip() if np.isfinite(fit.ll) else '.') + '\n')


def _ridge_check(m, theta, npar):
    """Structural parameters behind a near-unit root of the state transition at theta (empty
    when the solution is not on such a ridge)."""
    m.ss_init = None
    try:
        sol = solve_model(m, theta)
    except (StataError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        return []
    if not sol.ok or sol.H is None or not np.all(np.isfinite(sol.H)):
        return []
    try:
        lam = float(np.max(np.abs(np.linalg.eigvals(np.asarray(sol.H, float)))))
    except np.linalg.LinAlgError:
        return []
    if lam <= 0.99:
        return []
    return [j for j in range(npar) if 0.95 < abs(theta[j]) < 1.05]


def _ridge_restart(ip, m, fv, a, T, th0, gh, llh, Y, npar, nbfgs):
    """If the converged point lies on a ridge near a unit root, optimise again (silently) from
    a grid of starting values: each autoregressive parameter at the ridge in .1, .3, .5, .7, .9,
    the other structural parameters at their starting values, shock standard deviations at the
    standard deviation of the observed variables. Returns (gh, ll, ic, conv, optimizer) of a
    clearly better fit, else None."""
    import itertools
    theta = a + T @ gh
    cand = _ridge_check(m, theta, npar)
    if not cand or not np.isfinite(llh):
        return None
    grid = (0.1, 0.3, 0.5, 0.7, 0.9)
    if len(cand) <= 2:
        combos = list(itertools.product(grid, repeat=len(cand)))
    else:
        combos = [(g,) * len(cand) for g in grid]
    sdy = float(np.mean(np.std(Y, axis=0, ddof=1))) if Y.size else 1.0
    if not (np.isfinite(sdy) and sdy > 0):
        sdy = 1.0
    best = None
    for combo in combos:
        st = np.array(th0, float)
        for j, v in zip(cand, combo):
            st[j] = v * np.sign(theta[j]) if theta[j] else v
        st[npar:] = sdy
        g0 = T.T @ (st - a)
        try:
            o2 = _StataOptimize(ip, fv, g0, False, nbfgs, maxiter=100)
            m.ss_init = None
            g2, l2, ic2, c2, _ = o2.run()
        except (StataError, ValueError, FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError):
            continue
        if c2 and np.isfinite(l2) and (best is None or l2 > best[1]):
            best = (g2, l2, ic2, c2, o2)
            # the first clearly better optimum ends the search (keeps the cost of the check low)
            if l2 > llh + max(0.01, 1e-4 * (abs(llh) + 1)):
                break
    m.ss_init = None
    if best is None or best[1] <= llh + max(0.01, 1e-4 * (abs(llh) + 1)):
        return None
    return best


def _display(ip, fit, level=None, nocns=False):
    level = level or fit.level
    crit = _crit(level)
    _header(ip, fit)
    if fit.cns_txt and not nocns:
        for t in fit.cns_txt:
            ip.txt(t + '\n')
    note_ll = getattr(fit, 'restart_note', None)
    if note_ll is not None:
        import textwrap
        msg = ('Note: Stata Web restarted the optimizer from other starting values; the first run '
               'ended on a likelihood ridge near a unit root (log likelihood '
               f'{g_fmt(note_ll, 10).strip()}). Stata itself may report the iteration log differently.')
        ip.txt('\n'.join(textwrap.wrap(msg, 79, subsequent_indent='      ')) + '\n')
    m = fit.m
    dv = m.observed[0] if len(m.observed) == 1 else ''
    _table_head(ip, dv, level=level)
    _eqhead(ip, '/structural')
    se = np.sqrt(np.maximum(np.diag(fit.V), 0))
    npar = len(m.params)
    for j, nm in enumerate(m.params):
        kind = 'constrained' if j in fit.fixed else 'normal'
        _coef_row(ip, nm, fit.theta[j], se[j], kind, crit)
    _sep(ip)
    for c, sname in enumerate(m.shocked):
        j = npar + c
        kind = 'constrained' if j in fit.fixed else 'normal'
        _coef_row(ip, f'sd(e.{sname})', fit.theta[j], se[j], kind, crit, aux=True)
    ip.txt('-' * 78 + '\n')
    if fit.idskip:
        ip.txt('Note: Skipped identification check.\n')
    elif getattr(fit, 'id_final', None):
        ip.txt('Note: Parameters not identified at reported values.\n')
    if fit.solve and fit.sol_ok:
        if fit.kind == 'dsgenl':
            ip.txt('Note: Model solved at specified parameters; maximization options ignored.\n')
        else:
            ip.txt('Note: Model solved at specified parameters.\n')
    if not fit.sol_ok:
        ip.txt('Warning: Model cannot be solved at current parameter values. Current values\n'
               '         imply a model that is not saddle-path stable.\n')


# ====================================================================== the command
def _parse_from(ip, raw, names):
    vals = {}
    if not raw:
        return vals
    raw = raw.split(',')[0].strip()
    # init_specs: matrix names and name=# pairs, mixed; later ones override (from(b alpha=0.3))
    for m in re.finditer(r'([/\w:().]+)\s*=\s*(-?[\d.eE+-]+)|(\S+)', raw):
        if m.group(3):
            M = ip.get_matrix(m.group(3))
            for j, cn in enumerate(M.colnames):
                vals[re.sub(r'^(/structural:|/:|/)', '', cn)] = float(M.a.ravel()[j])
        else:
            nm = re.sub(r'^(/structural:|/:|/)', '', m.group(1))
            vals[nm] = float(m.group(2))
    return vals


def _split_body(main):
    """Equations '(..)(..)' then optional if/in."""
    depth = 0
    last = -1
    for i, c in enumerate(main):
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                last = i
        elif depth == 0 and not c.isspace():
            break
    return main[:last + 1], main[last + 1:]


_ALLOWED = {'solve', 'noidencheck', 'from', 'constraints', 'nolog', 'log', 'level', 'nocnsreport',
            'observed', 'unobserved', 'exostate', 'endostate', 'linearapprox', 'nodemean', 'post',
            'idtolerance', 'steadytolerance', 'steadyinit', 'vce', 'iterate', 'technique', 'difficult',
            'tolerance', 'ltolerance', 'nrtolerance', 'coeflegend', 'noci', 'nopvalues', 'trace',
            'gradient', 'showstep', 'hessian', 'showtolerance', 'cformat', 'pformat', 'sformat', 'nolstretch'}


def _parse_technique(spec):
    """technique(bfgs) / technique(bfgs 5 nr 10) -> [(tech, iterations)]; a single technique runs
    alone (0 = no switching); in a list a technique without a count runs 5 iterations (Stata)."""
    toks = spec.split()
    out = []
    i = 0
    while i < len(toks):
        t = toks[i].lower()
        if t not in ('nr', 'bfgs'):
            raise StataError(f'Stata Web: technique({t}) is not supported with dsge (available: nr, bfgs)', 198)
        n = None
        if i + 1 < len(toks) and re.match(r'^\d+$', toks[i + 1]):
            n = int(toks[i + 1])
            i += 1
        out.append([t, n])
        i += 1
    if not out:
        return None
    if len(out) == 1:
        return [(out[0][0], 0)]
    return [(t, 5 if n is None else n) for t, n in out]


def _canon_opt(n):
    for full, mn in (('constraints', 6), ('observed', 3), ('unobserved', 5), ('exostate', 3), ('endostate', 4),
                     ('linearapprox', 4), ('noidencheck', 6), ('nocnsreport', 5), ('iterate', 4),
                     ('technique', 4), ('level', 3)):
        if full.startswith(n) and len(n) >= mn:
            return full
    return n


def _run(ip, kind, rest):
    from .syntax import parse_command
    from .cmds_var import _need_ts
    s = rest.strip()
    if not s or s.startswith(','):
        est = ip.est
        if est is None or est.get('cmd') != kind:
            raise StataError('last estimates not found' if kind == 'dsge' else 'results for dsgenl not found', 301)
        o = Options(s[1:] if s.startswith(',') else '')
        for n in o.names():
            if _canon_opt(n) not in ('level', 'nocnsreport', 'noci', 'nopvalues', 'coeflegend'):
                raise StataError(f'option {n} not allowed', 198)
        lev = o.get('level', 3)
        _display(ip, est['_fit'], level=float(lev) if lev else None, nocns=o.has('nocnsreport', 5))
        return
    k = find_top(s, ',')
    main = s if k < 0 else s[:k]
    opts = Options(s[k + 1:] if k >= 0 else '')
    for n in opts.names():
        cn = _canon_opt(n)
        if cn not in _ALLOWED:
            raise StataError(f'option {n} not allowed', 198)
        if kind == 'dsge' and cn in ('observed', 'unobserved', 'exostate', 'endostate', 'linearapprox',
                                     'steadyinit', 'steadytolerance'):
            raise StataError(f'option {n}() not allowed', 198)
    body, tail = _split_body(main)
    p = parse_command(tail)
    d = ip.data
    _need_ts(d)
    m = parse_dsgenl(ip, body, opts) if kind == 'dsgenl' else parse_dsge(ip, body, opts)
    solve = opts.has('solve')
    nolog = opts.has('nolog')
    idskip = opts.has('noidencheck', 6)
    demean = not opts.has('nodemean')
    lev = opts.get('level', 3)
    level = float(lev) if lev else 95.0
    # sample (time order)
    mask = ip.mark(p)
    for v in m.observed:
        nm = d.resolve(v, required=False)
        if nm is None:
            raise StataError(f'variable {v} not found', 111)
        mask &= ~np.isnan(np.asarray(d.cols[nm], float))
    tv = d.ts['time']
    tvals = np.asarray(d.cols[tv], float)
    order = np.argsort(tvals, kind='stable')
    rows = order[mask[order]]
    if len(rows) == 0:
        raise StataError('no observations', 2000)
    msk = np.zeros(d.n, bool)
    msk[rows] = True
    from .cmds_var import _gaps
    if _gaps(d, msk) > 0:
        # the Kalman filter needs consecutive periods; Stata refuses such a sample
        raise StataError('gaps not allowed', 459)
    Yraw = np.column_stack([np.asarray(d.cols[d.resolve(v)], float)[rows] for v in m.observed])
    mu = Yraw.mean(axis=0) if demean else np.zeros(Yraw.shape[1])
    Y = Yraw - mu
    # parameters: structural (order of appearance) then shock standard deviations
    pnames = m.params + [f'sd(e.{sv})' for sv in m.shocked]
    npar = len(m.params)
    if len(m.observed) > len(m.shocked):
        # stochastic singularity: Stata refuses the model before any computation
        raise StataError('cannot have more variables than shocks', 198)
    fromv = _parse_from(ip, opts.get('from'), pnames)
    th0 = np.zeros(len(pnames))
    for j, nm in enumerate(pnames):
        if nm in fromv and fromv[nm] != 0:
            th0[j] = fromv[nm]
        elif nm in fromv:
            # Stata treats a 0 in from() as "not given" and starts that parameter (structural or
            # shock standard deviation) at 0.2 + 0.01*j
            th0[j] = 0.2 + 0.01 * (j + 1)
        elif j < npar and nm in m.init:
            th0[j] = m.init[nm]
        elif j < npar:
            th0[j] = 0.2 + 0.01 * (j + 1)
        else:
            th0[j] = 1.0
    cspec = opts.get('constraints', 6)
    cns_txt = []
    R = np.zeros((0, len(pnames)))
    r = np.zeros(0)
    if cspec:
        R, r, cns_txt = _cns_matrix(ip, cspec, pnames)
    a, T = _free_param(R, r, len(pnames))
    if R.shape[0]:
        th0 = a + T @ (T.T @ (th0 - a))
    fixed = set()
    for i in range(R.shape[0]):
        nz = np.flatnonzero(R[i])
        if len(nz) == 1:
            fixed.add(int(nz[0]))
    if kind == 'dsgenl':
        ip.txt('Solving at initial parameter vector ...\n')
    llf = _ll_factory(m, Y)
    m.ss_init = None
    ll0, s0 = llf(th0)
    if not s0.ok and getattr(s0, 'reason', '') == 'steady':
        raise StataError('could not find steady-state of model under initial parameter vector', 498)
    free_idx = [j for j in range(len(pnames)) if np.any(np.abs(T[j]) > 0)]
    if not idskip and not (solve and kind == 'dsge'):
        if kind == 'dsgenl':
            ip.txt('Checking identification ...\n')
        if s0.ok:
            tol = float(opts.get('idtolerance') or 1e-6)
            bad = _idcheck(m, th0, free_idx, tol)
            if bad:
                raise StataError('identification failure at starting values\n    Constrain some parameters or '
                                 'specify option noidencheck. Likely source of\n    identification failure:  '
                                 + ' '.join('{' + b + '}' for b in bad), 498)
    fit = Fit()
    fit.kind, fit.m = kind, m
    fit.title = 'DSGE model' if kind == 'dsge' else 'First-order DSGE model'
    fit.mask, fit.rows, fit.N, fit.level = msk, rows, len(rows), level
    fit.cns_txt, fit.fixed, fit.solve, fit.idskip = cns_txt, fixed, solve, idskip
    fit.R, fit.r, fit.pnames, fit.mu, fit.Y, fit.demean = R, r, pnames, mu, Y, demean
    if solve:
        fit.theta = th0
        fit.V = np.zeros((len(pnames), len(pnames)))
        fit.ll = ll0 if s0.ok else np.nan
        fit.ic, fit.conv, fit.ilog = 0, 0, [fit.ll]
        fit.grad = np.zeros(len(pnames))
    else:
        if not s0.ok:
            raise StataError('model cannot be solved at initial values\n    Initial values imply a model that is '
                             'not saddle-path stable.', 498)

        llv = _llv_factory(m, Y)

        def fv(g):
            return llv(a + T @ g)
        g0 = T.T @ th0
        it_opt = opts.get('iterate', 4)
        tq = opts.get('technique', 4)
        cyc = _parse_technique(tq) if tq else None
        fit.technique = (' '.join(f'{t} {n}' if len(cyc) > 1 else t for t, n in cyc)) if cyc else None
        opt = _StataOptimize(ip, fv, g0, not nolog, 5 if kind == 'dsge' else 10,
                             maxiter=int(it_opt) if it_opt else 300, cycle=cyc)
        m.ss_init = None
        gh, llh, ic, conv, ilog = opt.run()
        Hf, gg = opt.H, opt.gradient
        # Safety net (not in Stata): an optimum on the likelihood ridge near a unit root is
        # checked by restarting the optimizer from a coarse grid of starting values.
        fit.restart_note = None
        alt = _ridge_restart(ip, m, fv, a, T, th0, gh, llh, Y, npar, 5 if kind == 'dsge' else 10)
        if alt is not None:
            fit.restart_note = llh
            gh, llh, ic, conv, opt = alt
            Hf, gg = opt.H, opt.gradient
        if conv:
            # The iteration log above follows Stata's optimizer; its last iterate carries the noise of
            # numerical second derivatives taken with very small steps (Stata's own reruns differ in the
            # 6th digit).  Report the exact maximum instead, with an accurate OIM Hessian.
            gh, llh, Hf, gg = _polish(fv, gh, llh)
        # standard errors as Stata computes them: deriv()'s numerical Hessian (its step
        # search, scales kept from the iterations) at the reported point -- also when the
        # iteration limit stopped the optimizer (Stata reports standard errors then too)
        if conv or opt.tech() != 'nr' or Hf is None or not np.all(np.isfinite(Hf)):
            try:
                opt.D.set_params(gh)
                g_d, H_d = opt.D.hessian()
                if H_d is not None and np.all(np.isfinite(H_d)):
                    Hf, gg = H_d, g_d
            except (StataError, FloatingPointError, ValueError, np.linalg.LinAlgError):
                pass
        theta = a + T @ gh
        inv, ok = _invsym_neg(Hf)
        if ok:
            Vg = inv
        elif Hf is not None and np.all(np.isfinite(Hf)):
            # as Stata's invsym(): a generalised inverse (dropped columns get zero variance)
            from .mata import _invsym_np
            Vg = _invsym_np(-np.asarray(Hf, float))
        else:
            Vg = np.full((len(gh), len(gh)), np.nan)    # Hessian with NaN/Inf: no standard errors
        V = T @ Vg @ T.T
        V = (V + V.T) / 2
        for c in range(len(m.shocked)):
            j = npar + c
            if theta[j] < 0:
                theta[j] = -theta[j]
                V[j, :] *= -1
                V[:, j] *= -1
        if kind == 'dsgenl':
            ic += 1          # Stata's dsgenl reports one more than the last iteration shown
        fit.theta, fit.V, fit.ll, fit.ic, fit.conv, fit.ilog = theta, V, llh, ic, int(conv), ilog
        fit.grad = T @ gg
    m.ss_init = None
    sfin = solve_model(m, fit.theta)
    fit.sol = sfin
    fit.sol_ok = bool(sfin.ok)
    fit.id_final = None
    if not idskip and not solve and fit.sol_ok:
        try:
            fit.id_final = _idcheck(m, fit.theta, free_idx, float(opts.get('idtolerance') or 1e-6))
        except (StataError, ValueError, FloatingPointError, np.linalg.LinAlgError):
            fit.id_final = None
        m.ss_init = None
    _post(ip, fit, kind, rest)
    _display(ip, fit)


def _post(ip, fit, kind, rest):
    from .cmds_var import tfmt
    m = fit.m
    d = ip.data
    tv = d.ts['time']
    fmt = d.formats.get(tv, '%9.0g')
    tvals = np.asarray(d.cols[tv], float)[fit.rows]
    s = fit.sol
    nx = len(m.states)
    rank = 0 if fit.solve else int(np.linalg.matrix_rank(np.where(np.isfinite(fit.V), fit.V, 0.0)))
    vals = {'N': fit.N, 'll': fit.ll if np.isfinite(fit.ll) else None, 'k': len(fit.pnames), 'ic': fit.ic,
            'rank': rank, 'converged': fit.conv, 'k_state': nx, 'k_control': len(m.controls),
            'k_shock': len(m.shocked), 'k_observed': len(m.observed), 'k_dv': len(m.observed),
            'k_stable': int(s.nstable) if hasattr(s, 'nstable') else 0, 'k_eq': 1 + len(m.shocked), 'rc': 0,
            'tmin': float(tvals.min()), 'tmax': float(tvals.max())}
    # insertion order = Stata's ereturn list order
    if kind == 'dsge':
        sorder = ['N', 'll', 'k', 'ic', 'rank', 'converged', 'k_state', 'k_control', 'k_shock', 'k_observed',
                  'k_dv', 'k_stable', 'k_eq', 'rc', 'tmin', 'tmax']
    else:
        sorder = ['ll', 'N', 'rc', 'k_eq', 'tmin', 'tmax', 'k_state', 'k_control', 'k_shock', 'k_observed',
                  'k_dv', 'k', 'ic', 'k_stable', 'converged', 'rank']
    scal = {k_: vals[k_] for k_ in sorder}
    if kind == 'dsge':
        cmdline = 'dsge ' + rest.strip()
        state = ' '.join(m.states)
        control = ' '.join(m.controls)
    else:
        cmdline = rest.strip()       # Stata 19 stores dsgenl's command line without the command name
        state = ' '.join(m.endo) + ' ' + ' '.join(m.exo) if m.endo else ' ' + ' '.join(m.exo)
        control = ' '.join(m.unobserved) + ' ' + ' '.join(m.observed) + ' '
    mv = {'cmd': kind, 'cmdline': cmdline, 'title': fit.title, 'tmins': tfmt(tvals.min(), fmt),
          'tmaxs': tfmt(tvals.max(), fmt), 'tvar': tv, 'tsfmt': fmt, 'marginsnotok': '_ALL',
          'method': 'gf0', 'estat_cmd': f'{kind}_estat', 'predict': f'{kind}_p', 'opt': 'optimize',
          'technique': 'nr' if fit.solve else (getattr(fit, 'technique', None) or
                                               ('bfgs 5 nr 0' if kind == 'dsge' else 'bfgs 10 nr')),
          'idencheck': 'skipped' if fit.idskip else 'passed', 'depvar': ' '.join(m.observed),
          'observed': ' '.join(m.observed), 'state': state, 'control': control, 'properties': 'b V',
          'shock': ' '.join(m.shocked), 'vce': 'oim'}
    if kind == 'dsge':
        morder = ['cmdline', 'cmd', 'title', 'tmaxs', 'tmins', 'tvar', 'tsfmt', 'marginsnotok', 'method',
                  'estat_cmd', 'predict', 'opt'] + ([] if fit.solve else ['vce']) +                  ['technique', 'idencheck', 'depvar', 'observed', 'state', 'control', 'properties']
    else:
        morder = ['cmd', 'cmdline', 'title', 'predict', 'estat_cmd', 'idencheck', 'technique', 'depvar',
                  'observed', 'shock', 'state', 'control', 'tsfmt', 'tmaxs', 'tmins', 'tvar', 'marginsnotok', 'opt',
                  'method', 'properties']
    mac = {k_: mv[k_] for k_ in morder}
    mm = {}
    if s.ok:
        mm['policy'] = E.Matrix(s.G, m.controls, m.states)
        mm['transition'] = E.Matrix(s.H, ['F.' + v for v in m.states], m.states)
        mm['shock_coeff'] = E.Matrix(s.M, ['F.' + v for v in m.states], m.shocked)
    if hasattr(s, 'lam'):
        lam = s.lam
        ev = np.array([x.real if np.isfinite(x) else np.nan for x in lam])
        mm['eigenvalues'] = E.Matrix(ev[None, :], ['Eigenvalues'],
                                     ['stable' if abs(x) < 1 else 'unstable' for x in lam])
    if kind == 'dsgenl' and getattr(s, 'ss', None) is not None:
        mm['steady'] = E.Matrix(s.ss[:, None], m.vars, ['steady'])
    if fit.R.shape[0]:
        mm['Cns'] = E.Matrix(np.column_stack([fit.R, fit.r]), None, None)
    il = np.full((20, 1), np.nan)
    for i, v in enumerate(fit.ilog[:20]):
        il[i, 0] = v
    mm['ilog'] = E.Matrix(il)
    mm['gradient'] = E.Matrix(np.asarray(fit.grad)[None, :], ['r1'], fit.pnames)
    if kind == 'dsge':
        xorder = ['Cns', 'eigenvalues', 'gradient', 'ilog', 'shock_coeff', 'transition', 'policy']
    else:
        xorder = ['Cns', 'eigenvalues', 'ilog', 'steady', 'shock_coeff', 'transition', 'policy', 'gradient']
    mats = {k_: mm[k_] for k_ in xorder if k_ in mm}
    est = {'names': list(fit.pnames), 'b': fit.theta.copy(), 'V': fit.V.copy(), 'cmd': kind,
           'sample': fit.mask.copy(), 'scalars': scal, 'macros': mac, 'matrices': mats, 'stat': 'z',
           'depvar': ' '.join(m.observed), 'colinfo': None, 'df_r': None, '_fit': fit}
    est['replay'] = lambda ip_: _display(ip_, fit)
    est['estat'] = lambda ip_, sub, pp: _estat(ip_, fit, sub, pp)
    est['predict_multi'] = lambda ip_, pp, typ, toks: _predict(ip_, fit, pp, typ, toks)
    est['irf_hook'] = lambda step, level: _irf(fit, step, level)
    ip.set_estimation(est)
    eqn = ['/structural:' + n for n in m.params] + ['/:' + n for n in fit.pnames[len(m.params):]]
    ip.e.matrices['b'] = E.Matrix(fit.theta[None, :], ['y1'], eqn)
    ip.e.matrices['V'] = E.Matrix(fit.V, eqn, eqn)


@command('dsge')
def cmd_dsge(ip, cmd, rest, by):
    return _run(ip, 'dsge', rest)


@command('dsgenl')
def cmd_dsgenl(ip, cmd, rest, by):
    return _run(ip, 'dsgenl', rest)


# ====================================================================== delta method
def _delta(fit, fn):
    """Value and delta-method standard errors of fn(theta) (an array)."""
    fit.m.ss_init = None
    v0 = np.asarray(fn(fit.theta), float)
    V = fit.V
    act = [j for j in range(len(fit.theta)) if V[j, j] > 0]
    if not act:
        return v0, np.zeros_like(v0)
    J = np.zeros((v0.size, len(act)))
    for c, j in enumerate(act):
        h = 1e-6 * max(1.0, abs(fit.theta[j]))
        tp, tm = fit.theta.copy(), fit.theta.copy()
        tp[j] += h
        tm[j] -= h
        J[:, c] = (np.asarray(fn(tp), float).ravel() - np.asarray(fn(tm), float).ravel()) / (2 * h)
    Va = V[np.ix_(act, act)]
    var = np.einsum('ij,jk,ik->i', J, Va, J)
    return v0, np.sqrt(np.maximum(var, 0)).reshape(v0.shape)


def _solved(fit, th):
    s = solve_model(fit.m, th)
    if not s.ok:
        raise StataError('model cannot be solved at the current parameter values', 498)
    return s


# ====================================================================== estat
def _estat(ip, fit, sub, p):
    m = fit.m
    compact = p.opts.has('compact', 4)
    lev = p.opts.get('level', 3)
    level = float(lev) if lev else fit.level
    if sub and 'policy'.startswith(sub) and len(sub) >= 3:
        if not fit.sol_ok:
            raise StataError('model cannot be solved at the current parameter values', 498)
        val, se = _delta(fit, lambda th: _solved(fit, th).G)
        ip.set_r(matrices={'policy': E.Matrix(val, m.controls, m.states)})
        return _matrix_table(ip, 'Policy matrix', m.controls, m.states, val, se, compact, level, 'policy matrix')
    if sub and 'transition'.startswith(sub) and len(sub) >= 3:
        if not fit.sol_ok:
            raise StataError('model cannot be solved at the current parameter values', 498)
        val, se = _delta(fit, lambda th: _solved(fit, th).H)
        rn = ['F.' + v for v in m.states]
        ip.set_r(matrices={'transition': E.Matrix(val, rn, m.states)})
        return _matrix_table(ip, 'Transition matrix of state variables', rn, m.states, val, se, compact, level,
                             'transition matrix')
    if sub and 'stable'.startswith(sub) and len(sub) >= 4:
        return _estat_stable(ip, fit)
    if sub and 'steady'.startswith(sub) and len(sub) >= 4:
        if fit.kind != 'dsgenl':
            raise StataError('estat steady only available after dsgenl', 321)
        val, se = _delta(fit, lambda th: _solved(fit, th).ss)
        ip.set_r(matrices={'steady': E.Matrix(val[:, None], m.vars, ['steady'])})
        return _vector_table(ip, 'Location of model steady-state', m.vars, val, se, compact, level,
                             'steady-state')
    if sub and 'covariance'.startswith(sub) and len(sub) >= 3:
        return _estat_cov(ip, fit, p, level)
    raise StataError(f'estat {sub} not valid', 321)


def _estat_cov(ip, fit, p, level):
    """estat covariance [varlist] [, post level(#)]: model-implied covariances of the control variables,
    delta-method standard errors (as Stata 19: var(i) then cov(i,j); with a varlist every other variable
    of the list is shown for each one, the pair named in list order)."""
    addc = None
    for n, _a in p.opts.items:
        if 'addcovariance'.startswith(n) and len(n) >= 4 and _a is not None:
            addc = _a.split()
            continue
        if not any(full.startswith(n) and len(n) >= ml for full, ml in (('level', 1), ('post', 4))):
            raise StataError(f'option {n} not allowed', 198)
    m = fit.m
    if not fit.sol_ok:
        raise StataError('model cannot be solved at the current parameter values', 498)
    ctrl = list(m.controls)
    given = p.body.split()[1:]
    ip.txt('\nEstimated covariances of model variables\n\n')
    sel = []
    for v in given:
        if v not in ctrl:
            raise StataError(f'{v} not found', 111)
        if v not in sel:
            sel.append(v)
    lags = []                       # addcovariance(L.x ...): covariances with first lags
    for v in addc or []:
        mm_ = re.match(r'^[Ll]\.(\w+)$', v)
        if not mm_ or mm_.group(1) not in ctrl:
            raise StataError(f'{v} not found', 111)
        if mm_.group(1) not in lags:
            lags.append(mm_.group(1))
    pairs = []                      # (row variable, label, i, j, lag) with i, j indexes into ctrl
    if not given and not addc:
        for a, va in enumerate(ctrl):
            pairs.append((va, f'var({va})', a, a, 0))
            for vb in ctrl[a + 1:]:
                pairs.append((va, f'cov({va},{vb})', a, ctrl.index(vb), 0))
    else:
        sel = sel or ctrl
        for a, va in enumerate(sel):
            pairs.append((va, f'var({va})', ctrl.index(va), ctrl.index(va), 0))
            for b, vb in enumerate(sel):
                if b != a:
                    x, y = (va, vb) if a < b else (vb, va)
                    pairs.append((va, f'cov({x},{y})', ctrl.index(x), ctrl.index(y), 0))
            for w in lags:
                pairs.append((va, f'cov({va},L.{w})', ctrl.index(va), ctrl.index(w), 1))
    ii = np.array([q[2] for q in pairs])
    jj = np.array([q[3] for q in pairs])
    kk = np.array([q[4] for q in pairs])

    def fn(th):
        s = _solved(fit, th)
        with np.errstate(all='ignore'):
            P = sla.solve_discrete_lyapunov(s.H, s.M @ s.M.T)
        C0 = s.G @ P @ s.G.T
        C1 = s.G @ s.H @ P @ s.G.T
        C1 = (C1 + C1.T) / 2               # Stata reports the symmetric part of cov(x_t, w_{t-1})
        return np.where(kk == 1, C1[ii, jj], C0[ii, jj])

    fit.m.ss_init = None
    val = np.asarray(fn(fit.theta), float)
    V = fit.V
    act = [j for j in range(len(fit.theta)) if V[j, j] > 0]
    Vd = np.zeros((val.size, val.size))
    if act:
        J = np.zeros((val.size, len(act)))
        for c, j in enumerate(act):
            h = 1e-6 * max(1.0, abs(fit.theta[j]))
            tp, tm = fit.theta.copy(), fit.theta.copy()
            tp[j] += h
            tm[j] -= h
            J[:, c] = (fn(tp) - fn(tm)) / (2 * h)
        Vd = J @ V[np.ix_(act, act)] @ J.T
    se = np.sqrt(np.maximum(np.diag(Vd), 0))
    crit = _crit(level)
    lw = _label_width(ip, [q[1] for q in pairs])
    _table_head(ip, '', delta=True, level=level, lw=lw)
    prev = None
    for k, (row, lab, _i, _j, _l) in enumerate(pairs):
        if row != prev:
            if prev is not None:
                _sep(ip, lw)
            _eqhead(ip, row, lw)
            prev = row
        ip.txt(f'{lab[:lw + 1]:>{lw + 1}}|')
        b, s_ = val[k], se[k]
        if not (s_ > 1e-9 * max(1.0, abs(b))):
            ip.res(f'{_g9(b):>11}{".":>11}{".":>9}{".":>8}{".":>13}{".":>12}\n')
            continue
        z = b / s_
        pv = 2 * sps.norm.sf(abs(z))
        ip.res(f'{_g9(b):>11}{_g9(s_):>11}{z:9.2f}{pv:8.3f}{_g9(b - crit * s_):>13}{_g9(b + crit * s_):>12}\n')
    ip.txt('-' * (lw + 66) + '\n')
    names = [f'{q[0]}:{q[1]}' for q in pairs]
    bm = E.Matrix(val[None, :], ['r1'], names)
    Vm = E.Matrix(Vd, names, names)
    if p.opts.has('post', 4):
        ip.est = None
        ip.e = type(ip.e)()
        ip.e.matrices['b'] = E.Matrix(val[None, :], ['y1'], names)
        ip.e.matrices['V'] = Vm
        ip.e.macros['properties'] = 'b V'
        return
    ip.set_r(matrices={'b': bm, 'V': Vm})


def _matrix_table(ip, title, rows, cols, val, se, compact, level, what):
    ip.txt('\n' + title + '\n\n')
    crit = _crit(level)
    if compact:
        _compact_matrix(ip, rows, cols, val)
        return
    _table_head(ip, '', delta=True, level=level)
    miss = False
    for i, rn in enumerate(rows):
        if i > 0:
            _sep(ip)
        _eqhead(ip, rn)
        for j, cn in enumerate(cols):
            v, s_ = val[i, j], se[i, j]
            if s_ <= 1e-9 * max(1.0, abs(v)):
                s_ = 0.0
            if v == 0 and s_ == 0:
                _coef_row(ip, cn, v, s_, 'omitted', crit)
                continue
            if s_ == 0:
                miss = True
            _coef_row(ip, cn, v, s_, 'normal', crit)
    ip.txt('-' * 78 + '\n')
    if miss:
        _note_se_missing(ip, what)


def _vector_table(ip, title, rows, val, se, compact, level, what):
    ip.txt('\n' + title + '\n\n')
    crit = _crit(level)
    if compact:
        ip.txt('-' * 26 + '\n')
        ip.txt(f'{"":>12} | Coefficient\n')
        ip.txt('-' * 13 + '+' + '-' * 12 + '\n')
        for i, rn in enumerate(rows):
            ip.txt(f'{rn[:12]:>12} |')
            ip.res(f'{val[i]:>12.2f}\n')
        ip.txt('-' * 26 + '\n')
        return
    _table_head(ip, '', delta=True, level=level)
    miss = False
    for i, rn in enumerate(rows):
        s_ = se[i] if se[i] > 1e-9 * max(1.0, abs(val[i])) else 0.0
        if s_ <= 0:
            miss = True
        _coef_row(ip, rn, val[i], s_, 'normal', crit)
    ip.txt('-' * 78 + '\n')
    if miss:
        _note_se_missing(ip, what)


def _compact_matrix(ip, rows, cols, val):
    nc = len(cols)
    w = 14 + 10 + 11 * (nc - 1)
    ip.txt('-' * w + '\n')
    ip.txt(f'{"":>12} |' + ''.join((f' {c[:9]:>9}' if j == 0 else f' {c[:10]:>10}') for j, c in enumerate(cols))
           + '\n')
    ip.txt('-' * 13 + '+' + '-' * (w - 14) + '\n')
    for i, rn in enumerate(rows):
        ip.txt(f'{rn[:12]:>12} |')
        ip.res(''.join((f' {_g9(val[i, j]):>9}' if j == 0 else f' {_g9(val[i, j]):>10}') for j in range(nc)) + '\n')
    ip.txt('-' * w + '\n')


def _estat_stable(ip, fit):
    from .fmt import fmt_num
    s = fit.sol
    lam = s.lam
    ip.txt('\n\nStability results\n\n')
    ip.txt('-' * 25 + '\n')
    ip.txt(f'{"":>10} |  Eigenvalues \n')
    ip.txt('-' * 11 + '+' + '-' * 13 + '\n')
    for x in lam:
        st = 'stable' if abs(x) < 1 else 'unstable'
        v = x.real if np.isfinite(x) else np.nan
        sv = fmt_num(v, '%9.4g').strip() if np.isfinite(v) else '.'
        ip.txt(f'{st:>10} |')
        ip.res(f'{sv:>13} \n')
    ip.txt('-' * 25 + '\n')
    nst = int(np.sum(np.abs(lam) < 1))
    nx = len(fit.m.states)
    if nst == nx:
        ip.txt('The process is saddle-path stable.\n')
    else:
        ip.txt('The process is not saddle-path stable.\n')
    ev = np.array([x.real if np.isfinite(x) else np.nan for x in lam])
    ip.set_r(matrices={'eigenvalues': E.Matrix(ev[None, :], ['Eigenvalues'],
                                               ['stable' if abs(x) < 1 else 'unstable' for x in lam])},
             scalars={'stable': 1.0 if nst == nx else 0.0})


def _note_se_missing(ip, what):
    """Stata's note wraps at the line size (one line under set linesize 160)."""
    msg = f'Note: Standard errors reported as missing for constrained {what} values.'
    if len(msg) <= ip.wrap_width() - 2:
        ip.txt(msg + '\n')
    else:
        ip.txt(f'Note: Standard errors reported as missing for constrained {what}\n      values.\n')


# ====================================================================== irf (used by cmds_var.irf create)
def _irf(fit, step, level):
    """IRF of every model variable to a one-standard-deviation shock (Stata's statistic irf).
    Returns (res, order, model, impulses); res['irf'][h, response, impulse] on the order grid."""
    m = fit.m
    order = m.states + m.controls
    nv = len(order)
    if not fit.sol_ok:
        raise StataError('model cannot be solved at the current parameter values', 498)
    sh_idx = [order.index(v) for v in m.shocked]
    nx = len(m.states)

    def fn(th):
        s = _solved(fit, th)
        out = np.zeros((step + 1, nv, len(m.shocked)))
        for c in range(len(m.shocked)):
            x = s.M[:, c].copy()
            for h in range(step + 1):
                out[h, :nx, c] = x
                out[h, nx:, c] = s.G @ x
                x = s.H @ x
        return out
    val, se = _delta(fit, fn)
    full = np.full((step + 1, nv, nv), np.nan)
    sfull = np.full((step + 1, nv, nv), np.nan)
    for c, j in enumerate(sh_idx):
        full[:, :, j] = val[:, :, c]
        sfull[:, :, j] = se[:, :, c]
    return {'irf': full, 'stdirf': sfull}, order, fit.kind, list(m.shocked)


# ====================================================================== predict
def _newvar_range(t):
    """f1-f4 -> f1 f2 f3 f4 (Stata newvarlist)."""
    mm = re.match(r'^([A-Za-z_]\w*?)(\d+)-([A-Za-z_]\w*?)(\d+)$', t)
    if mm and mm.group(1) == mm.group(3) and int(mm.group(2)) <= int(mm.group(4)):
        return [f'{mm.group(1)}{i}' for i in range(int(mm.group(2)), int(mm.group(4)) + 1)]
    return [t]


def _predict(ip, fit, p, typ, toks):
    m = fit.m
    d = ip.data
    kind = 'states' if p.opts.has('states', 5) else 'xb'
    sm = (p.opts.get('smethod') or 'onestep').strip().lower()
    if sm not in ('onestep', 'filter'):
        raise StataError(f'option smethod({sm}) not allowed', 198)
    if sm == 'filter' and kind != 'states':
        raise StataError('options xb and smethod(filter) may not be combined', 184)
    if not p.opts.names():
        ip.txt('(option xb assumed; fitted values)\n')
    n_need = len(m.states) if kind == 'states' else len(m.observed)
    names = []
    for t in toks:
        if t.endswith('*'):
            names += [f'{t[:-1]}{i + 1}' for i in range(n_need)]
        else:
            names += _newvar_range(t)
    if not names:
        raise StataError('varlist required', 100)
    if len(names) > n_need:
        raise StataError('too many variables specified', 103)
    for nm in names:
        if nm in d.cols:
            raise StataError(f'variable {nm} already defined', 110)
    fit.m.ss_init = None
    s = fit.sol
    if not s.ok:
        raise StataError('model cannot be solved at the current parameter values', 498)
    idx = [m.controls.index(v) for v in m.observed]
    Z = s.G[idx]
    # As Stata (smethod(onestep)): the Kalman filter runs over the whole prediction sample (all
    # observations meeting if/in, not only the estimation sample), started from the stationary
    # distribution at its first observation, so the prediction one period past the estimation
    # sample is a true one-step forecast.  Missing observed values skip the update step.
    mask = ip.mark(p)
    prow = np.flatnonzero(mask)
    if d.ts and d.ts.get('time') and len(prow):
        tv = np.asarray(d.cols[d.ts['time']], float)[prow]
        prow = prow[np.argsort(tv, kind='stable')]
    Yraw_p = np.column_stack([np.asarray(d.cols[d.resolve(v)], float)[prow] for v in m.observed])
    # Stata demeans the observed variables over the prediction sample (not the estimation sample)
    if getattr(fit, 'demean', True) and Yraw_p.size:
        with np.errstate(all='ignore'):
            mu_p = np.array([np.nanmean(c) if np.isfinite(c).any() else 0.0 for c in Yraw_p.T])
    else:
        mu_p = np.zeros(Yraw_p.shape[1])
    Yp = Yraw_p - mu_p
    nx = s.H.shape[0]
    Q = s.M @ s.M.T
    with np.errstate(all='ignore'):
        P = sla.solve_discrete_lyapunov(s.H, Q)
    P = (P + P.T) / 2
    x = np.zeros(nx)
    xs = np.zeros((len(prow), nx))
    xf = np.full((len(prow), nx), np.nan)       # filtered states x(t|t)
    fv = np.zeros((len(prow), len(idx)))
    for t in range(len(prow)):
        xs[t] = x
        F = Z @ P @ Z.T
        F = (F + F.T) / 2
        fv[t] = np.diag(F)
        yt = Yp[t]
        ok = np.isfinite(yt)
        if ok.any():
            Zo = Z[ok]
            Fo = F[np.ix_(ok, ok)]
            K = P @ Zo.T @ np.linalg.pinv(Fo)
            x = x + K @ (yt[ok] - Zo @ x)
            P = P - K @ Zo @ P
        xf[t] = x
        x = s.H @ x
        P = s.H @ P @ s.H.T + Q
        P = (P + P.T) / 2
    # (as Stata: the storage type given applies to the first new variable only)
    for k_, nm in enumerate(names):
        vals = np.full(d.n, np.nan)
        if kind == 'states':
            if sm == 'filter':
                # Stata's smethod(filter): x(t|t); the last observation of the sample is missing
                vals[prow[:-1]] = xf[:-1, k_]
            else:
                vals[prow] = xs[:, k_]
            lab = f'xb states prediction, {m.states[k_]}, onestep'
        else:
            vals[prow] = xs @ Z[k_] + mu_p[k_]
            lab = f'xb prediction, {m.observed[k_]}, onestep'
        d.add_var(nm, vals, (typ or 'float') if k_ == 0 else 'float', label=lab)
    rm = p.opts.get('rmse')
    if rm and kind != 'states':
        rnames = [x for t in rm.split() for x in (_newvar_range(t) if not t.endswith('*') else [t])]
        if len(rnames) == 1 and rnames[0].endswith('*'):
            rnames = rnames * len(idx)
        for k_, nm in enumerate(rnames[:len(idx)]):
            if nm.endswith('*'):
                nm = f'{nm[:-1]}{k_ + 1}'
            vals = np.full(d.n, np.nan)
            vals[prow] = np.sqrt(np.maximum(fv[:, k_], 0))
            d.add_var(nm, vals, 'float', label=f'xb RMSE, {m.observed[k_]}')
