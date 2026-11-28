"""Time-series models: arima (exact ML via the Kalman filter, ARMAX, multiplicative seasonal terms,
conditional ML), arch/garch, their predict and estat aroots.

Follows Stata's arima.ado / arima_dr.ado / kalarma1.ado and arch.ado / arch_dr.ado:
  * arima: state space form of Hamilton (1994, ch. 13); P(1|0) from the stationary
    distribution; per-observation log likelihood from the prediction-error decomposition;
    starting values from regress + the Monfort-Gourieroux "long AR" residuals; vce(opg) default.
  * arch: conditional ML with ARMA disturbances primed by zeros and the ARCH/GARCH recursion
    primed by the mean squared residual at the current parameters (arch0(xb)).
The optimizer mimics ml's technique(bhhh 5 bfgs 10) and then polishes the optimum with Newton steps
on a numerical Hessian so that the reported estimates are the maximum to display precision.
"""
import datetime
import math
import re

import numpy as np
from scipy import stats as sps

from . import expr as E
from .errors import StataError
from .fmt import g_fmt, comma_int, abbrev
from .interp import command, alias
from .syntax import parse_command, split_top, parse_numlist

alias('arima', 'arim')

LOG2PI = math.log(2 * math.pi)


# ====================================================================== small helpers
def _register_date_funcs():
    """yq()/ym()/yh()/yw() if the expression engine does not have them yet (setdefault: never overrides)."""
    def mk(per):
        def f(c, a):
            y = np.asarray(a[0], dtype=float)
            k = np.asarray(a[1], dtype=float)
            r = (y - 1960) * per + k - 1
            return float(r) if r.ndim == 0 else r
        return f
    for nm, per in (('yq', 4), ('ym', 12), ('yh', 2), ('yw', 52)):
        E.FUNCS.setdefault(nm, mk(per))


_register_date_funcs()

_MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def _tsfmt(v, fmt):
    """Format a time value with its %t display format (%tq, %tm, %th, %tw, %ty, %td)."""
    if v is None or not np.isfinite(v):
        return '.'
    m = re.match(r'%-?t([dwmqhy])', fmt or '')
    if not m:
        return g_fmt(float(v))
    k = m.group(1)
    v = int(round(v))
    if k == 'q':
        return f'{1960 + v // 4}q{v % 4 + 1}'
    if k == 'm':
        return f'{1960 + v // 12}m{v % 12 + 1}'
    if k == 'h':
        return f'{1960 + v // 2}h{v % 2 + 1}'
    if k == 'w':
        return f'{1960 + v // 52}w{v % 52 + 1}'
    if k == 'y':
        return str(v)
    dt = datetime.date(1960, 1, 1) + datetime.timedelta(days=v)
    return f'{dt.day:02d}{_MONTHS[dt.month - 1]}{dt.year}'


def _parse_tlit(ip, s):
    """Time literal for dynamic(): tq(1985q1), tm(1990m3), th(), tw(), ty(1990), td(01jan1990), or an expression."""
    s = s.strip()
    m = re.match(r'^t([qmhwy])\(\s*(-?\d+)\s*(?:[qmhw]\s*(\d+))?\s*\)$', s, re.I)
    if m:
        k, y = m.group(1).lower(), int(m.group(2))
        per = {'q': 4, 'm': 12, 'h': 2, 'w': 52}.get(k)
        if per is None:
            return float(y)
        return float((y - 1960) * per + int(m.group(3) or 1) - 1)
    m = re.match(r'^td\(\s*(\d{1,2})([a-z]{3})(\d{4})\s*\)$', s, re.I)
    if m:
        dt = datetime.date(int(m.group(3)), _MONTHS.index(m.group(2).lower()) + 1, int(m.group(1)))
        return float((dt - datetime.date(1960, 1, 1)).days)
    v = E.eval_expr(s, E.Ctx(ip, ip.data))
    if isinstance(v, np.ndarray):
        v = v[0]
    return float(v)


def _gd(x, w, dd):
    """Stata %w.ddg."""
    if x is None or not np.isfinite(x):
        return '.'
    for dig in range(dd, 0, -1):
        s = f'{x:.{dig}g}'
        if 'e' in s:
            mant, ex = s.split('e')
            if '.' in mant:
                mant = mant.rstrip('0').rstrip('.')
            s = f'{mant}e{ex[0]}{int(ex[1:]):02d}'
        elif '.' in s:
            s = s.rstrip('0').rstrip('.')
        if s.startswith('0.'):
            s = s[1:]
        elif s.startswith('-0.'):
            s = '-' + s[2:]
        if len(s) <= w - (0 if s.startswith('-') else 1) or dig == 1:
            return s
    return s


def _numlist(s):
    if s is None or not s.strip():
        return []
    out = sorted(set(int(round(v)) for v in parse_numlist(s)))
    if any(v <= 0 for v in out):
        raise StataError('invalid numlist has elements outside of allowed range', 125)
    return out


_TSOP_RE = re.compile(r'^((?:[LlFfDdSs]\d*)+)\.(.+)$')
_TSOPS_RE = re.compile(r'([LlFfDdSs])(\d*)')


def _ops_of(prefix):
    return [(m.group(1).upper(), int(m.group(2)) if m.group(2) else 1) for m in _TSOPS_RE.finditer(prefix)]


def _ops_str(ops):
    return ''.join(o + (str(k) if k != 1 else '') for o, k in ops)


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


class TsVar:
    """A (possibly time-series operated) variable: values, canonical name, base, row label."""

    def __init__(self, ip, d, tok, extra_ops=None):
        m = _TSOP_RE.match(tok)
        ops = _ops_of(m.group(1)) if m else []
        base = m.group(2) if m else tok
        if extra_ops:
            ops = list(extra_ops) + ops
        ops = [(o, k) for o, k in ops if k != 0]
        self.base = d.resolve(base)
        if d.isstr(self.base):
            raise StataError('string variables not allowed in varlist;\n' + self.base + ' is a string variable', 109)
        self.ops = ops
        self.values = _apply_ops(ip, d, d.cols[self.base].astype(float), ops)
        self.name = (_ops_str(ops) + '.' + self.base) if ops else self.base
        if not ops:
            self.label = None
        elif len(ops) == 1:
            self.label = f'{ops[0][0]}{ops[0][1]}.'
        else:
            self.label = _ops_str(ops) + '.'
        # matrix stripe name (Stata writes L1. as L.)
        self.stripe = self.name


def _expand_tokens(d, toks):
    """Expand varlist tokens: L(1/2).x, plain varlists (wildcards, ranges)."""
    out = []
    for t in toks:
        m = re.match(r'^([LlFfDdSs])\(([^)]*)\)\.(.+)$', t)
        if m:
            for k in parse_numlist(m.group(2)):
                out.append(f'{m.group(1).upper()}{int(k)}.{m.group(3)}' if int(k) != 0 else m.group(3))
            continue
        if _TSOP_RE.match(t):
            out.append(t)
            continue
        out.extend(d.expand_varlist([t]))
    return out


def _ols(y, X):
    """OLS without fuss: returns b, residuals, rss (X may have zero columns)."""
    if X.shape[1] == 0:
        return np.zeros(0), y.copy(), float(y @ y)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    return b, e, float(e @ e)


def _pmul(a, b):
    """Batched polynomial product: a (B, n1), b (B, n2)."""
    B, n1 = a.shape
    n2 = b.shape[1]
    out = np.zeros((B, n1 + n2 - 1))
    for j in range(n2):
        bj = b[:, j]
        if np.any(bj != 0):
            out[:, j:j + n1] += a * bj[:, None]
    return out


_YW_CACHE = {}


def _ar_acov(Phi, sig2):
    """Covariance of the Hamilton state (z_t,...,z_{t-r+1}) of an AR(r) z_t: Toeplitz of the Yule-Walker
    autocovariances.  Equals the unique solution of P = F P F' + Q that Stata gets with lusolve."""
    B, r = Phi.shape
    n = r + 1
    if r not in _YW_CACHE:
        idx = []
        for i in range(1, r + 1):
            ks = np.arange(n)
            idx.append((ks, np.abs(ks - i)))
        toe = np.abs(np.arange(r)[:, None] - np.arange(r)[None, :])
        _YW_CACHE[r] = (idx, toe)
    idx, toe = _YW_CACHE[r]
    A = np.zeros((B, n, n))
    A[:, np.arange(n), np.arange(n)] = 1.0
    for i in range(r):
        ks, cs = idx[i]
        A[:, ks, cs] -= Phi[:, i:i + 1]
    rhs = np.zeros((B, n, 1))
    rhs[:, 0, 0] = sig2
    try:
        g = np.linalg.solve(A, rhs)[:, :, 0]
    except np.linalg.LinAlgError:
        g = np.full((B, n), np.nan)
        for b in range(B):
            try:
                g[b] = np.linalg.solve(A[b], rhs[b])[:, 0]
            except np.linalg.LinAlgError:
                pass
    return g[:, toe]


def _kalman(Phi, Hm, sig2, W, obs, want_pred=False, P0=None):
    """Batched Kalman filter for y_t - x_t b = H' xi_t, xi_t = F xi_{t-1} + v_t, var(v) = sig2 e1 e1'.
    Phi, Hm (B, r); sig2 (B,); W (B, T) disturbances on the time grid; obs (T,) observed flags.
    Returns ll (B, nobs) [and pred, mse (B, T)]."""
    B, r = Phi.shape
    T = W.shape[1]
    nobs = int(obs.sum())
    ll = np.empty((B, nobs))
    pred = np.empty((B, T)) if want_pred else None
    mse = np.empty((B, T)) if want_pred else None
    with np.errstate(all='ignore'):
        P = _ar_acov(Phi, sig2) if P0 is None else np.broadcast_to(P0, (B, r, r)).copy()
        F = np.zeros((B, r, r))
        F[:, 0, :] = Phi
        if r > 1:
            F[:, np.arange(1, r), np.arange(r - 1)] = 1.0
        Ft = F.transpose(0, 2, 1)
        xi = np.zeros((B, r))
        Hc = Hm[:, :, None]
        j = 0
        steady = False
        PH = f = lf = K = None
        for t in range(T):
            if not steady:
                PH = np.matmul(P, Hc)[:, :, 0]
                f = np.sum(Hm * PH, axis=1)
            pr = np.sum(Hm * xi, axis=1)
            if want_pred:
                pred[:, t] = pr
                mse[:, t] = f
            if obs[t]:
                e = W[:, t] - pr
                if not steady:
                    lf = np.log(f)
                    K = PH / f[:, None]
                ll[:, j] = -0.5 * (LOG2PI + lf + e * e / f)
                j += 1
                xi = xi + K * e[:, None]
                if not steady:
                    Pu = P - PH[:, :, None] * K[:, None, :]
            else:
                if steady:
                    steady = False
                Pu = P
            if r > 1:
                xi = np.concatenate([np.sum(Phi * xi, axis=1)[:, None], xi[:, :-1]], axis=1)
            else:
                xi = Phi * xi
            if not steady:
                Pn = np.matmul(np.matmul(F, Pu), Ft)
                Pn[:, 0, 0] += sig2
                if obs[t]:
                    dif = np.max(np.abs(Pn - P))
                    if np.isfinite(dif) and dif <= 1e-15 * (1.0 + np.max(np.abs(P))):
                        steady = True
                P = Pn
    if want_pred:
        return ll, pred, mse
    return ll


# ====================================================================== optimizer (ml-like)
class _MLProblem:
    """llobs(TH (B,k)) -> (B, nobs) observation log likelihoods (nan if not computable)."""

    def __init__(self, llobs, k):
        self.llobs = llobs
        self.k = k

    def tot(self, TH):
        L = self.llobs(TH)
        s = np.sum(L, axis=1)
        s[~np.isfinite(s)] = -np.inf
        return s, L


def _mreldif(a, b):
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1))) if len(a) else 0.0


def _tot1(prob, TH):
    s, _ = prob.tot(TH)
    return s


def _forward(prob, b, d, f):
    """ml_opt Forward: after a good full step b (value f), keep stepping by 0.125d, 0.25d, ... while improving."""
    js = np.arange(1, 9)
    cand = b[None, :] + (0.125 * (2.0 ** js - 1))[:, None] * d[None, :]
    vals = _tot1(prob, cand)
    best_b, best_f = b, f
    for j in range(len(js)):
        if np.isfinite(vals[j]) and vals[j] > best_f:
            best_b, best_f = cand[j], vals[j]
        else:
            return best_b, best_f
    return _forward(prob, best_b, d * 2.0 ** len(js), best_f)


def _backward(prob, b0, d, f0):
    """ml_opt Backward: halve the step (at most 60 times) until the criterion does not decrease."""
    done = 0
    while done < 60:
        js = np.arange(done + 1, min(done + 16, 60) + 1)
        cand = b0[None, :] + (0.5 ** js)[:, None] * d[None, :]
        vals = _tot1(prob, cand)
        for j, v in zip(js, vals):
            if np.isfinite(v) and v >= f0:
                return cand[j - js[0]], float(v), int(j)
        done = int(js[-1])
    return b0, f0, 61


def _solvstep(f, x1, f1, x2, f2, x3, f3, ctr):
    """ml_adjs SolvStep: quadratic (else linear) interpolation of the delta/df curve."""
    x = np.nan
    try:
        X = np.array([[1, x1, x1 * x1], [1, x2, x2 * x2], [1, x3, x3 * x3]], float)
        bq = np.linalg.inv(X) @ np.array([f1, f2, f3], float)
        c = bq[0] - f
        disc = bq[1] ** 2 - 4 * bq[2] * c
        if disc >= 0 and bq[2] != 0:
            x = (-bq[1] + math.sqrt(disc)) / (2 * bq[2])
    except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
        x = np.nan
    if not np.isfinite(x):
        if f3 != f1:
            x = ((x3 - x1) / (f3 - f1)) * (f - f1) + x1
    if not np.isfinite(x) or x <= 0:
        minx = ctr * min(x1, x2, x3)
        if minx > 1e-12:
            x = minx * ctr
        else:
            maxx = ctr * max(x1, x2, x3)
            x = maxx * ctr + (1 - ctr) * minx
        x = x + 1e-6 * x1 + 1e-6 * x2 + 1e-6 * x3
    return x


def _gets(mingoal, goal0, goal1, S, df, Sold1, dfold1, Sold2, dfold2):
    if df < mingoal:
        return 2 * S
    mgoal = (goal0 + goal1) / 2
    if not np.isfinite(Sold2) or not np.isfinite(dfold2):
        newS = (Sold1 - S) * (mgoal - df) / (dfold1 - df) + S if dfold1 != df else np.nan
    else:
        x, y0, x0, y1, x1, y2, x2 = mgoal, S, df, Sold1, dfold1, Sold2, dfold2
        try:
            newS = (y0 * (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2))
                    + y1 * (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2))
                    + y2 * (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1)))
        except ZeroDivisionError:
            newS = np.nan
    if (not np.isfinite(newS) or newS <= 0 or (df > goal1 and newS > S) or (df < goal0 and newS < S)):
        return S * (2 if df < goal0 else .5)
    return newS


class _StataDeriv:
    """Numerical scores as Stata's ml (rdu0 evaluators, ml_adjs 'erd' with bracket):
    h_i = (|b_i| + 1e-3) * 1e-3, the scale S_i adapted so that |f(b) - f(b - h_i S_i)| lies in
    [(|f|+1e-8)1e-8, (|f|+1e-7)1e-7]; the perturbation is rounded to float; S_i is remembered."""

    def __init__(self, prob):
        self.prob = prob
        self.S = np.ones(prob.k)

    def _point(self, b, i, delta):
        x = b.copy()
        x[i] = b[i] + float(np.float32(delta))
        return x

    def evaluate(self, b, want_obs=True):
        prob = self.prob
        k = prob.k
        h = (np.abs(b) + 1e-3) * 1e-3
        Svec = self.S
        pts = [b] + [self._point(b, i, -h[i] * Svec[i]) for i in range(k)]
        tot, L = prob.tot(np.array(pts))
        f = float(tot[0])
        if not np.isfinite(f):
            return f, None, None, None
        goal0 = (abs(f) + 1e-8) * 1e-8
        goal1 = (abs(f) + 1e-7) * 1e-7
        midgoal = (goal0 + goal1) / 2
        fm = tot[1:].copy()
        Lm = L[1:].copy()
        state = []
        for i in range(k):
            df = abs(f - fm[i]) if np.isfinite(fm[i]) else np.nan
            st = {'S': Svec[i], 'S0': Svec[i], 'fm0': fm[i], 'Lm0': Lm[i].copy(), 'df': df,
                  'mode': 'done' if (np.isfinite(df) and goal0 <= df <= goal1) else
                  ('mis' if not np.isfinite(df) else 'brack'), 'iter': 0}
            if st['mode'] == 'brack':
                st['s3'], st['df3'] = 0.0, 0.0
                st['s2'], st['df2'] = st['S'], df
                st['S'] = 3 * st['S'] if df < goal0 else st['S'] / 3
                st['first'] = True
                st['swapi'] = 3
            state.append(st)
        # bracketing rounds, all parameters in lockstep
        for _rnd in range(25):
            act = [i for i in range(k) if state[i]['mode'] in ('brack', 'mis')]
            if not act:
                break
            P = []
            for i in act:
                st = state[i]
                if st['mode'] == 'mis':
                    st['S'] = st['S'] / 2
                    st['iter'] += 1
                elif not st['first']:
                    st['S'] = _solvstep(midgoal, st['s1'], st['df1'], st['s2'], st['df2'], st['s3'], st['df3'],
                                        1 / 3)
                P.append(self._point(b, i, -h[i] * st['S']))
            tv, Lv = prob.tot(np.array(P))
            for j, i in enumerate(act):
                st = state[i]
                fmi = tv[j]
                if not np.isfinite(fmi):
                    st['mode'] = 'mis' if st['iter'] < 50 else 'fail'
                    continue
                df = abs(f - fmi)
                fm[i] = fmi
                Lm[i] = Lv[j]
                if st['mode'] == 'mis':
                    st['mode'] = 'done'
                    continue
                if st['first']:
                    st['s1'], st['df1'] = st['S'], df
                    st['first'] = False
                    st['iter'] = 1
                else:
                    sw = st['swapi']
                    st[f's{sw}'], st[f'df{sw}'] = st['S'], df
                    st['swapi'] = sw % 3 + 1
                    st['iter'] += 1
                if goal0 <= df <= goal1:
                    st['mode'] = 'done'
                elif st['iter'] > 20:
                    st['S'], fm[i], Lm[i] = st['S0'], st['fm0'], st['Lm0']
                    st['mode'] = 'done'
        steps = np.array([float(np.float32(h[i] * state[i]['S'])) for i in range(k)])
        Pp = [self._point(b, i, h[i] * state[i]['S']) for i in range(k)]
        tp, Lp = prob.tot(np.array(Pp))
        self.S = np.array([state[i]['S'] for i in range(k)])
        Sobs = ((Lp - Lm) / (2 * steps[:, None])).T
        g = Sobs.sum(axis=0)
        self.steps = steps
        self.fp, self.fm = tp, fm
        self.f = f
        return f, g, Sobs, steps

    def hessian(self, b):
        """ml_erdu0: -H from the same steps (second differences)."""
        f, g, Sobs, h = self.evaluate(b)
        k = self.prob.k
        fp, fm = self.fp, self.fm
        pts = []
        for i in range(k):
            for j in range(i):
                x = b.copy()
                x[i] += h[i]
                x[j] += h[j]
                pts.append(x)
                x = b.copy()
                x[i] -= h[i]
                x[j] -= h[j]
                pts.append(x)
        D = np.zeros((k, k))
        for i in range(k):
            D[i, i] = -(fp[i] - 2 * f + fm[i]) / h[i] ** 2
        if pts:
            tv, _ = self.prob.tot(np.array(pts))
            q = 0
            for i in range(k):
                for j in range(i):
                    fpp, fmm = tv[q], tv[q + 1]
                    q += 2
                    D[i, j] = D[j, i] = -(fpp + fmm + 2 * f - fp[i] - fm[i] - fp[j] - fm[j]) / (2 * h[i] * h[j])
        return D, Sobs, g


def _maximize(ip, prob, th0, show, word, maxiter=300, gtol=0.05):
    """Stata's (version 8) ml_opt with technique(bhhh 5 bfgs 10) and rdu0 evaluators:
    BHHH: H = sum of outer products of numerical scores, step = g inv(H);
    BFGS: inverse-Hessian update of ml_erdu0_bfgs (starting from the last BHHH inverse);
    stepping: full step, then Forward (0.125, x2, ...) or Backward (halving);
    convergence: mreldif(b) <= 1e-6 or reldif(ll) <= 1e-7, then gtolerance and nrtolerance(1e-5).
    Returns th, ll, iterations, converged, ilog."""
    k = prob.k
    b = np.array(th0, float)
    sched = ['bhhh'] * 5 + ['bfgs'] * 10

    state = {'m': 0, 'Vm': None, 'dfp_b': None, 'dfp_g': None, 'resets': 0}
    deriv = _StataDeriv(prob)

    def eval2(b):
        m = state['m']
        tech = sched[m % len(sched)]
        if show:
            if m == 0:
                ip.txt(f'(setting optimization to {tech.upper()})\n')
            elif m % len(sched) in (0, 5):
                ip.txt(f'(switching optimization to {tech.upper()})\n')
        f, g, S, _ = deriv.evaluate(b)
        if not np.isfinite(f):
            return f, None
        if tech == 'bhhh':
            state['Vm'] = ('H', S.T @ S)
        else:
            if m == 0 or state['Vm'] is None:
                H = np.eye(k)
            else:
                H = state['Vm'][1]
                db = b - state['dfp_b']
                dg = g - state['dfp_g']
                dbdgp = float(db @ dg)
                dgHdgp = float(dg @ H @ dg)
                if abs(dbdgp * dgHdgp) > 1e-8 * float(dg @ dg) * float(db @ db):
                    dd = db / dbdgp - H @ dg / dgHdgp
                    H = H - np.outer(db, db) / dbdgp - np.outer(H @ dg, dg @ H) / dgHdgp + dgHdgp * np.outer(dd, dd)
                    H = (H + H.T) / 2
                else:
                    if show:
                        ip.txt(f'BFGS stepping has contracted, resetting BFGS Hessian ({state["resets"]})\n')
                    state['resets'] += 1
                    H = np.eye(k)
            state['Vm'] = ('Hinv', H)
        state['dfp_b'], state['dfp_g'] = b.copy(), g.copy()
        state['m'] = m + 1
        return f, g

    f, g = eval2(b)
    if not np.isfinite(f):
        raise StataError('initial values not feasible', 1400)
    ilog = [f]
    kback = 0
    back_ct = 0
    ic = 1
    conv = False

    def line(i, backed):
        if show:
            ip.txt(f'Iteration {i}:{" " if i < 10 else ""} {word} = ')
            ip.res(f'{g_fmt(f, 10):>10}')
            ip.txt('  (backed up)\n' if backed else '\n')

    while not conv and ic <= maxiter:
        f0, b0 = f, b.copy()
        kind, M = state['Vm']
        if kind == 'H':
            try:
                Vst = np.linalg.inv(M)
            except np.linalg.LinAlgError:
                Vst = np.linalg.pinv(M)
            state['Vm'] = ('Hinv', Vst)        # Inverse renames V -> syminv(V)
        else:
            Vst = M
        line(ic - 1, kback >= 6)
        back_ct = back_ct + 1 if kback >= 6 else 0
        d = Vst @ g
        b1 = b + d
        f1 = float(_tot1(prob, b1[None, :])[0])
        if not np.isfinite(f1) or f1 < f0:
            b, f, kback = _backward(prob, b0, d, f0)
            if kback > 60:
                b, kback = b0, 60
        else:
            b, f = _forward(prob, b1, d, f1)
            kback = 0
        f, g = eval2(b)
        if not np.isfinite(f):
            raise StataError('discontinuous region encountered\ncannot compute an improvement', 430)
        ilog.append(f)
        conv = _mreldif(b, b0) <= 1e-6 or abs(f - f0) / (abs(f0) + 1) <= 1e-7
        if conv and gtol is not None:
            conv = bool(np.all(np.abs(g) * (np.abs(b) + 1e-7) <= gtol)) or back_ct > 30
        if conv:
            kind, M = state['Vm']
            if kind == 'H':
                try:
                    nr = float(g @ np.linalg.solve(M, g))
                except np.linalg.LinAlgError:
                    nr = np.inf
            else:
                nr = float(g @ M @ g)
            conv = nr < 1e-5
            if conv:
                kback = 0
        ic += 1
    line(ic - 1, kback >= 6)
    if show:
        ip.txt('\n')
    if not conv:
        ip.txt('convergence not achieved\n')
    return b, f, ic - 1, conv, ilog, deriv


def _parse_vce(p):
    v = (p.opts.get('vce', 1) or '').strip().lower()
    if p.opts.has('robust') or (v and 'robust'.startswith(v)):
        return 'robust'
    if v == 'oim' or p.opts.has('hessian', 3):
        return 'oim'
    if v and v != 'opg':
        raise StataError(f'vcetype {v} not allowed', 198)
    return 'opg'


def _final_vce(deriv, th, vce):
    """vce(opg): inverse outer product of Stata-style numerical scores at the final point;
    vce(oim): inverse numerical Hessian (ml_erdu0);
    vce(robust): inverse numerical Hessian sandwiching the score outer product, times N/(N-1)."""
    if vce == 'oim':
        D, _, g = deriv.hessian(th)
        try:
            return np.linalg.inv(D), g
        except np.linalg.LinAlgError:
            return np.linalg.pinv(D), g
    if vce != 'robust':
        f, g, S, _ = deriv.evaluate(th)
        G = S.T @ S
        try:
            return np.linalg.inv(G), g
        except np.linalg.LinAlgError:
            return np.linalg.pinv(G), g
    D, _, g = deriv.hessian(th)
    try:
        Vi = np.linalg.inv(D)
    except np.linalg.LinAlgError:
        Vi = np.linalg.pinv(D)
    f, g, S, _ = deriv.evaluate(th)
    n = S.shape[0]
    return Vi @ (S.T @ S) @ Vi * n / (n - 1), g


def _wald(b, V, idx):
    if not idx:
        return np.nan, 0, np.nan
    bb = b[idx]
    VV = V[np.ix_(idx, idx)]
    try:
        chi2 = float(bb @ np.linalg.solve(VV, bb))
    except np.linalg.LinAlgError:
        chi2 = float(bb @ np.linalg.pinv(VV) @ bb)
    df = len(idx)
    return chi2, df, float(sps.chi2.sf(chi2, df))


# ====================================================================== data set-up
class _TsData:
    pass


def _ts_setup(ip, p, toks, d_ops=None, cons=True):
    d = ip.data
    if not d.ts or not d.ts.get('time'):
        raise StataError('time variable not set, use tsset varname ...', 111)
    if d.ts.get('panel'):
        raise StataError('sample may not include multiple panels', 459)
    if p.weight:
        raise StataError('weights not allowed', 101)
    toks = _expand_tokens(d, toks)
    if not toks:
        raise StataError('varlist required', 100)
    vs = [TsVar(ip, d, t, d_ops) for t in toks]
    tvar = d.ts['time']
    tv = d.cols[tvar].astype(float)
    mask = ip.mark(p) & np.isfinite(tv)
    for v in vs:
        mask &= np.isfinite(v.values)
    if not mask.any():
        raise StataError('no observations', 2000)
    S = _TsData()
    S.d, S.tvar, S.tv = d, tvar, tv
    S.delta = float(d.ts.get('delta') or 1.0)
    S.fmt = d.formats.get(tvar, '%9.0g')
    S.dep = vs[0]
    S.xs = vs[1:]
    S.cons = cons
    S.mask = mask
    rows = np.flatnonzero(mask)
    rows = rows[np.argsort(tv[rows], kind='stable')]
    S.rows = rows
    S.n = len(rows)
    S.t = tv[rows]
    S.y = S.dep.values[rows]
    cols = [v.values[rows] for v in S.xs]
    if cons:
        cols.append(np.ones(S.n))
    S.X = np.column_stack(cols) if cols else np.zeros((S.n, 0))
    S.xnames = [v.name for v in S.xs] + (['_cons'] if cons else [])
    g = np.rint((S.t - S.t[0]) / S.delta).astype(int)
    S.g = g
    S.T = int(g[-1]) + 1
    S.obs = np.zeros(S.T, dtype=bool)
    S.obs[g] = True
    miss = ~S.obs
    S.N_gaps = int(np.sum(miss[1:] & ~miss[:-1])) if S.T > 1 else 0
    S.tmin, S.tmax = float(S.t[0]), float(S.t[-1])
    # equation name of the regression part
    S.eqname = S.dep.base
    S.eqid = 'eq1' if S.dep.ops else S.dep.base
    return S


def _lagvec(ip, S, x, k):
    """Lag k of a full-length vector using the tsset time variable."""
    return ip._lag(S.d, x, k)


def _monfort(ip, S, u_full, touse, minlag):
    """Whitened residuals from an 'infinite' AR regression of u (arima.ado, Monfort)."""
    k = 30
    done = False
    usemin = usemax = None
    maxlag = 3
    while not done and k > 0:
        usemin = min(minlag, 1) if k > 10 else minlag
        usemax = max(maxlag, usemin + k)
        t2 = touse & np.isfinite(u_full)
        for L in range(usemin, usemax + 1):
            t2 &= np.isfinite(_lagvec(ip, S, u_full, L))
        if t2.sum() > 2 * k:
            done = True
        k -= 5
    while usemax > usemin:
        lags = [(_lagvec(ip, S, u_full, L) if L else u_full) for L in range(usemin, usemax + 1)]
        ok = touse & np.isfinite(u_full)
        for z in lags:
            ok &= np.isfinite(z)
        nreg = len(lags) + 1
        if ok.sum() >= nreg:
            X = np.column_stack([z[ok] for z in lags] + [np.ones(int(ok.sum()))])
            _, e, _ = _ols(u_full[ok], X)
            out = np.full(len(u_full), np.nan)
            out[ok] = e
            return out
        usemax -= 1
    return None


def _fix_arma(T, nar, nma):
    T = T.copy()
    s = T[:nar].sum()
    if abs(s) > .95:
        T[:nar] *= .95 / abs(s)
    for i in range(nar, nar + nma):
        if abs(T[i]) > .95:
            T[i] = .95 * T[i] / abs(T[i])
    return T


def _arma_start(ip, S, u_full, ar, ma, touse):
    """Monfort residuals + regress u L(ar).u L(ma).e, nocons.  Returns (coefs, sigma or None, e_full)."""
    lags = ar + ma
    minlag = min(lags)
    e_full = _monfort(ip, S, u_full, touse, minlag)
    if e_full is None:
        return np.zeros(len(lags)), None, None
    regs = [_lagvec(ip, S, u_full, L) for L in ar] + [_lagvec(ip, S, e_full, L) for L in ma]
    ok = touse & np.isfinite(u_full)
    for z in regs:
        ok &= np.isfinite(z)
    if ok.sum() < len(regs) or ok.sum() == 0:
        return np.zeros(len(lags)), None, e_full
    X = np.column_stack([z[ok] for z in regs])
    b, _, rss = _ols(u_full[ok], X)
    return _fix_arma(b, len(ar), len(ma)), math.sqrt(rss / ok.sum()), e_full


# ====================================================================== display
def _vce_title(vce):
    return {'opg': 'OPG', 'robust': 'Semirobust', 'oim': 'OIM'}.get(vce, '')


def _ts_header(ip, title, S, word, ll, chi2, df, pv):
    ip.txt(f'{title}\n\n')
    samp = f'Sample: {_tsfmt(S.tmin, S.fmt)} thru {_tsfmt(S.tmax, S.fmt)}'
    if S.N_gaps == 1:
        samp += ', but with a gap'
    elif S.N_gaps > 1:
        samp += ', but with gaps'
    chis = f'{chi2:.2f}' if df else '.'
    if len(chis) > 10:
        chis = f'{chi2:.2e}'
    ps = f'{pv:.4f}' if df else '.'
    lab = f'Wald chi2({df})' if df else 'Wald chi2(.)'
    rows = [(samp, 'Number of obs', comma_int(S.n)), ('', lab, chis),
            (f'{word} = {g_fmt(ll, 9)}', 'Prob > chi2', ps)]
    for left, key, val in rows:
        ip.txt(f'{left:<48}{key:<18}= ')
        ip.res(f'{val:>10}\n')
    ip.txt('\n')


def _coef_row(ip, label, b, se, crit, lower0=False):
    ip.txt(f'{label:>12} |')
    if not np.isfinite(se) or se <= 0:
        ip.res(f'{g_fmt(b, 9):>11}{".":>11}{".":>9}{".":>8}{".":>13}{".":>12}\n')
        return
    z = b / se
    pz = 2 * sps.norm.sf(abs(z))
    zs = f'{z:9.2f}'
    if len(f'{z:.2f}') > 7:
        zs = f'{z:9.1e}'
    lo, hi = b - crit * se, b + crit * se
    if lower0 and lo < 0:
        lo = 0.0
    ip.res(f'{g_fmt(b, 9):>11}{g_fmt(se, 9):>11}{zs}{pz:8.3f}{g_fmt(lo, 9):>13}{g_fmt(hi, 9):>12}\n')


def _print_table(ip, depvar, vce, eqs, aux, b, V, level=95, note=False):
    """eqs: list of (title, items); item = ('plain', label, idx) or ('group', name, [(label, idx)]).
    aux: list of (label, idx, lower0)."""
    se = np.sqrt(np.maximum(np.diag(V), 0))
    se = np.where(np.diag(V) > 0, se, np.nan)
    crit = sps.norm.ppf(1 - (100 - level) / 200)
    ip.txt('-' * 78 + '\n')
    vt = _vce_title(vce)
    if vt:
        ip.txt(f'{"":>12} |' + ' ' * (18 - len(vt) // 2) + vt + '\n')
    ip.txt(f'{abbrev(depvar, 12):>12} | Coefficient  std. err.      z    P>|z|     [{level:g}% conf. interval]\n')
    for title, items in eqs:
        ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
        ip.res(f'{abbrev(title, 12):<12}')
        ip.txt(' |\n')
        prev = None
        for it in items:
            if it[0] == 'group':
                if prev is not None:
                    ip.txt(f'{"":>12} |\n')
                ip.txt(f'{abbrev(it[1], 12):>12} |\n')
                for lab, i in it[2]:
                    _coef_row(ip, lab, b[i], se[i], crit)
            else:
                if prev == 'group':
                    ip.txt(f'{"":>12} |\n')
                _coef_row(ip, abbrev(it[1], 12), b[it[2]], se[it[2]], crit)
            prev = it[0]
    for lab, i, lower0 in aux:
        ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
        _coef_row(ip, lab, b[i], se[i], crit, lower0)
    ip.txt('-' * 78 + '\n')
    if note:
        ip.txt('Note: The test of the variance against zero is one sided, and the two-sided\n'
               '      confidence interval is truncated at zero.\n')


def _xeq_items(S, start=0):
    """Display items of the regression equation (ts-operated regressors grouped by variable)."""
    items = []
    i = start
    for v in S.xs:
        if v.label is None:
            items.append(('plain', v.base, i))
        elif items and items[-1][0] == 'group' and items[-1][1] == v.base:
            items[-1][2].append((v.label, i))
        else:
            items.append(('group', v.base, [(v.label, i)]))
        i += 1
    if S.cons:
        items.append(('plain', '_cons', i))
    return items


def _lagname(k):
    return f'L{k}.' if k != 1 else 'L.'


def _parse_level(p):
    lv = p.opts.get('level', 1)
    if lv:
        return float(lv)
    return 95.0


def _gap_note(ip, S, cond=False):
    if S.N_gaps:
        ip.txt(f'Number of gaps in sample = {S.N_gaps}\n')
        if cond:
            ip.txt('Note: Conditioning reset at each gap.\n\n')
        else:
            ip.txt('(note: filtering over missing observations)\n\n')


# ====================================================================== arima
def _seasonal_terms(p):
    """mar#(numlist, s) / mma#(numlist, s) options -> {s: (arlags, malags)} in order of appearance."""
    out = {}
    order = []
    for kind in ('mar', 'mma'):
        vals = list(p.opts.all(kind))
        for i in range(1, 9):
            vals += list(p.opts.all(f'{kind}{i}'))
        for v in vals:
            if v is None:
                continue
            if ',' not in v:
                raise StataError(f'{kind}({v}) is badly specified', 198)
            lst, s = v.rsplit(',', 1)
            s = int(float(s))
            if s <= 1:
                raise StataError(f'{kind}({v}) seasonality term must be > 1', 198)
            if s not in out:
                out[s] = ([], [])
                order.append(s)
            if kind == 'mar':
                out[s] = (_numlist(lst), out[s][1])
            else:
                out[s] = (out[s][0], _numlist(lst))
    return out, order


class _ArimaSpec:
    pass


def _arima_spec(ip, p, toks):
    o = p.opts
    ar = _numlist(o.get('ar'))
    ma = _numlist(o.get('ma'))
    d_ops = []
    if o.has('arima'):
        if ar or ma:
            raise StataError('ar() and ma() not allowed with arima()', 198)
        pdq = [int(float(x)) for x in re.split(r'[,\s]+', o.get('arima').strip()) if x]
        if len(pdq) != 3 or min(pdq) < 0:
            raise StataError('arima() invalid', 198)
        ar = list(range(1, pdq[0] + 1))
        ma = list(range(1, pdq[2] + 1))
        if pdq[1]:
            d_ops.append(('D', pdq[1]))
    seas, order = _seasonal_terms(p)
    if o.has('sarima'):
        if seas:
            raise StataError('mma() and mar() not allowed with sarima()', 198)
        v = [int(float(x)) for x in re.split(r'[,\s]+', o.get('sarima').strip()) if x]
        if len(v) != 4:
            raise StataError('sarima() invalid', 198)
        sp, sd, sq, ss = v
        if ss <= 1:
            raise StataError('sarima() seasonality term must be > 1', 198)
        for _ in range(sd):
            d_ops.append(('S', ss))
        if sp or sq:
            seas = {ss: (list(range(1, sp + 1)), list(range(1, sq + 1)))}
            order = [ss]
    blocks = []
    if ar or ma:
        blocks.append((1, ar, ma))
    for s in order:
        blocks.append((s, seas[s][0], seas[s][1]))
    sp = _ArimaSpec()
    sp.ar, sp.ma, sp.blocks, sp.d_ops = ar, ma, blocks, d_ops
    sp.ar_max = sum(s * max(a) for s, a, m in blocks if a)
    sp.ma_max = sum(s * max(m) for s, a, m in blocks if m)
    sp.seasons = [s for s, a, m in blocks]
    if 1 not in sp.seasons and not (ar or ma):
        sp.seasons = sp.seasons
    return sp


def _unpack_arima(TH, kx, blocks):
    B = TH.shape[0]
    beta = TH[:, :kx]
    pos = kx
    arp = np.ones((B, 1))
    map_ = np.ones((B, 1))
    for s, arl, mal in blocks:
        if arl:
            poly = np.zeros((B, s * max(arl) + 1))
            poly[:, 0] = 1
            for j, L in enumerate(arl):
                poly[:, s * L] = -TH[:, pos + j]
            pos += len(arl)
            arp = _pmul(arp, poly)
        if mal:
            poly = np.zeros((B, s * max(mal) + 1))
            poly[:, 0] = 1
            for j, L in enumerate(mal):
                poly[:, s * L] = TH[:, pos + j]
            pos += len(mal)
            map_ = _pmul(map_, poly)
    sigma = TH[:, pos]
    phi = -arp[:, 1:]
    theta = map_[:, 1:]
    r = max(phi.shape[1], theta.shape[1] + 1, 1)
    Phi = np.zeros((B, r))
    Phi[:, :phi.shape[1]] = phi
    Hm = np.zeros((B, r))
    Hm[:, 0] = 1
    Hm[:, 1:1 + theta.shape[1]] = theta
    return beta, Phi, Hm, sigma


@command('arima')
def cmd_arima(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') in ('arima',) or (ip.est and ip.est.get('cond')):
            return ip.est['replay'](ip)
        raise StataError('last estimates not found', 301)
    sp = _arima_spec(ip, p, toks)
    cons = not p.opts.has('noconstant', 5)
    S = _ts_setup(ip, p, toks, sp.d_ops, cons)
    if p.opts.has('condition', 4):
        if any(s != 1 for s in sp.seasons):
            raise StataError('may not use condition with seasonal models', 198)
        return _arch_fit(ip, p, rest, S, sp.ar, sp.ma, [], [], condition=True)
    kx = S.X.shape[1]
    blocks = sp.blocks
    # ---------------------------------------------------------------- starting values
    d = S.d
    touse = S.mask
    if kx:
        bx, e, rss = _ols(S.y, S.X)
        u_full = np.full(d.n, np.nan)
        u_full[S.rows] = e
        sigma0 = math.sqrt(rss / S.n)
    else:
        bx = np.zeros(0)
        u_full = S.dep.values.copy()
        ok = np.isfinite(u_full)
        sigma0 = float(np.std(u_full[ok], ddof=1)) if ok.sum() > 1 else 1.0
    th0 = list(bx)
    if sp.ar or sp.ma:
        T0, sg, _ = _arma_start(ip, S, u_full, sp.ar, sp.ma, touse)
        th0 += list(T0)
        if sg is not None:
            sigma0 = sg
    for s, arl, mal in blocks:
        if s != 1:
            th0 += [0.0] * (len(arl) + len(mal))
    th0.append(sigma0)
    th0 = np.array(th0, float)
    k = len(th0)
    # ---------------------------------------------------------------- likelihood
    Yg = np.zeros(S.T)
    Yg[S.g] = S.y
    Xg = np.zeros((S.T, kx))
    Xg[S.g] = S.X

    def llobs(TH):
        beta, Phi, Hm, sigma = _unpack_arima(TH, kx, blocks)
        W = Yg[None, :] - beta @ Xg.T
        return _kalman(Phi, Hm, sigma * sigma, W, S.obs)
    prob = _MLProblem(llobs, k)
    vce = _parse_vce(p)
    word = 'Log pseudolikelihood' if vce == 'robust' else 'Log likelihood'
    show = not (p.opts.has('nolog') or getattr(ip, 'quiet', False))
    if show:
        ip.txt('\n')
        _gap_note(ip, S)
    elif S.N_gaps:
        _gap_note(ip, S)
    th, ll, iters, conv, ilog, deriv = _maximize(ip, prob, th0, show, word)
    V, grad = _final_vce(deriv, th, vce)
    # ---------------------------------------------------------------- names
    names, eqn = [], []
    for nm in S.xnames:
        names.append(f'{S.eqname}:{nm}')
        eqn.append(S.eqid)
    items_arma = []
    pos = kx
    for s, arl, mal in blocks:
        en = 'ARMA' if s == 1 else f'ARMA{s}'
        its = []
        if arl:
            grp = []
            for L in arl:
                names.append(f'{en}:{_lagname(L)}ar')
                eqn.append(f'AR{s}_terms')
                grp.append((f'L{L}.', pos))
                pos += 1
            its.append(('group', 'ar', grp))
        if mal:
            grp = []
            for L in mal:
                names.append(f'{en}:{_lagname(L)}ma')
                eqn.append(f'MA{s}_terms')
                grp.append((f'L{L}.', pos))
                pos += 1
            its.append(('group', 'ma', grp))
        items_arma.append((en, its))
    names.append('sigma:_cons')
    eqn.append('SIGMA')
    isig = pos
    # ---------------------------------------------------------------- tests
    slopes = list(range(len(S.xs)))
    test_idx = slopes + list(range(kx, isig))
    chi2, df, pv = _wald(th, V, test_idx)
    _, _, p_first = _wald(th, V, slopes)
    eqs = ([(S.eqname, _xeq_items(S))] if kx else []) + items_arma
    level = _parse_level(p)
    sigma = float(th[isig])
    scal = {'rc': 0, 'll': ll, 'converged': 1 if conv else 0, 'rank': k, 'k': k, 'k_dv': 1, 'ic': iters,
            'N': S.n, 'k_eq_model': 1, 'sigma': sigma, 'p': p_first if slopes else E.MISS,
            'df_m': df, 'chi2': chi2 if df else E.MISS, 'k1': kx, 'tmin': S.tmin, 'tmax': S.tmax,
            'k_eq': (1 if kx else 0) + len(blocks) + 1, 'N_gaps': S.N_gaps, 'ar_max': sp.ar_max,
            'ma_max': sp.ma_max}
    mac = {'cmd': 'arima', 'cmdline': f'arima {rest.strip()}', 'predict': 'arima_p', 'estat_cmd': 'arima_estat',
           'covariates': ' '.join(v.name for v in S.xs) if S.xs else '_NONE',
           'marginsnotok': 'stdp mse Residuals YResiduals', 'marginsok': 'xb y default'}
    if sp.ma:
        mac['ma'] = ' '.join(str(x) for x in sp.ma)
    if sp.ar:
        mac['ar'] = ' '.join(str(x) for x in sp.ar)
    mac['eqnames'] = ' '.join(eqn)
    mac['seasons'] = ' '.join(str(s) for s in sp.seasons) if sp.seasons else ''
    nseas = 0
    for s, arl, mal in blocks:
        if s != 1:
            nseas += 1
            if arl:
                mac[f'mar{nseas}'] = f'{" ".join(map(str, arl))}, {s}'
            if mal:
                mac[f'mma{nseas}'] = f'{" ".join(map(str, mal))}, {s}'
    mac.update({'tmaxs': _tsfmt(S.tmax, S.fmt), 'tmins': _tsfmt(S.tmin, S.fmt), 'chi2type': 'Wald',
                'vcetype': _vce_title(vce), 'vce': vce, 'opt': 'ml', 'title': 'ARIMA regression',
                'depvar': S.dep.name, 'ml_method': 'rdu0', 'user': 'arima_dr', 'technique': 'bhhh bfgs',
                'tech_steps': '5 10', 'properties': 'b V'})
    il = np.full((1, 20), np.nan)
    for i, v in enumerate(ilog[:20]):
        il[0, i] = v
    est = {'names': names, 'b': th, 'V': V, 'df_r': None, 'depvar': S.dep.name, 'sample': S.mask.copy(),
           'cmd': 'arima', 'stat': 'z', 'vce': vce, 'nomargins': True, 'scalars': scal, 'macros': mac,
           'matrices': {'gradient': E.Matrix(grad.reshape(1, -1), ['r1'], names),
                        'ilog': E.Matrix(il, ['r1'], [f'c{i + 1}' for i in range(20)])}}
    model = {'kind': 'arima', 'S': S, 'kx': kx, 'blocks': blocks, 'th': th, 'cond': False}
    est['tsmodel'] = model
    pseudo = vce == 'robust'

    def replay(ip_, first=False):
        if not first:
            ip_.txt('\n')
        _ts_header(ip_, 'ARIMA regression', S, 'Log pseudolikelihood' if pseudo else 'Log likelihood', ll,
                   chi2, df, pv)
        _print_table(ip_, S.dep.name, vce, eqs, [('/sigma', isig, True)], th, V, level, note=True)
    est['replay'] = replay
    est['predict'] = None
    est['predict_multi'] = lambda ip_, pp, typ, tk: _predict_ts(ip_, est, pp, typ, tk)
    est['estat'] = lambda ip_, sub, pp: _estat_ts(ip_, est, sub, pp)
    ip.set_estimation(est)
    replay(ip, show)


# ====================================================================== arch / garch / conditional arima
def _arch_prev(S, lags):
    """For each sample position and lag: index of the sample position at time t - lag (or -1)."""
    pos = {int(gg): i for i, gg in enumerate(S.g)}
    out = {}
    for L in lags:
        out[L] = np.array([pos.get(int(gg) - L, -1) for gg in S.g], dtype=int)
    return out


def _arch_ll_factory(S, kx, ar, ma, arch, garch, condition):
    n = S.n
    lags = sorted(set(ar) | set(ma) | set(arch) | set(garch))
    prev = _arch_prev(S, lags)
    nar, nma, na, ng = len(ar), len(ma), len(arch), len(garch)
    Y, X = S.y, S.X
    prev_ok = {L: prev[L] >= 0 for L in lags}

    def resid(TH):
        B = TH.shape[0]
        beta = TH[:, :kx]
        U = Y[None, :] - beta @ X.T
        pos = kx
        A = U.copy()
        for j, L in enumerate(ar):
            rho = TH[:, pos + j][:, None]
            lagu = np.where(prev_ok[L][None, :], U[:, np.maximum(prev[L], 0)], 0.0)
            A -= rho * lagu
        pos += nar
        if nma:
            th_ = TH[:, pos:pos + nma]
            Ev = np.zeros((B, n))
            pl = [prev[L] for L in ma]
            for i in range(n):
                acc = A[:, i].copy()
                for j in range(nma):
                    q = pl[j][i]
                    if q >= 0:
                        acc -= th_[:, j] * Ev[:, q]
                Ev[:, i] = acc
        else:
            Ev = A
        pos += nma
        return Ev, pos

    def variance(TH, Ev, pos):
        B = TH.shape[0]
        E2 = Ev * Ev
        if condition:
            return np.broadcast_to(TH[:, pos][:, None], (B, n)), None
        sig0 = E2.mean(axis=1)
        al = TH[:, pos:pos + na]
        ga = TH[:, pos + na:pos + na + ng]
        a0 = TH[:, pos + na + ng]
        base = np.broadcast_to(a0[:, None], (B, n)).copy()
        for j, L in enumerate(arch):
            lag = np.where(prev_ok[L][None, :], E2[:, np.maximum(prev[L], 0)], sig0[:, None])
            base += al[:, j][:, None] * lag
        if ng:
            S2 = np.zeros((B, n))
            pl = [prev[L] for L in garch]
            for i in range(n):
                acc = base[:, i].copy()
                for j in range(ng):
                    q = pl[j][i]
                    acc += ga[:, j] * (S2[:, q] if q >= 0 else sig0)
                S2[:, i] = acc
        else:
            S2 = base
        return S2, sig0

    def llobs(TH):
        with np.errstate(all='ignore'):
            Ev, pos = resid(TH)
            S2, _ = variance(TH, Ev, pos)
            L = -0.5 * (LOG2PI + np.log(S2) + Ev * Ev / S2)
        return L
    return llobs, resid, variance


def _fix_arch(T, ncols):
    T = T.copy()
    s = 0.0
    for i in range(ncols):
        if T[i] < .01:
            T[i] = .01
        s += T[i]
    if T[-1] <= 0:
        T[-1] = .01
    if s > .95:
        T[:ncols] *= .95 / s
    return T


@command('arch')
def cmd_arch(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'arch':
            return ip.est['replay'](ip)
        raise StataError('last estimates not found', 301)
    o = p.opts
    ar, ma = _numlist(o.get('ar')), _numlist(o.get('ma'))
    arch, garch = _numlist(o.get('arch')), _numlist(o.get('garch'))
    for opt in ('saarch', 'tarch', 'aarch', 'narch', 'narchk', 'abarch', 'atarch', 'sdgarch', 'earch', 'egarch',
                'parch', 'tparch', 'aparch', 'nparch', 'nparchk', 'pgarch', 'archm', 'archmlags', 'het',
                'distribution'):
        if o.has(opt):
            raise StataError(f'option {opt}() is not available in this version of arch '
                             f'(arch() and garch() are supported)', 198)
    a0 = (o.get('arch0') or 'xb').strip().lower()
    if a0 != 'xb':
        raise StataError(f'option arch0({a0}) is not available in this version (arch0(xb) is used)', 198)
    m0 = (o.get('arma0') or 'zero').strip().lower()
    if m0 not in ('zero', '0'):
        raise StataError(f'option arma0({m0}) is not available in this version (arma0(zero) is used)', 198)
    if o.has('condobs'):
        raise StataError('option condobs() is not available in this version', 198)
    cons = not o.has('noconstant', 5)
    S = _ts_setup(ip, p, toks, None, cons)
    _arch_fit(ip, p, rest, S, ar, ma, arch, garch, condition=False)


def _arch_fit(ip, p, rest, S, ar, ma, arch, garch, condition):
    d = S.d
    kx = S.X.shape[1]
    touse = S.mask
    archany = bool(arch or garch) and not condition
    homo = not archany        # constant variance: arima condition, or arch without ARCH terms
    # ---------------------------------------------------------------- starting values
    if kx:
        bx, e, _ = _ols(S.y, S.X)
        u_full = np.full(d.n, np.nan)
        u_full[S.rows] = e
    else:
        bx = np.zeros(0)
        u_full = S.dep.values.copy()
    th0 = list(bx)
    if ar or ma:
        T0, _, e_full = _arma_start(ip, S, u_full, ar, ma, touse)
        th0 += list(T0)
        if e_full is None:
            e_full = u_full.copy()
    else:
        e_full = u_full
    e2_full = e_full * e_full
    ok2 = touse & np.isfinite(e2_full)
    mean_e2 = float(e2_full[ok2].mean()) if ok2.any() else 1.0
    if homo:
        th0.append(mean_e2)
    else:
        T1 = None
        s_full = _monfort(ip, S, e2_full, touse, min(arch + garch)) if garch else None
        regs = [_lagvec(ip, S, e2_full, L) for L in arch]
        if garch and s_full is not None:
            regs += [_lagvec(ip, S, s_full, L) for L in garch]
        if (not garch) or s_full is not None:
            ok = touse & np.isfinite(e2_full)
            for z in regs:
                ok &= np.isfinite(z)
            if ok.sum() > len(regs) + 1:
                Xr = np.column_stack([z[ok] for z in regs] + [np.ones(int(ok.sum()))])
                T1, _, _ = _ols(e2_full[ok], Xr)
                na = len(arch)
                for i, L in enumerate(arch):
                    if L in garch:
                        gj = na + garch.index(L)
                        T1[i] = T1[i] + T1[gj]
                        T1[gj] = -T1[gj]
                T1 = _fix_arch(T1, len(T1) - 1)
        if T1 is None:
            T1 = np.array([0.0] * (len(arch) + len(garch)) + [mean_e2])
        th0 += list(T1)
    # arch.ado hands its starting values to ml with 9 decimal places
    th0 = np.round(np.array(th0, float), 9)
    k = len(th0)
    llobs, resid_fn, var_fn = _arch_ll_factory(S, kx, ar, ma, arch, garch, homo)
    prob = _MLProblem(llobs, k)
    vce = _parse_vce(p)
    word = 'Log pseudolikelihood' if vce == 'robust' else 'Log likelihood'
    show = not (p.opts.has('nolog') or getattr(ip, 'quiet', False))
    if show:
        ip.txt('\n')
    _gap_note(ip, S, cond=True)
    th, ll, iters, conv, ilog, deriv = _maximize(ip, prob, th0, show, word)
    V, grad = _final_vce(deriv, th, vce)
    Ev, pos = resid_fn(th[None, :])
    _, sig0 = var_fn(th[None, :], Ev, pos)
    archi = float(sig0[0]) if sig0 is not None else mean_e2   # condition: priming value at the start
    # ---------------------------------------------------------------- names
    names, eqn = [], []
    for nm in S.xnames:
        names.append(f'{S.eqname}:{nm}')
        eqn.append(S.eqid)
    pos = kx
    arma_items = []
    if ar:
        grp = []
        for L in ar:
            names.append(f'ARMA:{_lagname(L)}ar')
            eqn.append('AR1_terms' if condition else 'ARMA')
            grp.append((f'L{L}.', pos))
            pos += 1
        arma_items.append(('group', 'ar', grp))
    if ma:
        grp = []
        for L in ma:
            names.append(f'ARMA:{_lagname(L)}ma')
            eqn.append('MA1_terms' if condition else 'ARMA')
            grp.append((f'L{L}.', pos))
            pos += 1
        arma_items.append(('group', 'ma', grp))
    arch_items = []
    aux = []
    if homo:
        names.append('SIGMA2:_cons')
        eqn.append('SIGMA' if condition else 'HET')
        aux = [('/SIGMA2', pos, False)]
        pos += 1
    elif archany:
        for nm, lst in (('arch', arch), ('garch', garch)):
            if lst:
                grp = []
                for L in lst:
                    names.append(f'ARCH:{_lagname(L)}{nm}')
                    eqn.append('ARCH')
                    grp.append((f'L{L}.', pos))
                    pos += 1
                arch_items.append(('group', nm, grp))
        names.append('ARCH:_cons')
        eqn.append('ARCH')
        arch_items.append(('plain', '_cons', pos))
        pos += 1
    eqs = ([(S.eqname, _xeq_items(S))] if kx else [])
    if arma_items:
        eqs.append(('ARMA', arma_items))
    if arch_items:
        eqs.append(('ARCH', arch_items))
    slopes = list(range(len(S.xs)))
    test_idx = slopes + list(range(kx, kx + len(ar) + len(ma)))
    chi2, df, pv = _wald(th, V, test_idx)
    if archany:
        title = 'ARCH family regression'
    else:
        title = 'Time-series regression'
    if ar and ma:
        title += ' -- ARMA disturbances'
    elif ar:
        title += ' -- AR disturbances'
    elif ma:
        title += ' -- MA disturbances'
    level = _parse_level(p)
    scal = {'rc': 0, 'll': ll, 'converged': 1 if conv else 0, 'rank': k, 'k': k, 'k_dv': 1, 'ic': iters,
            'N': S.n, 'k_eq_model': 1, 'p': pv if df else E.MISS, 'df_m': df if df else E.MISS,
            'chi2': chi2 if df else E.MISS, 'tmin': S.tmin, 'tmax': S.tmax, 'archi': archi,
            'N_gaps': S.N_gaps, 'condobs': 0, 'archany': 1 if archany else 0,
            'k_eq': (1 if kx else 0) + (1 if (ar or ma) else 0) + 1,
            'k_aux': 1 if homo else 0}
    cmdname = 'arima' if condition else 'arch'
    mac = {'cmd': 'arch', 'cmdline': f'{cmdname} {rest.strip()}',
           'covariates': ' '.join(v.name for v in S.xs) if S.xs else '_NONE',
           'marginsnotok': 'Residuals YResiduals', 'marginsok': 'xb y Variance Het default',
           'dist': 'gaussian', 'tech': 'technique(bhhh 5 bfgs 10)',
           'predict': 'arima_p' if condition else 'arch_p', 'estat_cmd': 'arima_estat' if condition else 'arch_estat'}
    if arch:
        mac['arch'] = ' '.join(map(str, arch))
    if garch:
        mac['garch'] = ' '.join(map(str, garch))
    if ma:
        mac['ma'] = ' '.join(map(str, ma))
    if ar:
        mac['ar'] = ' '.join(map(str, ar))
    mac['eqnames'] = ' '.join(eqn)
    mac.update({'tmaxs': _tsfmt(S.tmax, S.fmt), 'tmins': _tsfmt(S.tmin, S.fmt), 'chi2type': 'Wald',
                'vcetype': _vce_title(vce), 'vce': vce, 'opt': 'ml', 'title': title, 'depvar': S.dep.name,
                'ml_method': 'rdu0', 'user': 'arch_dr', 'technique': 'bhhh bfgs', 'tech_steps': '5 10',
                'properties': 'b V'})
    if condition:
        mac['cond'] = 'condition'
        mac['seasons'] = '1'
        scal.update({'k1': kx, 'sigma': math.sqrt(max(th[-1], 0)), 'ma_max': max(ma) if ma else 0,
                     'ar_max': max(ar) if ar else 0})
    il = np.full((1, 20), np.nan)
    for i, v in enumerate(ilog[:20]):
        il[0, i] = v
    mats = {'gradient': E.Matrix(grad.reshape(1, -1), ['r1'], names),
            'ilog': E.Matrix(il, ['r1'], [f'c{i + 1}' for i in range(20)])}
    r = max(max(ar) if ar else 0, (max(ma) if ma else 0) + 1)
    if condition:
        mats['P0'] = E.Matrix(th[-1] * np.eye(r), [f'r{i + 1}' for i in range(r)], [f'c{i + 1}' for i in range(r)])
    est = {'names': names, 'b': th, 'V': V, 'df_r': None, 'depvar': S.dep.name, 'sample': S.mask.copy(),
           'cmd': 'arch', 'stat': 'z', 'vce': vce, 'nomargins': True, 'scalars': scal, 'macros': mac,
           'matrices': mats, 'cond': condition}
    est['tsmodel'] = {'kind': 'arch', 'S': S, 'kx': kx, 'ar': ar, 'ma': ma, 'arch': arch, 'garch': garch,
                      'th': th, 'cond': condition, 'archi': archi,
                      'blocks': [(1, ar, ma)] if (ar or ma) else []}
    pseudo = vce == 'robust'

    def replay(ip_, first=False):
        if not first:
            ip_.txt('\n')
        _ts_header(ip_, title, S, 'Log pseudolikelihood' if pseudo else 'Log likelihood', ll, chi2, df, pv)
        _print_table(ip_, S.dep.name, vce, eqs, aux, th, V, level, note=False)
    est['replay'] = replay
    est['predict'] = None
    est['predict_multi'] = lambda ip_, pp, typ, tk: _predict_ts(ip_, est, pp, typ, tk)
    est['estat'] = lambda ip_, sub, pp: _estat_ts(ip_, est, sub, pp)
    ip.set_estimation(est)
    replay(ip, show)


# ====================================================================== predict
def _pred_kind(pp):
    kind, dyn, struct = None, None, False
    for nm, arg in pp.opts.items:
        n = nm.lower()
        if n == 'xb':
            kind = 'xb'
        elif n == 'y':
            kind = 'y'
        elif n == 'mse':
            kind = 'mse'
        elif len(n) >= 2 and 'yresiduals'.startswith(n):
            kind = 'yresiduals'
        elif len(n) >= 1 and 'residuals'.startswith(n):
            kind = 'residuals'
        elif len(n) >= 1 and 'variance'.startswith(n):
            kind = 'variance'
        elif n == 'het':
            kind = 'het'
        elif len(n) >= 1 and 'dynamic'.startswith(n):
            dyn = arg
        elif len(n) >= 3 and 'structural'.startswith(n):
            struct = True
        elif n == 't0':
            raise StataError('option t0() not supported in this version', 198)
        else:
            raise StataError(f'option {nm} not allowed', 198)
    return kind, dyn, struct


def _pred_rows(ip, est, pp):
    m = est['tsmodel']
    S = m['S']
    d = ip.data
    if not d.ts or d.ts.get('time') != S.tvar:
        raise StataError('time variable not set, use tsset varname ...', 111)
    tv = d.cols[S.tvar].astype(float)
    mask = ip.mark(pp) & np.isfinite(tv)
    rows = np.flatnonzero(mask)
    rows = rows[np.argsort(tv[rows], kind='stable')]
    dep = TsVar(ip, d, S.dep.name)
    xs = [TsVar(ip, d, v.name) for v in S.xs]
    cols = [v.values[rows] for v in xs]
    if S.cons:
        cols.append(np.ones(len(rows)))
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 0))
    return S, d, tv, rows, dep, X


def _undiff(S, d, tv, rows, dep, pred, dyn):
    """Invert the D./S. operators of the dependent variable (arima_p op_inv)."""
    poly = np.array([1.0])
    for o, k in dep.ops:
        if o == 'D':
            for _ in range(k):
                poly = np.convolve(poly, [1.0, -1.0])
        elif o == 'S':
            q = np.zeros(k + 1)
            q[0], q[k] = 1.0, -1.0
            poly = np.convolve(poly, q)
        else:
            raise StataError(f'y prediction not available with {o}. operator on the dependent variable', 198)
    base = d.cols[dep.base].astype(float)
    pos = {float(tv[r]): i for i, r in enumerate(rows)}
    allpos = {float(tv[r]): r for r in range(d.n) if np.isfinite(tv[r])}
    yhat = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        acc = pred[i]
        for j in range(1, len(poly)):
            if poly[j] == 0:
                continue
            tt = float(tv[r]) - j * S.delta
            if dyn is not None and tt >= dyn and tt in pos:
                v = yhat[pos[tt]]
            else:
                rr = allpos.get(tt)
                v = base[rr] if rr is not None else np.nan
            acc = acc - poly[j] * v
        yhat[i] = acc
    return yhat, base[rows]


def _predict_ts(ip, est, pp, typ, toks):
    if len(toks) != 1:
        raise StataError('too many variables specified' if len(toks) > 1 else 'varlist required', 103 if toks else 100)
    name = toks[0]
    d = ip.data
    if name in d.cols:
        raise StataError(f'variable {name} already defined', 110)
    kind, dyn_s, struct = _pred_kind(pp)
    m = est['tsmodel']
    if struct:
        raise StataError('option structural not supported in this version', 198)
    S, d, tv, rows, dep, X = _pred_rows(ip, est, pp)
    th = m['th']
    kx = m['kx']
    dyn = _parse_tlit(ip, dyn_s) if dyn_s else None
    postlab = f'dyn({dyn_s.strip()})' if dyn_s else 'one-step'
    nrow = len(rows)
    yv = dep.values[rows]
    xb = X @ th[:kx] if kx else np.zeros(nrow)
    if kx:
        xb = np.where(np.all(np.isfinite(X), axis=1), xb, np.nan)
    use_kalman = m['kind'] == 'arima' or m['cond']
    mse_v = None
    var_v = None
    if use_kalman:
        if nrow:
            g = np.rint((tv[rows] - tv[rows][0]) / S.delta).astype(int)
            T = int(g[-1]) + 1
        else:
            g, T = np.zeros(0, int), 0
        w = yv - xb
        obs_r = np.isfinite(w)
        if dyn is not None:
            obs_r &= tv[rows] < dyn
        W = np.zeros((1, T))
        W[0, g[obs_r]] = w[obs_r]
        obs = np.zeros(T, dtype=bool)
        obs[g[obs_r]] = True
        if m['kind'] == 'arima':
            beta, Phi, Hm, sigma = _unpack_arima(th[None, :], kx, m['blocks'])
            s2 = sigma * sigma
            P0 = None
        else:
            beta, Phi, Hm, _ = _unpack_arima(np.concatenate([th[:-1], [1.0]])[None, :], kx, m['blocks'])
            s2 = np.array([th[-1]])
            P0 = th[-1] * np.eye(Phi.shape[1])
        _, pr, ms = _kalman(Phi, Hm, s2, W, obs, want_pred=True, P0=P0)
        pred = xb + pr[0, g]
        mse_v = ms[0, g]
    else:
        ar, ma, arch, garch = m['ar'], m['ma'], m['arch'], m['garch']
        pos0 = kx
        rho = th[pos0:pos0 + len(ar)]
        tma = th[pos0 + len(ar):pos0 + len(ar) + len(ma)]
        pos1 = pos0 + len(ar) + len(ma)
        al = th[pos1:pos1 + len(arch)]
        ga = th[pos1 + len(arch):pos1 + len(arch) + len(garch)]
        a0 = th[pos1 + len(arch) + len(garch)]
        sig0 = m['archi']
        tpos = {float(tv[r]): i for i, r in enumerate(rows)}
        u = yv - xb
        e = np.full(nrow, np.nan)
        s2 = np.full(nrow, np.nan)
        pred = np.full(nrow, np.nan)

        def lagv(arr, i, L, miss):
            j = tpos.get(float(tv[rows[i]]) - L * S.delta)
            if j is None:
                return miss
            v = arr[j]
            return v if np.isfinite(v) else miss
        if dyn is not None:
            raise StataError('dynamic() not supported after arch in this version', 198)
        for i in range(nrow):
            h = a0
            for j, L in enumerate(arch):
                ev = lagv(e, i, L, np.nan)
                h += al[j] * (ev * ev if np.isfinite(ev) else sig0)
            for j, L in enumerate(garch):
                h += ga[j] * lagv(s2, i, L, sig0)
            s2[i] = h
            hat = 0.0
            for j, L in enumerate(ar):
                hat += rho[j] * lagv(u, i, L, 0.0)
            for j, L in enumerate(ma):
                hat += tma[j] * lagv(e, i, L, 0.0)
            pred[i] = xb[i] + hat
            e[i] = u[i] - hat
        var_v = s2
    out = None
    if kind in (None, 'xb'):
        if kind is None:
            ip.txt('(option xb assumed; predicted values)\n' if use_kalman else
                   '(option xb assumed; linear prediction)\n')
        out, lab = pred, f'xb prediction, {postlab}'
    elif kind == 'residuals':
        out, lab = yv - pred, f'residual, {postlab}'
    elif kind == 'mse':
        if mse_v is None:
            raise StataError('option mse not allowed', 198)
        out, lab = mse_v, f'MSE of xb, {postlab}'
    elif kind == 'variance':
        if var_v is None:
            raise StataError('option variance not allowed', 198)
        out, lab = var_v, f'Conditional variance, {postlab}'
    elif kind in ('y', 'yresiduals'):
        yhat, base = _undiff(S, d, tv, rows, dep, pred, dyn)
        if kind == 'y':
            out, lab = yhat, f'y prediction, {postlab}'
        else:
            out, lab = base - yhat, f'y residual, {postlab}'
    else:
        raise StataError(f'option {kind} not allowed', 198)
    vals = np.full(d.n, np.nan)
    vals[rows] = out
    d.add_var(name, vals, typ or 'float')
    d.varlab[name] = lab
    nm = int(np.isnan(d.cols[name]).sum())
    if nm:
        ip.txt(f'({comma_int(nm)} missing value{"s" if nm != 1 else ""} generated)\n')


# ====================================================================== estat aroots
def _aroots_table(ip, M, kind):
    ev = np.linalg.eigvals(M) if M.size else np.zeros(0)
    mod = np.abs(ev)
    order = np.argsort(-mod, kind='stable')
    ev, mod = ev[order], mod[order]
    ip.txt('\n   Eigenvalue stability condition\n')
    ip.txt('  +' + '-' * 40 + '+\n')
    ip.txt('  |        Eigenvalue        |   Modulus   |\n')
    ip.txt('  |' + '-' * 26 + '+' + '-' * 13 + '|\n')
    for z, md in zip(ev, mod):
        re_, im = float(z.real), float(z.imag)
        cel = ''
        if abs(im) > 1e-10 * max(1.0, abs(re_)):
            cel = ('-' if im < 0 else '+') + f'{_gd(abs(im), 10, 7):>10}' + 'i'
        ip.txt('  |')
        ip.res(f' {_gd(re_, 10, 7):>10} ')
        ip.res(f'{cel:<14}')
        ip.txt('|')
        ip.res(f'  {_gd(md, 8, 7):>8}   ')
        ip.txt('|\n')
    ip.txt('  +' + '-' * 40 + '+\n')
    inside = bool(np.all(mod < 1))
    if inside:
        ip.txt('   All the eigenvalues lie inside the unit circle.\n')
        ip.txt('   AR parameters satisfy stability condition.\n' if kind == 'ar' else
               '   MA parameters satisfy invertibility condition.\n')
    else:
        ip.txt('   At least one eigenvalue is at least 1.0.\n')
        ip.txt('   AR parameters do not satisfy stability condition.\n' if kind == 'ar' else
               '   MA parameters do not satisfy invertibility condition.\n')
    return ev, mod


def _companion(c):
    p = len(c)
    M = np.zeros((p, p))
    if p:
        M[0, :] = c
        if p > 1:
            M[np.arange(1, p), np.arange(p - 1)] = 1.0
    return M


def _estat_ts(ip, est, sub, pp):
    m = est['tsmodel']
    if not sub or not 'aroots'.startswith(sub) or len(sub) < 2:
        raise StataError(f'estat {sub} not valid', 321)
    if m['kind'] == 'arch' and not m['cond']:
        raise StataError(f'estat {sub} not valid', 321)
    kx = m['kx']
    th = m['th']
    blocks = m['blocks']
    if not blocks:
        raise StataError('the model does not contain AR or MA terms', 198)
    thx = th if m['kind'] == 'arima' else np.concatenate([th[:-1], [1.0]])
    B1 = thx[None, :]
    pos = kx
    arp = np.ones((1, 1))
    map_ = np.ones((1, 1))
    for s, arl, mal in blocks:
        if arl:
            poly = np.zeros((1, s * max(arl) + 1))
            poly[:, 0] = 1
            for j, L in enumerate(arl):
                poly[:, s * L] = -B1[:, pos + j]
            pos += len(arl)
            arp = _pmul(arp, poly)
        if mal:
            poly = np.zeros((1, s * max(mal) + 1))
            poly[:, 0] = 1
            for j, L in enumerate(mal):
                poly[:, s * L] = B1[:, pos + j]
            pos += len(mal)
            map_ = _pmul(map_, poly)
    rmat = {}
    if arp.shape[1] > 1:
        A = _companion(-arp[0, 1:])
        ev, mod = _aroots_table(ip, A, 'ar')
        cn = [f'c{i + 1}' for i in range(len(ev))]
        rmat.update({'Re_ar': E.Matrix(ev.real.reshape(1, -1), ['r1'], cn),
                     'Im_ar': E.Matrix(ev.imag.reshape(1, -1), ['r1'], cn),
                     'Modulus_ar': E.Matrix(mod.reshape(1, -1), ['r1'], cn),
                     'ar': E.Matrix(A, [f'r{i + 1}' for i in range(len(A))], [f'c{i + 1}' for i in range(len(A))])})
    if map_.shape[1] > 1:
        A = _companion(-map_[0, 1:])
        ev, mod = _aroots_table(ip, A, 'ma')
        cn = [f'c{i + 1}' for i in range(len(ev))]
        rmat.update({'Re_ma': E.Matrix(ev.real.reshape(1, -1), ['r1'], cn),
                     'Im_ma': E.Matrix(ev.imag.reshape(1, -1), ['r1'], cn),
                     'Modulus_ma': E.Matrix(mod.reshape(1, -1), ['r1'], cn),
                     'ma': E.Matrix(A, [f'r{i + 1}' for i in range(len(A))], [f'c{i + 1}' for i in range(len(A))])})
    ip.set_r(matrices=rmat)
