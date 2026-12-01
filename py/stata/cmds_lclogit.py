"""Latent class conditional logit: lclogit2, lclogitml2, lclogitpr2, lclogitcov2, lclogitwtp2
(Hong Il Yoo's package, ado version HIY 1.3.0, followed step by step).

lclogit2 runs the EM algorithm of lclogit2.ado: the starting split of the decision makers into
classes uses runiform() draws (one per id) from Stata's 64-bit Mersenne Twister seeded with seed()
(or, without seed(), with the current `set seed` value), so the split, the EM log and the estimates
are those of Stata.  M-steps: weighted conditional logits (one per class) solved by Newton to full
precision; with fixed coefficients or constraints(), the joint M-step of lclogit2_clogit_gf0; with
membership(), the fractional multinomial logit of fmlogit for the class shares.
lclogitml2 maximises the latent class likelihood directly (Newton-Raphson with analytic gradient
and Hessian; Stata uses gf0 numerical derivatives, so the last digits of the log may differ).
"""
import math

import numpy as np

from . import expr as E
from .design import coef_table
from .errors import StataError
from .fmt import display_num, comma_int, num_to_macro
from .interp import command, COMMANDS
from .syntax import parse_command, split_top


# ====================================================================== Stata runiform() (mt64)
class _MT64:
    """MT19937-64, seeded as Stata's `set seed #` (init_genrand64); runiform() = genrand64_real3."""
    _A = 0xB5026F5AA96619E9
    _M = (1 << 64) - 1

    def __init__(self, seed):
        M = self._M
        mt = [0] * 312
        mt[0] = int(seed) & M
        for i in range(1, 312):
            mt[i] = (6364136223846793005 * (mt[i - 1] ^ (mt[i - 1] >> 62)) + i) & M
        self.mt, self.mti = mt, 312

    def _twist(self):
        mt, A = self.mt, self._A
        UM, LM = 0xFFFFFFFF80000000, 0x7FFFFFFF
        for i in range(312):
            x = (mt[i] & UM) | (mt[(i + 1) % 312] & LM)
            xA = x >> 1
            if x & 1:
                xA ^= A
            mt[i] = mt[(i + 156) % 312] ^ xA
        self.mti = 0

    def u64(self):
        if self.mti >= 312:
            self._twist()
        x = self.mt[self.mti]
        self.mti += 1
        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71D67FFFEDA60000
        x ^= (x << 37) & 0xFFF7EEE000000000
        x ^= x >> 43
        return x & self._M

    def runiform(self, n):
        return np.array([((self.u64() >> 12) + 0.5) * 2.0 ** -52 for _ in range(n)])


# ====================================================================== helpers
def _reldif(a, b):
    return abs(a - b) / (abs(b) + 1)


def _mreldif(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1))) if a.size else 0.0


def _vlist(d, s):
    return d.expand_varlist(s.split()) if s and s.strip() else []


def _int_opt(p, name, minlen, default):
    v = p.opts.get(name, minlen)
    if v is None or str(v).strip() == '':
        return default
    try:
        return int(float(v))
    except ValueError:
        raise StataError(f'option {name}() incorrectly specified', 198)


def _float_opt(p, name, minlen, default):
    v = p.opts.get(name, minlen)
    if v is None or str(v).strip() == '':
        return default
    try:
        return float(v)
    except ValueError:
        raise StataError(f'option {name}() incorrectly specified', 198)


def _groupcodes(x):
    """Codes 0..G-1 of the sorted distinct values of x (missing last, as one group)."""
    x = np.asarray(x, float)
    nanm = np.isnan(x)
    u = np.unique(x[~nanm])
    codes = np.searchsorted(u, np.where(nanm, 0, x))
    codes = np.where(nanm, len(u), codes)
    return codes, len(u) + (1 if nanm.any() else 0)


class _Data:
    """Estimation data sorted by id, group: segment starts of persons and choice sets."""

    def __init__(self, Y, Xr, Xf, Wp, idv, gv, rows):
        self.Y, self.Xr, self.Xf, self.rows = Y, Xr, Xf, rows
        n = len(Y)
        self.N = n
        newp = np.ones(n, bool)
        newp[1:] = idv[1:] != idv[:-1]
        newg = newp.copy()
        newg[1:] |= gv[1:] != gv[:-1]
        self.ps = np.flatnonzero(newp)
        self.gs = np.flatnonzero(newg)
        self.rp = np.cumsum(newp) - 1
        self.rg = np.cumsum(newg) - 1
        self.Np, self.G = len(self.ps), len(self.gs)
        self.gp = self.rp[self.gs]
        self.ny = np.add.reduceat(Y, self.gs)          # chosen alternatives per choice set
        self.nyr = self.ny[self.rg]
        self.W = Wp[self.ps] if Wp is not None else np.ones((self.Np, 1))
        self.K, self.F = Xr.shape[1], Xf.shape[1]

    def probs(self, V):
        """V (N, C) -> P (N, C), log P (N, C)."""
        m = np.maximum.reduceat(V, self.gs, axis=0)
        Ex = np.exp(V - m[self.rg])
        S = np.add.reduceat(Ex, self.gs, axis=0)
        lse = m + np.log(S)
        lp = V - lse[self.rg]
        return np.exp(lp), lp

    def lnps(self, lp):
        return np.add.reduceat(self.Y[:, None] * lp, self.ps, axis=0)


def _shares(W, gam, C):
    """gam: (C-1)*M1 vector -> shares (Np, C), base class C."""
    M1 = W.shape[1]
    Z = np.zeros((W.shape[0], C))
    if C > 1:
        Z[:, :C - 1] = W @ gam.reshape(C - 1, M1).T
    Z -= Z.max(axis=1, keepdims=True)
    S = np.exp(Z)
    return S / S.sum(axis=1, keepdims=True)


def _split_theta(th, C, K, M1, F):
    br = th[:C * K].reshape(C, K)
    gam = th[C * K:C * K + (C - 1) * M1]
    bf = th[C * K + (C - 1) * M1:C * K + (C - 1) * M1 + F]
    return br, gam, bf


def _utilities(D, br, bf):
    V = D.Xr @ br.T
    if D.F:
        V = V + (D.Xf @ bf)[:, None]
    return V


def _cpll(D, th, C):
    """Log likelihood, posterior class probabilities (Np, C), shares (Np, C)."""
    M1 = D.W.shape[1]
    br, gam, bf = _split_theta(th, C, D.K, M1, D.F)
    P, lp = D.probs(_utilities(D, br, bf))
    a = D.lnps(lp)
    Sh = _shares(D.W, gam, C)
    with np.errstate(divide='ignore'):
        la = np.log(Sh) + a
    m = la.max(axis=1, keepdims=True)
    L = np.exp(la - m)
    s = L.sum(axis=1, keepdims=True)
    ll = float(np.sum(m[:, 0] + np.log(s[:, 0])))
    return ll, L / s, Sh, P, lp


# ---------------------------------------------------------------- M-step objective (gf0 of the ado)
def _q_fun(D, CP, C):
    """Q(beta) = sum_n sum_c CP_nc ln ProbSeq_nc over [beta_1..beta_C, beta_fix]: (ll, g, H)."""
    K, F = D.K, D.F
    Z = np.hstack([D.Xr, D.Xf]) if F else D.Xr
    P_ = C * K + F

    def fun(b, todo=2):
        br = b[:C * K].reshape(C, K)
        bf = b[C * K:]
        P, lp = D.probs(_utilities(D, br, bf))
        w = CP[D.rp]                                    # (N, C)
        ll = float(np.sum(w * D.Y[:, None] * lp))
        if todo == 0:
            return ll
        g = np.zeros(P_)
        H = np.zeros((P_, P_))
        for c in range(C):
            R = w[:, c] * (D.Y - D.nyr * P[:, c])
            gc = Z.T @ R
            zbar = np.add.reduceat(P[:, c:c + 1] * Z, D.gs, axis=0)
            Zt = Z - zbar[D.rg]
            Hc = -(Zt * (w[:, c] * D.nyr * P[:, c])[:, None]).T @ Zt
            ix = list(range(c * K, (c + 1) * K)) + list(range(C * K, C * K + F))
            g[ix] += gc
            H[np.ix_(ix, ix)] += Hc
        return ll, g, H
    return fun


def _nr(fun, b0, T=None, a=None):
    """Stata's ml Newton-Raphson (mlstep.nr_maximize: same steps and stopping rules as clogit/ml),
    so that the M-steps stop where Stata's clogit stops.  Optional constraints b = a + T phi."""
    from .mlstep import nr_maximize
    b0 = np.asarray(b0, float)
    if T is None:
        def f2(b, todo):
            if todo == 0:
                v = fun(b, 0)
                return v if np.isfinite(v) else np.nan
            return fun(b, 2)
        return nr_maximize(f2, b0)['b']

    def fphi(ph, todo):
        b = a + T @ ph
        if todo == 0:
            v = fun(b, 0)
            return v if np.isfinite(v) else np.nan
        ll, g, H = fun(b, 2)
        return ll, T.T @ g, T.T @ H @ T
    ph = nr_maximize(fphi, T.T @ (b0 - a))['b']
    return a + T @ ph


def _wcl_fun(D, Z, w):
    """Weighted conditional logit log likelihood (row weights w): fun(b, todo) -> ll or (ll, g, H)."""
    Y, nyr, gs, rg = D.Y, D.nyr, D.gs, D.rg
    wy = w * Y
    wg = (w * nyr)[gs]                     # weight x number chosen, per choice set
    used = wy != 0

    def fun(b, todo=2):
        V = Z @ b
        with np.errstate(over='ignore'):
            Ex = np.exp(V)
        if not np.all(np.isfinite(Ex)):
            m = np.maximum.reduceat(V, gs)
            Ex = np.exp(V - m[rg])
            S = np.add.reduceat(Ex, gs)
            lse = m + np.log(S)
        else:
            S = np.add.reduceat(Ex, gs)
            lse = np.log(S)
        ll = float(wy[used] @ (V[used] - lse[rg[used]]))
        if todo == 0:
            return ll
        P = Ex / S[rg]
        a = w * nyr * P
        g = Z.T @ (wy - a)
        zbar = np.add.reduceat(P[:, None] * Z, gs, axis=0)
        H = -((Z * a[:, None]).T @ Z) + (zbar * wg[:, None]).T @ zbar
        return ll, g, (H + H.T) / 2
    return fun


def _clogit(D, w_person, cols_fix=True):
    """Weighted conditional logit (weights per person) on [Xr, Xf]: estimates."""
    F = D.F if cols_fix else 0
    Z = np.hstack([D.Xr, D.Xf]) if F else D.Xr
    w = w_person[D.rp]
    fun = _wcl_fun(D, Z, w)
    # clogit.ado: starting values are the slopes of -logit y x, iter(20)- on the same sample
    from .mlstep import nr_maximize
    sel = w > 0
    X = np.column_stack([Z[sel], np.ones(int(sel.sum()))])
    yl = D.Y[sel]
    wl = w[sel]

    def lf(b, todo):
        xb = X @ b
        with np.errstate(all='ignore'):
            lp1 = -np.logaddexp(0, -xb)
            lp0 = -np.logaddexp(0, xb)
        ll = float(np.sum(wl * (yl * lp1 + (1 - yl) * lp0)))
        if todo == 0:
            return ll if np.isfinite(ll) else np.nan
        pr = np.exp(lp1)
        return ll, X.T @ (wl * (yl - pr)), -(X * (wl * pr * (1 - pr))[:, None]).T @ X
    b0 = np.zeros(X.shape[1])
    pb = float(np.sum(wl * yl) / np.sum(wl)) if np.sum(wl) > 0 else 0.5
    if 0 < pb < 1:
        b0[-1] = math.log(pb / (1 - pb))
    try:
        bs = nr_maximize(lf, b0, maxiter=20)['b'][:-1]
        if not np.all(np.isfinite(bs)) or not np.isfinite(fun(bs, 0)):
            bs = np.zeros(Z.shape[1])
    except Exception:  # noqa: BLE001
        bs = np.zeros(Z.shape[1])
    return _nr(fun, bs)


def _fmlogit(D, CP, C, gam0=None):
    """Fractional multinomial logit of the posterior class probabilities on membership vars."""
    W = D.W
    M1 = W.shape[1]
    m = C - 1

    def fun(gm, todo=2):
        Sh = _shares(W, gm, C)
        with np.errstate(divide='ignore'):
            ll = float(np.sum(CP * np.log(np.maximum(Sh, 1e-300))))
        if todo == 0:
            return ll
        R = CP - Sh * CP.sum(axis=1, keepdims=True)
        g = (W.T @ R[:, :m]).T.reshape(-1)
        H = np.zeros((m * M1, m * M1))
        tot = CP.sum(axis=1)
        for a_ in range(m):
            for c_ in range(a_, m):
                wt = tot * Sh[:, a_] * ((1.0 if a_ == c_ else 0.0) - Sh[:, c_])
                blk = -(W.T @ (W * wt[:, None]))
                H[a_ * M1:(a_ + 1) * M1, c_ * M1:(c_ + 1) * M1] = blk
                H[c_ * M1:(c_ + 1) * M1, a_ * M1:(a_ + 1) * M1] = blk.T
        return ll, g, H
    return _nr(fun, np.zeros(m * M1) if gam0 is None else gam0)


# ---------------------------------------------------------------- full likelihood (lclogitml2)
def _ml_fun(D, C):
    K, F = D.K, D.F
    W = D.W
    M1 = W.shape[1]
    goff = C * K
    foff = C * K + (C - 1) * M1
    P_ = foff + F

    def fun(th, todo=2):
        ll, h, Sh, P, lp = _cpll(D, th, C)
        if todo == 0:
            return ll if np.isfinite(ll) else np.nan
        Dm = np.zeros((D.Np, C, P_))
        R = D.Y[:, None] - D.nyr[:, None] * P           # (N, C)
        H = np.zeros((P_, P_))
        Z = np.hstack([D.Xr, D.Xf]) if F else D.Xr
        for c in range(C):
            Gz = np.add.reduceat(R[:, c:c + 1] * Z, D.ps, axis=0)   # (Np, K+F)
            Dm[:, c, c * K:(c + 1) * K] = Gz[:, :K]
            if F:
                Dm[:, c, foff:] = Gz[:, K:]
            for dd in range(C - 1):
                Dm[:, c, goff + dd * M1:goff + (dd + 1) * M1] = ((1.0 if c == dd else 0.0) - Sh[:, dd])[:, None] * W
            # second derivative of ln ProbSeq_c, weighted by the posterior
            zbar = np.add.reduceat(P[:, c:c + 1] * Z, D.gs, axis=0)
            Zt = Z - zbar[D.rg]
            Hc = -(Zt * (h[D.rp, c] * D.nyr * P[:, c])[:, None]).T @ Zt
            ix = list(range(c * K, (c + 1) * K)) + list(range(foff, foff + F))
            H[np.ix_(ix, ix)] += Hc
        gn = np.einsum('nc,ncp->np', h, Dm)
        g = gn.sum(axis=0)
        A = (Dm * np.sqrt(h)[:, :, None]).reshape(-1, P_)
        H += A.T @ A - gn.T @ gn
        # second derivative of the share index: -(diag(pi) - pi pi') (x) W W'
        for a_ in range(C - 1):
            for c_ in range(a_, C - 1):
                wt = Sh[:, a_] * ((1.0 if a_ == c_ else 0.0) - Sh[:, c_])
                blk = -(W.T @ (W * wt[:, None]))
                sa = slice(goff + a_ * M1, goff + (a_ + 1) * M1)
                sc = slice(goff + c_ * M1, goff + (c_ + 1) * M1)
                H[sa, sc] += blk
                if a_ != c_:
                    H[sc, sa] += blk.T
        return ll, g, (H + H.T) / 2
    return fun


# ====================================================================== parsing / sample
def _parse(ip, cmd, rest, is_ml):
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    vs = d.expand_varlist(toks)
    if not vs:
        raise StataError('varlist required', 100)
    depvar, fix = vs[0], vs[1:]
    if not p.opts.has('group', 2):
        raise StataError('option group() required', 198)
    if not p.opts.has('nclasses', 3):
        raise StataError('option nclasses() required', 198)
    if not p.opts.has('rand', 4):
        raise StataError('option rand() required', 198)
    group = d.resolve(p.opts.get('group', 2).strip())
    C = _int_opt(p, 'nclasses', 3, 2)
    rand = _vlist(d, p.opts.get('rand', 4))
    idv = d.resolve(p.opts.get('id', 2).strip()) if p.opts.has('id', 2) else group
    memb = _vlist(d, p.opts.get('membership', 3)) if p.opts.has('membership', 3) else []
    seed = p.opts.get('seed', 4) if p.opts.has('seed', 4) else ''
    seed = (seed or '').strip()
    if C < 2:
        raise StataError(f'nclasses({C}) must be >=2.', 197)
    if seed:
        try:
            sv = float(seed)
        except ValueError:
            raise StataError('invalid numlist', 121)
        if sv < 0 or sv > 2147483647:
            raise StataError(f'seed({seed}) must be between 0 and 2^31-1 (2,147,483,647).', 197)
    for v in [group, idv] + fix + rand + memb:
        if d.isstr(v):
            raise StataError(f'variable {v} is not numeric.', 498)
    for v in fix + rand:
        if v == depvar:
            raise StataError(f'{depvar} cannot be specified as both dependent and independent variables.', 498)
    for v in fix:
        if v in rand:
            raise StataError(f'remove {v} from the main command line or rand():\nthe coefficient on {v} '
                             'cannot be both homogeneous and heterogeneous across classes.', 498)
    mask = ip.mark(p)
    for v in [depvar, group, idv] + fix + rand + memb:
        mask &= ~np.isnan(d.cols[v].astype(float))
    return p, dict(depvar=depvar, fix=fix, rand=rand, group=group, id=idv, memb=memb, C=C, seed=seed,
                   mask=mask)


def _build(ip, s):
    """Checks of the ado, clogit's sample (groups whose outcome varies) and the sorted data."""
    d = ip.data
    mask = s['mask'].copy()
    y = d.cols[s['depvar']].astype(float)
    idx = d.cols[s['id']].astype(float)
    gx = d.cols[s['group']].astype(float)
    if s['memb']:
        rows = np.flatnonzero(mask)
        o = rows[np.lexsort((rows, idx[rows]))]
        for v in s['memb']:
            x = d.cols[v].astype(float)[o]
            same = idx[o][1:] == idx[o][:-1]
            dif = (x[1:] - x[:-1])[same]
            if len(np.unique(dif)) > 1:
                raise StataError(f'remove {v} from membership():\nacross all observations with the same level '
                                 f'of {s["id"]}, a variable listed in membership() must remain constant.', 498)
    if np.any(mask & (y != 0) & (y != 1)):
        raise StataError(f'{s["depvar"]} is not a 0/1 variable which equals 1 for the chosen alternative.', 450)
    # clogit drops choice sets with no variation in the outcome
    rows = np.flatnonzero(mask)
    if rows.size:
        gc, G = _groupcodes(gx[rows])
        smin = np.full(G, np.inf)
        smax = np.full(G, -np.inf)
        np.minimum.at(smin, gc, y[rows])
        np.maximum.at(smax, gc, y[rows])
        bad = (smin == smax)[gc]
        mask[rows[bad]] = False
    if not mask.any():
        raise StataError('no observations', 2000)
    rows = np.flatnonzero(mask)
    o = rows[np.lexsort((rows, gx[rows], idx[rows]))]
    Y = y[o]
    Xr = np.column_stack([d.cols[v].astype(float)[o] for v in s['rand']])
    Xf = np.column_stack([d.cols[v].astype(float)[o] for v in s['fix']]) if s['fix'] else np.zeros((len(o), 0))
    Wp = None
    if s['memb']:
        Wp = np.column_stack([d.cols[v].astype(float)[o] for v in s['memb']] + [np.ones(len(o))])
    D = _Data(Y, Xr, Xf, Wp, idx[o], gx[o], o)
    s['mask'] = mask
    return D


def _seed_value(ip, s):
    if s['seed']:
        return int(float(s['seed']))
    try:
        return int(ip.seed)
    except (TypeError, ValueError):
        return 123456789


def _random_split(ip, s, D):
    """lclogit2.ado: one runiform() per id (all ids of the data, ascending), split at 1/C, 2/C ..."""
    d = ip.data
    idx = d.cols[s['id']].astype(float)
    codes, nid = _groupcodes(idx)
    u = _MT64(_seed_value(ip, s)).runiform(nid)
    # codes of the estimation persons in the full-data id order
    allu = np.unique(idx[~np.isnan(idx)])
    pid_vals = idx[D.rows[D.ps]]
    pos = np.searchsorted(allu, pid_vals)
    pr = u[pos]
    C = s['C']
    prop = float(num_to_macro(1.0 / C))
    cls = np.full(D.Np, -1)
    cls[pr <= prop] = 0
    for k in range(2, C + 1):
        cls[(pr > (k - 1) * prop) & (pr <= k * prop)] = k - 1
    return cls


def _start_clogits(D, cls, C, with_fix):
    """Starting values: clogit of each class's subsample; returns (C, K) and (C, F)."""
    K, F = D.K, D.F
    BR = np.zeros((C, K))
    BF = np.zeros((C, F))
    for c in range(C):
        w = (cls == c).astype(float)
        ok = w.sum() > 0
        if not ok:
            if not with_fix:
                raise StataError('no observations', 2000)
            w = np.ones(D.Np)
        b = _clogit(D, w, cols_fix=with_fix)
        BR[c] = b[:K]
        if with_fix and F:
            BF[c] = b[K:]
    return BR, BF


def _cns(ip, spec, names):
    from .cmds_dsge import _cns_matrix, _free_param
    R, r, _ = _cns_matrix(ip, spec, names)
    a, T = _free_param(R, r, len(names))
    return a, T, R.shape[0]


# ====================================================================== output
def _matlist(ip, rows, colnames, A, rowtitle, total_line, roweq=None):
    """matlist ..., format(%7.3f) rowtitle() border(top bottom) [lines(rowtotal)] noblank.
    roweq: equation name of the rows, printed on its own line (matrix CMB has "Coef of")."""
    C = len(colnames)
    w = 13 + 9 * C
    ip.txt('-' * w + '\n')
    ip.txt(f'{rowtitle:>12} |' + ''.join((' ' if j == 0 else '  ') + f'{cn:>7}' for j, cn in enumerate(colnames))
           + ' \n')
    ip.txt('-' * 13 + '+' + '-' * (9 * C - 1) + '\n')
    if roweq:
        ip.txt(f'{roweq:<12} |' + ' ' * (9 * C - 1) + '\n')
    for i, rn in enumerate(rows):
        if total_line and i == len(rows) - 1:
            ip.txt('-' * 13 + '+' + '-' * (9 * C - 1) + '\n')
        ip.txt(f'{rn[:12]:>12} |')
        for j in range(C):
            v = A[i, j]
            ip.res((' ' if j == 0 else '  ') + (f'{v:7.3f}' if np.isfinite(v) else f'{".":>7}'))
        ip.txt(' \n')
    ip.txt('-' * w + '\n')


def _blocks(C):
    return [list(range(k, min(C, k + 5))) for k in range(0, C, 5)]


def _replay_em(ip):
    e = ip.e
    C = int(e.scalars['nclasses'])
    B = e.matrices['B']
    Pm = e.matrices['P']
    rand = e.macros.get('indepvars_rand', '').split()
    fix = e.macros.get('indepvars_fix', '').split()
    memb = e.macros.get('indepvars_share', '').split()
    ip.txt('\nLatent class model with %d latent classes\n\n' % C)
    if memb:
        ip.txt('Choice model parameters and average classs shares\n')
    cols = [f'Class{c + 1}' for c in range(C)]
    if C > 20:
        ip.txt('Note: Results for models with more than 20 classes can be displayed using the matrices in '
               + ('e(B) and e(P)\n' if not fix else 'e(B), e(b_fix) and e(P)\n'))
    A = np.asarray(B.a, float).T
    rows = list(rand)
    if fix:
        bfix = np.asarray(e.matrices['b_fix'].a, float).reshape(-1)
        A = np.vstack([A, np.repeat(bfix[:, None], C, axis=1)])
        rows += fix
    A = np.vstack([A, np.asarray(Pm.a, float).reshape(1, -1)])
    rows.append('Class Share')
    for blk in _blocks(C):
        _matlist(ip, rows, [cols[c] for c in blk], A[:, blk], 'Variable', True)
    if memb:
        ip.txt(f'\nClass membership model parameters : Class{C} = Reference class\n')
        CM = np.asarray(e.matrices['CMB'].a, float).T
        for blk in _blocks(C):
            _matlist(ip, memb + ['_cons'], [cols[c] for c in blk], CM[:, blk], 'Variable', False, 'Coef of')
    ip.txt(f'\nNote: {e.macros.get("title", "")}\n')


def _replay_ml(ip, est, level=95):
    ip.txt('\nLatent class model with %d latent classes\n' % est['lcl']['C'])
    names = est['names']
    eqs = []
    for i, nm in enumerate(names):
        eq = nm.split(':', 1)[0]
        if not eqs or eqs[-1][0] != eq:
            eqs.append((eq, []))
        eqs[-1][1].append(i)
    b = np.asarray(est['b'], float)
    V = np.asarray(est['V'], float)
    level = int(level) if float(level) == int(level) else float(level)
    for k, (eq, ix) in enumerate(eqs):
        sub = {'names': [names[i].split(':', 1)[1] for i in ix], 'b': b[ix], 'V': V[np.ix_(ix, ix)],
               'colinfo': None, 'df_r': None, 'depvar': est['depvar']}
        coef_table(ip, sub, 'z', level=level, header=(k == 0), footer=(k == len(eqs) - 1), eq_title=eq[:12])


def _ordered(dct, keys):
    """Keys in the order ereturn list shows them (as Stata does), the rest after."""
    out = {k: dct[k] for k in keys if k in dct}
    out.update({k: v for k, v in dct.items() if k not in out})
    return out


_EM_MAC = ['seed', 'title', 'cmd', 'indepvars_fix', 'indepvars_share', 'indepvars_rand', 'depvar', 'id', 'group',
           'properties']
_ML_MAC = ['seed', 'title', 'cmd', 'indepvars_fix', 'indepvars_share', 'indepvars_rand', 'id', 'group',
           'deriv_useminbound', 'opt', 'predict', 'vce', 'user', 'ml_method', 'technique', 'which', 'depvar',
           'properties']
_MATS = ['CMB', 'PB', 'P', 'B', 'b_fix', 'b_share', 'b_rand', 'ilog', 'gradient']


def _names(s, C, memb_names):
    K = s['rand']
    names = [f'Class{c + 1}:{v}' for c in range(C) for v in K]
    names += [f'Share{c + 1}:{v}' for c in range(C - 1) for v in memb_names]
    names += [f'Fix:{v}' for v in s['fix']]
    return names


def _post_common(ip, s, D, th, C, cmdname):
    """B, P, PB, CMB and the parameter blocks (as both .ado files compute them)."""
    K, F = D.K, D.F
    M1 = D.W.shape[1]
    br, gam, bf = _split_theta(th, C, K, M1, F)
    memb_names = s['memb'] + ['_cons']
    Sh = _shares(D.W, gam, C)
    Pv = Sh.mean(axis=0)
    rand = s['rand']
    mats = {}
    mats['b_rand'] = E.Matrix(br.reshape(1, -1), ['y1'], [f'Class{c + 1}:{v}' for c in range(C) for v in rand])
    mats['b_share'] = E.Matrix(gam.reshape(1, -1), ['y1'],
                               [f'Share{c + 1}:{v}' for c in range(C - 1) for v in memb_names])
    if F:
        mats['b_fix'] = E.Matrix(bf.reshape(1, -1), ['y1'], [f'Fix:{v}' for v in s['fix']])
    mats['B'] = E.Matrix(br, [f'Class{c + 1}' for c in range(C)], [f'Coef of:{v}' for v in rand])
    mats['P'] = E.Matrix(Pv.reshape(-1, 1), [f'Class{c + 1}' for c in range(C)], ['Class Share'])
    mats['PB'] = E.Matrix((Pv @ br).reshape(1, -1), ['Coef'], [f'Mean of:{v}' for v in rand])
    CMB = np.zeros((C, M1))
    CMB[:C - 1] = gam.reshape(C - 1, M1)
    mats['CMB'] = E.Matrix(CMB, [f'Class{c + 1}' for c in range(C)], [f'Coef of:{v}' for v in memb_names])
    N_i = D.Np
    N_g = len(np.unique(ip.data.cols[s['group']].astype(float)[D.rows]))
    macros = {'group': s['group'], 'id': s['id'], 'depvar': s['depvar'], 'indepvars_rand': ' '.join(rand)}
    if s['memb']:
        macros['indepvars_share'] = ' '.join(s['memb'])
    if F:
        macros['indepvars_fix'] = ' '.join(s['fix'])
    macros['cmd'] = cmdname
    lcl = {'C': C, 'rand': rand, 'fix': s['fix'], 'memb': s['memb'], 'id': s['id'], 'group': s['group'],
           'depvar': s['depvar']}
    return mats, macros, N_i, N_g, lcl


# ====================================================================== lclogit2
@command('lclogit2')
def cmd_lclogit2(ip, cmd, rest, by):
    p0 = parse_command(rest)
    if not p0.body.strip():
        if ip.est is None or ip.e.macros.get('cmd') not in ('lclogit2', 'lclogitml2'):
            raise StataError('last estimates not found', 301)
        _replay_em(ip)
        return
    p, s = _parse(ip, cmd, rest, False)
    ltol = _float_opt(p, 'ltolerance', 4, 1e-6)
    tol = _float_opt(p, 'tolerance', 3, 0.0004)
    iterate = _int_opt(p, 'iterate', 4, 1000)
    tolcheck = p.opts.has('tolcheck', 4)
    if ltol < 0:
        raise StataError(f'ltolerance({num_to_macro(ltol)}) must be >= 0.', 197)
    if tol < 0:
        raise StataError(f'tolerance({num_to_macro(tol)}) must be >= 0.', 197)
    if iterate < 0:
        raise StataError(f'iterate({iterate}) must be >= 0.', 197)
    cspec = (p.opts.get('constraints', 5) or '').strip() if p.opts.has('constraints', 5) else ''
    D = _build(ip, s)
    C = s['C']
    K, F = D.K, D.F
    M1 = D.W.shape[1]
    memb = bool(s['memb'])
    joint = bool(F) or bool(cspec)
    cls = _random_split(ip, s, D)
    BR, BF = _start_clogits(D, cls, C, joint)
    bf = BF.mean(axis=0) if F else np.zeros(0)
    gam = np.full((C - 1) * M1, 0.01)
    a_c = T_c = None
    ncns = 0
    if cspec:
        pnames = [f'Class{c + 1}:{v}' for c in range(C) for v in s['rand']] + [f'Fix:{v}' for v in s['fix']]
        a_c, T_c, ncns = _cns(ip, cspec, pnames)
    th = np.concatenate([BR.reshape(-1), gam, bf])
    ll, CP, Sh, _, _ = _cpll(D, th, C)

    def show(i, v):
        ip.txt(f'Iteration {i}:  log likelihood = ')
        ip.res(display_num(v) + '\n')
    show(0, ll)
    i = 0
    hist = {}
    rank_pref = C * K + F - ncns
    while i < iterate:
        i += 1
        if not joint:
            for c in range(C):
                BR[c] = _nr(_wcl_fun(D, D.Xr, CP[D.rp, c]), BR[c])
        else:
            fun = _q_fun(D, CP, C)
            b0 = np.concatenate([BR.reshape(-1), bf])
            b = _nr(fun, b0, T_c, a_c)
            BR = b[:C * K].reshape(C, K)
            bf = b[C * K:]
        if not memb:
            S = CP.sum(axis=0) / CP.sum()
            gam = np.log(S[:C - 1] / S[C - 1])
        else:
            gam = _fmlogit(D, CP, C)
        th = np.concatenate([BR.reshape(-1), gam, bf])
        ll, CP, Sh, _, _ = _cpll(D, th, C)
        show(i, ll)
        hist[i] = (ll, th.copy())
        if i > 6:
            if _reldif(ll, hist[i - 5][0]) <= ltol:
                if not tolcheck:
                    break
                if _mreldif(th, hist[i - 5][1]) <= tol:
                    break
            hist.pop(i - 5, None)
    converged = 0 if i == iterate else 1
    if not converged:
        ip.txt('The maximum number of iterations has been reached.\n')
    mats, macros, N_i, N_g, lcl = _post_common(ip, s, D, th, C, 'lclogit2')
    names = _names(s, C, s['memb'] + ['_cons'])
    k = K * C + M1 * (C - 1) + F
    rank = (rank_pref + M1 * (C - 1)) if cspec else k
    sc = {'nclasses': C, 'N': D.N, 'N_i': N_i, 'N_g': N_g, 'll': ll, 'k': k, 'k_rand': K,
          'k_share': M1 - 1, 'k_fix': F, 'rank': rank, 'aic': -2 * ll + rank * 2,
          'caic': -2 * ll + rank * (math.log(N_i) + 1), 'bic': -2 * ll + rank * math.log(N_i),
          'converged': converged}
    macros['title'] = 'Model estimated via EM algorithm'
    macros['seed'] = s['seed'] if s['seed'] else str(_seed_value(ip, s))
    macros['properties'] = 'b'
    macros, mats = _ordered(macros, _EM_MAC), _ordered(mats, _MATS)
    est = {'names': names, 'b': th, 'V': np.zeros((len(th), len(th))), 'colinfo': None, 'df_r': None,
           'depvar': s['depvar'], 'sample': s['mask'], 'cmd': 'lclogit2', 'stat': 'z',
           'scalars': sc, 'macros': macros, 'matrices': mats, 'lcl': lcl, 'nomargins': True, 'predict': None}
    est['replay'] = lambda ip_: _replay_em(ip_)
    ip.set_estimation(est)
    ip.e.matrices.pop('V', None)
    _replay_em(ip)


# ====================================================================== lclogitml2
@command('lclogitml2')
def cmd_lclogitml2(ip, cmd, rest, by):
    from .mlstep import nr_maximize
    from .models import _print_log
    p0 = parse_command(rest)
    if not p0.body.strip():
        if ip.est is None or ip.e.macros.get('cmd') != 'lclogitml2':
            raise StataError('last estimates not found', 301)
        lev = _float_opt(p0, 'level', 1, float(ip.globals.get('S_level', 95) or 95))
        _replay_ml(ip, ip.est, lev)
        return
    p, s = _parse(ip, cmd, rest, True)
    level = _float_opt(p, 'level', 1, float(ip.globals.get('S_level', 95) or 95))
    iterate = _int_opt(p, 'iterate', 4, 300)
    nolog = p.opts.has('nolog', 3) or p.opts.has('nolog', 5)
    cspec = (p.opts.get('constraints', 5) or '').strip() if p.opts.has('constraints', 5) else ''
    frm = (p.opts.get('from', 2) or '').strip() if p.opts.has('from', 2) else ''
    if cspec and not frm:
        raise StataError('When constraints are specified it is compulsory to supply starting values using '
                         'the from option', 498)
    D = _build(ip, s)
    C = s['C']
    K, F = D.K, D.F
    M1 = D.W.shape[1]
    names = _names(s, C, s['memb'] + ['_cons'])
    P_ = len(names)
    if frm:
        mname, _, mopt = frm.partition(',')
        mname = mname.strip()
        if mname not in ip.matrices:
            raise StataError(f'matrix {mname} not found', 111)
        M = ip.matrices[mname]
        v = np.asarray(M.a, float).reshape(-1)
        cn = list(M.colnames)
        th0 = np.zeros(P_)
        if 'copy' in mopt:
            if len(v) != P_:
                raise StataError('initial vector: wrong number of elements', 503)
            th0 = v.copy()
        else:
            hit = 0
            for j, nm in enumerate(cn):
                if nm in names:
                    th0[names.index(nm)] = v[j]
                    hit += 1
            if hit == 0 and len(v) == P_:
                th0 = v.copy()
    else:
        cls = _random_split(ip, s, D)
        BR, BF = _start_clogits(D, cls, C, True)
        th0 = np.concatenate([BR.reshape(-1), np.full((C - 1) * M1, 0.01), BF.mean(axis=0) if F else []])
    fun = _ml_fun(D, C)
    ncns = 0
    if cspec:
        a_c, T_c, ncns = _cns(ip, cspec, names)
        ph0 = T_c.T @ (th0 - a_c)

        def fphi(ph, todo):
            th = a_c + T_c @ ph
            if todo == 0:
                return fun(th, 0)
            ll, g, H = fun(th, 2)
            return ll, T_c.T @ g, T_c.T @ H @ T_c
        res = nr_maximize(fphi, ph0, maxiter=iterate)
        th = a_c + T_c @ res['b']
        Hphi = res['H']
        from .mata import _invsym_np
        V = T_c @ _invsym_np(-Hphi) @ T_c.T
        ll, g, _ = fun(th, 2)
    else:
        res = nr_maximize(fun, th0, maxiter=iterate)
        th = res['b']
        from .mata import _invsym_np
        V = _invsym_np(-res['H'])
        ll, g = res['ll'], res['g']
    lls = [l for l, _ in res['log']]

    class _L(list):
        pass
    lg = _L(lls)
    lg.notes = [nt for _, nt in res['log']]
    if not nolog and not ip.quiet:
        _print_log(ip, lg, end=False)
    if not res['converged']:
        ip.txt('convergence not achieved\n')
    mats, macros, N_i, N_g, lcl = _post_common(ip, s, D, th, C, 'lclogitml2')
    rank = P_ - ncns
    ilog = np.full(20, np.nan)
    ilog[:min(20, len(lls))] = lls[:20]
    mats['ilog'] = E.Matrix(ilog.reshape(1, -1), ['r1'], [f'c{j + 1}' for j in range(20)])
    mats['gradient'] = E.Matrix(np.asarray(g, float).reshape(1, -1), ['r1'], names)
    sc = {'rank': rank, 'N': D.N, 'ic': len(lls) - 1, 'k': P_, 'k_eq': C + (C - 1) + (1 if F else 0),
          'k_dv': 1, 'converged': 1 if res['converged'] else 0, 'rc': 0, 'll': ll, 'k_eq_model': 0,
          'nclasses': C, 'N_i': N_i, 'N_g': N_g, 'k_rand': K, 'k_share': M1 - 1, 'k_fix': F,
          'aic': -2 * ll + rank * 2, 'bic': -2 * ll + rank * math.log(N_i),
          'caic': -2 * ll + rank * (math.log(N_i) + 1)}
    macros.update({'title': 'Model estimated via NR algorithm', 'deriv_useminbound': 'off', 'opt': 'moptimize',
                   'predict': 'ml_p', 'vce': 'oim', 'user': 'lclogitml2_gf0()', 'ml_method': 'gf0',
                   'technique': 'nr', 'which': 'max', 'properties': 'b V'})
    if s['seed'] and not frm:
        macros['seed'] = s['seed']
    macros, mats = _ordered(macros, _ML_MAC), _ordered(mats, _MATS)
    est = {'names': names, 'b': th, 'V': V, 'colinfo': None, 'df_r': None, 'depvar': s['depvar'],
           'sample': s['mask'], 'cmd': 'lclogitml2', 'stat': 'z', 'vce': 'oim', 'scalars': sc, 'macros': macros,
           'matrices': mats, 'lcl': lcl, 'nomargins': True, 'predict': None}
    est['replay'] = lambda ip_: _replay_ml(ip_, est, level)
    ip.set_estimation(est)
    _replay_ml(ip, est, level)


# ====================================================================== lclogitpr2
def _need_lcl(ip):
    if ip.est is None or ip.e.macros.get('cmd') not in ('lclogit2', 'lclogitml2') or 'lcl' not in ip.est:
        raise StataError('last estimates not found', 301)
    return ip.est['lcl']


def _predict_all(ip, mask):
    """Rows (sorted by id, group) of the prediction sample: shares, choice probs, posteriors."""
    L = _need_lcl(ip)
    d = ip.data
    C = L['C']
    rows = np.flatnonzero(mask)
    idx = d.cols[L['id']].astype(float)
    gx = d.cols[L['group']].astype(float)
    o = rows[np.lexsort((rows, gx[rows], idx[rows]))]
    Y = d.cols[L['depvar']].astype(float)[o]
    Xr = np.column_stack([d.cols[v].astype(float)[o] for v in L['rand']])
    Xf = np.column_stack([d.cols[v].astype(float)[o] for v in L['fix']]) if L['fix'] else np.zeros((len(o), 0))
    Wr = np.column_stack([d.cols[v].astype(float)[o] for v in L['memb']] + [np.ones(len(o))])
    D = _Data(Y, Xr, Xf, None, idx[o], gx[o], o)
    th = np.asarray(ip.e.matrices['b'].a, float).reshape(-1)
    M1 = Wr.shape[1]
    br, gam, bf = _split_theta(th, C, D.K, M1, D.F)
    V = _utilities(D, br, bf)
    with np.errstate(all='ignore'):
        Ex = np.exp(V)
        S = np.add.reduceat(Ex, D.gs, axis=0)
        P = Ex / S[D.rg]
        ShR = _shares(Wr, gam, C)                       # rowwise shares
        lps = np.add.reduceat(np.log(P) * Y[:, None], D.ps, axis=0)
        PS = np.exp(lps)
        Shp = ShR[D.ps]
        num = PS * Shp
        CPp = num / num.sum(axis=1, keepdims=True)
    return o, D, C, ShR, P, CPp[D.rp]


def _newvar(ip, name, vals_rows, o, typ, label):
    d = ip.data
    out = np.full(d.n, np.nan)
    out[o] = vals_rows
    d.add_var(name, out, typ)
    d.varlab[name] = label
    nm = int(np.isnan(d.cols[name]).sum())
    if nm and not ip.quiet:
        ip.txt(f'({comma_int(nm)} missing value{"s" if nm != 1 else ""} generated)\n')


@command('lclogitpr2')
def cmd_lclogitpr2(ip, cmd, rest, by):
    L = _need_lcl(ip)
    p = parse_command(rest)
    toks = p.body.split()
    typ = 'float'
    if toks and toks[0] in ('float', 'double', 'byte', 'int', 'long'):
        typ = toks.pop(0)
    if len(toks) != 1:
        raise StataError('invalid syntax' if toks else 'varlist required', 198 if toks else 100)
    stub = toks[0]
    C = L['C']
    has_cls = p.opts.has('class', 2)
    classes = [int(float(x)) for x in p.opts.get('class', 2).split()] if has_cls else list(range(1, C + 1))
    for c in classes:
        if c < 1 or c > C:
            raise StataError('class() invalid -- invalid numlist has elements outside of allowed range', 125)
    flags = [f for f in ('pr0', 'pr', 'up', 'cp') if p.opts.has(f, len(f))]
    if has_cls and 'pr0' in flags:
        raise StataError('class() and pr0 cannot be specified at the same time.', 184)
    if len(flags) > 1:
        raise StataError('only one of pr0, pr, up and cp can be specified at a time.', 184)
    kind = flags[0] if flags else 'pr'
    d = ip.data
    news = [] if kind == 'pr0' else [f'{stub}{c}' for c in classes]
    if kind not in ('up', 'cp'):
        news.append(stub)
    for nm in news:
        if d.has(nm):
            raise StataError(f'variable {nm} already defined', 110)
    mask = ip.mark(p)
    o, D, C, ShR, P, CP = _predict_all(ip, mask)
    if kind == 'up':
        M, lab = ShR, 'prior probability of being in class %d'
    elif kind == 'cp':
        M, lab = CP, 'posterior probability of being in class %d'
    else:
        M, lab = P, 'probability of choice if in class %d'
    if kind != 'pr0':
        for c in classes:
            _newvar(ip, f'{stub}{c}', M[:, c - 1], o, typ, lab % c)
    if kind not in ('up', 'cp'):
        _newvar(ip, stub, np.sum(P * ShR, axis=1), o, typ, 'probability of choice unconditional on class')


# ====================================================================== lclogitcov2
@command('lclogitcov2')
def cmd_lclogitcov2(ip, cmd, rest, by):
    from .cmds_core import _list_matrix
    L = _need_lcl(ip)
    p = parse_command(rest)
    d = ip.data
    vs = d.expand_varlist(p.body.split())
    rand = L['rand']
    if len(vs) > len(rand):
        raise StataError('too many variables specified', 103)
    if not vs or any(v not in rand for v in vs):
        raise StataError('some of specified variables do not have heterogeneous coefficients.', 197)
    vn = (p.opts.get('varname', 3) or 'var_').strip() if p.opts.has('varname', 3) else 'var_'
    cn = (p.opts.get('covname', 3) or 'cov_').strip() if p.opts.has('covname', 3) else 'cov_'
    nk = len(vs)
    for j in range(1, nk + 1):
        if d.has(f'{vn}{j}'):
            raise StataError(f'{vn}{j} already defined.', 110)
        for k in range(j + 1, nk + 1):
            if d.has(f'{cn}{j}{k}'):
                raise StataError(f'{cn}{j}{k}  already defined.', 110)
    mask = ip.mark(p)
    o, D, C, ShR, P, CP = _predict_all(ip, mask)
    b = ip.e.matrices['b']
    bv = np.asarray(b.a, float).reshape(-1)
    bn = list(b.colnames)
    Bc = np.array([[bv[bn.index(f'Class{c + 1}:{v}')] for v in vs] for c in range(C)])  # (C, nk)
    mean = ShR @ Bc                                       # (rows, nk)
    var = np.zeros((len(o), nk))
    cov = {}
    for j in range(nk):
        var[:, j] = np.sum(ShR * (Bc[None, :, j] - mean[:, j:j + 1]) ** 2, axis=1)
    for j in range(nk):
        for k in range(j + 1, nk):
            cov[(j, k)] = np.sum(ShR * (Bc[None, :, j] - mean[:, j:j + 1]) * (Bc[None, :, k] - mean[:, k:k + 1]),
                                 axis=1)
    # last observation of each id (sort id group, over all observations) that is in the sample
    idx = d.cols[L['id']].astype(float)
    gx = d.cols[L['group']].astype(float)
    allr = np.lexsort((np.arange(d.n), gx, idx))
    lastmask = np.zeros(d.n, bool)
    ida = idx[allr]
    lst = np.ones(d.n, bool)
    if d.n > 1:
        lst[:-1] = ~((ida[1:] == ida[:-1]) | (np.isnan(ida[1:]) & np.isnan(ida[:-1])))
    lastmask[allr[lst]] = True
    sel = lastmask[o]
    CB = np.zeros((nk, nk))
    for j in range(nk):
        CB[j, j] = float(np.mean(var[sel, j])) if sel.any() else np.nan
        for k in range(j + 1, nk):
            CB[j, k] = CB[k, j] = float(np.mean(cov[(j, k)][sel])) if sel.any() else np.nan
    keep = not p.opts.has('nokeep', 3)
    if keep:
        for j in range(nk):
            _newvar(ip, f'{vn}{j + 1}', var[:, j], o, 'double', f'variance of coef on {vs[j]}')
            for k in range(j + 1, nk):
                pass
        # Stata creates var_1..var_k first, then the covariances
        for j in range(nk):
            for k in range(j + 1, nk):
                _newvar(ip, f'{cn}{j + 1}{k + 1}', cov[(j, k)], o, 'double',
                        f'cov b/w coefs on {vs[j]} and {vs[k]}')
    M = E.Matrix(CB, list(vs), list(vs))
    ip.txt('\n     Implied variances and covariances of random coefficients\n')
    ip.txt(f'             averaged across {L["id"]} in the prediction sample.\n')
    _list_matrix(ip, 'CB', M, 'noheader')
    if p.opts.has('matrix', 3):
        ip.matrices[p.opts.get('matrix', 3).strip()] = E.Matrix(CB, list(vs), list(vs))


# ====================================================================== lclogitwtp2
@command('lclogitwtp2')
def cmd_lclogitwtp2(ip, cmd, rest, by):
    L = _need_lcl(ip)
    p = parse_command(rest)
    income = (p.opts.get('income', 6) or '').strip() if p.opts.has('income', 6) else ''
    cost = (p.opts.get('cost', 4) or '').strip() if p.opts.has('cost', 4) else ''
    nonlcom = p.opts.has('nonlcom', 5)
    known = {'income', 'cost', 'nonlcom'}
    other = [o_ for o_ in p.opts.names() if not any(k.startswith(o_) for k in known)]
    if not income and not cost:
        raise StataError('either income() or cost() must be specified.', 198)
    if income and cost:
        raise StataError('income() and cost() cannot be specified at the same time.', 184)
    if nonlcom and other:
        raise StataError('option nonlcom cannot be combined with nlcom options.', 184)
    d = ip.data
    money = d.resolve(income or cost)
    b = ip.e.matrices['b']
    bv = np.asarray(b.a, float).reshape(-1)
    bn = list(b.colnames)
    C = L['C']

    def B(nm):
        return bv[bn.index(nm)]
    mu_rand = f'Class1:{money}' in bn
    mu_fix = f'Fix:{money}' in bn
    if not mu_rand and not mu_fix:
        raise StataError(f'no estimated coefficient on variable {money}.', 197)
    cmdn = ip.e.macros.get('cmd')
    if cmdn == 'lclogit2' and nonlcom:
        ip.txt('NOTES: lclogit2 results are active. option nonlcom is irrelevant.\n')
    if cmdn == 'lclogit2' and other:
        ip.txt('NOTES: lclogit2 results are active. nlcom options (e.g. ' + ' '.join(other) + ') are irrelevant.\n')
    if mu_rand:
        # the ado keeps only the last class's sign check
        c = C
        x = B(f'Class{c}:{money}')
        bad = (x < 0) if income else (x > 0)
        if bad and income:
            ip.txt(f'NOTES: at least one coef. on {income} is negative. check if option income() is appropriate given your model.\n')
        if bad and cost:
            ip.txt(f'NOTES: at least one coef. on {cost} is positive. check if option cost() is appropriate given your model.\n')
    if mu_fix:
        x = B(f'Fix:{money}')
        bad = (x < 0) if income else (x > 0)
        if bad and income:
            ip.txt(f'NOTES: the coef. on {income} is negative. check if option income() is appropriate given your model.\n')
        if bad and cost:
            ip.txt(f'NOTES: the coef. on {cost} is positive. check if option cost() is appropriate given your model.\n')

    def mu(c):
        nm = f'Class{c}:{money}' if mu_rand else f'Fix:{money}'
        return (B(nm), f'_b[{nm}]') if income else (-B(nm), f'(-1 * _b[{nm}])')
    rand = [v for v in L['rand'] if v != money]
    fix = [v for v in L['fix'] if v != money]
    if not rand and not fix:
        raise StataError(f'{money} is the only independent variable in the model.', 197)
    rows = []
    colnames = []
    for c in range(1, C + 1):
        row = []
        m, _ = mu(c)
        for v in rand:
            row.append(B(f'Class{c}:{v}') / m)
        if mu_rand:
            for v in fix:
                row.append(B(f'Fix:{v}') / m)
        rows.append(row)
    colnames = [f'WTP:{v}' for v in rand] + ([f'WTP:{v}' for v in fix] if mu_rand else [])
    WR = np.array(rows) if colnames else np.zeros((C, 0))
    wfix = None
    if mu_fix and fix:
        m1, _ = mu(1)
        wfix = np.array([[B(f'Fix:{v}') / m1 for v in fix]])
    ip.txt('\nWillingness-to-pay (WTP) coefficients\n\n')
    disp = WR
    dnames = [x.split(':', 1)[1] for x in colnames]
    if wfix is not None:
        disp = np.hstack([WR, np.repeat(wfix, C, axis=0)])
        dnames = dnames + fix
    cols = [f'Class{c + 1}' for c in range(C)]
    if C > 20:
        ip.txt('Note: Results for models with more than 20 classes can be displayed using '
               + ('matrix r(WTP_rand).\n' if wfix is None else 'matrices r(WTP_rand) and r(WTP_fix).\n'))
    for blk in _blocks(C):
        _matlist(ip, dnames, [cols[c] for c in blk], disp.T[:, blk], 'WTP for', False)
    if cmdn == 'lclogitml2' and not nonlcom:
        items = []
        for c in range(1, C + 1):
            _, ms = mu(c)
            for v in rand:
                items.append(f'(C{c}_{v}: _b[Class{c}:{v}] / {ms})')
            if mu_rand:
                for v in fix:
                    items.append(f'(C{c}_{v}: _b[Fix:{v}] / {ms})')
        if mu_fix:
            _, ms1 = mu(1)
            for v in fix:
                items.append(f'(Fix_{v}: _b[Fix:{v}] / {ms1})')
        ip.txt('\nPlease wait: -nlcom- is calculating standard errors for the WTP coefficients.\n')
        line = ' '.join(items)
        if other:
            oth = rest[rest.find(',') + 1:] if ',' in rest else ''
            raw = ' '.join(tok for tok in split_top(oth)
                           if tok.strip() and not any(k.startswith(tok.split('(')[0].strip()) for k in known))
            line += ', ' + raw
        COMMANDS['nlcom'](ip, 'nlcom', line, None)
    mats = {'WTP_rand': E.Matrix(WR, cols, colnames if colnames else ['c1'])}
    if wfix is not None:
        mats['WTP_fix'] = E.Matrix(wfix, ['Fix'], [f'WTP:{v}' for v in fix])
    ip.set_r(matrices=mats)
