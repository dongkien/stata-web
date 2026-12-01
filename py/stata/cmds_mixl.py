"""cmds_mixl: mixed logit by maximum simulated likelihood (Arne Risa Hole's mixlogit 1.4.0)
with its postestimation commands mixlcov, mixlbeta and mixlpred.

The algorithm follows mixlogit.ado / mixlog_d1.ado line by line:
  * sample: if/in, nonmissing depvar, regressors, group, id, cluster; then the groups clogit
    keeps (at least one chosen and one unchosen alternative); exactly one chosen per group;
  * decision makers ("persons") are the values of id (or the groups when id() is not given),
    taken in sorted order; person n gets the Halton points 1+burn+nrep*(n-1), ..., of the
    sequences in the first krnd primes (mata halton()), transformed by invnormal();
  * starting values: the clogit estimates (ln() of the last ln(#) random coefficients) and 0.1
    for every standard deviation (or every Cholesky element with corr);
  * ml model d1: analytic gradient, Hessian by central differences of the gradient with steps
    (|b_i|+1e-4)*1e-4, as optimize()'s opt__eval_nr_d1, Newton-Raphson with ml's step rules
    (mlstep.nr_maximize); LR test against clogit (lf0). For speed, a Newton step whose
    analytic Hessian is negative definite uses that Hessian (equal to the numerical one to
    ~1e-8); "not concave" steps and the reported e(V) use the numerical Hessian, as Stata;
  * robust / cluster: the sandwich V*G'G*V*c built from the person-level scores, as the second
    `ml model d2 ..., iter(0)` call of mixlogit.ado does; the model test is then a Wald test of
    the Mean equation.
Everything is vectorised over observations x draws with numpy (no loop over persons)."""
import math
import os

import numpy as np
from scipy import special as spc
from scipy import stats as sps

from . import expr as E
from .errors import StataError
from .fmt import g_fmt, comma_int, abbrev
from .interp import command
from .syntax import parse_command, split_top, unquote

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71)


# ================================================================ draws
def _radical_inverse(idx, base):
    """Halton point of index idx (>= 1) in the given base (van der Corput radical inverse)."""
    idx = np.asarray(idx, dtype=np.int64).copy()
    x = np.zeros(idx.shape)
    f = 1.0 / base
    while idx.any():
        x += f * (idx % base)
        idx //= base
        f /= base
    return x


def _draws(npers, krnd, nrep, burn):
    """ERR[n, j, r] = invnormal(halton(nrep, krnd, 1+burn+nrep*n)')[j, r] for persons n = 0..np-1."""
    if krnd > len(_PRIMES):
        raise StataError(f'maximum dimension is {len(_PRIMES)}', 3200)
    idx = 1 + burn + np.arange(npers * nrep, dtype=np.int64)
    out = np.empty((npers, krnd, nrep))
    for j in range(krnd):
        out[:, j, :] = spc.ndtri(_radical_inverse(idx, _PRIMES[j])).reshape(npers, nrep)
    return out


# ================================================================ data layout
class _Layout:
    """Observations sorted by (id, group); contiguous blocks of groups and persons."""

    def __init__(self, X, y, gvals, pvals):
        o = np.lexsort((gvals, pvals))          # sort id group (stable)
        self.order = o
        self.X = np.ascontiguousarray(X[o], dtype=float)
        self.y = None if y is None else y[o].astype(float)
        g = gvals[o]
        pv = pvals[o]
        newg = np.ones(len(g), dtype=bool)
        newg[1:] = (g[1:] != g[:-1]) | (pv[1:] != pv[:-1])
        self.gst = np.flatnonzero(newg)                       # first obs of each group
        self.go = np.cumsum(newg) - 1                         # group of each obs
        newp = np.ones(len(g), dtype=bool)
        newp[1:] = pv[1:] != pv[:-1]
        self.pst_obs = np.flatnonzero(newp)                   # first obs of each person
        self.po = np.cumsum(newp) - 1                         # person of each obs
        self.pst_grp = self.go[self.pst_obs]                  # first group of each person
        self.pid = pv[self.pst_obs]                           # id value of each person
        self.np = len(self.pst_obs)
        self.ng = len(self.gst)
        if self.y is not None:
            self.ch = np.flatnonzero(self.y != 0)               # chosen obs (one per group)
        # dense padded tensors (person, occasion, alternative): batched matrix products
        t_in = self.go - self.pst_grp[self.po]                # occasion within person
        j_in = np.arange(len(g)) - self.gst[self.go]          # alternative within group
        Tm = int(t_in.max()) + 1 if len(g) else 1
        Jm = int(j_in.max()) + 1 if len(g) else 1
        self.Tm, self.Jm = Tm, Jm
        flat = (self.po * Tm + t_in) * Jm + j_in
        self.flat = flat
        K = self.X.shape[1]
        Xp = np.zeros((self.np * Tm * Jm, K))
        Xp[flat] = self.X
        self.Xp = Xp.reshape(self.np, Tm * Jm, K)
        self.XpT = np.ascontiguousarray(self.Xp.transpose(0, 2, 1))
        valid = np.zeros(self.np * Tm * Jm, dtype=bool)
        valid[flat] = True
        # an occasion a person does not have: one dummy alternative with utility 0 and y = 1
        occ = np.zeros(self.np * Tm, dtype=bool)
        occ[self.po * Tm + t_in] = True
        dummy = np.flatnonzero(~occ) * Jm
        valid[dummy] = True
        self.bias = np.where(valid, 0.0, -np.inf).reshape(self.np, Tm, Jm, 1)
        self.anybias = not valid.all()
        if self.y is not None:
            yp = np.zeros(self.np * Tm * Jm)
            yp[flat] = self.y
            yp[dummy] = 1.0
            self.yp = yp.reshape(self.np, Tm, Jm, 1)
            # chosen alternative of each occasion (exactly one in estimation) and the sum of the
            # chosen rows of X per person (the y part of the score, the same for every draw)
            y2 = yp.reshape(self.np * Tm, Jm)
            self.single = bool(np.all(y2.sum(axis=1) == 1))
            self.chj = np.argmax(y2, axis=1)
            self.Xch = np.matmul(self.XpT, yp.reshape(self.np, Tm * Jm, 1))[:, :, 0]   # (np, K)


class _Mixl:
    def __init__(self, lay, kfix, krnd, krln, corr, nrep, burn, w=None):
        self.L = lay
        self.kfix, self.krnd, self.krln, self.corr = kfix, krnd, krln, corr
        self.nrep = nrep
        self.kall = kfix + krnd
        self.ncho = krnd * (krnd + 1) // 2
        self.npar = self.kall + (self.ncho if corr else krnd)
        self.ERR = _draws(lay.np, krnd, nrep, burn)
        self.w = np.ones(lay.np) if w is None else np.asarray(w, float)
        # vech order of the lower triangle (column by column): l11 l21 l31 l22 l32 l33
        self.tri = [(k, j) for j in range(krnd) for k in range(j, krnd)]
        self.tri_k = np.array([k for k, _ in self.tri], dtype=int)
        self.tri_j = np.array([j for _, j in self.tri], dtype=int)

    def _chol(self, th):
        K = self.krnd
        if self.corr:
            S = np.zeros((K, K))
            S[self.tri_k, self.tri_j] = th[self.kall:self.kall + self.ncho]
            return S
        return np.diag(th[self.kall:self.kall + K])

    def betas(self, th):
        """Random coefficients per person and draw: (np, krnd, R)."""
        th = np.asarray(th, float)
        S = self._chol(th)
        B = th[self.kfix:self.kall][None, :, None] + np.matmul(S, self.ERR)
        if self.krln:
            B[:, self.krnd - self.krln:, :] = np.exp(B[:, self.krnd - self.krln:, :])
        return B

    def utilities(self, th, B):
        """Utilities X*beta (np, Tm*Jm, R): fixed part once per row, random part per draw."""
        L = self.L
        kf = self.kfix
        V = np.matmul(L.Xp[:, :, kf:] if kf else L.Xp, B)
        if kf:
            V += (L.Xp[:, :, :kf] @ th[:kf])[:, :, None]
        return V

    def softmax(self, V):
        """Choice probabilities (np, Tm, Jm, R) from utilities (a new array)."""
        L = self.L
        V = V.reshape(L.np, L.Tm, L.Jm, self.nrep)
        if L.anybias:
            EV = V + L.bias
        else:
            EV = V.copy()
        # as mixlog_d1 (exp(XB)/colsum) when no exp() can overflow; otherwise shift by the max
        if not (EV.max() < 700.0):
            EV -= EV.max(axis=2, keepdims=True)
            np.exp(EV, out=EV)
            EV /= EV.sum(axis=2, keepdims=True)
            return EV
        np.exp(EV, out=EV)
        den = EV.sum(axis=2, keepdims=True)
        if not (den.min() > 1e-280):
            EV = V + L.bias if L.anybias else V.copy()
            EV -= EV.max(axis=2, keepdims=True)
            np.exp(EV, out=EV)
            den = EV.sum(axis=2, keepdims=True)
        EV /= den
        return EV

    def probs(self, th, B=None):
        """Choice probabilities (np, Tm, Jm, R) on the padded layout."""
        th = np.asarray(th, float)
        if B is None:
            B = self.betas(th)
        return self.softmax(self.utilities(th, B))

    def evaluate(self, th, grad=True, B=None, V=None):
        """ll, gradient (sum over persons), person scores G (np x npar)."""
        L = self.L
        th = np.asarray(th, float)
        if B is None:
            B = self.betas(th)
        EV = self.softmax(self.utilities(th, B) if V is None else V)
        if L.single:
            Pch = EV.reshape(L.np * L.Tm, L.Jm, self.nrep)[np.arange(L.np * L.Tm), L.chj]
            Pch = Pch.reshape(L.np, L.Tm, self.nrep)
        else:
            Pch = (EV * L.yp).sum(axis=2)                          # (np, Tm, R)
        R = np.prod(Pch, axis=1)                                   # (np, R)
        sR = R.sum(axis=1)
        Pn = sR / self.nrep
        with np.errstate(divide='ignore', invalid='ignore'):
            ll = float(np.sum(self.w * np.log(Pn)))
        if not np.isfinite(ll):
            return np.nan, None, None
        if not grad:
            return ll, None, None
        # sum over a person's rows of (y - P) * x: the y part does not depend on the draw
        S = L.Xch[:, :, None] - np.matmul(L.XpT, EV.reshape(L.np, L.Tm * L.Jm, self.nrep))
        kf, kr = self.kfix, self.krnd
        Sr = S[:, kf:, :]
        if self.krln:
            Sr = Sr.copy()
            Sr[:, kr - self.krln:, :] *= B[:, kr - self.krln:, :]
        Gm = np.empty((L.np, self.kall))
        if kf:
            Gm[:, :kf] = np.einsum('nr,nkr->nk', R, S[:, :kf, :])
        RS = R[:, None, :] * Sr                                    # (np, kr, R)
        Gm[:, kf:] = RS.sum(axis=2)
        if self.corr:
            A = np.matmul(RS, self.ERR.transpose(0, 2, 1))         # (np, k, j)
            Gs = A[:, self.tri_k, self.tri_j]
        else:
            Gs = np.einsum('njr,njr->nj', RS, self.ERR)
        G = np.concatenate([Gm, Gs], axis=1) / sR[:, None]
        g = self.w @ G
        return ll, g, G

    def _factors(self, B):
        """Column of X and draw-specific factor of each parameter: dV/dtheta_p = X[:, c_p] * F_p."""
        L = self.L
        kf, kr, kall = self.kfix, self.krnd, self.kall
        lnk = kr - self.krln
        cidx = list(range(kall))
        F = np.ones((L.np, self.npar, self.nrep))
        for j in range(kr):
            if j >= lnk:
                F[:, kf + j, :] = B[:, j, :]
        pairs = self.tri if self.corr else [(j, j) for j in range(kr)]
        for q, (k, j) in enumerate(pairs):
            cidx.append(kf + k)
            F[:, kall + q, :] = self.ERR[:, j, :] * (B[:, k, :] if k >= lnk else 1.0)
        return np.array(cidx), F, pairs

    def hessian_analytic(self, th):
        """Analytic Hessian of the simulated log likelihood (used for the Newton steps; the
        reported V comes from the numerical Hessian, as in Stata)."""
        L = self.L
        th = np.asarray(th, float)
        B = self.betas(th)
        EV = self.probs(th, B)
        nP, T, J, R = L.np, L.Tm, L.Jm, self.nrep
        if L.single:
            Pch = EV.reshape(nP * T, J, R)[np.arange(nP * T), L.chj].reshape(nP, T, R)
        else:
            Pch = (EV * L.yp).sum(axis=2)
        Rr = np.prod(Pch, axis=1)
        sR = Rr.sum(axis=1)
        if not np.all(sR > 0):
            return None
        om = Rr / sR[:, None]                                       # (np, R)
        EVf = EV.reshape(nP, T * J, R)
        S = L.Xch[:, :, None] - np.matmul(L.XpT, EVf)                # (np, K, R)
        cidx, F, pairs = self._factors(B)
        Mg = S[:, cidx, :] * F                                     # (np, npar, R)
        G = np.einsum('nr,npr->np', om, Mg)
        K = L.X.shape[1]
        if not hasattr(L, 'XX'):
            L.XX = (L.Xp[:, :, :, None] * L.Xp[:, :, None, :]).reshape(nP, T * J, K * K)
        A1 = np.matmul(EVf.transpose(0, 2, 1), L.XX).reshape(nP, R, K, K)
        xbar = np.matmul(EV.transpose(0, 1, 3, 2), L.Xp.reshape(nP, T, J, K))   # (np, T, R, K)
        xb = xbar.transpose(0, 2, 1, 3)                              # (np, R, T, K)
        A2 = np.matmul(xb.transpose(0, 1, 3, 2), xb)                 # (np, R, K, K)
        C = (A1 - A2)[:, :, cidx][:, :, :, cidx]                    # (np, R, p, q)
        W = om[:, None, :] * F
        Hn = np.matmul(om[:, None, :] * Mg, Mg.transpose(0, 2, 1))
        Hn -= np.einsum('npr,nqr,nrpq->npq', W, F, C)
        if self.krln:
            lnk = self.krnd - self.krln
            kf, kall = self.kfix, self.kall
            for k in range(lnk, self.krnd):
                ps = [(kf + k, None)] + [(kall + q, j) for q, (kk, j) in enumerate(pairs) if kk == k]
                base = om * S[:, kf + k, :] * B[:, k, :]                # (np, R)
                for p, jp in ps:
                    ap = 1.0 if jp is None else self.ERR[:, jp, :]
                    for q, jq in ps:
                        aq = 1.0 if jq is None else self.ERR[:, jq, :]
                        Hn[:, p, q] += np.sum(base * ap * aq, axis=1)
        Hn -= G[:, :, None] * G[:, None, :]
        H = np.einsum('n,npq->pq', self.w, Hn)
        return (H + H.T) / 2

    def hessian(self, th):
        """Numerical Hessian from the analytic gradient, as optimize()'s d1 evaluators:
        H[i,] = (g(b + h_i e_i) - g(b - h_i e_i)) / (2 h_i), h_i = (|b_i| + 1e-4) * 1e-4, then
        (H + H')/2. A change of one parameter moves one column of the coefficient matrix, so the
        utilities are updated by that column instead of being recomputed."""
        L = self.L
        th = np.asarray(th, float)
        k = len(th)
        H = np.empty((k, k))
        eps = 1e-4
        kf = self.kfix
        B0 = self.betas(th)
        V0 = self.utilities(th, B0)
        for i in range(k):
            if i < kf:
                col = i
            elif i < self.kall:
                col = i
            elif self.corr:
                col = kf + self.tri[i - self.kall][0]
            else:
                col = kf + (i - self.kall)
            h = (abs(th[i]) + eps) * eps
            gg = []
            for sgn in (1.0, -1.0):
                tp = th.copy()
                tp[i] = th[i] + sgn * h
                if i < kf:
                    Bp = B0
                    V = V0 + (tp[i] - th[i]) * L.Xp[:, :, col][:, :, None]
                else:
                    Bp = self.betas(tp)
                    j = col - kf
                    V = V0 + L.Xp[:, :, col][:, :, None] * (Bp[:, j, :] - B0[:, j, :])[:, None, :]
                _, gv, _ = self.evaluate(tp, B=Bp, V=V)
                gg.append(gv)
            if gg[0] is None or gg[1] is None:
                H[i, :] = np.nan
            else:
                H[i, :] = (gg[0] - gg[1]) / (2 * h)
        return (H + H.T) / 2


# ================================================================ clogit (starting values)
def _clogit(lay, w_obs, maxit=100):
    """Conditional logit by Newton-Raphson; returns b, ll, H."""
    X, y = lay.X, lay.y
    gst, go = lay.gst, lay.go
    k = X.shape[1]
    wg = w_obs[lay.gst]

    def fun(b):
        V = X @ b
        V = V - np.maximum.reduceat(V, gst)[go]
        EV = np.exp(V)
        den = np.add.reduceat(EV, gst)
        P = EV / den[go]
        ll = float(np.sum(wg * np.log(P[lay.ch])))
        Xb = np.add.reduceat(P[:, None] * X, gst, axis=0)      # (ng, k)
        Xd = X - Xb[go]
        g = (w_obs * (y - P)) @ X
        H = -(Xd * (w_obs * P)[:, None]).T @ Xd
        return ll, g, H
    b = np.zeros(k)
    ll, g, H = fun(b)
    for _ in range(maxit):
        step = np.linalg.solve(-H, g)
        t = 1.0
        while True:
            ll1, g1, H1 = fun(b + t * step)
            if ll1 >= ll - 1e-12 or t < 1e-10:
                break
            t /= 2
        b = b + t * step
        dl = ll1 - ll
        ll, g, H = ll1, g1, H1
        if abs(dl) < 1e-13 * (abs(ll) + 1) and np.max(np.abs(t * step)) < 1e-11:
            break
    return b, ll, H


# ================================================================ helpers
def _num(s, name, default):
    if s is None:
        return default
    try:
        return int(float(s))
    except ValueError:
        raise StataError(f'option {name}() incorrectly specified', 198)


def _varlist(d, s):
    if not s:
        return []
    return d.expand_varlist(split_top(s.replace(',', ' ')))


def _errw(ip, text):
    """Error text, broken at the line size with "> " continuations as Stata displays it."""
    try:
        lim = max(int(ip.wrap_width()), 20)
    except Exception:  # noqa: BLE001
        lim = 79
    out = []
    for line in text.split('\n'):
        while len(line) > lim:
            out.append(line[:lim])
            line = '> ' + line[lim:]
        out.append(line)
    ip.err('\n'.join(out))


def _invsym(A):
    from .mata import _invsym_np
    return _invsym_np(A)


def _sandwich(Vb, G, w, wtype, clust):
    if clust is not None:
        _, inv = np.unique(clust, return_inverse=True)
        nc = int(inv.max()) + 1
        S = np.zeros((nc, G.shape[1]))
        np.add.at(S, inv, w[:, None] * G)
        M = S.T @ S
        c = nc / (nc - 1)
    elif wtype in ('iweight', 'pweight'):
        n = G.shape[0]
        M = (G * (w ** 2)[:, None]).T @ G
        c = n / (n - 1)
    else:
        n = float(np.sum(w))
        M = (G * w[:, None]).T @ G
        c = n / (n - 1)
    # mixlogit returns invsym(c*V*M*V) as -H; ml's V is invsym() of that
    return _invsym(_invsym(c * (Vb @ M @ Vb)))


def _crit(level):
    return sps.norm.ppf(1 - (100 - level) / 200)


def _coef_row(ip, lab, b, se, crit):
    ip.txt(f'{abbrev(lab, 12) if not lab.startswith("/") else lab:>12} |')
    z = b / se if se > 0 else np.nan
    p = 2 * sps.norm.sf(abs(z)) if z == z else np.nan
    zs = f'{z:9.2f}' if z == z else f'{".":>9}'
    ps = f'{p:8.3f}' if p == p else f'{".":>8}'
    if se > 0:
        tail = f'{g_fmt(b - crit * se, 9):>13}{g_fmt(b + crit * se, 9):>12}'
    else:
        tail = f'{".":>13}{".":>12}'
    ses = g_fmt(se, 9) if se > 0 else '.'
    ip.res(f'{g_fmt(b, 9):>11}{ses:>11}{zs}{ps}{tail}\n')


def _level_of(ip, s):
    if s is None or s == '':
        try:
            return float(ip.globals.get('S_level', 95))
        except (TypeError, ValueError):
            return 95.0
    try:
        lv = float(s)
    except ValueError:
        raise StataError('level() must be a number', 198)
    if lv < 10 or lv > 99.99:
        raise StataError('level() must be between 10 and 99.99 inclusive', 198)
    return lv


def _lvl_txt(level):
    return f'{int(level)}' if float(level).is_integer() else f'{level:g}'


# ================================================================ display
def _replay(ip, est, level, note):
    sc, mc = est['scalars'], est['macros']
    corr = bool(sc.get('corr'))
    names, b, V = est['names'], np.asarray(est['b']), np.asarray(est['V'])
    se = np.sqrt(np.maximum(np.diag(V), 0))
    rob = mc.get('vcetype')
    word = 'Log likelihood'
    right = [('Number of obs', comma_int(int(sc['N']))),
             (f'{mc["chi2type"]} chi2({int(sc["df_m"])})', f'{sc["chi2"]:.2f}'),
             ('Prob > chi2', f'{sc["p"]:.4f}')]
    from .design import right_lines_compact
    right_lines_compact(ip, [mc['title'], '', f'{word} = {g_fmt(sc["ll"], 10)}'], right)
    ip.txt('\n')
    if mc.get('clustvar'):
        s = f'(Std. err. adjusted for {comma_int(int(sc["N_clust"]))} clusters in {mc["clustvar"]})'
        ip.txt(f'{s:>78}\n')
    crit = _crit(level)
    sep = '-' * 13 + '+' + '-' * 64 + '\n'
    ip.txt('-' * 78 + '\n')
    if rob:
        ip.txt(f'{"":>12} |{" " * (18 - len(rob) // 2)}{rob}\n')
    lab = 'Coefficient  std. err.' if rob else 'Coefficient  Std. err.'
    ip.txt(f'{abbrev(mc["depvar"], 12):>12} | {lab}      z    P>|z|     [{_lvl_txt(level)}% conf. interval]\n')
    ip.txt(sep)
    kall = int(sc['kfix'] + sc['krnd'])
    if not corr:
        ip.res(f'{"Mean":<12}')
        ip.txt(' |\n')
    for i in range(kall):
        _coef_row(ip, names[i].split(':', 1)[1], b[i], se[i], crit)
    ip.txt(sep)
    if not corr:
        ip.res(f'{"SD":<12}')
        ip.txt(' |\n')
    for i in range(kall, len(names)):
        eq, nm = names[i].split(':', 1)
        _coef_row(ip, ('/' + eq) if corr else nm, b[i], se[i], crit)
    ip.txt('-' * 78 + '\n')
    if note:
        ip.txt('The sign of the estimated standard deviations is irrelevant: interpret them as\n')
        ip.txt('being positive\n')


# ================================================================ mixlogit
def _sample(ip, p, d, yv, xs, gv, idv, extra):
    mask = ip.mark(p, d)
    for v in [yv] + xs + [gv] + ([idv] if idv else []) + extra:
        mask &= ~np.isnan(d.cols[v].astype(float))
    return mask


def _wvec(ip, p, d):
    if not p.weight:
        return None, None, None
    wt = p.weight[0]
    if wt == 'aweight':
        raise StataError('aweights not allowed', 101)
    w = np.asarray(E.eval_expr(p.weight[1], E.Ctx(ip, d)), dtype=float) * np.ones(d.n)
    return w, wt, p.weight[1]


@command('mixlogit')
def cmd_mixlogit(ip, cmd, rest, by):
    p = parse_command(rest)
    if not p.body.strip() and not p.if_exp and not p.in_range:
        est = ip.est
        if est is None or est.get('cmd') != 'mixlogit':
            raise StataError('last estimates not found', 301)
        lv = _level_of(ip, p.opts.get('level', 1))
        ip.txt('\n')
        _replay(ip, est, lv, not (p.opts.has('corr') and est['scalars'].get('corr')))
        return
    _estimate(ip, p)


_MIXL_OPTS = (('group', 2), ('rand', 4), ('id', 2), ('ln', 2), ('corr', 4), ('nrep', 4), ('burn', 4),
              ('robust', 1), ('cluster', 2), ('from', 2), ('level', 1), ('userdraws', 4), ('numerical', 3),
              ('trace', 2), ('gradient', 4), ('hessian', 4), ('showstep', 8), ('iterate', 4),
              ('tolerance', 3), ('ltolerance', 4), ('gtolerance', 4), ('nrtolerance', 5),
              ('constraints', 5), ('technique', 4), ('difficult', 3), ('coll', 4))


def _check_opts(o, allowed):
    """As -syntax-: an option that is not in the list is an error (mixlogit has no vce(), nolog)."""
    for n, a in o.items:
        ok = any(full.startswith(n) and len(n) >= mn for full, mn in allowed)
        if not ok:
            raise StataError(f'option {n}{"()" if a is not None else ""} not allowed', 198)


def _estimate(ip, p):
    d = ip.data
    o = p.opts
    _check_opts(o, _MIXL_OPTS)
    toks = split_top(p.body)
    allv = d.expand_varlist(toks)
    if not allv:
        raise StataError('varlist required', 100)
    yv, fixed = allv[0], allv[1:]
    gs = o.get('group', 2)
    if not gs:
        raise StataError('option group() required', 198)
    rs = o.get('rand', 4)
    if not rs:
        raise StataError('option rand() required', 198)
    gv = d.resolve(gs.strip())
    rand = _varlist(d, rs)
    idv = d.resolve(o.get('id').strip()) if o.get('id') else None
    ln = _num(o.get('ln'), 'ln', 0)
    corr = o.has('corr', 4)
    nrep = _num(o.get('nrep', 4), 'nrep', 50)
    burn = _num(o.get('burn', 4), 'burn', 15)
    robust = o.has('robust', 1)
    clv = o.get('cluster', 2)
    clv = d.resolve(clv.strip()) if clv else None
    level = _level_of(ip, o.get('level', 1))
    maxit = _num(o.get('iterate', 4), 'iterate', 16000)
    if o.has('technique', 4) and 'bhhh' in (o.get('technique', 4) or ''):
        _errw(ip, 'technique(bhhh) is not allowed.\n')
        raise StataError('', 498)
    if o.has('constraints', 5):
        if not o.has('from', 2):
            _errw(ip, 'When constraints are specified it is compulsory to supply starting values '
                      'using the from option\n')
            raise StataError('', 498)
        raise StataError('mixlogit: option constraints() is not supported in Stata Web', 198)
    if o.has('userdraws', 4):
        raise StataError('mixlogit: option userdraws is not supported in Stata Web', 198)
    for what, v in (('group', gv), ('id', idv), ('cluster', clv)):
        if v and d.isstr(v):
            _errw(ip, f'The {what} variable must be numeric\n')
            raise StataError('', 498)
    for a in fixed:
        if a in rand:
            _errw(ip, f'The variable {a} is specified to have both fixed and random coefficients\n')
            raise StataError('', 498)
    kfix, krnd = len(fixed), len(rand)
    if ln < 0 or ln > krnd:
        raise StataError('option ln() incorrectly specified', 198)
    rhs = fixed + rand
    w, wtype, wexp = _wvec(ip, p, d)
    if wtype == 'pweight' and not clv:
        robust = True
    mask = _sample(ip, p, d, yv, rhs, gv, idv, [clv] if clv else [])
    if w is not None:
        mask &= ~np.isnan(w)
    # --- clogit's sample: drop groups with all positive or all negative outcomes
    y = d.cols[yv].astype(float)
    g = d.cols[gv].astype(float)
    idx = np.flatnonzero(mask)
    ug, ginv = np.unique(g[idx], return_inverse=True)
    pos = np.bincount(ginv, weights=(y[idx] != 0).astype(float), minlength=len(ug))
    cnt = np.bincount(ginv, minlength=len(ug))
    keepg = (pos > 0) & (pos < cnt)
    mask[idx[~keepg[ginv]]] = False
    if w is not None and np.any(w[mask] < 0) and wtype != 'iweight':
        raise StataError('negative weights encountered', 402)
    if not mask.any():
        raise StataError('no observations', 2000)
    idx = np.flatnonzero(mask)
    N = len(idx)
    if wtype == 'fweight':
        N = int(round(float(np.sum(w[idx]))))
    X = np.column_stack([d.cols[v][idx].astype(float) for v in rhs])
    # collinearity (as _rmcoll)
    Xc = X - X.mean(axis=0)
    if np.linalg.matrix_rank(Xc) < X.shape[1]:
        _errw(ip, 'Some variables are collinear - check your model specification\n')
        raise StataError('', 498)
    yy = y[idx]
    gg = g[idx]
    # within-group variance
    order = np.argsort(gg, kind='stable')
    gso = gg[order]
    st = np.flatnonzero(np.r_[True, gso[1:] != gso[:-1]])
    for c, v in enumerate(rhs):
        xs = X[order, c]
        mx = np.maximum.reduceat(xs, st)
        mn = np.minimum.reduceat(xs, st)
        if np.all(mx == mn):
            _errw(ip, f'Variable {v} has no within-group variance\n')
            raise StataError('', 459)
    if not np.all((yy == 0) | (yy == 1)):
        _errw(ip, 'The dependent variable must be a 0-1 variable indicating which alternatives are chosen\n')
        raise StataError('', 450)
    if np.any(np.add.reduceat(yy[order], st) != 1):
        _errw(ip, 'At least one group has more than one chosen alternative\n')
        raise StataError('', 498)
    pv = d.cols[idv][idx].astype(float) if idv else gg
    if w is not None and idv:
        wi = w[idx]
        o2 = np.lexsort((wi, pv))
        if np.any((pv[o2][1:] == pv[o2][:-1]) & (wi[o2][1:] != wi[o2][:-1])):
            _errw(ip, 'Weights must be the same within decision-makers\n')
            raise StataError('', 498)
    lay = _Layout(X, yy, gg, pv)
    w_obs = np.ones(N) if w is None else w[idx][lay.order]
    wper = None if w is None else w_obs[lay.pst_obs]
    clust = None
    if clv:
        clust = d.cols[clv][idx].astype(float)[lay.order][lay.pst_obs]
        nclust = len(np.unique(d.cols[clv][idx].astype(float)))
    # --- clogit: starting values and the constant-only comparison ll
    bcl, llcl, _ = _clogit(lay, w_obs)
    kcl = kfix + krnd
    M = _Mixl(lay, kfix, krnd, ln, corr, nrep, burn, wper)
    names = [f'Mean:{v}' for v in rhs]
    if corr:
        names += [f'l{k + 1}{j + 1}:_cons' for k, j in M.tri]
    else:
        names += [f'SD:{v}' for v in rand]
    fr = o.get('from', 2)
    if fr:
        b0 = _from(ip, fr, names)
    else:
        b0 = bcl.copy()
        for i in range(ln):
            c = kcl - ln + i
            if b0[c] <= 0:
                _errw(ip, 'Variables specified to have log-normally distributed coefficients should have positive\n')
                _errw(ip, 'coefficients in the conditional logit model. Try multiplying the variable by -1.\n')
                raise StataError('', 498)
            b0[c] = math.log(b0[c])
        b0 = np.r_[b0, np.full(M.npar - kcl, 0.1)]

    def fun(b, todo):
        ll, gr, _ = M.evaluate(b, grad=todo > 0)
        if todo == 0:
            return ll
        if not np.isfinite(ll):
            return ll, np.zeros(len(b)), np.zeros((len(b), len(b)))
        # Newton steps with the analytic Hessian where it is negative definite (it agrees with
        # Stata's numerical Hessian to ~1e-8 and costs a fifth of its 2*k gradient evaluations);
        # where it is not, the modified (Marquardt) step is sensitive to such differences, so the
        # numerical Hessian of optimize()'s d1 method is used, as in Stata
        H = M.hessian_analytic(b)
        if H is not None:
            from .mata import _invsym_np, _check_concave
            if _check_concave(H, _invsym_np(-H)):
                return ll, gr, H
        return ll, gr, M.hessian(b)
    from .mlstep import nr_maximize
    res = nr_maximize(fun, b0, maxiter=maxit)
    b = res['b']
    ll = res['ll']
    # e(V) from the numerical Hessian of optimize()'s d1 method, as Stata reports it
    H = M.hessian(b) if np.isfinite(ll) else res['H']
    Vb = _invsym(-H)
    log = res['log']
    vcetype = None
    if robust or clv:
        _, _, Gp = M.evaluate(b)
        Vb = _sandwich(Vb, Gp, M.w, wtype, clust)
        vcetype = 'Robust'
    npar = len(b)
    kcl_ = kcl
    if vcetype:
        sel = list(range(kcl_))
        bs = b[sel]
        chi2 = float(bs @ _invsym(Vb[np.ix_(sel, sel)]) @ bs)
        df = kcl_
    else:
        chi2 = 2 * (ll - llcl)
        df = npar - kcl_
    # e() in the order Stata lists them (it differs between the LR and the robust run)
    # with robust/cluster e(converged) is that of mixlogit's second ml run (iter(0)): 1
    conv = 1 if (res['converged'] or vcetype) else 0
    rank = int(np.sum(np.diag(Vb) != 0)) if npar else 0
    pval = float(sps.chi2.sf(chi2, df)) if df > 0 else np.nan
    keq = 2 if not corr else 1 + M.ncho
    if vcetype:
        sc = {'rc': 0, 'll': ll, 'converged': conv, 'rank': rank, 'k': npar, 'k_eq': keq, 'k_dv': 0,
              'ic': 0, 'N': N, 'k_eq_model': 1, 'df_m': df, 'chi2': chi2, 'p': pval}
    else:
        sc = {'rc': 0, 'll': ll, 'converged': conv, 'rank': rank, 'df_m': df, 'll_0': llcl, 'chi2': chi2,
              'p': pval, 'k': npar, 'k_eq': keq, 'k_dv': 0, 'ic': max(len(log) - 1, 0), 'N': N,
              'k_eq_model': 1}
    if clv:
        sc['N_clust'] = nclust
    sc.update({'kfix': kfix, 'krnd': krnd, 'krln': ln, 'nrep': nrep, 'burn': burn,
               'corr': 1 if corr else 0})
    if corr:
        sc['k_aux'] = M.ncho
    sc['userdraws'] = 0
    mc = {'cmd': 'mixlogit'}
    if wtype:
        mc['wtype'] = wtype
        mc['wexp'] = '= ' + wexp.strip()
    if clv:
        mc['clustvar'] = clv
    if vcetype:
        mc['vcetype'] = vcetype
    if idv:
        mc['id'] = idv
    mc.update({'group': gv, 'depvar': yv, 'indepvars': ' '.join(rhs), 'title': 'Mixed logit model',
               'predict': 'ml_p'})
    if vcetype:
        mc.update({'chi2type': 'Wald', 'vce': 'oim', 'opt': 'ml', 'ml_method': 'd2', 'user': 'mixlog_d1'})
    else:
        mc.update({'vce': 'oim', 'opt': 'ml', 'ml_method': 'd1', 'user': 'mixlog_d1', 'chi2type': 'LR'})
    mc.update({'technique': 'nr', 'properties': 'b V'})
    ilog = np.zeros((1, 20))
    if not vcetype:
        lv = [l for l, _ in log][:20]
        ilog[0, :len(lv)] = lv
    est = {'names': names, 'b': b, 'V': Vb, 'colinfo': None, 'df_r': None, 'depvar': yv, 'sample': mask,
           'cmd': 'mixlogit', 'stat': 'z', 'vce': 'robust' if vcetype else 'oim', 'scalars': sc, 'macros': mc,
           'matrices': {'gradient': E.Matrix(np.asarray(res['g'], float).reshape(1, -1), ['r1'], names),
                        'ilog': E.Matrix(ilog, ['r1'], [f'c{i + 1}' for i in range(20)])}}
    est['replay'] = lambda ip_: (ip_.txt('\n'), _replay(ip_, est, level, True))
    est['predict'] = None
    est['nomargins'] = True
    ip.set_estimation(est)
    if not ip.quiet:
        from .models import _print_log, _LLog
        lls = _LLog(l for l, _ in log)
        lls.notes = [nt for _, nt in log]
        _print_log(ip, lls, end=res['converged'])
        if not res['converged']:
            ip.err('convergence not achieved\n')
            ip.txt('\n')
    else:
        if not res['converged']:
            ip.err('convergence not achieved\n')
        ip.txt('\n')
    _replay(ip, est, level, not corr)


def _from(ip, fr, names):
    fr = fr.strip()
    copy = False
    if ',' in fr:
        fr, opt = fr.split(',', 1)
        fr = fr.strip()
        copy = 'copy'.startswith(opt.strip()) and opt.strip() != ''
    m = None
    try:
        m = ip.get_matrix(fr)
    except Exception:
        m = None
    if m is None:
        try:
            vals = [float(t) for t in fr.split()]
            if len(vals) != len(names):
                raise StataError('from(): wrong number of values', 503)
            return np.array(vals)
        except ValueError:
            raise StataError(f'matrix {fr} not found', 111)
    v = np.asarray(m.a, float).reshape(-1)
    cn = list(m.colnames or [])
    b = np.zeros(len(names))
    if not copy and cn and any(c in names for c in cn):
        for c, x in zip(cn, v):
            if c in names:
                b[names.index(c)] = x
        return b
    if len(v) != len(names):
        raise StataError('from(): matrix has wrong number of columns', 503)
    return v.copy()


# ================================================================ postestimation helpers
def _need(ip):
    est = ip.est
    if est is None or est.get('cmd') not in ('mixlogit', 'mixlogitwtp'):
        raise StataError('last estimates not found', 301)
    return est


def _post_model(ip, est, mask, nrep, burn, need_y):
    d = ip.data
    mc, sc = est['macros'], est['scalars']
    rhs = mc['indepvars'].split()
    idx = np.flatnonzero(mask)
    X = np.column_stack([d.cols[v][idx].astype(float) for v in rhs])
    gg = d.cols[mc['group']][idx].astype(float)
    pv = d.cols[mc['id']][idx].astype(float) if mc.get('id') else gg
    y = d.cols[mc['depvar']][idx].astype(float) if need_y else None
    lay = _Layout(X, y, gg, pv)
    lay.idx = idx
    M = _Mixl.__new__(_Mixl)
    M.L = lay
    M.kfix, M.krnd, M.krln = int(sc['kfix']), int(sc['krnd']), int(sc['krln'])
    M.corr = bool(sc.get('corr'))
    M.nrep = nrep
    M.kall = M.kfix + M.krnd
    M.ncho = M.krnd * (M.krnd + 1) // 2
    M.ERR = _draws(lay.np, M.krnd, nrep, burn)
    M.w = np.ones(lay.np)
    M.tri = [(k, j) for j in range(M.krnd) for k in range(j, M.krnd)]
    M.tri_k = np.array([k for k, _ in M.tri], dtype=int)
    M.tri_j = np.array([j for _, j in M.tri], dtype=int)
    return M, lay


def _bfull(est):
    return np.asarray(est['b'], float)


# ================================================================ mixlpred
@command('mixlpred')
def cmd_mixlpred(ip, cmd, rest, by):
    est = _need(ip)
    p = parse_command(rest)
    d = ip.data
    toks = split_top(p.body)
    typ = 'double'
    if len(toks) == 2 and toks[0] in ('float', 'double'):
        toks = toks[1:]
    if len(toks) != 1:
        raise StataError('too many variables specified' if len(toks) > 1 else 'varlist required',
                         103 if len(toks) > 1 else 100)
    newv = toks[0]
    if d.has(newv):
        raise StataError(f'variable {newv} already defined', 110)
    _check_opts(p.opts, (('nrep', 4), ('burn', 4)))
    nrep = _num(p.opts.get('nrep', 4), 'nrep', 50)
    burn = _num(p.opts.get('burn', 4), 'burn', 15)
    mc = est['macros']
    mask = ip.mark(p, d)
    for v in mc['indepvars'].split() + [mc['group']] + ([mc['id']] if mc.get('id') else []):
        mask &= ~np.isnan(d.cols[v].astype(float))
    out = np.full(d.n, np.nan)
    if mask.any():
        M, lay = _post_model(ip, est, mask, nrep, burn, False)
        P = M.probs(_bfull(est)).mean(axis=3).reshape(-1)[lay.flat]
        out[lay.idx[lay.order]] = P
    d.add_var(newv, out, typ=typ)


# ================================================================ mixlbeta
@command('mixlbeta')
def cmd_mixlbeta(ip, cmd, rest, by):
    est = _need(ip)
    p = parse_command(rest)
    d = ip.data
    mc = est['macros']
    keepv = d.expand_varlist(split_top(p.body))
    if not keepv:
        raise StataError('varlist required', 100)
    _check_opts(p.opts, (('saving', 3), ('nrep', 4), ('burn', 4), ('replace', 7)))
    sv = p.opts.get('saving', 3)
    if not sv:
        raise StataError('option saving() required', 198)
    nrep = _num(p.opts.get('nrep', 4), 'nrep', 50)
    burn = _num(p.opts.get('burn', 4), 'burn', 15)
    replace = p.opts.has('replace', 7)
    rhs = mc['indepvars'].split()
    for v in keepv:
        if v not in rhs:
            raise StataError(f'variable {v} not found', 111)
    mask = ip.mark(p, d)
    for v in keepv + [mc['depvar']] + rhs + [mc['group']] + ([mc['id']] if mc.get('id') else []):
        mask &= ~np.isnan(d.cols[v].astype(float))
    # groups with no chosen alternative in the sample are dropped
    g = d.cols[mc['group']].astype(float)
    y = d.cols[mc['depvar']].astype(float)
    idx = np.flatnonzero(mask)
    if len(idx):
        ug, inv = np.unique(g[idx], return_inverse=True)
        cho = np.bincount(inv, weights=y[idx], minlength=len(ug))
        mask[idx[cho[inv] == 0]] = False
    if not mask.any():
        raise StataError('no observations', 2000)
    M, lay = _post_model(ip, est, mask, nrep, burn, True)
    b = _bfull(est)
    B = M.betas(b)
    EV = M.probs(b, B)
    # probability of the chosen alternative(s) per occasion, product over a person's occasions
    R = np.prod((EV * lay.yp).sum(axis=2), axis=1)
    sR = R.sum(axis=1)
    full = np.empty((lay.np, M.kall))
    if M.kfix:
        full[:, :M.kfix] = b[:M.kfix][None, :]
    full[:, M.kfix:] = np.einsum('nr,njr->nj', R, B) / sR[:, None]
    from .data import Data, write_dta
    nd = Data()
    nd.set_obs(lay.np)
    idname = mc.get('id') or mc['group']
    nd.add_var(idname, lay.pid, typ='double')
    for v in keepv:
        nd.add_var(v, full[:, rhs.index(v)], typ='double')
    fn = unquote(sv.strip())
    if ',' in fn:
        fn, so = fn.split(',', 1)
        fn = unquote(fn.strip())
        replace = replace or so.strip().startswith('replace')
    path = ip.path(fn, ext='.dta')
    shown = fn if os.path.splitext(fn)[1] else fn + '.dta'
    existed = os.path.exists(path)
    if existed and not replace:
        raise StataError(f'file {shown} already exists', 602)
    if replace and not existed:
        ip.txt(f'(file {shown} not found)\n')
    dd = os.path.dirname(path)
    if dd:
        os.makedirs(dd, exist_ok=True)
    write_dta(nd, path)
    _fix_varnames(path, nd.vars)
    ip.txt(f'file {shown} saved\n')


def _fix_varnames(path, names):
    """pandas' to_stata renames variables that are Mata reserved words (local -> _local); Stata
    itself accepts them. Put the intended names back into the <varnames> block (format 118)."""
    try:
        with open(path, 'rb') as fh:
            raw = bytearray(fh.read())
        a = raw.find(b'<varnames>')
        b = raw.find(b'</varnames>')
        if a < 0 or b < 0:
            return
        a += len(b'<varnames>')
        w = (b - a) // max(len(names), 1)
        if w * len(names) != b - a or w < 33:
            return
        changed = False
        for i, nm in enumerate(names):
            ent = bytes(raw[a + i * w:a + (i + 1) * w]).split(b'\0', 1)[0].decode('utf-8', 'replace')
            if ent != nm and len(nm.encode()) < w:
                raw[a + i * w:a + (i + 1) * w] = nm.encode().ljust(w, b'\0')
                changed = True
        if changed:
            with open(path, 'wb') as fh:
                fh.write(bytes(raw))
    except OSError:
        pass


# ================================================================ mixlcov
@command('mixlcov')
def cmd_mixlcov(ip, cmd, rest, by):
    est = _need(ip)
    p = parse_command(rest)
    o = p.opts
    _check_opts(o, (('sd', 2), ('post', 4), ('iter', 4)))
    sc, mc = est['scalars'], est['macros']
    if not sc.get('corr'):
        raise StataError('equation l11 not found', 303)
    krnd = int(sc['krnd'])
    kfix = int(sc['kfix'])
    items = []
    if not o.has('sd'):
        for i in range(1, krnd + 1):
            for j in range(i, krnd + 1):
                terms = [f'[l{j}{k}]_b[_cons]*[l{i}{k}]_b[_cons]' for k in range(1, i + 1)]
                items.append(f'(v{j}{i}: {" + ".join(terms)})')
    else:
        ind = mc['indepvars'].split()
        for i in range(1, krnd + 1):
            terms = [f'[l{i}{k}]_b[_cons]*[l{i}{k}]_b[_cons]' for k in range(1, i + 1)]
            items.append(f'({ind[i + kfix - 1]}: sqrt({" + ".join(terms)}))')
    _num(o.get('iter'), 'iter', 100)
    _nlcom_chol(ip, est, items, o.has('post'), _level_of(ip, o.get('level', 1)))


def _nlcom_chol(ip, est, items, post, level):
    """nlcom for the expressions mixlcov builds; [lij]_b[_cons] read from e(b) (delta method)."""
    import re
    names = est['names']
    b0 = np.asarray(est['b'], float)
    V0 = np.asarray(est['V'], float)
    parsed = []
    for it in items:
        m = re.match(r'^\((\w+):\s*(.*)\)$', it, re.S)
        parsed.append((m.group(1), m.group(2)))

    def ev(expr, b):
        def rep(mm):
            key = f'{mm.group(1)}:_cons'
            if key not in names:
                raise StataError(f'equation {mm.group(1)} not found', 303)
            return repr(float(b[names.index(key)]))
        py = re.sub(r'\[(\w+)\]_b\[_cons\]', rep, expr).replace('sqrt', 'math.sqrt')
        return float(eval(py, {'math': math}))
    vals, G = [], []
    for nm, ex in parsed:
        v = ev(ex, b0)
        g = np.zeros(len(b0))
        for j in range(len(b0)):
            if not names[j].endswith(':_cons'):
                continue
            h = 1e-5 * max(abs(b0[j]), 1e-2)
            bp, bm = b0.copy(), b0.copy()
            bp[j] += h
            bm[j] -= h
            g[j] = (ev(ex, bp) - ev(ex, bm)) / (2 * h)
        vals.append(v)
        G.append(g)
    G = np.array(G)
    V = G @ V0 @ G.T
    ip.txt('\n')
    lim = 79
    try:
        lim = max(int(ip.wrap_width()), 20)
    except Exception:
        pass
    for nm, ex in parsed:
        line = f'{abbrev(nm, 12):>12}: {ex}'
        out, col = [], 0
        for ch in line:
            if col >= lim:
                out.append('\n> ')
                col = 2
            out.append(ch)
            col += 1
        ip.txt(''.join(out) + '\n')
    ip.txt('\n')
    from .design import coef_table
    rn = [nm for nm, _ in parsed]
    res = {'names': rn, 'b': np.array(vals), 'V': V, 'colinfo': None, 'df_r': None,
           'depvar': est.get('depvar', '')}
    coef_table(ip, res, 'z', level=level)
    ip.set_r(matrices={'b': E.Matrix(np.array(vals).reshape(1, -1), ['r1'], rn),
                       'V': E.Matrix(V, rn, rn)})
    if post:
        new = dict(res)
        new.update({'cmd': 'nlcom', 'stat': 'z', 'sample': est.get('sample'), 'vce': 'delta',
                    'scalars': {'N': est.get('scalars', {}).get('N', np.nan)}, 'macros': {'cmd': 'nlcom'}})
        new['replay'] = lambda ip_: coef_table(ip_, new, 'z')
        ip.set_estimation(new)


# ================================================================ _b[x] after mixlogit
# Stata reads _b[x] (no equation) as the coefficient of x in the first equation ([Mean]x).
# The engine's Interp.match_coef matches only names without equation; this wrapper adds the
# first-equation rule for mixlogit results only (other estimators are left unchanged).
def _install_first_eq_rule():
    from .interp import Interp
    if getattr(Interp.match_coef, '_mixl_wrapped', False):
        return
    orig = Interp.match_coef

    def match_coef(self, name, est=None):
        r = orig(self, name, est)
        if r is not None:
            return r
        e = est or self.est
        if not e or e.get('cmd') != 'mixlogit':
            return None
        names = e['names']
        nm = name.strip()
        if ':' in nm or not names or ':' not in names[0]:
            return None
        eq1 = names[0].split(':', 1)[0]
        key = f'{eq1}:{nm}'
        if key in names:
            return key
        if self.data is not None:
            v = self.data.resolve(nm, required=False)
            if v and f'{eq1}:{v}' in names:
                return f'{eq1}:{v}'
        return None
    match_coef._mixl_wrapped = True
    Interp.match_coef = match_coef


_install_first_eq_rule()
