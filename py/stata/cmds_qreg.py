"""Quantile and robust regression: qreg, bsqreg, sqreg, iqreg, rreg.

qreg follows qreg.ado / _qregwls.ado of Stata 19: one weighted-least-squares step gives the
starting order, then a Barrodale-Roberts simplex (steepest edge, exact line search) from the
basis of the k observations with the smallest WLS check losses. The VCE is the "fitted" method
(re-estimate at tau -/+ h, Hall-Sheather bandwidth by default) unless vce(, kernel/residual).
rreg follows rreg.ado (Cook's D screen, Huber then biweight IRLS, pseudo-value regression)."""
import math

import numpy as np
from scipy import stats as sps

from .design import coef_table, Col
from .errors import StataError
from .estim import prepare_linear, assemble, detect_omitted, full_bV, _predict_linear, _store_rhs
from .fmt import g_fmt, comma_int, fmt_num
from .interp import command, canon_coef
from .syntax import parse_command, split_top


# ================================================================ numerical core
def _check(r, q):
    return np.where(r >= 0, q * r, (q - 1) * r)


def _wls(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def _qreg_wls(y, X, q, w):
    """_qregwls with iterate(1): returns (check losses p, weighted sum of p)."""
    b = _wls(X, y, w)
    r = np.abs(y - X @ b)
    use = r > 1e-10 * np.abs(y)
    if use.any():
        y1 = y + r * (2 * q - 1)
        b = _wls(X[use], y1[use], w[use] / r[use])
    p = _check(y - X @ b, q)
    return p, float(np.sum(w * p))


def _initial_basis(X, order):
    k = X.shape[1]
    h = []
    for i in order:
        cand = h + [int(i)]
        if np.linalg.matrix_rank(X[cand]) == len(cand):
            h = cand
            if len(h) == k:
                return h
    raise StataError('matrix not of full rank', 459)


def _qreg_br(y, X, q, w, order, maxit=None):
    """Barrodale-Roberts simplex. Returns dict(b, objs (list of float or 'note'), basis, r, alt)."""
    n, k = X.shape
    h = _initial_basis(X, order)
    inb = np.zeros(n, bool)
    inb[h] = True
    scale = float(np.max(np.abs(y))) if n else 1.0
    tol = 1e-10 * max(scale, 1e-300)
    tolg = 1e-10 * float(np.sum(w))
    log = []
    alt = False
    maxit = maxit or max(1000, 50 * n)
    b = np.zeros(k)
    r = y.copy()
    conv = False
    for _ in range(maxit):
        B = np.linalg.inv(X[h])
        b = B @ y[h]
        r = y - X @ b
        r[h] = 0.0
        log.append(float(np.sum(w * _check(r, q))))
        Z = X @ B
        nb = ~inb
        pos = nb & (r > tol)
        neg = nb & (r < -tol)
        zer = nb & ~pos & ~neg
        a = np.where(pos, q, np.where(neg, q - 1, 0.0)) * w
        lin = -(a @ Z)
        if zer.any():
            Zz = Z[zer]
            wz = w[zer][:, None]
            zp = (wz * (q * np.maximum(-Zz, 0) + (1 - q) * np.maximum(Zz, 0))).sum(0)
            zm = (wz * (q * np.maximum(Zz, 0) + (1 - q) * np.maximum(-Zz, 0))).sum(0)
        else:
            zp = zm = 0.0
        wh = w[h]
        G = np.concatenate([wh * (1 - q) + lin + zp, wh * q - lin + zm])
        m = int(np.argmin(G))
        if G[m] >= -tolg:
            conv = True
            break
        j, s = (m, 1.0) if m < k else (m - k, -1.0)
        xd = s * Z[:, j]
        cand = nb & (np.abs(r) > tol) & (r * xd > 0)
        idx = np.nonzero(cand)[0]
        if idx.size == 0:
            raise StataError('convergence not achieved', 430)
        t = r[idx] / xd[idx]
        o = idx[np.argsort(t, kind='stable')]
        slope = G[m] + np.cumsum(w[o] * np.abs(xd[o]))
        hit = np.nonzero(slope >= -tolg)[0]
        if hit.size == 0:
            raise StataError('convergence not achieved', 430)
        kk = int(hit[0])
        if abs(slope[kk]) <= tolg and not alt:
            alt = True
            log.append('note')
        ent = int(o[kk])
        inb[h[j]] = False
        h[j] = ent
        inb[ent] = True
    return {'b': b, 'log': log, 'basis': list(h), 'r': r, 'conv': conv,
            'obj': float(np.sum(w * _check(r, q)))}


def qreg_fit(y, X, q, w=None):
    """Full qreg point estimate (WLS start + BR). Returns dict with b, log, order, wls_sum, ..."""
    n = len(y)
    w = np.ones(n) if w is None else np.asarray(w, float)
    p, wsum = _qreg_wls(y, X, q, w)
    order = np.lexsort((np.arange(n), p))
    res = _qreg_br(y, X, q, w, order)
    res['order'] = order
    res['wls_sum'] = wsum
    return res


def _raw_quantile(y, q, w):
    o = np.argsort(y, kind='stable')
    cw = np.cumsum(w[o])
    tgt = q * cw[-1]
    i = int(np.searchsorted(cw, tgt - 1e-9 * max(1.0, abs(tgt)), side='left'))
    qv = float(y[o][min(i, len(y) - 1)])
    return qv, float(np.sum(w * _check(y - qv, q)))


def _pctile(x, p):
    """Stata _pctile / summarize, detail percentile (no weights)."""
    xs = np.sort(np.asarray(x, float))
    n = len(xs)
    P = n * p / 100.0
    Pi = int(round(P))
    if abs(P - Pi) < 1e-12 * max(1.0, P) and 1 <= Pi < n:
        return float((xs[Pi - 1] + xs[Pi]) / 2)
    return float(xs[min(max(int(math.ceil(P)) - 1, 0), n - 1)])


def _bwidth(n, tau, method, alpha):
    it = sps.norm.ppf(tau)
    if method == 'hsheather':
        z = sps.norm.ppf(1 - alpha / 2)
        return n ** (-1 / 3) * z ** (2 / 3) * (1.5 * sps.norm.pdf(it) ** 2 / (2 * it ** 2 + 1)) ** (1 / 3)
    if method == 'bofinger':
        return n ** (-1 / 5) * ((4.5 * sps.norm.pdf(it) ** 4) / (2 * it ** 2 + 1) ** 2) ** (1 / 5)
    z = sps.norm.ppf(1 - alpha / 2)
    return z * math.sqrt(tau * (1 - tau) / n)


def _kernel(name, u):
    a = np.abs(u)
    if name == 'biweight':
        return (15 / 16) * (1 - u ** 2) ** 2 * (a < 1)
    if name == 'cosine':
        return (1 + np.cos(2 * np.pi * u)) * (a < 0.5)
    if name == 'epanechnikov':
        return (3 / 4) * (1 - 0.2 * u ** 2) / math.sqrt(5) * (a < math.sqrt(5))
    if name == 'epan2':
        return (3 / 4) * (1 - u ** 2) * (a < 1)
    if name == 'gaussian':
        return sps.norm.pdf(u)
    if name == 'parzen':
        return (4 / 3 - 8 * u ** 2 + 8 * a ** 3) * (a <= 0.5) + (8 / 3) * (1 - a) ** 3 * ((a > 0.5) & (a <= 1))
    if name == 'rectangle':
        return 0.5 * (a < 1)
    return (1 - a) * (a < 1)


_KERNELS = ['epanechnikov', 'epan2', 'biweight', 'cosine', 'gaussian', 'parzen', 'rectangle', 'triangle']


def _parse_qvce(s):
    """vce(iid|robust [, fitted residual kernel(k) hsheather bofinger chamberlain])."""
    vce, method, kernel, bw = '', '', '', 'hsheather'
    if s is None:
        return vce, 'fitted', kernel, bw
    main, _, sub = s.partition(',')
    for t in main.split():
        tl = t.lower()
        if tl == 'iid':
            vce = 'iid'
        elif tl.startswith('r') and 'robust'.startswith(tl):
            vce = 'robust'
        else:
            raise StataError(f'option vce({s}) is not allowed', 198)
    for t in split_top(sub):
        tl = t.lower()
        if tl.startswith('fit'):
            method = 'fitted'
        elif tl.startswith('res'):
            method = 'residual'
        elif tl.startswith('ker'):
            method = 'kernel'
            arg = tl[tl.find('(') + 1:-1].strip() if '(' in tl else ''
            kernel = 'epanechnikov'
            if arg:
                kernel = next((kn for kn in _KERNELS if kn.startswith(arg[:3]) and
                               (arg == 'epan2') == (kn == 'epan2')), None)
                if kernel is None:
                    raise StataError(f'invalid vce() specification; suboption kernel({arg}) is not allowed', 198)
        elif tl.startswith('bo'):
            bw = 'bofinger'
        elif tl.startswith('hs'):
            bw = 'hsheather'
        elif tl.startswith('ch'):
            bw = 'chamberlain'
        else:
            raise StataError(f'invalid vce() specification; suboption {t} is not allowed', 198)
    if vce == 'robust' and method == 'residual':
        raise StataError(f'option vce(robust, residual) is invalid', 184)
    return vce, method or 'fitted', kernel, bw


def _qreg_vce(y, X, q, w, wtype, fit, vce, method, kernel, bwm, level, N):
    """GetVCE of qreg.ado. Returns V (k x k), sparsity, bwidth, kband."""
    alpha = 1 - level / 100
    w2 = w * w if wtype == 'iweight' else w
    J = X.T @ (X * w2[:, None])
    kband = None
    s = H = None
    if method == 'fitted':
        h = _bwidth(N, q, bwm, alpha)
        tl, tu = q - h, q + h
        if tl <= 0 or tu >= 1:
            raise StataError('VCE computation failed; try a different bandwidth or bsqreg', 498)
        fl = _qreg_br(y, X, tl, w, fit['order'])
        fu = _qreg_br(y, X, tu, w, fit['order'])
        xl, xu = X @ fl['b'], X @ fu['b']
        if vce == 'iid':
            s = (np.sum(w * xu) / w.sum() - np.sum(w * xl) / w.sum()) / (2 * h)
        else:
            fi = xu - xl
            fi = np.where(fi > math.sqrt(np.finfo(float).eps), 2 * h / np.where(fi == 0, 1, fi), 0.0)
            H = np.linalg.pinv(X.T @ (X * (w * fi)[:, None]))
    elif method == 'residual':
        if wtype:
            raise StataError('vce(, residual) with weights not supported', 198)
        keep = np.ones(len(y), bool)
        keep[fit['basis']] = False
        Nr = int(keep.sum())
        h = _bwidth(Nr, q, bwm, alpha)
        tl, tu = q - h, q + h
        if tl < 0 or tu > 1:
            raise StataError('VCE computation failed; try a different bandwidth or bsqreg', 498)
        rr = fit['r'][keep]
        s = (_pctile(rr, 100 * tu) - _pctile(rr, 100 * tl)) / (2 * h)
        if s < np.finfo(float).eps:
            raise StataError('sparsity estimate is too small', 498)
    else:
        if wtype:
            raise StataError('vce(, kernel) with weights not supported', 198)
        r = fit['r']
        irq = _pctile(r, 75) - _pctile(r, 25)
        sd = float(np.std(r, ddof=1))
        h = _bwidth(N, q, bwm, alpha)
        kk = min(sd, irq / 1.34)
        if q - h <= 0 or q + h >= 1:
            raise StataError('VCE computation failed; try a different bandwidth or bsqreg', 498)
        kband = kk * (sps.norm.ppf(q + h) - sps.norm.ppf(q - h))
        kv = _kernel(kernel, r / kband)
        if vce == 'iid':
            s = kband / np.mean(kv)
        else:
            H = np.linalg.pinv(X.T @ (X * kv[:, None]) / kband)
    if vce == 'iid':
        V = q * (1 - q) * s ** 2 * np.linalg.pinv(J)
    else:
        V = q * (1 - q) * H @ J @ H
        s = np.nan
    return V, s, h, kband


# ================================================================ shared setup / printing
def _setup(ip, p, toks, allow_w=('fweight', 'iweight', 'pweight'), extra=None):
    d = ip.data
    if not toks:
        raise StataError('varlist required', 100)
    yv, y, cols, mask, w, wtype = prepare_linear(ip, p, d, toks[1:], toks[0], extra_mask=extra)
    if w is not None and wtype not in allow_w:
        raise StataError(f'{wtype}s not allowed', 101)
    if p.opts.has('noconstant', 4):
        raise StataError('option noconstant is not allowed', 198)
    Xall, names, info = assemble(cols, mask, cons=True)
    active = detect_omitted(Xall, info, cons=True)
    for c in info:
        if c.omitted and c.kind != 'cons':
            ip.txt(f'note: {canon_coef(c.name)} omitted because of collinearity.\n')
    n = int(mask.sum())
    if n == 0:
        raise StataError('no observations', 2000)
    ww = w[mask] if w is not None else np.ones(n)
    return d, yv, y[mask], cols, mask, Xall, info, active, ww, wtype


def _qlabel(q):
    return 'Median regression' if q == 0.5 else f'{g_fmt(q, 10)} Quantile regression'


def _prform(q):
    s = f'{q:4.2f}'
    return s[1:] if s.startswith('0') else s


def _level(p):
    lv = p.opts.get('level', 1)
    v = float(lv) if lv else 95.0
    return int(v) if v.is_integer() else v


def _parse_q(p, default=0.5):
    s = p.opts.get('quantile', 1)
    if not s:
        return default
    v = float(s)
    if v >= 1:
        v = v / 100
    if v <= 0 or v >= 1:
        raise StataError(f'quantile({s}) is out of range', 198)
    return v


def _dots(ip, reps, marks):
    ip.txt(f'\nBootstrap replications ({reps}): ')
    good = 0
    for m in marks:
        if m == 'x':
            ip.txt('x')
            continue
        good += 1
        ip.txt(f'{good}' if good % 10 == 0 else '.')
    ip.txt(' done\n')


def _bootstrap(ip, y, X, qs, reps, combine):
    """Resample rows; combine(list of b per quantile) -> vector. Returns (draws, marks)."""
    n, k = X.shape
    draws, marks = [], []
    tries = 0
    while len(draws) < reps:
        tries += 1
        if tries > 20 * reps + 100:
            raise StataError('insufficient observations to compute bootstrap standard errors', 2000)
        from .srng import stata_bsample_index
        idx = stata_bsample_index(ip.rng, n)
        cnt = np.bincount(idx, minlength=n).astype(float)
        keep = cnt > 0
        Xb, yb, wb = X[keep], y[keep], cnt[keep]
        if np.linalg.matrix_rank(Xb) < k:
            marks.append('x')
            continue
        try:
            bs = [qreg_fit(yb, Xb, q, wb)['b'] for q in qs]
        except (StataError, np.linalg.LinAlgError):
            marks.append('x')
            continue
        draws.append(combine(bs))
        marks.append('.')
    return np.array(draws), marks


def _boot_V(draws):
    D = draws - draws.mean(axis=0)
    return D.T @ D / (len(draws) - 1)


def _print_qlog(ip, fit):
    ip.txt('\nIteration 1:  WLS sum of weighted deviations = ')
    ip.res(f'{g_fmt(fit["wls_sum"], 10):>10}\n\n')
    i = 0
    for v in fit['log']:
        if v == 'note':
            ip.txt('note: alternate solutions exist.\n')
            continue
        i += 1
        ip.txt(f'Iteration {i}:{" " if i < 10 else ""} Sum of abs. weighted deviations = ')
        ip.res(f'{g_fmt(v, 10):>10}\n')


def _qheader(ip, title, N, rdev, qv, adev):
    ip.txt('\n' + f'{title:<52}' + 'Number of obs = ')
    ip.res(f'{comma_int(N):>10}\n')
    ip.txt('  Raw sum of deviations')
    ip.res(f'{g_fmt(rdev, 9):>9}')
    ip.txt(' (about ')
    ip.res(g_fmt(qv, 10))
    ip.txt(')\n')
    ip.txt('  Min sum of deviations')
    ip.res(f'{g_fmt(adev, 9):>9}')
    pad = 52 - 23 - 9
    ip.txt(' ' * pad + 'Pseudo R2     = ')
    ip.res(f'{1 - adev / rdev:>10.4f}\n\n')


def _base_est(cmd, info, active, bact, Vact, yv, mask, N, k, df_m):
    b, V = full_bV(len(info), active, bact, Vact)
    names = [c.name for c in info]
    return {'names': names, 'b': b, 'V': V, 'colinfo': info, 'df_r': N - k, 'depvar': yv, 'sample': mask,
            'cmd': cmd, 'stat': 't', 'nomargins': True}


def _lin_predict(est):
    def predict(ip_, kind, m_):
        if kind in (None, '', 'xb'):
            if not kind:
                ip_.txt('(option xb assumed; fitted values)\n')
            return _predict_linear(ip_, est, 'xb')
        if kind in ('residuals', 'resid', 'res', 'r', 'residual', 're', 'resi', 'resid'):
            return _predict_linear(ip_, est, 'residuals')
        raise StataError(f'option {kind} not allowed', 198)
    return predict


def _fit_n(w, wtype, n):
    return int(round(w.sum())) if wtype == 'fweight' else n


def _byable(fn):
    """by varlist: run the estimator once per group (results of the last group are kept)."""
    def wrapper(ip, cmd, rest, by):
        if by:
            from .cmds_stats import by_loop
            return by_loop(ip, by, lambda m: fn(ip, cmd, rest, None, m))
        return fn(ip, cmd, rest, None, None)
    wrapper.__name__ = fn.__name__
    return wrapper


# ================================================================ qreg
@command('qreg')
@_byable
def cmd_qreg(ip, cmd, rest, by, extra=None):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'qreg':
            return ip.est['replay'](ip)
        raise StataError('last estimates not found', 301)
    q = _parse_q(p)
    level = _level(p)
    d, yv, yy, cols, mask, Xall, info, active, w, wtype = _setup(ip, p, toks, extra=extra)
    vce, method, kernel, bwm = _parse_qvce(p.opts.get('vce'))
    if vce == 'iid' and wtype == 'pweight':
        raise StataError('option vce(iid) is not possible with pweighted data; pweights imply robust', 404)
    if not vce:
        vce = 'robust' if wtype == 'pweight' else 'iid'
    if wtype == 'pweight':
        wtype = 'iweight'
    X = Xall[:, active]
    n, k = X.shape
    if n <= 2:
        raise StataError('insufficient observations', 2001)
    fit = qreg_fit(yy, X, q, w)
    N = _fit_n(w, wtype, n)
    qv, rdev = _raw_quantile(yy, q, w)
    adev = fit['obj']
    Nv = N if wtype != 'iweight' else n
    Vact, sparsity, bw, kband = _qreg_vce(yy, X, q, w, wtype, fit, vce, method, kernel, bwm, level, Nv)
    df_m = sum(1 for j in active if info[j].kind != 'cons')
    est = _base_est('qreg', info, active, fit['b'], Vact, yv, mask, N, k, df_m)
    est['vce'] = vce
    est['scalars'] = {'N': N, 'df_m': df_m, 'df_r': N - k, 'q': q, 'q_v': qv, 'sum_adev': adev,
                      'sum_rdev': rdev, 'sum_w': float(w.sum()), 'f_r': 1 / sparsity if sparsity == sparsity else np.nan,
                      'sparsity': sparsity, 'bwidth': bw, 'r2_p': 1 - adev / rdev, 'convcode': 0, 'rank': k}
    est['macros'] = {'cmd': 'qreg', 'depvar': yv, 'vce': vce, 'bwmethod': bwm, 'denmethod': method,
                     'predict': 'qreg_p', 'properties': 'b V'}
    if vce != 'iid':
        est['macros']['vcetype'] = 'Robust'
    if method == 'kernel':
        est['macros']['kernel'] = kernel
        est['scalars']['kbwidth'] = kband
    if p.weight:
        est['macros']['wtype'] = p.weight[0]
        est['macros']['wexp'] = '= ' + p.weight[1]
    rob = 'Robust' if vce != 'iid' else None

    def replay(ip_, show_log=False):
        if show_log and not p.opts.has('nolog', 3):
            _print_qlog(ip_, fit)
        _qheader(ip_, _qlabel(q), N, rdev, qv, adev)
        coef_table(ip_, est, 't', robust=rob, level=level)
    est['replay'] = lambda ip_: replay(ip_, False)
    est['predict'] = _lin_predict(est)
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    replay(ip, True)


# ================================================================ bsqreg
def _reps(p, default=20):
    s = p.opts.get('reps', 1)
    r = int(float(s)) if s else default
    if r < 2:
        raise StataError(f'reps({r}) must be greater than 1', 198)
    return r


@command('bsqreg')
@_byable
def cmd_bsqreg(ip, cmd, rest, by, extra=None):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'bsqreg':
            return ip.est['replay'](ip)
        raise StataError('last estimates not found', 301)
    if p.weight:
        raise StataError('weights not allowed', 101)
    q = _parse_q(p)
    level = _level(p)
    reps = _reps(p)
    d, yv, yy, cols, mask, Xall, info, active, w, wtype = _setup(ip, p, toks, extra=extra)
    X = Xall[:, active]
    n, k = X.shape
    fit = qreg_fit(yy, X, q)
    qv, rdev = _raw_quantile(yy, q, w)
    adev = fit['obj']
    nodots = p.opts.has('nodots', 4)
    draws, marks = _bootstrap(ip, yy, X, [q], reps, lambda bs: bs[0])
    Vact = _boot_V(draws)
    df_m = sum(1 for j in active if info[j].kind != 'cons')
    est = _base_est('bsqreg', info, active, fit['b'], Vact, yv, mask, n, k, df_m)
    est['scalars'] = {'N': n, 'df_r': n - k, 'q': q, 'q_v': qv, 'sum_adev': adev, 'sum_rdev': rdev,
                      'reps': reps, 'r2_p': 1 - adev / rdev, 'convcode': 0, 'rank': k}
    est['macros'] = {'cmd': 'bsqreg', 'depvar': yv, 'predict': 'qreg_p'}
    title = ('Median regression' if q == 0.5 else f'{g_fmt(q, 10)} Quantile regression') + f', bootstrap({reps}) SEs'

    def replay(ip_):
        _qheader(ip_, title, n, rdev, qv, adev)
        coef_table(ip_, est, 't', level=level)
    est['replay'] = replay
    est['predict'] = _lin_predict(est)
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    if not (p.opts.has('nolog', 3) or p.opts.has('nodots', 4)):
        ip.txt('(fitting base model)\n')
        _dots(ip, reps, marks)
    replay(ip)


# ================================================================ sqreg / iqreg
def _parse_qlist(s, default):
    if not s:
        return list(default)
    out = []
    for t in s.replace(',', ' ').split():
        v = float(t)
        if v >= 1:
            v = v / 100
        if v <= 0 or v >= 1:
            raise StataError(f'quantiles({s}) invalid', 198)
        out.append(v)
    return out


def _eqnames(qs):
    pw = 10
    while True:
        pw *= 10
        if all(abs(q * pw - math.trunc(q * pw)) <= 1.2e-7 * max(abs(q * pw), 1) for q in qs) or pw > 1e8:
            break
    f = math.ceil(math.log10(pw))
    return ['q' + f'{math.trunc(q * pw):0{f}d}' for q in qs]


def _boot_label():
    return ' ' * 13 + 'Bootstrap'


@command('sqreg')
@_byable
def cmd_sqreg(ip, cmd, rest, by, extra=None):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'sqreg':
            return ip.est['replay'](ip)
        raise StataError('last estimates not found', 301)
    if p.weight:
        raise StataError('weights not allowed', 101)
    qs = _parse_qlist(p.opts.get('quantiles', 1), [0.5])
    level = _level(p)
    reps = _reps(p)
    d, yv, yy, cols, mask, Xall, info0, active, w, wtype = _setup(ip, p, toks, extra=extra)
    X = Xall[:, active]
    n, k = X.shape
    if n < 4:
        raise StataError('insufficient observations', 2001)
    eqn = _eqnames(qs)
    if len(set(eqn)) < len(eqn):
        raise StataError(f'only {len(set(eqn))} out of {len(qs)} quantiles are unique within a relative '
                         'precision of c(epsfloat)', 498)
    fits = [qreg_fit(yy, X, q) for q in qs]
    raws = [_raw_quantile(yy, q, w) for q in qs]
    draws, marks = _bootstrap(ip, yy, X, qs, reps, lambda bs: np.concatenate(bs))
    Vall = _boot_V(draws)
    K0 = len(info0)
    names, info = [], []
    for e in eqn:
        for c in info0:
            nc = Col(name=f'{e}:{c.name}', values=c.values, term=c.term, group=c.group, level=c.level,
                     kind=c.kind, vars=c.vars)
            nc.base, nc.omitted, nc.compact = c.base, c.omitted, c.compact
            info.append(nc)
            names.append(nc.name)
    bfull = np.zeros(len(names))
    Vfull = np.zeros((len(names), len(names)))
    pos = [a * K0 + j for a in range(len(qs)) for j in active]
    bfull[pos] = np.concatenate([f['b'] for f in fits])
    Vfull[np.ix_(pos, pos)] = Vall
    est = {'names': names, 'b': bfull, 'V': Vfull, 'colinfo': info, 'df_r': n - k, 'depvar': yv,
           'sample': mask, 'cmd': 'sqreg', 'stat': 't', 'nomargins': True,
           'scalars': {'N': n, 'df_r': n - k, 'reps': reps, 'n_q': len(qs), 'convcode': 0, 'rank': len(pos)},
           'macros': {'cmd': 'sqreg', 'depvar': yv, 'eqnames': ' '.join(eqn), 'vcetype': 'Bootstrap',
                      'predict': 'sqreg_p'}}
    for i, (f, (qv, rd)) in enumerate(zip(fits, raws), 1):
        est['scalars'][f'sumrdv{i}'] = rd
        est['scalars'][f'sumadv{i}'] = f['obj']
        est['scalars'][f'q{i}'] = qs[i - 1]
        est['scalars'][f'r2_p_q{i}'] = 1 - f['obj'] / rd

    def replay(ip_):
        ip_.txt('\n' + f'{"Simultaneous quantile regression":<52}' + 'Number of obs = ')
        ip_.res(f'{comma_int(n):>10}\n')
        for i, (f, (qv, rd)) in enumerate(zip(fits, raws)):
            if i == 0:
                ip_.txt('  bootstrap(')
                ip_.res(f'{reps}')
                ip_.txt(') SEs')
                ip_.txt(' ' * (52 - 17 - len(str(reps))))
            else:
                ip_.txt(' ' * 52)
            ip_.txt(f'{_prform(qs[i])} Pseudo R2 = ')
            ip_.res(f'{1 - f["obj"] / rd:>10.4f}\n')
        ip_.txt('\n')
        for a, e in enumerate(eqn):
            sl = list(range(a * K0, (a + 1) * K0))
            sub = {'names': [info0[i].name for i in range(K0)], 'b': bfull[sl], 'V': Vfull[np.ix_(sl, sl)],
                   'colinfo': [_rename(info[s], info0[i].name) for i, s in zip(range(K0), sl)],
                   'df_r': n - k, 'depvar': yv}
            coef_table(ip_, sub, 't', robust=_boot_label(), level=level, header=(a == 0),
                       footer=(a == len(eqn) - 1), eq_title=e)

    def predict(ip_, kind, m_):
        eq = 0
        sub = {**est, 'names': [info0[i].name for i in range(K0)], 'b': bfull[eq * K0:(eq + 1) * K0]}
        if kind in (None, '', 'xb'):
            return _predict_linear(ip_, sub, 'xb')
        if kind and kind.startswith('r'):
            return _predict_linear(ip_, sub, 'residuals')
        raise StataError(f'option {kind} not allowed', 198)

    def predict_multi(ip_, pp, typ, tk):
        from .models import _finish_predict
        eqo = pp.opts.get('equation', 2)
        eq = 0
        if eqo:
            e = eqo.strip().lstrip('#')
            if e in eqn:
                eq = eqn.index(e)
            else:
                try:
                    eq = int(e) - 1
                except ValueError:
                    raise StataError(f'equation {eqo} not found', 303)
        kinds = [x for x in pp.opts.names() if not 'equation'.startswith(x) or len(x) < 2]
        kind = kinds[0] if kinds else 'xb'
        if not kinds:
            ip_.txt('(option xb assumed; fitted values)\n')
        sub ={**est, 'names': [info0[i].name for i in range(K0)], 'b': bfull[eq * K0:(eq + 1) * K0]}
        if kind == 'xb':
            vals, lab = _predict_linear(ip_, sub, 'xb'), f'Linear prediction, {eqn[eq]}'
        elif kind.startswith('r'):
            vals, lab = _predict_linear(ip_, sub, 'residuals'), f'Residuals, {eqn[eq]}'
        else:
            raise StataError(f'option {kind} not allowed', 198)
        if eq == 0 and not eqo:
            lab = 'Linear prediction' if kind == 'xb' else 'Residuals'
        _finish_predict(ip_, pp, typ, tk, vals, lab)
    est['replay'] = replay
    est['predict'] = predict
    est['predict_multi'] = predict_multi
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    if not (p.opts.has('nolog', 3) or p.opts.has('nodots', 4)):
        ip.txt('(fitting base model)\n')
        _dots(ip, reps, marks)
    replay(ip)


def _rename(c, name):
    nc = Col(name=name, values=c.values, term=c.term, group=c.group, level=c.level, kind=c.kind, vars=c.vars)
    nc.base, nc.omitted, nc.compact = c.base, c.omitted, c.compact
    return nc


@command('iqreg')
@_byable
def cmd_iqreg(ip, cmd, rest, by, extra=None):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'iqreg':
            return ip.est['replay'](ip)
        raise StataError('last estimates not found', 301)
    if p.weight:
        raise StataError('weights not allowed', 101)
    qs = _parse_qlist(p.opts.get('quantiles', 1), [0.25, 0.75])
    if len(qs) != 2 or qs[0] >= qs[1]:
        raise StataError(f'quantiles({p.opts.get("quantiles", 1)}) invalid', 198)
    level = _level(p)
    reps = _reps(p)
    d, yv, yy, cols, mask, Xall, info, active, w, wtype = _setup(ip, p, toks, extra=extra)
    X = Xall[:, active]
    n, k = X.shape
    if n < 4:
        raise StataError('insufficient observations', 2001)
    f0, f1 = qreg_fit(yy, X, qs[0]), qreg_fit(yy, X, qs[1])
    (_, rd0), (_, rd1) = _raw_quantile(yy, qs[0], w), _raw_quantile(yy, qs[1], w)
    draws, marks = _bootstrap(ip, yy, X, qs, reps, lambda bs: bs[1] - bs[0])
    Vact = _boot_V(draws)
    df_m = sum(1 for j in active if info[j].kind != 'cons')
    est = _base_est('iqreg', info, active, f1['b'] - f0['b'], Vact, yv, mask, n, k, df_m)
    est['scalars'] = {'N': n, 'df_r': n - k, 'reps': reps, 'q0': qs[0], 'q1': qs[1],
                      'sumrdev0': rd1, 'sumrdev1': rd0, 'sumadev0': f1['obj'], 'sumadev1': f0['obj'],
                      'r2_p_q0': 1 - f0['obj'] / rd0, 'r2_p_q1': 1 - f1['obj'] / rd1, 'convcode': 0, 'rank': k}
    est['macros'] = {'cmd': 'iqreg', 'depvar': yv, 'vcetype': 'Bootstrap', 'predict': 'qreg_p'}

    def replay(ip_):
        title = f'{g_fmt(qs[1], 10)}-{g_fmt(qs[0], 10)} Interquantile regression'
        ip_.txt('\n' + f'{title:<52}' + 'Number of obs = ')
        ip_.res(f'{comma_int(n):>10}\n')
        ip_.txt('  bootstrap(')
        ip_.res(f'{reps}')
        ip_.txt(') SEs' + ' ' * (52 - 17 - len(str(reps))) + f'{_prform(qs[1])} Pseudo R2 = ')
        ip_.res(f'{1 - f1["obj"] / rd1:>10.4f}\n')
        ip_.txt(' ' * 52 + f'{_prform(qs[0])} Pseudo R2 = ')
        ip_.res(f'{1 - f0["obj"] / rd0:>10.4f}\n\n')
        coef_table(ip_, est, 't', robust=_boot_label(), level=level)
    est['replay'] = replay
    est['predict'] = _lin_predict(est)
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    if not (p.opts.has('nolog', 3) or p.opts.has('nodots', 4)):
        ip.txt('(fitting base model)\n')
        _dots(ip, reps, marks)
    replay(ip)


# ================================================================ rreg
def _wreg(X, y, w):
    """Weighted LS on observations with w > 0; returns b and residuals for all rows."""
    use = w > 0
    b = _wls(X[use], y[use], w[use])
    return b, y - X @ b, int(use.sum())


@command('rreg')
@_byable
def cmd_rreg(ip, cmd, rest, by, extra=None):
    p = parse_command(rest)
    toks = split_top(p.body)
    if not toks:
        if ip.est and ip.est.get('cmd') == 'rreg':
            return ip.est['replay'](ip)
        raise StataError('last estimates not found', 301)
    if p.weight:
        raise StataError('weights not allowed', 101)
    level = _level(p)
    tol = float(p.opts.get('tolerance', 2) or 0.01)
    tune0 = float(p.opts.get('tune', 2) or 7)
    iterate = int(float(p.opts.get('iterate', 2) or 1000))
    if tol <= 0:
        raise StataError('tolerance() must be positive', 198)
    if tune0 <= 0:
        raise StataError('tune() must be positive', 198)
    if iterate <= 0:
        raise StataError('iterate() must be positive', 198)
    genwt = p.opts.get('genwt', 1)
    d = ip.data
    if genwt:
        genwt = genwt.strip()
        if genwt in d.cols:
            raise StataError(f'variable {genwt} already defined', 110)
    tune = tune0 * 4.685 / 7
    d_, yv, yy, cols, mask0, Xall, info, active, w, wtype = _setup(ip, p, toks, extra=extra)
    X = Xall[:, active]
    n, k = X.shape
    # OLS and Cook's D
    XtXi = np.linalg.inv(X.T @ X)
    b0 = XtXi @ (X.T @ yy)
    e0 = yy - X @ b0
    hlev = np.einsum('ij,jk,ik->i', X, XtXi, X)
    s2 = float(e0 @ e0) / (n - k)
    with np.errstate(divide='ignore', invalid='ignore'):
        cook = e0 ** 2 * hlev / (k * s2 * (1 - hlev) ** 2)
    keep = ~(cook > 1) & ~(hlev >= 1 - 1e-12)
    X, yy = X[keep], yy[keep]
    idx_s = np.nonzero(mask0)[0][keep]
    mask = np.zeros(d.n, bool)
    mask[idx_s] = True
    n = len(yy)
    _, res, _ = _wreg(X, yy, np.ones(n))
    absdev = np.abs(res - np.median(res))
    weight = np.ones(n)
    log = []
    it = 1
    mx = 1.0
    nolog = p.opts.has('nolog', 3)
    while mx > 5 * tol and it <= iterate:
        oldw = weight
        m = np.median(absdev)
        ar = np.abs(res)
        weight = np.where(ar > 2 * m, 2 * m / np.where(ar == 0, 1, ar), 1.0)
        _, res, _ = _wreg(X, yy, weight)
        absdev = np.abs(res - np.median(res))
        mx = float(np.max(np.abs(weight - oldw)))
        log.append(('   Huber', it, mx))
        it += 1
    huber_warn = mx > 5 * tol
    mx = 1.0
    notyet = True
    scale = 1.0
    nw = n
    while (mx > tol and it <= iterate) or notyet:
        notyet = False
        oldw = weight
        scale = np.median(absdev) / 0.6745
        weight = np.maximum(1 - (res / (tune * scale)) ** 2, 0) ** 2
        if not np.any(weight != 0):
            raise StataError('all weights went to zero;', 2000)
        _, res, nw = _wreg(X, yy, weight)
        absdev = np.abs(res - np.median(res))
        mx = float(np.max(np.abs(weight - oldw)))
        log.append(('Biweight', it, mx))
        it += 1
    bi_warn = mx > tol
    u = res / scale
    psi_d = (1 - (1 / tune ** 2) * u ** 2) * (1 - (5 / tune ** 2) * u ** 2)
    psi_d[np.abs(u) > tune] = 0
    aa = float(np.mean(psi_d))
    lam = 1 + ((k - 1 + 1) / nw) * (1 - aa) / aa
    bw, _, _ = _wreg(X, yy, weight)
    ystar = X @ bw + (lam * scale / aa) * u * weight
    XtXi = np.linalg.inv(X.T @ X)
    bb = XtXi @ (X.T @ ystar)
    e = ystar - X @ bb
    df_r = n - k
    s2 = float(e @ e) / df_r
    Vact = s2 * XtXi
    cons = any(info[j].kind == 'cons' for j in active)
    slopes = [i for i, j in enumerate(active) if info[j].kind != 'cons']
    df_m = len(slopes)
    if cons:
        ybar = ystar.mean()
        mss = float(np.sum((X @ bb - ybar) ** 2))
    else:
        mss = float(np.sum((X @ bb) ** 2))
    F = (mss / df_m) / s2 if df_m > 0 else np.nan
    pF = sps.f.sf(F, df_m, df_r) if df_m > 0 else np.nan
    b, V = full_bV(len(info), active, bb, Vact)
    names = [c.name for c in info]
    est = {'names': names, 'b': b, 'V': V, 'colinfo': info, 'df_r': df_r, 'depvar': yv, 'sample': mask,
           'cmd': 'rreg', 'stat': 't',
           'scalars': {'N': n, 'df_m': df_m, 'df_r': df_r, 'F': F, 'rank': k, 'r2': np.nan},
           'macros': {'cmd': 'rreg', 'depvar': yv, 'title': 'Robust regression', 'genwt': genwt or '',
                      'predict': 'rreg_p', 'marginsok': 'XB default'}}
    est['scalars'].pop('r2')

    def replay(ip_, show_log=False):
        if show_log and not nolog:
            ip_.txt('\n')
            for lab, i, v in log:
                ip_.txt(f'{lab} iteration {i}:{" " if i < 10 else ""} Maximum difference in weights = ')
                ip_.res(f'{g_fmt(v, 10)}\n')
            if huber_warn:
                ip_.txt(f'Warning: Huber iterations did not converge in {iterate} iterations\n')
            if bi_warn:
                ip_.txt(f'\nWarning: Did not converge in {iterate} iterations\n')
        ip_.txt('\nRobust regression' + ' ' * 31 + 'Number of obs     = ')
        ip_.res(f'{comma_int(n):>10}\n')
        ip_.txt(' ' * 48 + f'F({df_m:>3},{df_r:>10}) = ')
        ip_.res(f'{fmt_num(F, "%10.2f").strip() if F == F else ".":>10}\n')
        ip_.txt(' ' * 48 + 'Prob > F          = ')
        ip_.res(f'{fmt_num(pF, "%10.4f").strip() if pF == pF else ".":>10}\n\n')
        coef_table(ip_, est, 't', level=level)
    est['replay'] = lambda ip_: replay(ip_, False)
    est['predict'] = _lin_predict(est)
    _store_rhs(est, toks[1:], cols, d)
    ip.set_estimation(est)
    if genwt:
        gv = np.full(d.n, np.nan)
        gv[idx_s] = weight
        d.add_var(genwt, gv, 'double')
        d.varlab[genwt] = 'Robust Regression Weight'
    replay(ip, True)
