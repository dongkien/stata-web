"""Newton-Raphson maximisation with the step logic of Stata's optimize()/ml.

Shared by maximum-likelihood commands whose log must match Stata's ("Iteration k: Log likelihood
= ..."). The rules follow Stata's optimize_utilities.mata (same as mata optimize() in mata.py):
  * direction delta = g * invsym(-H); "concave" when invsym() dropped no column;
  * full step; if it improves, keep stepping forward by 1/8, 1/4, 1/2, ... of delta while the
    function improves; otherwise halve the step towards the old point (at most 60 times);
  * a Hessian that is not concave is made so by inflating its diagonal (m-marquardt), the step
    then scaled to a small relative change of the function;
  * convergence: (mreldif(b) <= ptol or reldif(ll) <= vtol) and g*invsym(-H)*g' < nrtol;
  * the log line of an iteration says "(not concave)" or, after 6 or more halvings, "(backed up)".
"""
import numpy as np


def nr_maximize(fun, b0, maxiter=300, ptol=1e-6, vtol=1e-7, nrtol=1e-5):
    """fun(b, todo): todo 0 -> ll; todo 2 -> (ll, g, H) with analytic derivatives.

    Returns dict(b, ll, g, H, log=[(ll, note), ...], converged, iterations)."""
    from .mata import _invsym_np, _check_concave
    p = np.array(b0, dtype=float)
    f, g, H = fun(p, 2)
    if not np.isfinite(f):
        return {'b': p, 'll': f, 'g': g, 'H': H, 'log': [(f, '  ')], 'converged': False, 'iterations': 0}
    log = []
    vals = [f]
    backup = 0
    converged = False

    def F(q):
        v = fun(q, 0)
        return v if np.isfinite(v) else np.nan

    it = 1
    while it <= maxiter:
        p0, v0 = p.copy(), f
        invH = _invsym_np(-H)
        concave = _check_concave(H, invH)
        log.append((v0, '  (not concave)' if not concave else ('  (backed up)' if backup >= 6 else '  ')))
        start = 1 / 8
        if concave:
            delta = g @ invH
        else:
            Hm = H.copy()
            adj = 1.1
            tr0 = float(np.trace(invH))
            while True:
                Hm = Hm - adj * np.diag(np.abs(np.diag(Hm)))
                invH = _invsym_np(-Hm)
                if _check_concave(Hm, invH) or adj > 1e30:
                    break
                adj *= 2
            tr = float(np.trace(invH))
            adj = tr0 / tr if tr else 0.0
            if adj > 0:
                invH = adj * invH
            delta = g @ invH
            if len(vals) <= 2:
                eps = 1e-2
            else:
                eps = min(1e-2, max(1e-8, 0.1 * (vals[-1] - vals[-2]) / abs(vals[-2]) if vals[-2] else 1e-8))
            gd = float(g @ delta)
            c = eps * abs(v0) / gd if gd else 2.0
            delta = (c if np.isfinite(c) else 2.0) * delta
            start = 1.0
        p = p0 + delta
        fv = F(p)
        if not (fv == fv) or fv < v0:
            iback = 1
            while iback <= 60 and (not (fv == fv) or fv < v0):
                p = (p + p0) / 2
                fv = F(p)
                iback += 1
            if iback > 60:
                p = p0.copy()
            backup = iback - 1
        else:
            d = start * delta
            while True:
                v1, p1 = fv, p
                p = p1 + d
                fv = F(p)
                d = 2 * d
                if not (fv == fv and fv > v1):
                    break
            p = p1
            backup = 0
        f, g, H = fun(p, 2)
        pdif = float(np.max(np.abs(p - p0) / (np.abs(p0) + 1))) if p.size else 0.0
        vdif = abs(f - v0) / (abs(v0) + 1)
        conv = pdif <= ptol or vdif <= vtol
        if conv:
            invH = _invsym_np(-H)
            conv = _check_concave(H, invH) and abs(float(g @ invH @ g)) < nrtol
        vals.append(f)
        it += 1
        if conv:
            converged = True
            break
    invH = _invsym_np(-H)
    concave = _check_concave(H, invH)
    log.append((f, '  (not concave)' if not concave else ('  (backed up)' if backup >= 6 else '  ')))
    return {'b': p, 'll': f, 'g': g, 'H': H, 'log': log, 'converged': converged, 'iterations': it}
