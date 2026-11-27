"""ddml (partial linear model, regress learners) and psacalc (Oster 2019 delta)."""
import re

import numpy as np

from .design import build_design, coef_table
from .errors import StataError
from .fmt import comma_int
from .interp import command
from .syntax import parse_command, split_top


def _lstsq_cons(y, X):
    M = np.column_stack([X, np.ones(len(y))])
    b = np.linalg.lstsq(M, y, rcond=None)[0]
    return b, M


# ================================================================ ddml
_REG_LEARNERS = ('reg', 'regr', 'regre', 'regres', 'regress')


@command('ddml')
def cmd_ddml(ip, cmd, rest, by):
    s = rest.strip()
    m = re.match(r'^init\s+(\w+)(.*)$', s, re.S)
    if m:
        model = m.group(1)
        if model != 'partial':
            raise StataError(f'ddml {model}: Stata Web chỉ hỗ trợ mô hình partial', 198)
        p = parse_command(m.group(2))
        k = int(float(p.opts.get('kfolds') or 5))
        ip.ddml = {'model': model, 'kfolds': k, 'y': None, 'd': None, 'fitted': False}
        return
    st = getattr(ip, 'ddml', None)
    m = re.match(r'^E\[\s*(\w+)\s*\|\s*X\s*\]\s*:\s*(.*)$', s, re.S)
    if m:
        if st is None:
            raise StataError('ddml init required first', 198)
        lhs, est_cmd = m.group(1), m.group(2).strip()
        toks = split_top(est_cmd.split(',')[0])
        if not toks or toks[0] not in _REG_LEARNERS:
            raise StataError(f'ddml learner {toks[0] if toks else ""}: Stata Web chỉ hỗ trợ learner reg', 198)
        d = ip.data
        var = d.resolve(toks[1])
        role = 'y' if lhs.upper() == 'Y' else 'd'
        st[role] = {'var': var, 'x': toks[2:], 'learner': f'{var}1_reg' if role == 'd' else 'Y1_reg'}
        st['fitted'] = False
        ip.txt(f'Learner {st[role]["learner"]} added successfully.\n')
        return
    if s.startswith('crossfit'):
        if st is None or st['y'] is None or st['d'] is None:
            raise StataError('ddml: E[Y|X] and E[D|X] equations required before crossfit', 198)
        d = ip.data
        mask = np.ones(d.n, bool)
        for v in (st['y']['var'], st['d']['var']):
            mask &= ~np.isnan(d.cols[v].astype(float))
        cy, mask = build_design(ip, d, st['y']['x'], mask)
        cd, mask = build_design(ip, d, st['d']['x'], mask)
        n = int(mask.sum())
        K = st['kfolds']
        fold = np.empty(n, int)
        perm = ip.rng.permutation(n)
        fold[perm] = np.arange(n) % K
        res = {}
        for role, cols, label in (('y', cy, 'E[y|X]'), ('d', cd, 'E[D|X]')):
            yv = d.cols[st[role]['var']].astype(float)[mask]
            X = np.column_stack([c.values[mask] for c in cols]) if cols else np.zeros((n, 0))
            pred = np.empty(n)
            for k in range(K):
                tr, te = fold != k, fold == k
                b, _ = _lstsq_cons(yv[tr], X[tr])
                pred[te] = np.column_stack([X[te], np.ones(int(te.sum()))]) @ b
            res[role] = yv - pred
            ip.txt(f'Cross-fitting {label} equation: {st[role]["var"]}\n')
            ip.txt('Cross-fitting fold ' + ' '.join(str(k + 1) for k in range(K)) + ' ...completed cross-fitting\n')
        st.update({'fitted': True, 'mask': mask, 'res': res, 'n': n})
        return
    m = re.match(r'^estimate\b(.*)$', s, re.S)
    if m:
        if st is None or not st.get('fitted'):
            raise StataError('ddml crossfit required before estimate', 198)
        p = parse_command(m.group(1))
        ry, rd = st['res']['y'], st['res']['d']
        n = st['n']
        X = np.column_stack([rd, np.ones(n)])
        XtXi = np.linalg.inv(X.T @ X)
        b = XtXi @ X.T @ ry
        e = ry - X @ b
        robust = p.opts.has('robust') or p.opts.get('vce') in ('robust', 'r')
        if robust:
            meat = (X * e[:, None] ** 2).T @ X
            V = XtXi @ meat @ XtXi * n / (n - 2)
        else:
            V = XtXi * (e @ e) / (n - 2)
        yv, dv = st['y']['var'], st['d']['var']
        names = [dv, '_cons']
        ip.txt('\n\n')
        ip.txt(f'Model:                  partial, crossfit folds k={st["kfolds"]}, resamples r=1\n')
        ip.txt(f'Dependent variable (Y): {yv}\n Y learners:            {st["y"]["learner"]}\n')
        ip.txt(f'D equations (1):        {dv}\n D learners:            {st["d"]["learner"]}\n\n')
        ip.txt('DDML estimation results:\nspec  r     Y learner     D learner         b        SE \n')
        ip.res(f'   1  1 {st["y"]["learner"]:>13} {st["d"]["learner"]:>13} {b[0]:9.3f}  ({np.sqrt(V[0, 0]):.3f})\n\n')
        ip.txt('DDML model\n')
        ip.txt(f'{"y-E[y|X]  = y-" + st["y"]["learner"] + "_1":<45}  Number of obs   = {n:>9}\n')
        ip.txt(f'D-E[D|X]  = D-{st["d"]["learner"]}_1 \n')
        est = {'names': names, 'b': b, 'V': V, 'colinfo': None, 'df_r': None, 'depvar': yv,
               'sample': st['mask'], 'cmd': 'ddml', 'stat': 'z',
               'scalars': {'N': n},
               'macros': {'cmd': 'ddml', 'depvar': yv, 'model': 'partial',
                          'vcetype': 'Robust' if robust else ''}}
        est['replay'] = lambda ip_: coef_table(ip_, est, 'z', robust='Robust' if robust else None)
        ip.set_estimation(est)
        coef_table(ip, est, 'z', robust='Robust' if robust else None)
        ip.txt('\n')
        return
    raise StataError(f'ddml {s.split()[0] if s else ""}: subcommand not supported in Stata Web', 198)


# ================================================================ psacalc
@command('psacalc')
def cmd_psacalc(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = split_top(p.body)
    if len(toks) < 2 or toks[0] not in ('delta', 'beta'):
        raise StataError('syntax: psacalc delta varname [, rmax(#) beta(#)]', 198)
    if toks[0] != 'delta':
        raise StataError('psacalc beta: Stata Web hiện chỉ hỗ trợ psacalc delta', 198)
    if p.opts.get('mcontrol'):
        raise StataError('psacalc mcontrol(): chưa hỗ trợ trong Stata Web', 198)
    est = ip.est
    if est is None or est.get('cmd') != 'regress' or 'fit' not in est:
        raise StataError('psacalc must follow regress', 301)
    f = est['fit']
    d = ip.data
    tv = d.resolve(toks[1])
    cols = [c for c in f.info if c.kind != 'cons' and c.values is not None and not getattr(c, 'base', False)]
    xi = [k for k, c in enumerate(cols) if c.name == tv]
    if not xi:
        raise StataError(f'{tv} not found in the last regression', 111)
    mask = f.mask
    y = d.cols[f.depvar].astype(float)[mask]
    x = cols[xi[0]].values[mask].astype(float)
    W = np.column_stack([c.values[mask] for k, c in enumerate(cols) if k != xi[0]])

    def fit(yv, M):
        b, Mc = _lstsq_cons(yv, M)
        e = yv - Mc @ b
        return b, 1 - e.var() / yv.var(), e

    bo_, Ro, _ = fit(y, x[:, None])
    bt_, Rt, _ = fit(y, np.column_stack([x, W]))
    bo, bt = bo_[0], bt_[0]
    _, _, ex = fit(x, W)
    rmax = float(p.opts.get('rmax') or 1)
    beta = float(p.opts.get('beta') or 0)
    sy, sx, tx = y.var(), x.var(), ex.var()
    bb, db = bt - beta, bo - bt
    num = bb * (Rt - Ro) * sy * tx + bb * sx * tx * db ** 2 + 2 * bb ** 2 * (tx * db * sx) + bb ** 3 * (tx * sx - tx ** 2)
    den = ((rmax - Rt) * sy * db * sx + bb * (rmax - Rt) * sy * (sx - tx) + bb ** 2 * (tx * db * sx)
           + bb ** 3 * (tx * sx - tx ** 2))
    delta = num / den if den != 0 else np.nan
    line = '-------------+' + '-' * 64 + '\n'
    ip.txt('\n                 ---- Bound Estimate ----\n' + line)
    ip.txt('delta        |  ')
    ip.res(f'{delta:12.5f}\n')
    ip.txt(line + '\n                 ---- Inputs from Regressions ----\n')
    ip.txt('             |      Coeff.                      R-Squared\n' + line)
    ip.txt('Uncontrolled |  ')
    ip.res(f'{bo:13.5f}{Ro:24.3f}\n')
    ip.txt('Controlled   |  ')
    ip.res(f'{bt:13.5f}{Rt:24.3f}\n')
    ip.txt(line + '\n                 ---- Other Inputs ----\n' + line)
    ip.txt('R_max        |   ')
    ip.res(f'{rmax:.3f}\n')
    ip.txt('Beta         |   ')
    ip.res(f'{beta:9.6f}\n')
    ip.txt('Unr. Controls|   \n' + line)
    ip.set_r({'delta': delta, 'rmax': rmax, 'beta': beta, 'beta_o': bo, 'r2_o': Ro, 'beta_t': bt, 'r2_t': Rt,
              'N': int(mask.sum())})
