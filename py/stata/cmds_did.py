"""bacondecomp (Goodman-Bacon 2021) and did_imputation (Borusyak, Jaravel & Spiess 2024)."""
import numpy as np
from scipy import stats as sps

from .design import coef_table
from .errors import StataError
from .fmt import comma_int
from .interp import command
from .syntax import parse_command, split_top, parse_numlist


def _fe_matrix(uid, tid, U, T):
    """Unit dummies (all) + time dummies (drop first)."""
    A = (uid[:, None] == U[None, :]).astype(float)
    B = (tid[:, None] == T[None, 1:]).astype(float)
    return np.column_stack([A, B])


def _panel(ip, p):
    d = ip.data
    if not d.ts or not d.ts.get('panel') or not d.ts.get('time'):
        raise StataError('panel variable not set; use xtset panelvar timevar', 459)
    return d.ts['panel'], d.ts['time']


# ================================================================ bacondecomp
@command('bacondecomp')
def cmd_bacondecomp(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = split_top(p.body)
    if len(toks) != 2:
        raise StataError('bacondecomp: Stata Web hỗ trợ dạng bacondecomp depvar treatvar (không biến kiểm soát)', 198)
    d = ip.data
    pv, tv = _panel(ip, p)
    yv, dv = d.resolve(toks[0]), d.resolve(toks[1])
    mask = ip.mark(p)
    for v in (yv, dv, pv, tv):
        mask &= ~np.isnan(d.cols[v].astype(float))
    y = d.cols[yv].astype(float)[mask]
    D = d.cols[dv].astype(float)[mask]
    uid = d.cols[pv][mask]
    tid = d.cols[tv][mask]
    U, T = np.unique(uid), np.unique(tid)
    if len(y) != len(U) * len(T):
        raise StataError('bacondecomp requires a strongly balanced panel', 459)
    # TWFE coefficient (as reported by bacondecomp: xtreg ..., fe with default SE)
    X = np.column_stack([D, _fe_matrix(uid, tid, U, T)])
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    n, k = len(y), np.linalg.matrix_rank(X)
    se = np.sqrt(e @ e / (n - k) * XtXi[0, 0])
    # timing groups: first treated period per unit (0 = never treated)
    G = np.zeros(len(U))
    for j, u in enumerate(U):
        m = uid == u
        tt = tid[m][D[m] > 0]
        G[j] = tt.min() if len(tt) else 0
        if len(tt) and np.any(D[m][tid[m] >= tt.min()] == 0):
            raise StataError('bacondecomp: treatment must be absorbing (no switching off)', 459)
    grp = sorted(set(G))
    share = {g: np.mean(G == g) for g in grp}
    Dbar = {g: (np.mean(T >= g) if g > 0 else 0.0) for g in grp}
    Ym = {}
    for g in grp:
        units = U[G == g]
        Ym[g] = np.array([y[np.isin(uid, units) & (tid == t)].mean() for t in T])

    def did(a, c, pre, post):
        return (Ym[a][post].mean() - Ym[a][pre].mean()) - (Ym[c][post].mean() - Ym[c][pre].mean())

    tim = [g for g in grp if g > 0 and g > T[0]]
    always = [g for g in grp if g > 0 and g <= T[0]]
    rows = []
    for i, kk in enumerate(tim):
        for ll in tim[i + 1:]:
            nk, nl = share[kk], share[ll]
            Dk, Dl = Dbar[kk], Dbar[ll]
            nkl = nk / (nk + nl)
            w = T < ll
            bk = did(kk, ll, (T < kk) & w, (T >= kk) & w)
            sk = ((nk + nl) * (1 - Dl)) ** 2 * nkl * (1 - nkl) * ((Dk - Dl) / (1 - Dl)) * ((1 - Dk) / (1 - Dl))
            bl = did(ll, kk, (T >= kk) & (T < ll), T >= ll)
            sl = ((nk + nl) * Dk) ** 2 * nkl * (1 - nkl) * (Dl / Dk) * ((Dk - Dl) / Dk)
            rows += [('Early_v_Late', bk, sk), ('Late_v_Early', bl, sl)]
    agg = []
    for lab, ctrl in (('Never_v_timing', 0), ('Always_v_timing', None)):
        if lab == 'Never_v_timing' and 0 not in grp:
            continue
        if lab == 'Always_v_timing' and not always:
            continue
        bs, ss = [], []
        for kk in tim:
            nk, Dk = share[kk], Dbar[kk]
            if ctrl == 0:
                nu = share[0]
                nku = nk / (nk + nu)
                bs.append(did(kk, 0, T < kk, T >= kk))
                ss.append((nk + nu) ** 2 * nku * (1 - nku) * Dk * (1 - Dk))
            else:
                for a in always:
                    na = share[a]
                    nka = nk / (nk + na)
                    bs.append(did(kk, a, T < kk, T >= kk))
                    ss.append((nk + na) ** 2 * nka * (1 - nka) * Dk * (1 - Dk))
        if ss:
            agg.append((lab, float(np.dot(bs, ss) / np.sum(ss)), float(np.sum(ss))))
    tot = sum(r[2] for r in rows) + sum(a[2] for a in agg)
    table = [(lab, bb, ss / tot) for lab, bb, ss in rows] + [(lab, bb, ss / tot) for lab, bb, ss in agg]
    ip.txt(f'Computing decomposition across {len(grp)} timing groups\n')
    if 0 in grp:
        ip.txt('including a never-treated group\n')
    est = {'names': [dv], 'b': np.array([b[0]]), 'V': np.array([[se ** 2]]), 'colinfo': None, 'df_r': None,
           'depvar': yv, 'sample': mask, 'cmd': 'bacondecomp', 'stat': 'z',
           'scalars': {'N': n}, 'macros': {'cmd': 'bacondecomp', 'depvar': yv}}
    est['replay'] = lambda ip_: coef_table(ip_, est, 'z')
    ip.set_estimation(est)
    coef_table(ip, est, 'z')
    if p.opts.has('ddetail', 2) or p.opts.has('detail', 3):
        ip.txt('\nBacon Decomposition\n\n')
        ip.txt('+' + '-' * 51 + '+\n')
        ip.txt(f'|{"":22}|{"Beta":>13}   TotalWeight |\n')
        ip.txt('|' + '-' * 22 + '+' + '-' * 28 + '|\n')
        def g10(v):
            s = f'{v:.10f}'
            return s.replace('0.', '.', 1) if s.startswith(('0.', '-0.')) else s
        for lab, bb, ww in table:
            ip.txt(f'|{lab:>21} |')
            ip.res(f'{g10(bb):>13}{g10(ww):>14}')
            ip.txt(' |\n')
        ip.txt('+' + '-' * 51 + '+\n')
    # graph: 2x2 estimates against their weights
    from .graphs import Figure, apply_global_options, finish_graph, stata_color
    fig = Figure(ip)
    ax = fig.ax
    styles = {'Early_v_Late': ('navy', 'o'), 'Late_v_Early': ('maroon', '^'),
              'Never_v_timing': ('forest_green', 's'), 'Always_v_timing': ('dkorange', 'D')}
    for lab in styles:
        pts = [(ww, bb) for l2, bb, ww in table if l2 == lab]
        if pts:
            col, mk = styles[lab]
            ax.scatter([q[0] for q in pts], [q[1] for q in pts], color=stata_color(col), marker=mk, label=lab)
    ax.axhline(b[0], color='black', lw=0.8, ls='--')
    fig.set_default_titles(title=f'Overall DD Est. = {b[0]:.3f}', xtitle='Weight', ytitle='2x2 DD Estimate')
    fig.legend_default = True
    apply_global_options(fig, p.opts)
    finish_graph(ip, fig, p.opts)
    ip.set_r(scalars={'dd_estimate': b[0]})


# ================================================================ did_imputation
def _drop_singletons(uid, tid):
    keep = np.ones(len(uid), bool)
    while True:
        changed = False
        for ids in (uid, tid):
            vals, cnt = np.unique(ids[keep], return_counts=True)
            single = set(vals[cnt == 1])
            if single:
                m = keep & np.isin(ids, list(single))
                if m.any():
                    keep &= ~m
                    changed = True
        if not changed:
            return keep


@command('did_imputation')
def cmd_did_imputation(ip, cmd, rest, by):
    p = parse_command(rest)
    toks = split_top(p.body)
    if len(toks) != 4:
        raise StataError('syntax: did_imputation Y i t Ei [if] [in] [, options]', 198)
    d = ip.data
    yv, iv, tv, ev = (d.resolve(x) for x in toks)
    for opt in ('controls', 'unitcontrols', 'timecontrols', 'wtr', 'avgeffectsby', 'fe'):
        val = p.opts.get(opt)
        if opt == 'fe' and val and set(val.split()) <= {iv, tv}:
            continue
        if val:
            raise StataError(f'did_imputation {opt}(): chưa hỗ trợ trong Stata Web', 198)
    clv = p.opts.get('cluster', 4) or iv
    clv = d.resolve(clv)
    minn = float(p.opts.get('minn')) if p.opts.get('minn') is not None else 30.0
    npre = int(float(p.opts.get('pretrends') or 0))
    hspec = p.opts.get('horizons')
    allh = p.opts.has('allhorizons')
    mask = ip.mark(p)
    for v in (yv, iv, tv, clv):
        mask &= ~np.isnan(d.cols[v].astype(float))
    y = d.cols[yv].astype(float)
    uid = d.cols[iv].astype(float)
    tid = d.cols[tv].astype(float)
    E_ = d.cols[ev].astype(float)
    K = np.where(np.isnan(E_), np.nan, tid - E_)
    treated = mask & (K >= 0)
    if hspec or allh:
        H = sorted(set(K[treated].astype(int))) if allh else [int(h) for h in parse_numlist(hspec)]
        treated_keep = treated & np.isin(K, H)
        mask &= ~treated | treated_keep
        treated = treated_keep
    else:
        H = None
    untreated = mask & ~treated
    # autosample: drop treated obs whose unit or period has no untreated observation
    ok_u = np.isin(uid, np.unique(uid[untreated]))
    ok_t = np.isin(tid, np.unique(tid[untreated]))
    bad = treated & ~(ok_u & ok_t)
    if bad.any():
        if not p.opts.has('autosample'):
            raise StataError('could not impute FE for some treated observations; use autosample', 498)
        treated &= ~bad
        mask &= ~bad
    idx = np.where(mask)[0]
    tr = treated[idx]
    yy, uu, tt, KK, EE = y[idx], uid[idx], tid[idx], K[idx], E_[idx]
    cl = d.cols[clv].astype(float)[idx]
    U, T = np.unique(uu[~tr]), np.unique(tt[~tr])
    Z0 = _fe_matrix(uu[~tr], tt[~tr], U, T)
    Z1 = _fe_matrix(uu[tr], tt[tr], U, T)
    P = np.linalg.pinv(Z0.T @ Z0)
    th = P @ Z0.T @ yy[~tr]
    tau = yy[tr] - Z1 @ th
    res0 = yy[~tr] - Z0 @ th
    K1, E1 = KK[tr], EE[tr]
    cl0, cl1 = cl[~tr], cl[tr]
    clusters = np.unique(cl)
    if H is None:
        wsets = [('tau', np.ones(int(tr.sum())) / tr.sum())]
    else:
        wsets = [(f'tau{h}', (K1 == h) / max(np.sum(K1 == h), 1)) for h in H]
    names, bvec, eps_cols, omitted = [], [], [], []
    dropped = []
    for nm, w1 in wsets:
        if w1.sum() == 0:
            continue
        if minn > 0 and np.sum(w1 ** 2) / w1.sum() ** 2 > 1 / minn:
            dropped.append(nm)
            names.append(nm)
            bvec.append(0.0)
            eps_cols.append(None)
            continue
        est_ = float(w1 @ tau)
        v0 = -Z0 @ (P @ (Z1.T @ w1))
        # residuals on treated obs: tau minus its weighted average within cohort x horizon
        eps1 = np.zeros(len(tau))
        for e_ in np.unique(E1):
            for k_ in np.unique(K1):
                m = (E1 == e_) & (K1 == k_)
                if not m.any():
                    continue
                cw = np.array([w1[m & (cl1 == c)].sum() for c in cl1[m]])
                sw = cw * w1[m]
                den = sw.sum()
                avg = (sw @ tau[m]) / den if den != 0 else 0.0
                eps1[m] = tau[m] - avg
        col = np.array([v0[cl0 == c] @ res0[cl0 == c] + w1[cl1 == c] @ eps1[cl1 == c] for c in clusters])
        names.append(nm)
        bvec.append(est_)
        eps_cols.append(col)
    if dropped:
        ip.txt('WARNING: suppressing the following coefficients from estimation because of insufficient effective '
               f'sample size: {" ".join(dropped)}. To report them nevertheless, set the minn option to a smaller '
               'number or 0, but keep in mind that the estimates may be unreliable and their SE may be downward '
               'biased.\n')
    pre_F = pre_p = pre_df = None
    if npre > 0:
        K0 = KK[~tr]
        prem = np.column_stack([(K0 == -h).astype(float) for h in range(1, npre + 1)])
        keep = _drop_singletons(uu[~tr], tt[~tr])
        Zs = _fe_matrix(uu[~tr][keep], tt[~tr][keep], U, T)
        Xs = np.column_stack([prem[keep], Zs])
        ys = yy[~tr][keep]
        # sequentially drop collinear pre-trend dummies (later ones first omitted)
        act = []
        base_rank = np.linalg.matrix_rank(Zs)
        for h in range(npre):
            cand = act + [h]
            if np.linalg.matrix_rank(np.column_stack([prem[keep][:, cand], Zs])) == base_rank + len(cand):
                act = cand
        Xa = np.column_stack([prem[keep][:, act], Zs]) if act else Zs
        Xi = np.linalg.pinv(Xa.T @ Xa)
        bb = Xi @ Xa.T @ ys
        ee = ys - Xa @ bb
        cls = cl0[keep]
        Ns = len(ys)
        Gs = len(np.unique(cls))
        nested = all(len(np.unique(cls[uu[~tr][keep] == u])) == 1 for u in np.unique(uu[~tr][keep]))
        df_a = (len(np.unique(tt[~tr][keep])) - 1) + (0 if nested else len(np.unique(uu[~tr][keep])) - 1)
        dof = (Ns - 1) / (Ns - len(act) - df_a) * Gs / (Gs - 1)
        pre_b = np.zeros(npre)
        pre_cols = []
        for j, h in enumerate(act):
            pre_b[h] = bb[j]
        for h in range(npre):
            if h not in act:
                pre_cols.append(None)
                continue
            j = act.index(h)
            g_ = Xi[j] @ Xa.T  # FWL weights of this coefficient
            col = np.array([g_[cls == c] @ ee[cls == c] for c in clusters]) * np.sqrt(dof)
            pre_cols.append(col)
        for h in range(npre):
            names.append(f'pre{h + 1}')
            bvec.append(float(pre_b[h]))
            eps_cols.append(pre_cols[h])
        pre_df = Gs - 1
        if act:
            M = np.column_stack([pre_cols[h] for h in act])
            Vp = M.T @ M
            bp = pre_b[act]
            q = len(act)
            try:
                pre_F = float(bp @ np.linalg.solve(Vp, bp)) / q
                pre_p = float(sps.f.sf(pre_F, q, pre_df))
            except np.linalg.LinAlgError:
                pass
    kdim = len(names)
    V = np.zeros((kdim, kdim))
    live = [j for j in range(kdim) if eps_cols[j] is not None]
    if live:
        M = np.column_stack([eps_cols[j] for j in live])
        V[np.ix_(live, live)] = M.T @ M
    N = int(mask.sum())
    est = {'names': names, 'b': np.array(bvec), 'V': V, 'colinfo': None, 'df_r': None, 'depvar': yv,
           'sample': mask, 'cmd': 'did_imputation', 'stat': 'z',
           'scalars': {'N': N, 'Nc': int((~tr).sum())},
           'macros': {'cmd': 'did_imputation', 'depvar': yv}}
    if pre_F is not None:
        est['scalars'].update({'pre_F': pre_F, 'pre_p': pre_p, 'pre_df': pre_df})
    omit = [eps_cols[j] is None for j in range(kdim)]

    def show(ip_):
        ip_.txt('\n' + f'Number of obs = {N}'.rjust(78) + '\n')
        _table(ip_, yv, names, np.array(bvec), V, omit)
    est['replay'] = show
    ip.set_estimation(est)
    show(ip)


def _table(ip, depvar, names, b, V, omit):
    se = np.sqrt(np.maximum(np.diag(V), 0))
    ip.txt('-' * 78 + '\n')
    ip.txt(f'{depvar:>12} | Coefficient  Std. err.      z    P>|z|     [95% conf. interval]\n')
    ip.txt('-' * 13 + '+' + '-' * 64 + '\n')
    for nm, bb, s, om in zip(names, b, se, omit):
        ip.txt(f'{nm:>12} |')
        if om:
            ip.res(f'{"0":>11}')
            ip.txt('  (omitted)\n')
            continue
        z = bb / s if s > 0 else np.nan
        pv = 2 * sps.norm.sf(abs(z))
        from .fmt import g_fmt
        ip.res(f'{g_fmt(bb, 9):>11}{g_fmt(s, 9):>11}{z:9.2f}{pv:8.3f}{g_fmt(bb - 1.959964 * s, 9):>13}'
               f'{g_fmt(bb + 1.959964 * s, 9):>12}\n')
    ip.txt('-' * 78 + '\n')
