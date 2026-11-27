"""synth_runner (Galiani & Quistorff 2017) placebo inference and single_treatment_graphs."""
import numpy as np

from . import expr as E
from .causal2 import run_synth, _num
from .errors import StataError
from .fmt import g_fmt
from .interp import command
from .syntax import parse_command, Options


@command('synth_runner')
def cmd_synth_runner(ip, cmd, rest, by):
    p = parse_command(rest)
    d = ip.data
    if not d.ts or not d.ts.get('panel') or not d.ts.get('time'):
        raise StataError('panel variable not set; use tsset panelvar timevar', 459)
    unitvar, timevar = d.ts['panel'], d.ts['time']
    trunit = _num(p.opts.get('trunit'))
    trperiod = _num(p.opts.get('trperiod'))
    if trunit is None or trperiod is None:
        raise StataError('synth_runner: Stata Web hỗ trợ dạng trunit() trperiod() (một đơn vị xử lý)', 198)
    ip.txt('Estimating the treatment effects\n')
    res = run_synth(ip, d, p, trunit, trperiod)
    units, times = res.units, res.times
    J = len(res.donors)
    ip.txt('Estimating the possible placebo effects (one set for each of the 1 treatment periods)\n')
    ip.txt(f'|{"":27}| Total: {J}\n')
    gaps, pre_rmspe, post_rmspe, syn = {}, {}, {}, {}
    for j in res.donors:
        u = units[j]
        r2 = run_synth(ip, d, p, u, trperiod, donors_excl=(trunit,), fast=True)
        gaps[u] = r2.gap
        syn[u] = r2.y_syn
        pre_rmspe[u] = np.sqrt(r2.pre_mspe)
        post_rmspe[u] = np.sqrt(r2.post_mspe)
    ip.txt('.' * J + '|\n\n')
    ip.txt(f'Conducting inference: 5 steps, and {J} placebo averages\n')
    for s in range(1, 6):
        ip.txt(f'Step {s}... Finished\n')
    post = res.post
    tr_eff = res.gap[post]
    tr_pre = res.rmspe
    do_eff = np.array([gaps[u][post] for u in gaps])
    do_pre = np.array([pre_rmspe[u] for u in gaps])
    pv = np.array([np.sum(np.abs(tr_eff[k]) <= np.abs(do_eff[:, k])) / J for k in range(len(post))])
    tr_t = tr_eff / tr_pre
    do_t = do_eff / do_pre[:, None]
    pv_t = np.array([np.sum(np.abs(tr_t[k]) <= np.abs(do_t[:, k])) / J for k in range(len(post))])
    tr_post = np.sqrt(res.post_mspe)
    do_post = np.array([post_rmspe[u] for u in gaps])
    p_joint = float(np.sum(tr_post <= do_post) / J)
    p_joint_t = float(np.sum(tr_post / tr_pre <= do_post / do_pre) / J)
    p_pre = float(np.sum(tr_pre <= do_pre) / J)
    ip.txt('\nPost-treatment results: Effects, p-values, standardized p-values\n\n')
    ip.txt(f'{"":13}|{"estimates":>11}{"pvals":>11}{"pvals_std":>11} \n')
    ip.txt('-' * 13 + '+' + '-' * 34 + '\n')
    for k in range(len(post)):
        ip.txt(f'{"c" + str(k + 1):>12} |')
        ip.res(f'{g_fmt(tr_eff[k], 9):>10} {g_fmt(pv[k], 9):>10} {g_fmt(pv_t[k], 9):>10} \n')
    leads = [f'c{k + 1}' for k in range(len(post))]
    mats = {'b': E.Matrix(tr_eff.reshape(1, -1), ['y1'], leads),
            'pvals': E.Matrix(pv.reshape(1, -1), ['r1'], leads),
            'pvals_std': E.Matrix(pv_t.reshape(1, -1), ['r1'], leads)}
    sc = {'pval_joint_post': p_joint, 'pval_joint_post_std': p_joint_t, 'avg_pre_rmspe_p': p_pre,
          'n_pl': J, 'n_pl_used': J, 'treat_control_ratio': np.nan}
    ip.set_estimation({'names': [], 'b': np.zeros(0), 'V': np.zeros((0, 0)), 'cmd': 'synth_runner',
                       'scalars': sc, 'matrices': mats,
                       'macros': {'cmd': 'synth_runner', 'treat_type': 'single unit', 'depvar': res.yv,
                                  'trperiod': g_fmt(trperiod), 'trunit': g_fmt(trunit)}})
    ip.synth_runner_res = {'res': res, 'gaps': gaps, 'syn': syn, 'trunit': trunit, 'trperiod': trperiod,
                           'unitvar': unitvar}
    if p.opts.has('gen_vars'):
        _gen_vars(ip, d, res, gaps, syn, pre_rmspe, post_rmspe, trunit, trperiod, unitvar, timevar)


def _gen_vars(ip, d, res, gaps, syn, pre_rmspe, post_rmspe, trunit, trperiod, unitvar, timevar):
    yv = res.yv
    newv = ['lead', f'{yv}_synth', 'effect', 'pre_rmspe', 'post_rmspe']
    for v in newv:
        if v in d.cols:
            raise StataError(f'synth_runner, gen_vars: variable {v} already exists', 110)
    uv = d.cols[unitvar].astype(float)
    tv = d.cols[timevar].astype(float)
    times = res.times
    tix = {t: k for k, t in enumerate(times)}
    lead = np.full(d.n, np.nan)
    ys = np.full(d.n, np.nan)
    eff = np.full(d.n, np.nan)
    prr = np.full(d.n, np.nan)
    por = np.full(d.n, np.nan)
    for i in range(d.n):
        u, t = uv[i], tv[i]
        if t not in tix:
            continue
        k = tix[t]
        if u == trunit:
            lead[i] = t - trperiod + 1
            ys[i] = res.y_syn[k]
            eff[i] = res.gap[k]
            prr[i] = res.rmspe
            por[i] = np.sqrt(res.post_mspe)
        elif u in gaps:
            ys[i] = syn[u][k]
            eff[i] = gaps[u][k]
            prr[i] = pre_rmspe[u]
            por[i] = post_rmspe[u]
    for nm, vals in zip(newv, (lead, ys, eff, prr, por)):
        d.add_var(nm, vals, 'float')


@command('single_treatment_graphs')
def cmd_single_treatment_graphs(ip, cmd, rest, by):
    from .graphs import Figure, finish_graph, stata_color
    st = getattr(ip, 'synth_runner_res', None)
    if st is None or ip.e.macros.get('cmd') != 'synth_runner':
        raise StataError('Need to run this after -synth_runner- (with no other estimation routines in between).', 9)
    p = parse_command(rest)
    res, gaps, syn = st['res'], st['gaps'], st['syn']
    times = res.times
    trp = st['trperiod']
    diff = _num(p.opts.get('trlinediff'), -1)
    gray = stata_color(p.opts.get('do_color') or 'gs12')
    # raw outcomes: treated unit against all donors
    fig = Figure(ip)
    ax = fig.ax
    for j in res.donors:
        ax.plot(times, res.Yp[:, j], color=gray, lw=0.8)
    ax.plot(times, res.y_tr, color='black', lw=2)
    ax.axvline(trp + diff, color='gray', ls='--', lw=0.8)
    ax.plot([], [], color='black', lw=2, label=p.opts.get('treated_name') or 'Treated')
    ax.plot([], [], color=gray, lw=0.8, label=p.opts.get('donors_name') or 'Donors')
    fig.set_default_titles(xtitle=ip.data.ts['time'], ytitle=p.opts.get('raw_ytitle') or res.yv)
    fig.legend_default = True
    finish_graph(ip, fig, Options(''), name=p.opts.get('raw_gname') or 'raw')
    # effects: treated gap against placebo gaps
    fig = Figure(ip)
    ax = fig.ax
    for u in gaps:
        ax.plot(times, gaps[u], color=gray, lw=0.8)
    ax.plot(times, res.gap, color='black', lw=2)
    ax.axhline(0, color='black', lw=0.6)
    ax.axvline(trp + diff, color='gray', ls='--', lw=0.8)
    ax.plot([], [], color='black', lw=2, label=p.opts.get('treated_name') or 'Treated')
    ax.plot([], [], color=gray, lw=0.8, label=p.opts.get('donors_name') or 'Donors')
    fig.set_default_titles(xtitle=ip.data.ts['time'], ytitle=p.opts.get('effects_ytitle') or 'Effects')
    fig.legend_default = True
    finish_graph(ip, fig, Options(''), name=p.opts.get('effects_gname') or 'effects')
