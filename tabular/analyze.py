"""Summaries and figures for the offline stage (numpy + csv + matplotlib; no pandas).

  python -m tabular.analyze OUT [--metric w1_obs] [--x borrow|theta_bar] [--schedules const ...]

Writes into OUT/analysis/:
  curves.csv     mean and SEM over datasets per (method, schedule, T, kappa): theta-bar and metrics
  best.csv       per (method, schedule, T): the kappa with the lowest mean metric, its value and
                 theta-bar* (the "which estimator, tuned?" answer)
  biasvar.csv    per (method, schedule, T, kappa) reached by every dataset: squared bias and
                 variance of the estimate over datasets (summed over successors, averaged over rows;
                 `_freq`: rows visited in at least half the datasets)
  err_vs_<x>__<schedule>__<metric>.png/.pdf
                 one panel per T, error against smoothing strength x (default `borrow`, the mean TV
                 between each visited row's estimate and its empirical distribution), one curve per
                 method, one point per kappa
"""
import argparse
import csv
import pathlib
from collections import defaultdict

import numpy as np

ORDER = ['mle', 'dirichlet', 'sg', 'gpld', 'kl']
LABEL = {'mle': 'MLE', 'dirichlet': 'Dirichlet (no graph)', 'sg': 'SG, eq. (4)',
         'gpld': 'GPLD', 'kl': 'KLPLD joint'}
# Categorical slots 1-5 of the dataviz reference palette (light), in fixed order; markers are a
# second encoding so identity never rests on colour alone.
COLOR = dict(zip(ORDER, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']))
MARKER = dict(zip(ORDER, ['o', 's', '^', 'D', 'v']))
KEYS = ('method', 'schedule', 'T', 'kappa')


def read_csvs(files):
    rows = []
    for f in files:
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ('method', 'schedule'):
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def curves(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in KEYS)].append(r)
    num = [k for k, v in rows[0].items() if k not in KEYS + ('seed',) and isinstance(v, float)]
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1:])):
        c = dict(zip(KEYS, key))
        c['n_datasets'] = len(rs)
        for k in num:
            x = np.array([r[k] for r in rs], float)
            x = x[np.isfinite(x)]
            c[k] = x.mean() if len(x) else np.nan
            c[f'{k}_sem'] = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        out.append(c)
    return out


def best(cur, metric):
    groups = defaultdict(list)
    for c in cur:
        groups[(c['method'], c['schedule'], c['T'])].append(c)
    out = []
    for (m, sch, T), cs in groups.items():
        cs = [c for c in cs if np.isfinite(c[metric])]
        b = min(cs, key=lambda c: c[metric])
        out.append(dict(method=m, schedule=sch, T=int(T), kappa=b['kappa'], **{metric: b[metric]},
                        **{f'{metric}_sem': b[f'{metric}_sem']}, borrow=b['borrow'],
                        theta_bar=b['theta_bar'], n_datasets=b['n_datasets']))
    return sorted(out, key=lambda r: (r['schedule'], r['T'], r[metric]))


def biasvar(out):
    """Squared bias and variance over datasets from the saved estimates (est/*.npz)."""
    from .vargaus import VarGaus
    groups = defaultdict(list)
    for f in sorted((out / 'est').glob('*.npz')):
        m, sch, T, _ = f.stem.split('__')
        groups[(m, sch, int(T[1:]))].append(f)
    Pstar = VarGaus().P
    rows = []
    for (m, sch, T), files in sorted(groups.items()):
        data = [np.load(f) for f in files]
        common = set.intersection(*[set(np.round(d['kappa'], 9)) for d in data])
        vis = np.mean([d['N'] > 0 for d in data], 0)
        freq = vis >= 0.5
        for k in sorted(common):
            Ps = np.stack([d['P'][np.isclose(d['kappa'], k)][0].astype(np.float64) for d in data])
            mean = Ps.mean(0)
            var = Ps.var(0, ddof=1).sum(-1) if len(Ps) > 1 else np.full(mean.shape[:2], np.nan)
            bias2 = ((mean - Pstar) ** 2).sum(-1)
            mse = ((Ps - Pstar) ** 2).sum(-1).mean(0)
            rows.append(dict(method=m, schedule=sch, T=T, kappa=k, n_datasets=len(Ps),
                             bias2_all=bias2.mean(), var_all=var.mean(), mse_all=mse.mean(),
                             bias2_freq=bias2[freq].mean() if freq.any() else np.nan,
                             var_freq=var[freq].mean() if freq.any() else np.nan,
                             frac_freq=freq.mean()))
    return rows


def plot(cur, schedule, metric, path, x='borrow'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = [c for c in cur if c['schedule'] == schedule]
    Ts = sorted({c['T'] for c in d})
    ncol = min(len(Ts), 5)
    nrow = int(np.ceil(len(Ts) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.6 * nrow), squeeze=False)
    for ax, T in zip(axes.flat, Ts):
        for m in ORDER:
            e = sorted([c for c in d if c['method'] == m and c['T'] == T], key=lambda c: c[x])
            if not e:
                continue
            if m == 'mle':                                    # no smoothing by definition: a reference line
                ax.axhline(e[0][metric], color=COLOR[m], lw=1.2, ls='--', label=LABEL[m])
                continue
            ax.errorbar([c[x] for c in e], [c[metric] for c in e],
                        yerr=[c[f'{metric}_sem'] for c in e], color=COLOR[m], lw=2,
                        marker=MARKER[m], ms=4, capsize=0, label=LABEL[m])
        # The informative region is near each method's minimum, below the MLE line; heavily
        # smoothed points (and Dirichlet) run far above it, so clip the y-range there.
        ref = [c[metric] for c in d if c['T'] == T and c['method'] == 'mle']
        lo = min(c[metric] for c in d if c['T'] == T)
        if ref:
            ax.set_ylim(0.9 * lo, 1.0 * lo + 1.6 * (ref[0] - lo) + 1e-12)
        ax.set_title(f'T = {int(T):,}', fontsize=9)
        if x == 'theta_bar':
            ax.set_xlim(-0.02, 1.02)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(Ts):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r'$\bar\theta$ (average neighbour weight)' if x == 'theta_bar' else
                      'borrowed mass (mean TV from own data)', fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(metric, fontsize=8)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(l), fontsize=8, frameon=False)
    fig.suptitle(f'{metric} against smoothing strength, schedule = {schedule} '
                 '(mean ± SEM over datasets; one point per κ)', fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('--metric', default='w1_obs')
    p.add_argument('--schedules', nargs='+')
    p.add_argument('--x', default='borrow', choices=['borrow', 'theta_bar'])
    args = p.parse_args()
    out = pathlib.Path(args.out)
    rows = read_csvs(sorted((out / 'rows').glob('*.csv')))
    a = out / 'analysis'
    a.mkdir(exist_ok=True)
    cur = curves(rows)
    write_csv(a / 'curves.csv', cur)
    b = best(cur, args.metric)
    write_csv(a / 'best.csv', b)
    write_csv(a / 'biasvar.csv', biasvar(out))
    for sch in args.schedules or sorted({c['schedule'] for c in cur}):
        plot(cur, sch, args.metric, a / f'err_vs_{args.x}__{sch}__{args.metric}', args.x)
    print(f'{"schedule":10s} {"T":>7s} {"method":10s} {"kappa":>9s} {args.metric:>10s} {"sem":>8s} {"borrow*":>8s}')
    for r in b:
        print(f'{r["schedule"]:10s} {r["T"]:7d} {r["method"]:10s} {r["kappa"]:9.3g} {r[args.metric]:10.4f} '
              f'{r[args.metric + "_sem"]:8.4f} {r["borrow"]:8.3f}')
    print(f'wrote {a}')


if __name__ == '__main__':
    main()
