"""Summarise the online stage: python -m tabular.analyze_online OUT

Reads <OUT>/online/rows/*.csv and writes to <OUT>/online/analysis/:
  summary.csv  mean and SEM over seeds of regret, return, w1_obs, borrow per (method, schedule, kappa, T)
  best.csv     per (method, schedule) the kappa with the lowest regret averaged over refits
  {regret,w1_obs}__<schedule>.png/pdf   metric against T, best kappa per method (MLE dashed)
"""
import csv
import pathlib
import sys
from collections import defaultdict

import numpy as np

METRICS = ('regret', 'ret', 'w1_obs', 'borrow', 'fit_s')
STYLE = {'mle': ('#257de0', 'o', 'MLE'), 'dirichlet': ('#f47230', 's', 'Dirichlet (no graph)'),
         'sg': ('#00b894', '^', 'SG, eq. (4)'), 'gpld': ('#f2a600', 'D', 'GPLD'),
         'kl': ('#ee7fac', 'v', 'KLPLD joint')}


def load(out):
    groups = defaultdict(list)
    for f in sorted((out / 'online' / 'rows').glob('*.csv')):
        for r in csv.DictReader(open(f)):
            groups[(r['method'], r['schedule'], float(r['kappa']), int(r['T']))].append(r)
    summ = []
    for (m, sch, k, T), rs in sorted(groups.items()):
        row = dict(method=m, schedule=sch, kappa=k, T=T, n_seeds=len(rs))
        for key in METRICS:
            x = np.array([float(r[key]) for r in rs])
            row[key] = x.mean()
            row[key + '_sem'] = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        summ.append(row)
    return summ


def best(summ):
    by = defaultdict(list)
    for r in summ:
        by[(r['method'], r['schedule'], r['kappa'])].append(r['regret'])
    choice = {}
    for (m, sch, k), v in by.items():
        score = float(np.mean(v))
        if (m, sch) not in choice or score < choice[(m, sch)][1]:
            choice[(m, sch)] = (k, score)
    return choice


def plot(summ, choice, schedule, metric, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, (col, mk, lab) in STYLE.items():
        sch = 'const' if m == 'mle' else schedule
        if (m, sch) not in choice:
            continue
        k = choice[(m, sch)][0]
        rs = sorted((r for r in summ if r['method'] == m and r['schedule'] == sch and r['kappa'] == k),
                    key=lambda r: r['T'])
        T = np.array([r['T'] for r in rs])
        y = np.array([r[metric] for r in rs])
        e = np.array([r[metric + '_sem'] for r in rs])
        ls = '--' if m == 'mle' else '-'
        label = lab if m == 'mle' else f'{lab} (κ={k:g})'
        ax.plot(T, y, ls, color=col, marker=mk, ms=5, lw=2, label=label)
        ax.fill_between(T, y - e, y + e, color=col, alpha=0.15, lw=0)
    ax.set_xscale('log', base=2)
    if metric in ('regret', 'w1_obs'):
        ax.set_yscale('symlog' if metric == 'regret' else 'log', **({'linthresh': 1} if metric == 'regret' else {}))
    ax.set_xlabel('environment steps T')
    ax.set_ylabel(metric)
    ax.set_title(f'{metric} during online learning, schedule = {schedule} (mean ± SEM)', fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', dpi=150)
    plt.close(fig)


def main():
    out = pathlib.Path(sys.argv[1])
    dst = out / 'online' / 'analysis'
    dst.mkdir(parents=True, exist_ok=True)
    summ = load(out)
    with open(dst / 'summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    choice = best(summ)
    with open(dst / 'best.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'schedule', 'kappa', 'mean_regret_over_refits'])
        for (m, sch), (k, sc) in sorted(choice.items()):
            w.writerow([m, sch, k, sc])
    schedules = sorted({sch for (m, sch) in choice if m != 'mle'})
    for sch in schedules:
        for metric in ('regret', 'w1_obs'):
            plot(summ, choice, sch, metric, dst / f'{metric}__{sch}')
    print(f'wrote {dst}')
    for (m, sch), (k, sc) in sorted(choice.items()):
        print(f'{m:10s} {sch:10s} best kappa {k:g}  mean regret {sc:.1f}')


if __name__ == '__main__':
    main()
