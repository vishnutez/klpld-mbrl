"""Summaries and figures for toy/contact_switch.py.

Usage: python -m toy.analyze_contact_switch --root ../runs/toy/contact_switch
Reads <root>/slope*_*/results.csv and profiles.csv; writes <root>/analysis/.
"""
import argparse
import csv
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {'baseline': ('#257de0', 'Unpenalized'),
         'gp': ('#f2a600', 'GP (GPLD), λ'),
         'fisher': ('#ee7fac', 'Fisher (KLPLD), λ/4')}
METRICS = [
    ('err_edge', 'KL(q‖p), |x| < 0.01', 'Error at the contact'),
    ('err_far', 'KL(q‖p), |x| > 0.1', 'Error away from the contact'),
    ('sep_across', '‖u(−0.005) − u(+0.005)‖', 'Latent jump across the contact'),
    ('base', 'median ‖u(x−0.005) − u(x+0.005)‖', 'Latent step within a regime'),
]


def load(root, name):
  rows = []
  for f in sorted(root.glob(f'slope*_*/{name}')):
    rows += list(csv.DictReader(open(f)))
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--root', required=True)
  args = ap.parse_args()
  root = pathlib.Path(args.root)
  out = root / 'analysis'
  out.mkdir(exist_ok=True)
  rows = load(root, 'results.csv')
  for r in rows:
    r['base'] = float(r['sep_across']) / float(r['sep_ratio'])

  groups = defaultdict(list)
  for r in rows:
    groups[(float(r['slope']), r['obs'], r['method'], float(r['lam_gp']))].append(r)
  keys = ['err_edge', 'err_near', 'err_far', 'leak', 'sep_across', 'base', 'sep_ratio',
          'stretch_frac', 'pen_gp', 'pen_fisher']
  summary = []
  for (slope, obs, method, lam), rs in sorted(groups.items()):
    row = dict(slope=slope, obs=obs, method=method, lam_gp=lam, n=len(rs))
    for k in keys:
      v = np.array([float(r[k]) for r in rs])
      row[k] = v.mean()
      row[k + '_sem'] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    summary.append(row)
  with open(out / 'summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)

  slopes = sorted({s['slope'] for s in summary}, reverse=True)
  obss = [o for o in ('touch', 'pos') if any(s['obs'] == o for s in summary)]
  obs_label = {'touch': 'position + touch sensor', 'pos': 'position only'}
  for metric, ylabel, title in METRICS:
    fig, axes = plt.subplots(len(slopes), len(obss), figsize=(4.2 * len(obss), 3.2 * len(slopes)),
                             squeeze=False, sharex=True)
    for i, slope in enumerate(slopes):
      for j, obs in enumerate(obss):
        ax = axes[i, j]
        sel = [s for s in summary if s['slope'] == slope and s['obs'] == obs]
        base = [s for s in sel if s['method'] == 'baseline'][0]
        ax.axhline(base[metric], color=STYLE['baseline'][0], lw=2, ls='--',
                   label=STYLE['baseline'][1])
        ax.axhspan(base[metric] - base[metric + '_sem'], base[metric] + base[metric + '_sem'],
                   color=STYLE['baseline'][0], alpha=0.12, lw=0)
        for m in ('gp', 'fisher'):
          ss = sorted([s for s in sel if s['method'] == m], key=lambda s: s['lam_gp'])
          x = np.array([s['lam_gp'] for s in ss])
          y = np.array([s[metric] for s in ss])
          e = np.array([s[metric + '_sem'] for s in ss])
          ax.plot(x, y, color=STYLE[m][0], lw=2, marker='o', ms=5, label=STYLE[m][1])
          ax.fill_between(x, y - e, y + e, color=STYLE[m][0], alpha=0.18, lw=0)
        ax.set_xscale('log')
        ax.set_title(f'{obs_label[obs]}, slope {slope:g}', fontsize=10)
        ax.grid(alpha=0.25, lw=0.6)
        for side in ('top', 'right'):
          ax.spines[side].set_visible(False)
        if i == len(slopes) - 1:
          ax.set_xlabel('λ (GP); Fisher at λ/4')
        if j == 0:
          ax.set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'{title} (mean ± SEM, 5 seeds)', fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
      fig.savefig(out / f'{metric}.{ext}', dpi=150)
    plt.close(fig)

  prof = load(root, 'profiles.csv')
  lam_show = 0.1
  fig, axes = plt.subplots(2 * len(slopes), len(obss), figsize=(4.2 * len(obss), 2.6 * 2 * len(slopes)),
                           squeeze=False, sharex=True)
  for i, slope in enumerate(slopes):
    for j, obs in enumerate(obss):
      for row, kind, ylabel in ((2 * i, 'speed', '‖du/dx‖'), (2 * i + 1, 'leak', 'mass on wrong regime')):
        ax = axes[row, j]
        for m in ('baseline', 'gp', 'fisher'):
          pts = [p for p in prof if float(p['slope']) == slope and p['obs'] == obs
                 and p['method'] == m and p['kind'] == kind
                 and (m == 'baseline' or abs(float(p['lam_gp']) - lam_show) < 1e-9)]
          if not pts:
            continue
          x = np.array([float(p['x']) for p in pts])
          y = np.array([float(p['y']) for p in pts])
          ax.plot(x, y, color=STYLE[m][0], lw=2, label=STYLE[m][1])
        ax.set_yscale('log')
        ax.axvline(0, color='0.6', lw=0.8, ls=':')
        ax.grid(alpha=0.25, lw=0.6)
        for side in ('top', 'right'):
          ax.spines[side].set_visible(False)
        if j == 0:
          ax.set_ylabel(ylabel)
        if row == 0:
          ax.set_title(obs_label[obs], fontsize=10)
        ax.text(0.02, 0.95, f'slope {slope:g}', transform=ax.transAxes, fontsize=8, va='top')
  for ax in axes[-1]:
    ax.set_xlabel('x (contact at 0)')
  axes[0, 0].legend(frameon=False, fontsize=8)
  fig.suptitle(f'Latent speed and leakage near the contact (seed 0, λ = {lam_show:g})', fontsize=11)
  fig.tight_layout()
  for ext in ('png', 'pdf'):
    fig.savefig(out / f'profiles.{ext}', dpi=150)
  plt.close(fig)
  print(f'wrote {out}')


if __name__ == '__main__':
  main()
