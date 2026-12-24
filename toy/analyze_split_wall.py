"""Summarize the Stage 0 sweep (toy/split_wall.py): per N and arm, lambda chosen by the mean
validation error over seeds; test error by region (mean +- SEM over seeds), relative to the
unpenalized arm; and the split diagnostics (h, e, N_eff by region) of the unpenalized arm.

  python -m toy.analyze_split_wall ../runs/toy/split_wall/sweep
"""
import collections
import glob
import json
import pathlib
import sys

import numpy as np

CATS = ['sparse', 'dense', 'medium', 'wall']


def main(root):
  runs = collections.defaultdict(list)
  for f in glob.glob(f'{root}/n*/*/metrics.json'):
    d = json.loads(pathlib.Path(f).read_text())
    runs[(d['n'], d['kind'], d['lam'])].append(d)
  ns = sorted({k[0] for k in runs})
  summary = {}
  for n in ns:
    print(f'\nN = {n}')
    best = {}
    for kind in ['none', 'gp_exact', 'fisher_full', 'fisher_split']:
      cands = [(np.mean([d['val_err'] for d in v]), lam) for (nn, k, lam), v in runs.items()
               if nn == n and k == kind]
      if cands:
        best[kind] = min(cands)[1]
    base = {c: np.mean([d['test'][c]['err'] for d in runs[(n, 'none', best['none'])]])
            for c in CATS}
    print(f"  {'arm':14s} {'lam':>7s} {'val':>8s} " + ' '.join(f'{c:>17s}' for c in CATS))
    for kind, lam in best.items():
      v = runs[(n, kind, lam)]
      row = {}
      cells = []
      for c in CATS:
        x = np.array([d['test'][c]['err'] for d in v])
        row[c] = dict(mean=float(x.mean()), sem=float(x.std(ddof=1) / np.sqrt(len(x)))
                      if len(x) > 1 else 0.0, rel=float(x.mean() / base[c]))
        cells.append(f"{x.mean():.4g} ({x.mean() / base[c]:.2f})")
      val = np.mean([d['val_err'] for d in v])
      print(f'  {kind:14s} {lam:7.0e} {val:8.4g} ' + ' '.join(f'{s:>17s}' for s in cells))
      summary.setdefault(str(n), {})[kind] = dict(lam=lam, seeds=len(v), val=float(val),
                                                  test=row)
    v = runs[(n, 'none', best['none'])]
    diag = {c: {k: float(np.mean([d['train_split'][c][k] for d in v if d['train_split'][c]]))
                for k in ('h_over_floor', 'e_rel', 'neff', 'density')} for c in CATS}
    rho = float(np.mean([d['train_split']['spearman_logneff_density_smooth'] for d in v]))
    print('  split (none arm, training points): ' + '; '.join(
        f"{c}: h/floor {diag[c]['h_over_floor']:.3g}, e {diag[c]['e_rel']:.2g}, "
        f"Neff {diag[c]['neff']:.3g}" for c in CATS) + f'; rho(Neff, density) {rho:.2f}')
    summary[str(n)]['split_none'] = dict(diag, rho=rho)
  pathlib.Path(root, 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
  main(sys.argv[1])
