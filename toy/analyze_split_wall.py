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
KINDS = ['none', 'gp_exact', 'fisher_full', 'fisher_split_dis', 'fisher_split', 'fisher_h',
         'fisher_h_dec', 'fisher_split_net', 'fisher_h_net', 'oracle_split', 'oracle_h',
         'dens_true', 'kde_true0.3', 'kde_true0.5', 'kde_est0.3', 'kde_est0.5',
         'kde_cnt0.3', 'kde_sig0.3', 'kde_fexact0.3', 'kde_sig0.3b',
         'kde_true0.3k1', 'kde_sigk0.3b']


def main(root):
  runs = collections.defaultdict(list)
  for f in glob.glob(f'{root}/n*/*/metrics.json'):
    d = json.loads(pathlib.Path(f).read_text())
    kind = d['kind']
    if kind in ('kde_true', 'kde_est', 'kde_cnt', 'kde_sig', 'kde_sigk', 'kde_fexact'):
      # tag the kernel bandwidth, balanced measuring model, and a non-default oracle k
      kind = (f"{kind}{d['bw']}" + ('b' if d.get('balance') else '')
              + (f"k{d['knn']}" if d.get('knn', 32) != 32 else ''))
    runs[(d['n'], kind, d['lam'])].append(d)
  ns = sorted({k[0] for k in runs})
  summary = {}
  for n in ns:
    print(f'\nN = {n}')
    # lambda by the mean over regions of log(validation error / unpenalized), so the wall's
    # large absolute error does not decide the choice alone
    vbase = {c: np.mean([d['val_cat'][c] for d in runs[(n, 'none', 0.0)]]) for c in CATS}
    score = lambda v: np.mean([np.log(np.mean([d['val_cat'][c] for d in v]) / vbase[c])
                               for c in CATS])
    best = {}
    for kind in KINDS:
      cands = [(score(v), lam) for (nn, k, lam), v in runs.items() if nn == n and k == kind]
      if cands:
        best[kind] = min(cands)[1]
    base = {c: np.mean([d['test'][c]['err'] for d in runs[(n, 'none', best['none'])]])
            for c in CATS}
    print(f"  (* = lambda at the edge of its grid)")
    print(f"  {'arm':14s} {'lam':>7s} {'vscore':>8s} " + ' '.join(f'{c:>17s}' for c in CATS))
    for kind, lam in best.items():
      v = runs[(n, kind, lam)]
      row = {}
      cells = []
      for c in CATS:
        x = np.array([d['test'][c]['err'] for d in v])
        row[c] = dict(mean=float(x.mean()), sem=float(x.std(ddof=1) / np.sqrt(len(x)))
                      if len(x) > 1 else 0.0, rel=float(x.mean() / base[c]))
        cells.append(f"{x.mean():.4g} ({x.mean() / base[c]:.2f})")
      val = score(v)
      grid = sorted({k[2] for k in runs if k[0] == n and k[1] == kind})
      edge = '*' if kind != 'none' and lam in (grid[0], grid[-1]) else ' '
      print(f'  {kind:14s} {lam:7.0e}{edge}{val:8.4g} ' + ' '.join(f'{s:>17s}' for s in cells))
      summary.setdefault(str(n), {})[kind] = dict(lam=lam, seeds=len(v), val=float(val),
                                                  test=row)
    v = runs[(n, 'none', best['none'])]
    for name in ('train_split', 'train_split_dis', 'train_split_net', 'train_split_oracle'):
      if name not in v[0]:
        continue
      diag = {c: {k: float(np.median([d[name][c][k] for d in v if d[name][c]]))
                  for k in ('h_over_floor', 'e_rel', 'neff', 'density')} for c in CATS}
      rho = float(np.mean([d[name]['spearman_logneff_density_smooth'] for d in v]))
      print(f'  {name} (none arm): ' + '; '.join(
          f"{c}: h/floor {diag[c]['h_over_floor']:.3g}, e {diag[c]['e_rel']:.2g}, "
          f"Neff {diag[c]['neff']:.3g}" for c in CATS) + f'; rho(Neff, density) {rho:.2f}')
      summary[str(n)][name] = dict(diag, rho=rho)
  # one lambda for all N (chosen by the mean score over N): tests whether a decay is needed
  print('\nOne lambda across N (mean over N of the region-averaged log relative val error):')
  for kind in KINDS[1:]:
    lams = sorted({k[2] for k in runs if k[1] == kind})
    def score_all(lam):
      out = []
      for n in ns:
        vb = {c: np.mean([d['val_cat'][c] for d in runs[(n, 'none', 0.0)]]) for c in CATS}
        v = runs.get((n, kind, lam))
        if not v:
          return np.inf
        out.append(np.mean([np.log(np.mean([d['val_cat'][c] for d in v]) / vb[c])
                            for c in CATS]))
      return float(np.mean(out)), out
    if not lams:
      continue
    res = {lam: score_all(lam) for lam in lams}
    lam = min(res, key=lambda l: res[l][0] if isinstance(res[l], tuple) else np.inf)
    if isinstance(res[lam], tuple):
      print(f'  {kind:16s} lam {lam:.0e}: mean {res[lam][0]:+.3f}, per N ' +
            ' '.join(f'{x:+.3f}' for x in res[lam][1]))
  pathlib.Path(root, 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
  main(sys.argv[1])
