"""Compare hardness estimators with the true h, per point (toy/split_wall.py --dump 1).

  python -m toy.analyze_h runs/.../points.npz [...]

Estimators, all at the training points (raw target units, per output dim):
  s_k{bw}     kernel average of the held-out squared residual, bandwidth bw
  cnt{bw}     s_k - A / N_kde with a global trimmed A (the kde_cnt arm)
  ll{bw}      local-linear leave-one-out: each point's squared error when predicted by a
              kernel-weighted linear fit to its neighbours' targets (itself excluded), corrected
              for the fit's own variance (divided by 1 + (d + 1) / N_kde), then kernel-averaged.
              Data-only: it measures non-linearity at the kernel scale plus noise.
  knn{k}      mean held-out squared residual of the k nearest training points
Points are binned by region and, near the wall, by how far the step lands from it.
"""
import sys

import numpy as np
import torch

from toy.split_wall import kernel_sums, count_h


def loclin_loo(xn, Y, bw, ridge=1e-3, chunk=256):
  """Leave-one-out local-linear prediction error per point and dim."""
  x = torch.as_tensor(xn, dtype=torch.float64)
  y = torch.as_tensor(Y, dtype=torch.float64)
  n, d = x.shape
  out = []
  for i in range(0, n, chunk):
    q = x[i:i + chunk]
    w = torch.exp(-torch.cdist(q, x) ** 2 / (2 * bw * bw))
    idx = torch.arange(i, min(i + chunk, n))
    w[torch.arange(len(q)), idx] = 0.0                    # leave the point itself out
    Z = torch.cat([torch.ones(n, 1, dtype=x.dtype), x], 1)           # [n, d+1]
    Zc = Z[None] - torch.cat([torch.zeros(len(q), 1, dtype=x.dtype), q], 1)[:, None]  # centred
    A = torch.einsum('bn,bnk,bnl->bkl', w, Zc, Zc) + ridge * torch.eye(d + 1, dtype=x.dtype)
    B = torch.einsum('bn,bnk,nj->bkj', w, Zc, y)
    beta = torch.linalg.solve(A, B)                       # [b, d+1, out]
    pred = beta[:, 0]                                     # intercept = value at q
    out.append((pred - y[idx]) ** 2)
  return torch.cat(out).numpy()


def main(paths):
  for path in paths:
    z = np.load(path)
    xn, Y, hit, reach = z['xn'], z['Y'], z['hit'], z['reach']
    n, ht = int(z['n']), z['h_true']
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    est = {}
    for bw in (0.1, 0.3):
      nk, sk = kernel_sums(T(xn), T(xn), bw, T(z['s_full']))
      est[f's_k{bw}'] = sk.numpy()
      est[f'cnt{bw}'] = count_h(sk, nk.clamp(min=1.0), torch.full((2,), 1e-7))[0].numpy()
      ll = loclin_loo(xn, Y, bw) / (1.0 + 4.0 / nk.clamp(min=1.0).numpy()[:, None])
      est[f'll{bw}'] = kernel_sums(T(xn), T(xn), bw, T(ll))[1].numpy()
    d2 = torch.cdist(T(xn), T(xn))
    for k in (8, 32):
      nn = d2.topk(k + 1, largest=False).indices[:, 1:]
      est[f'knn{k}'] = z['s_full'][nn.numpy()].mean(1)
    if 'J_mem' in z:                                  # slope-based h (scale arbitrary)
      for nm in ('J_mem', 'J_ens'):
        est[nm] = z[nm]
        est[nm + '_k0.1'] = kernel_sums(T(xn), T(xn), 0.1, T(z[nm]))[1].numpy()
    if 'var_oob' in z:                                # held-out sigma^2 (~ h + e)
      est['sig_oob'] = z['var_oob']
    if 'var_in' in z:                                 # in-sample sigma^2 of the first pass
      est['sig_in'] = z['var_in']
      for bw in (0.05, 0.1):
        est[f'sig_in_k{bw}'] = kernel_sums(T(xn), T(xn), bw, T(z['var_in']))[1].numpy()
    # bins: regions (smooth points), then medium points by distance of the step from the wall
    x0 = z['X'][:, 0]
    bins = {'sparse': (~hit) & (x0 < -1 / 3), 'dense': (~hit) & (abs(x0) < 1 / 3),
            'medium far': (~hit) & (x0 >= 1 / 3) & (reach < 0.8),
            'near wall 0.1-0.2': (~hit) & (reach >= 0.8) & (reach < 0.9),
            'near wall <0.1': (~hit) & (reach >= 0.9), 'wall': hit}
    print(f'\n{path}  (n={n}, noise var {np.round(z["noise_var"], 7).tolist()})')
    print('  median of estimate / true h per dim (dx, dv), divided by the same in the dense')
    print('  region (1 everywhere = right shape); [rank corr with true h, all points]')
    print(f"  {'estimator':10s} " + ' '.join(f'{b:>19s}' for b in bins) + '   rank corr')
    rk = lambda v: np.argsort(np.argsort(v))
    print(f"  {'true h':10s} " + ' '.join(
        f'{np.median(ht[m, 0]):9.1e} {np.median(ht[m, 1]):9.1e}' for m in bins.values()))
    for name, h in est.items():
      # shape only: each estimator's ratio to the true h, divided by its dense-region value
      dn = [np.median(h[bins['dense'], j] / ht[bins['dense'], j]) for j in range(2)]
      ratio = [f'{np.median(h[m, 0] / ht[m, 0]) / dn[0]:9.2g} '
               f'{np.median(h[m, 1] / ht[m, 1]) / dn[1]:9.2g}' for m in bins.values()]
      rho = [np.corrcoef(rk(h[:, j]), rk(ht[:, j]))[0, 1] for j in range(2)]
      print(f'  {name:10s} ' + ' '.join(ratio) + f'   {rho[0]:.2f} {rho[1]:.2f}')
    print('  within-bin scatter: interquartile range of log10(estimate / true h), dx dv')
    print('  (0.3 = neighbours typically differ 2x; 1 = 10x)')
    for name, h in est.items():
      iqr = []
      for m in bins.values():
        for j in range(2):
          q = np.percentile(np.log10(np.maximum(h[m, j], 1e-30) / ht[m, j]), [25, 75])
          iqr.append(f'{q[1] - q[0]:4.2f}')
      print(f'  {name:10s} ' + ' '.join(f'{iqr[2*b]:>9s} {iqr[2*b+1]:>9s}'
                                         for b in range(len(bins))))
    print('  points per bin: ' + ', '.join(f'{b} {int(m.sum())}' for b, m in bins.items()))


if __name__ == '__main__':
  main(sys.argv[1:])
