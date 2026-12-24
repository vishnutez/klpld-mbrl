"""Stage 0 of notes/fisher_split_plan.md: a point mass hitting a wall, learned by the same
penalized Gaussian ensemble as PETS/MBPO, with the held-out variance split.

System (deterministic): state s = (x, v), action a in [-1, 1], dt = 0.1,
  v' = v + dt (2a - 3 sin(4x) cos(1.5v) - 0.5 v),  x' = x + dt v';
  if x' > 1 (the wall): x' = 2 - x', v' = -0.8 v'.
Target: s' - s. Smooth away from the wall; Delta x and Delta v jump where the step reaches it.

Training states are drawn unevenly in x: [-1, -1/3) sparse (10%), [-1/3, 1/3) dense (60%),
[1/3, 1] medium (30%, contains the wall band); v ~ U[-2, 2], a ~ U[-1, 1].
Test points are uniform over the box, labelled wall (the step reaches the wall) or by region.

Each point is held out from 2 of the 7 members (split.fold_mask), for every arm. fisher_split
fits twice: an unpenalized pass to measure e and h on the training points, then a fresh
penalized pass with those weights fixed. After training, every arm gets a held-out sigma fit
(means unchanged) for the calibration metrics.

  python -m toy.split_wall --n 3000 --kind fisher_split --lam 1e-3 --seed 0 --out ...
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

from mbpo_probe import split
from mbpo_probe.penalized import PenalizedGaussianMLP

DT, WALL, REST = 0.1, 1.0, 0.8
REGIONS = {'sparse': (-1.0, -1 / 3, 0.10), 'dense': (-1 / 3, 1 / 3, 0.60),
           'medium': (1 / 3, 1.0, 0.30)}


def step(s, a):
  x, v = s[:, 0], s[:, 1]
  v2 = v + DT * (2 * a[:, 0] - 3 * np.sin(4 * x) * np.cos(1.5 * v) - 0.5 * v)
  x2 = x + DT * v2
  hit = x2 > WALL
  x2 = np.where(hit, 2 * WALL - x2, x2)
  v2 = np.where(hit, -REST * v2, v2)
  return np.stack([x2, v2], 1), hit


def sample(n, rng, uniform=False):
  if uniform:
    x = rng.uniform(-1, 1, n)
  else:
    r = rng.choice(3, size=n, p=[v[2] for v in REGIONS.values()])
    lo = np.array([v[0] for v in REGIONS.values()])[r]
    hi = np.array([v[1] for v in REGIONS.values()])[r]
    x = rng.uniform(lo, hi)
  s = np.stack([x, rng.uniform(-2, 2, n)], 1)
  a = rng.uniform(-1, 1, (n, 1))
  s2, hit = step(s, a)
  return np.concatenate([s, a], 1), s2 - s, hit


def region_of(x):
  return np.select([x < -1 / 3, x < 1 / 3], [0, 1], 2)


def density(x, n):
  """Expected training points per unit volume of (x, v, a) at x, for n points."""
  frac = np.array([v[2] for v in REGIONS.values()])
  width = np.array([v[1] - v[0] for v in REGIONS.values()])
  return n * (frac / width)[region_of(x)] / (4.0 * 2.0)


def build(kind, lam, device):
  return PenalizedGaussianMLP(
      in_size=3, out_size=2, device=device, num_layers=3, ensemble_size=7, hid_size=64,
      deterministic=False, propagation_method=None, learn_logvar_bounds=False,
      activation_fn_cfg={'_target_': 'torch.nn.SiLU'}, pen_kind=kind, pen_lam0=lam,
      pen_c=1e30, pen_frac=0.5, obs_size=2).to(device)


def run(args):
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  X, Y, hit = sample(args.n, rng)
  Xt_np, Yt_np, hit_t = sample(args.n_test, np.random.default_rng(10_000 + args.seed),
                               uniform=True)
  mx, sx = X.mean(0), X.std(0)                      # input normalization (training data)
  T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
  x, y, xt = T((X - mx) / sx), T(Y), T((Xt_np - mx) / sx)
  mask = split.fold_mask(args.n, 7, args.heldout, rng)
  floor = T(args.floor * Y.var(0))
  batch = min(256, max(32, args.n // 8))
  out = dict(vars(args), batch=batch)

  def fit(kind, lam, yy):
    m = build(kind, lam, dev)
    split.train_members(m, x, yy, mask, args.steps, batch, rng=rng)
    return m

  t0 = time.time()
  if args.kind == 'fisher_split':
    m0 = fit('none', 0.0, y)
    split.fit_sigma_heldout(m0, x, y, mask, args.sigma_steps, batch, rng=rng)
    meas = split.measure(m0, x, mask, floor)
    wq = torch.quantile(meas['w'], torch.tensor([0.5, 0.9, 0.99, 1.0], device=dev), dim=0)
    out['w_quantiles_per_dim'] = wq.T.cpu().numpy().tolist()
    out['h_at_floor_frac'] = float((meas['h'] <= floor * 1.0001).float().mean())
    model = fit('fisher_split', args.lam, torch.cat([y, meas['w']], 1))
  else:
    model = fit(args.kind, args.lam, y)
  mu_t, var_insample = split.predict_members(model, xt)
  split.fit_sigma_heldout(model, x, y, mask, args.sigma_steps, batch, rng=rng)
  _, var_held = split.predict_members(model, xt)
  out['seconds'] = time.time() - t0

  # test metrics: error of the ensemble mean, normalized per dim by the test target variance
  yt = T(Yt_np)
  vt = yt[torch.as_tensor(~hit_t, device=dev)].var(0)
  err = (((mu_t.mean(0) - yt) ** 2) / vt).mean(1).cpu().numpy()
  z2_in = (((mu_t - yt) ** 2) / var_insample).mean((0, 2)).cpu().numpy()
  z2_held = (((mu_t - yt) ** 2) / var_held).mean((0, 2)).cpu().numpy()
  cats = {'wall': hit_t}
  for r, name in enumerate(REGIONS):
    cats[name] = (~hit_t) & (region_of(Xt_np[:, 0]) == r)
  out['test'] = {c: dict(n=int(k.sum()), err=float(err[k].mean()),
                         z2_insample=float(z2_in[k].mean()),
                         z2_heldout=float(z2_held[k].mean())) for c, k in cats.items()}
  out['test']['all'] = dict(n=len(err), err=float(err.mean()))
  # validation: a fresh draw from the training distribution, for choosing lambda
  Xv, Yv, _ = sample(args.n_test, np.random.default_rng(20_000 + args.seed))
  mu_v, _ = split.predict_members(model, T((Xv - mx) / sx))
  out['val_err'] = float((((mu_v.mean(0) - T(Yv)) ** 2) / vt).mean())

  # diagnostics of the split on the training points (the final model, held-out sigma)
  d = split.measure(model, x, mask, floor)
  neff = (d['h'] / d['e'].clamp(min=1e-30)).mean(1).cpu().numpy()
  hh = (d['h'] / floor).mean(1).cpu().numpy()
  ee = (d['e'] / T(Y.var(0))).mean(1).cpu().numpy()
  tr = {'wall': hit}
  for r, name in enumerate(REGIONS):
    tr[name] = (~hit) & (region_of(X[:, 0]) == r)
  dens = density(X[:, 0], args.n)
  out['train_split'] = {c: dict(n=int(k.sum()), h_over_floor=float(np.median(hh[k])),
                                e_rel=float(np.median(ee[k])),
                                neff=float(np.median(neff[k])),
                                density=float(np.median(dens[k]))) if k.any() else None
                        for c, k in tr.items()}
  smooth = ~hit
  rk = lambda v: np.argsort(np.argsort(v))
  out['train_split']['spearman_logneff_density_smooth'] = float(
      np.corrcoef(rk(neff[smooth]), rk(dens[smooth]))[0, 1])
  p = pathlib.Path(args.out)
  p.mkdir(parents=True, exist_ok=True)
  (p / 'metrics.json').write_text(json.dumps(out, indent=1))
  print(json.dumps({k: out[k] for k in ('n', 'kind', 'lam', 'seed', 'seconds')}),
        {c: round(v['err'], 5) for c, v in out['test'].items()}, flush=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--n', type=int, default=3000)
  ap.add_argument('--kind', default='none',
                  choices=['none', 'gp_exact', 'fisher_full', 'fisher_split'])
  ap.add_argument('--lam', type=float, default=0.0)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--heldout', type=int, default=2)
  ap.add_argument('--steps', type=int, default=4000)
  ap.add_argument('--sigma-steps', type=int, default=1500)
  ap.add_argument('--floor', type=float, default=1e-4, help='hardness floor / target var')
  ap.add_argument('--n-test', type=int, default=20000)
  ap.add_argument('--out', required=True)
  run(ap.parse_args())


if __name__ == '__main__':
  main()
