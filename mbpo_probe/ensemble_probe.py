"""Static GP vs Fisher probe on an MBPO-style Gaussian ensemble world model.

The model mirrors MBRL-Lib's GaussianMLP as MBPO uses it (Janner et al. 2019; Pineda et
al. 2021): an ensemble of 7 MLPs (4 hidden layers of 200 units, SiLU) mapping the
normalized [state, action] to the mean and log-variance of [next state - state, reward],
with MBRL-Lib's soft log-variance bounds (max 0.5, min -10, fixed), Gaussian NLL loss,
AdamW, independent shuffles per member and early stopping on a held-out split. It is fit
on a fixed offline dataset (Minari's D4RL MuJoCo simple + medium) rather than inside MBPO.

Penalties, on held-out states, per member, with u the state block of the input:
  GP        ||d mu / d u||_F^2                       (GPLD's MBPO port: mean state change)
  F_mean    sum_i ||d mu_i / d u||^2 / sigma_i^2     (Fisher trace, mean part)
  F_var     1/2 sum_i ||d log sigma_i^2 / d u||^2    (Fisher trace, variance part)
  F         F_mean + F_var = tr F of N(mu, diag sigma^2) in u
over the state outputs only (reward excluded, as in the port). u is the normalized
input; '_raw' variants differentiate with respect to the raw state instead.

Reported at several training stages: ratio F / GP (ratio of means; 10/50/90th
percentiles of per-point ratios), Spearman rank correlation over points, the share of F
from the variance term, how concentrated each penalty is on its top output dimension,
the spread of predicted variances across dimensions, and the cosines between the
parameter gradients of GP, F and F_mean.

Usage: python -m mbpo_probe.ensemble_probe --env hopper --out ../runs/mbpo_probe/hopper
"""
import argparse
import csv
import json
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as tF
from torch.func import functional_call, jacrev, vmap  # noqa: F401

E, HID, LAYERS = 7, 200, 4
MAX_LV, MIN_LV = 0.5, -10.0


def load_data(env, root):
  import minari
  os.environ.setdefault('MINARI_DATASETS_PATH', root)
  obs, act, nxt, rew = [], [], [], []
  for q in ('simple', 'medium'):
    ds = minari.load_dataset(f'mujoco/{env}/{q}-v0')
    for ep in ds.iterate_episodes():
      o = ep.observations
      obs.append(o[:-1]); nxt.append(o[1:]); act.append(ep.actions); rew.append(ep.rewards)
  return (np.concatenate(obs).astype(np.float32), np.concatenate(act).astype(np.float32),
          np.concatenate(nxt).astype(np.float32), np.concatenate(rew).astype(np.float32))


class Ensemble(torch.nn.Module):
  def __init__(self, din, dout):
    super().__init__()
    sizes = [din] + [HID] * LAYERS + [2 * dout]
    self.W = torch.nn.ParameterList()
    self.b = torch.nn.ParameterList()
    for a, c in zip(sizes[:-1], sizes[1:]):
      w = torch.empty(E, a, c)
      for e in range(E):
        torch.nn.init.trunc_normal_(w[e], std=1 / (2 * np.sqrt(a)))
      self.W.append(torch.nn.Parameter(w))
      self.b.append(torch.nn.Parameter(torch.zeros(E, 1, c)))
    self.dout = dout

  def forward(self, x):            # x [E, B, din] -> mean, logvar [E, B, dout]
    h = x
    for i in range(len(self.W)):
      h = torch.baddbmm(self.b[i], h, self.W[i])
      if i < len(self.W) - 1:
        h = tF.silu(h)
    mean, lv = h[..., :self.dout], h[..., self.dout:]
    lv = MAX_LV - tF.softplus(MAX_LV - lv)
    lv = MIN_LV + tF.softplus(lv - MIN_LV)
    return mean, lv


def member_fn(model, e, x):
  """One member on one input [din] -> (mean [dout], logvar [dout]); differentiable in the
  model's parameters (used inside jacrev for the input Jacobian)."""
  h = x
  for i in range(len(model.W)):
    h = h @ model.W[i][e] + model.b[i][e, 0]
    if i < len(model.W) - 1:
      h = tF.silu(h)
  mean, lv = h[:model.dout], h[model.dout:]
  lv = MAX_LV - tF.softplus(MAX_LV - lv)
  lv = MIN_LV + tF.softplus(lv - MIN_LV)
  return mean, lv


def penalties(model, x, ds, in_std):
  """Per member and point: GP, F_mean, F_var (normalized input) and raw-state variants.
  x: [E, n, din] normalized inputs. Returns dict of [E, n] tensors plus [E, n, ds]
  per-output-dimension contributions and the predicted variances."""
  out = {k: [] for k in ('gp', 'f_mean', 'f_var', 'gp_raw', 'f_mean_raw', 'f_var_raw',
                         'gp_dim', 'f_dim', 'var')}
  for e in range(E):
    def fn(xi, e=e):
      m, lv = member_fn(model, e, xi)
      return m[:ds], lv[:ds]
    jm, jl = vmap(jacrev(fn))(x[e])           # [n, ds, din] each
    _, lv = vmap(fn)(x[e])                      # [n, ds]
    jm, jl = jm[..., :ds], jl[..., :ds]         # with respect to the state block
    inv = torch.exp(-lv)
    for suffix, scale in (('', None), ('_raw', in_std)):
      a, b = (jm, jl) if scale is None else (jm / scale, jl / scale)
      rm, rl = (a ** 2).sum(-1), (b ** 2).sum(-1)       # [n, ds] per output dim
      out['gp' + suffix].append(rm.sum(-1))
      out['f_mean' + suffix].append((rm * inv).sum(-1))
      out['f_var' + suffix].append(0.5 * rl.sum(-1))
      if scale is None:
        out['gp_dim'].append(rm)
        out['f_dim'].append(rm * inv + 0.5 * rl)
    out['var'].append(torch.exp(lv))
  return {k: torch.stack(v) for k, v in out.items()}


def spearman(a, b):
  ra = np.argsort(np.argsort(a)).astype(np.float64)
  rb = np.argsort(np.argsort(b)).astype(np.float64)
  return float(np.corrcoef(ra, rb)[0, 1])


def flat_grad(loss, params):
  g = torch.autograd.grad(loss, params, retain_graph=True)
  return torch.cat([x.reshape(-1) for x in g])


def cos(a, b):
  return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def probe(model, xh, ds, in_std, ngrad):
  with torch.no_grad():
    p = penalties(model, xh, ds, in_std)
  P = {k: v.cpu().numpy() for k, v in p.items()}
  f = P['f_mean'] + P['f_var']
  f_raw = P['f_mean_raw'] + P['f_var_raw']
  gp, ratio = P['gp'], (P['f_mean'] + P['f_var']) / np.maximum(P['gp'], 1e-30)
  top = lambda d: float(np.mean(d.max(-1) / np.maximum(d.sum(-1), 1e-30)))
  var = P['var']                                   # [E, n, ds]
  row = {
      'gp': float(gp.mean()), 'fisher': float(f.mean()),
      'ratio_of_means': float(f.mean() / gp.mean()),
      'ratio_q10': float(np.quantile(ratio, 0.1)), 'ratio_q50': float(np.quantile(ratio, 0.5)),
      'ratio_q90': float(np.quantile(ratio, 0.9)),
      'ratio_raw_of_means': float(f_raw.mean() / P['gp_raw'].mean()),
      'spearman': float(np.mean([spearman(gp[e], f[e]) for e in range(E)])),
      'spearman_raw': float(np.mean([spearman(P['gp_raw'][e], f_raw[e]) for e in range(E)])),
      'spearman_fmean': float(np.mean([spearman(gp[e], P['f_mean'][e]) for e in range(E)])),
      'var_share': float(P['f_var'].mean() / f.mean()),
      'gp_top_dim_share': top(P['gp_dim']), 'f_top_dim_share': top(P['f_dim']),
      'var_dim_spread_log10': float(np.mean(np.log10(var.max(-1) / var.min(-1)))),
      'var_point_spread_log10': float(np.mean(np.log10(
          np.quantile(var, 0.9, axis=1) / np.quantile(var, 0.1, axis=1)))),
  }
  # Parameter-gradient cosines on a smaller batch (second order).
  params = [q for q in model.parameters()]
  xs = xh[:, :ngrad]
  pg = penalties(model, xs, ds, in_std)
  g_gp = flat_grad(pg['gp'].mean(), params)
  g_f = flat_grad((pg['f_mean'] + pg['f_var']).mean(), params)
  g_fm = flat_grad(pg['f_mean'].mean(), params)
  row.update(cos_gp_f=cos(g_gp, g_f), cos_gp_fmean=cos(g_gp, g_fm), cos_fmean_f=cos(g_fm, g_f))
  return row


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--env', required=True, choices=['hopper', 'walker2d', 'halfcheetah'])
  ap.add_argument('--out', required=True)
  ap.add_argument('--data-root', default='../runs/mbpo_probe/minari')
  ap.add_argument('--n-train', type=int, default=400000)
  ap.add_argument('--n-hold', type=int, default=20000)
  ap.add_argument('--epochs', type=int, default=60)
  ap.add_argument('--patience', type=int, default=5)
  ap.add_argument('--batch', type=int, default=256)
  ap.add_argument('--lr', type=float, default=1e-3)
  ap.add_argument('--wd', type=float, default=5e-5)
  ap.add_argument('--probe-epochs', type=int, nargs='+', default=[1, 5, 20])
  ap.add_argument('--n-probe', type=int, default=1024)
  ap.add_argument('--n-grad', type=int, default=256)
  ap.add_argument('--seed', type=int, default=0)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'

  obs, act, nxt, rew = load_data(args.env, str(pathlib.Path(args.data_root).resolve()))
  ok = np.isfinite(obs).all(1) & np.isfinite(nxt).all(1)
  obs, act, nxt, rew = obs[ok], act[ok], nxt[ok], rew[ok]
  idx = rng.permutation(len(obs))
  tr, ho = idx[:args.n_train], idx[args.n_train:args.n_train + args.n_hold]
  x = np.concatenate([obs, act], 1)
  y = np.concatenate([nxt - obs, rew[:, None]], 1)
  mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
  xn = (x - mu) / sd
  ds = obs.shape[1]
  dstd = y[tr, :ds].std(0)
  meta = dict(env=args.env, n=len(obs), ds=ds, da=act.shape[1],
              delta_std=dstd.tolist(), delta_std_ratio=float(dstd.max() / dstd.min()))
  print(json.dumps(meta), flush=True)
  (out / 'meta.json').write_text(json.dumps(meta, indent=1))

  T = lambda a: torch.tensor(a, device=dev)
  Xtr, Ytr, Xho, Yho = T(xn[tr]), T(y[tr]), T(xn[ho]), T(y[ho])
  in_std = T(sd[:ds])
  model = Ensemble(x.shape[1], y.shape[1]).to(dev)
  opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
  pidx = torch.tensor(rng.choice(len(ho), args.n_probe, replace=False), device=dev)
  xprobe = Xho[pidx][None].expand(E, -1, -1).contiguous()

  def holdout_mse():
    with torch.no_grad():
      m, _ = model(Xho[None].expand(E, -1, -1))
      return ((m - Yho[None]) ** 2).mean((1, 2))        # per member

  rows, best, bad = [], None, 0
  steps = len(tr) // args.batch
  todo = sorted(set(args.probe_epochs))

  def do_probe(ep, tag):
    t0 = time.time()
    row = dict(env=args.env, epoch=ep, tag=tag, holdout_mse=float(holdout_mse().mean()),
               **probe(model, xprobe, ds, in_std, args.n_grad))
    rows.append(row)
    print(f'[{args.env} {tag} ep{ep}] mse {row["holdout_mse"]:.4f} F/GP {row["ratio_of_means"]:.2f} '
          f'[{row["ratio_q10"]:.2f}, {row["ratio_q90"]:.2f}] rho {row["spearman"]:.3f} '
          f'var_share {row["var_share"]:.2f} topdim GP {row["gp_top_dim_share"]:.2f} '
          f'F {row["f_top_dim_share"]:.2f} cos(GP,F) {row["cos_gp_f"]:.3f} '
          f'cos(GP,Fmean) {row["cos_gp_fmean"]:.3f} ({time.time() - t0:.0f}s)', flush=True)

  do_probe(0, 'init')
  for ep in range(1, args.epochs + 1):
    perms = torch.stack([torch.randperm(len(tr), device=dev) for _ in range(E)])
    t0 = time.time()
    for s in range(steps):
      b = perms[:, s * args.batch:(s + 1) * args.batch]
      m, lv = model(Xtr[b])
      loss = (((m - Ytr[b]) ** 2) * torch.exp(-lv) + lv).mean()
      opt.zero_grad()
      loss.backward()
      opt.step()
    h = holdout_mse()
    score = float(h.mean())
    print(f'[{args.env}] epoch {ep} nll {loss.item():.3f} holdout mse {score:.4f} '
          f'({time.time() - t0:.0f}s)', flush=True)
    if todo and ep == todo[0]:
      do_probe(ep, 'train')
      todo.pop(0)
    if best is None or score < best - 1e-4 * abs(best):
      best, bad = score, 0
      torch.save(model.state_dict(), out / 'best.pt')
    else:
      bad += 1
      if bad >= args.patience:
        break
  model.load_state_dict(torch.load(out / 'best.pt'))
  do_probe(ep, 'final')
  with open(out / 'probe.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print(f'wrote {out / "probe.csv"}')


if __name__ == '__main__':
  main()
