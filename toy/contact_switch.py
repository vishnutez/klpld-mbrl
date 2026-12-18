"""Toy model: does a posterior smoothness penalty blur a contact switch, or make the
encoder separate the two sides of it?

A 1-D physical state x in [-1, 1] has a contact at x = 0. The target next-latent
distribution q(x) over K classes is smooth within each regime and jumps at the
contact: free flight (x > 0) puts its mass on classes near 3.5 + 2x, contact
(x < 0) on classes near 11.5 + 2x. A model mirrors the RSSM posterior:

    observation o(x)  ->  encoder MLP  ->  RMSNorm (fixed norm, as the tokens)  ->  u
    u  ->  head MLP  ->  K logits  ->  softmax with 1% unimix  ->  p

trained on cross-entropy to q, plus lambda times an exact penalty on dp/du at the
training points, with gradients into both the head and the encoder:

    gp      ||dp/du||_F^2                 (GPLD)
    fisher  sum_k ||dp_k/du||^2 / p_k     (tr F, KLPLD)

Two observations: 'pos' = [x] only, and 'touch' = [x, 1{x < 0}], a contact sensor.
--slope sets how fast the target drifts within a regime; at 0 each regime's target is
constant, so the penalty has nothing to act on except the contact itself.
Fisher is run at lambda_GP / 4 (the project's matched-strength convention).

Measured on a dense test grid:
  err_far, err_near, err_edge  mean KL(q || p) for |x| > 0.1, < 0.05, < 0.01
  leak                         mass p puts on the other regime's classes, |x| in [0.005, 0.05]
  sep_ratio                    ||u(-d) - u(+d)|| over the median of the same distance
                               ||u(x - d) - u(x + d)|| away from the contact, d = 0.005
  stretch_frac                 share of the latent path length int ||du/dx|| dx spent in |x| < 0.05
  pen_gp, pen_fisher           both exact penalties on the training points

Usage: python -m toy.contact_switch --out ../runs/toy/contact_switch
"""
import argparse
import csv
import functools
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

K = 16
UNIMIX = 0.01


SLOPE = 2.0   # within-regime drift of the target, classes per unit x (set by --slope)


def targets(x):
  c = jnp.where(x >= 0, 3.5 + SLOPE * x, 11.5 + SLOPE * x)
  k = jnp.arange(K)
  logit = -0.5 * ((k[None] - c[:, None]) / 0.8) ** 2
  return jax.nn.softmax(logit, -1)


def observe(x, obs):
  feats = [x[:, None]]
  if obs == 'touch':
    feats.append((x < 0).astype(jnp.float32)[:, None])
  return jnp.concatenate(feats, -1)


def init_mlp(key, sizes):
  params = []
  for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
    key, sub = jax.random.split(key)
    params.append((jax.random.normal(sub, (a, b)) / np.sqrt(a), jnp.zeros(b)))
  return params


def mlp(params, x):
  for i, (w, b) in enumerate(params):
    x = x @ w + b
    if i < len(params) - 1:
      x = jax.nn.silu(x)
  return x


def encode(enc, o):
  v = mlp(enc, o)
  return v / jnp.sqrt(jnp.mean(v ** 2, -1, keepdims=True) + 1e-6)   # RMSNorm, no scale


def head_probs(head, u):
  return (1 - UNIMIX) * jax.nn.softmax(mlp(head, u), -1) + UNIMIX / K


def penalties(head, u):
  """Exact GP and Fisher penalty per point, from the full Jacobian dp/du [K, d]."""
  jac = jax.vmap(jax.jacrev(lambda v: head_probs(head, v)))(u)     # [n, K, d]
  p = head_probs(head, u)                                          # [n, K]
  row = jnp.sum(jac ** 2, -1)                                      # ||dp_k/du||^2
  return row.sum(-1), (row / p).sum(-1)


def loss_fn(params, x, obs, method, lam):
  enc, head = params
  u = encode(enc, observe(x, obs))
  p = head_probs(head, u)
  ce = -jnp.sum(targets(x) * jnp.log(p), -1).mean()
  if method == 'baseline':
    return ce
  gp, fisher = penalties(head, u)
  return ce + lam * (gp if method == 'gp' else fisher).mean()


@functools.partial(jax.jit, static_argnames=('obs', 'method', 'steps', 'batch', 'd'))
def train(key, xs, lam, obs, method, steps, batch, d, lr):
  k1, k2, k3 = jax.random.split(key, 3)
  in_dim = 2 if obs == 'touch' else 1
  params = (init_mlp(k1, [in_dim, 64, 64, d]), init_mlp(k2, [d, 64, K]))
  opt = optax.adam(lr)
  state = opt.init(params)

  def step(carry, k):
    params, state = carry
    idx = jax.random.randint(k, (batch,), 0, xs.shape[0])
    grads = jax.grad(loss_fn)(params, xs[idx], obs, method, lam)
    updates, state = opt.update(grads, state)
    return (optax.apply_updates(params, updates), state), None

  (params, _), _ = jax.lax.scan(step, (params, state), jax.random.split(k3, steps))
  return params


def evaluate(params, xs_train, obs):
  enc, head = params
  kl = lambda x: jnp.sum(
      targets(x) * (jnp.log(targets(x) + 1e-12) - jnp.log(head_probs(head, encode(enc, observe(x, obs))))), -1)
  grid = jnp.linspace(-1, 1, 4001)
  grid = grid[jnp.abs(grid) > 1e-4]
  err = np.asarray(kl(grid))
  g = np.asarray(grid)
  out = {
      'err_far': float(err[np.abs(g) > 0.1].mean()),
      'err_near': float(err[np.abs(g) < 0.05].mean()),
      'err_edge': float(err[np.abs(g) < 0.01].mean()),
  }
  # Mass on the other regime's classes (0-7 belong to x > 0, 8-15 to x < 0).
  near = g[(np.abs(g) >= 0.005) & (np.abs(g) <= 0.05)]
  p = np.asarray(head_probs(head, encode(enc, observe(jnp.asarray(near), obs))))
  wrong = np.where(near[:, None] >= 0, p[:, 8:].sum(-1, keepdims=True), p[:, :8].sum(-1, keepdims=True))
  out['leak'] = float(wrong.mean() - UNIMIX / 2)   # unimix alone puts 0.5% there
  # Separation across the contact against the same step elsewhere.
  d = 0.005
  u = lambda x: np.asarray(encode(enc, observe(jnp.asarray(x, jnp.float32), obs)))
  across = np.linalg.norm(u([-d]) - u([d]))
  base_x = np.concatenate([np.linspace(-0.9, -0.1, 200), np.linspace(0.1, 0.9, 200)])
  base = np.median(np.linalg.norm(u(base_x - d) - u(base_x + d), axis=-1))
  out['sep_across'] = float(across)
  out['sep_ratio'] = float(across / base)
  # Share of latent path length near the contact (includes the jump at 0).
  fine = np.linspace(-1, 1, 20001)
  seg = np.linalg.norm(np.diff(u(fine), axis=0), axis=-1)
  mid = 0.5 * (fine[1:] + fine[:-1])
  out['stretch_frac'] = float(seg[np.abs(mid) < 0.05].sum() / seg.sum())
  gp, fisher = penalties(head, encode(enc, observe(xs_train, obs)))
  out['pen_gp'] = float(gp.mean())
  out['pen_fisher'] = float(fisher.mean())
  return out


def profiles(params, obs):
  """Leak and latent speed ||du/dx|| along x, for plots."""
  enc, head = params
  x = np.linspace(-0.25, 0.25, 2001)
  u = np.asarray(encode(enc, observe(jnp.asarray(x, jnp.float32), obs)))
  speed = np.linalg.norm(np.diff(u, axis=0), axis=-1) / np.diff(x)
  p = np.asarray(head_probs(head, encode(enc, observe(jnp.asarray(x, jnp.float32), obs))))
  wrong = np.where(x >= 0, p[:, 8:].sum(-1), p[:, :8].sum(-1))
  return x, wrong, 0.5 * (x[1:] + x[:-1]), speed


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--out', required=True)
  ap.add_argument('--seeds', type=int, default=5)
  ap.add_argument('--steps', type=int, default=6000)
  ap.add_argument('--batch', type=int, default=256)
  ap.add_argument('--n', type=int, default=2048)
  ap.add_argument('--d', type=int, default=8)
  ap.add_argument('--lr', type=float, default=1e-3)
  ap.add_argument('--slope', type=float, default=2.0)
  ap.add_argument('--obs', nargs='+', default=['touch', 'pos'])
  ap.add_argument('--lams', type=float, nargs='+',
                  default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
  args = ap.parse_args()
  global SLOPE
  SLOPE = args.slope
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)

  rows, keep = [], {}
  for seed in range(args.seeds):
    xs = jax.random.uniform(jax.random.PRNGKey(1000 + seed), (args.n,), minval=-1, maxval=1)
    for obs in args.obs:
      configs = [('baseline', 0.0, 0.0)] + [
          (m, lg, lg / 4 if m == 'fisher' else lg) for lg in args.lams for m in ('gp', 'fisher')]
      for method, lam_gp, lam in configs:
        t0 = time.time()
        params = train(jax.random.PRNGKey(seed), xs, lam, obs, method,
                       args.steps, args.batch, args.d, args.lr)
        row = dict(slope=args.slope, obs=obs, method=method, lam_gp=lam_gp, lam=lam, seed=seed,
                   **evaluate(params, xs, obs))
        rows.append(row)
        keep[(obs, method, lam_gp, seed)] = params
        print(f'{obs:5s} {method:8s} lam_gp={lam_gp:<6g} s{seed}  far {row["err_far"]:.4f} '
              f'near {row["err_near"]:.3f} leak {row["leak"]:.3f} sep {row["sep_ratio"]:.1f} '
              f'stretch {row["stretch_frac"]:.2f} ({time.time() - t0:.0f}s)', flush=True)
  with open(out / 'results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

  prof = []
  for (obs, method, lam_gp, seed), params in keep.items():
    if seed != 0:
      continue
    x, wrong, xm, speed = profiles(params, obs)
    prof += [dict(slope=args.slope, obs=obs, method=method, lam_gp=lam_gp, kind='leak', x=a, y=b)
             for a, b in zip(x, wrong)]
    prof += [dict(slope=args.slope, obs=obs, method=method, lam_gp=lam_gp, kind='speed', x=a, y=b)
             for a, b in zip(xm, speed)]
  with open(out / 'profiles.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(prof[0]))
    w.writeheader()
    w.writerows(prof)
  print(f'wrote {out / "results.csv"} ({len(rows)} rows) and profiles.csv')


if __name__ == '__main__':
  main()
