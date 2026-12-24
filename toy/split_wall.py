"""Stage 0 of notes/fisher_split_plan.md: a point mass hitting a wall, learned by the same
penalized Gaussian ensemble as PETS/MBPO, with the held-out variance split.

System (deterministic): state s = (x, v), action a in [-1, 1], dt = 0.1,
  v' = v + dt (2a - 3 sin(4x) cos(1.5v) - 0.5 v),  x' = x + dt v';
  if x' > 1 (the wall): x' = 2 - x', v' = -0.8 v'.
Target: s' - s. Smooth away from the wall; Delta x and Delta v jump where the step reaches it.

Training states are drawn unevenly in x: [-1, -1/3) sparse (10%), [-1/3, 1/3) dense (60%),
[1/3, 1] medium (30%, contains the wall band); v ~ U[-2, 2], a ~ U[-1, 1].
Test points are uniform over the box, labelled wall (the step reaches the wall) or by region.

Each point is held out from 2 of the 7 members (split.fold_mask), for every arm. The weighted
arms fit twice: an unpenalized pass to measure e and h on the training points, then a fresh
penalized pass with fixed per-point weights w (penalty kind fisher_split):

  fisher_split      w = e/h^2, learning-curve split (split.measure_curve: a second ensemble on
                    a fixed half of the data gives err at N/2; e = err_{N/2} - err_N)
  fisher_split_dis  w = e/h^2, disagreement split (split.measure: e = held-out disagreement)
  fisher_h          w = 1/h (learning-curve h): Fisher geometry with the hardness only
  fisher_h_dec      w = c/(c + N) / h: the same with the global data decay

  oracle_split      w = e/h^2 from the true split (needs --ref): err_N(x) is the true squared
                    error of the unpenalized N-point ensemble, h(x) that of a reference
                    ensemble trained on --make-ref's large N, plus the noise variance; both
                    averaged over the k nearest of a dense uniform set; e = err_N - h
  oracle_h          w = 1/h from the same

Density-count arms: w = 1 / (N(x) h(x)) in absolute units (no median scaling, fixed floors),
so near x the penalty totals lambda |J|^2 / h once per state, the tabular KL balance:
  dens_true         N = expected kernel count from the true density, h = true h (--ref)
  kde_true          N = kernel count sum_j K(x, x_j) over the training inputs, h = true h
  kde_est           N = kernel count, h = learning-curve h, kernel-averaged
  kde_sig           N = kernel count, h = in-sample sigma^2 of the first-pass model (fixed)
  kde_oob           N = kernel count, h = held-out sigma^2 of the measuring ensemble (members
                    that did not train on the point; sigma heads fitted on held-out points):
                    Fisher under the ensemble's predictive spread for new data, ~ h + e
  kde_one           N = kernel count, h = 1: GP times 1 / N (the count without Fisher)
  kde_sigk          kde_sig with sigma^2 kernel-averaged at bandwidth --hbw (smooth h)
  kde_fexact        fisher_exact (the live model's sigma^2, stop-gradient) times w = 1 / N_kde
  kde_cnt           N = kernel count, h from the count itself: the kernel-averaged held-out
                    squared residual s(x) ~ h(x) + A / N(x); A per dim by a trimmed global
                    regression of s on 1/N (hard points are the trimmed outliers), then
                    h(x) = s(x) - A / N(x). No half-data ensemble.
K is Gaussian with bandwidth --bw in normalized input units (K(x, x) = 1).

--noise f adds Gaussian noise (std f times the smooth-target std) to the training targets,
so the true h is the noise variance where the model can fit; test targets stay noiseless.
After training, every arm gets a held-out sigma fit (means unchanged) for calibration.
Training length is max(--steps, --epochs passes over a member's data).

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
BETA = [0.0]          # beta-NLL exponent for every fit (set from --beta)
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


def noise_std(frac):
  """Absolute noise std per target dim: frac times the smooth targets' std (fixed sample)."""
  _, Y, hit = sample(200_000, np.random.default_rng(999), uniform=True)
  return frac * Y[~hit].std(0)


@torch.no_grad()
def rollout_err(model, n, horizon, seed, mx, sx, my, sy, dev):
  """Open-loop rollouts from training-distribution starts under random actions: the model
  (ensemble mean, or one random member per step as in PETS/MBPO) is fed its own predictions.
  Returns the squared state error per step, normalized by the smooth targets' state variance
  (dims averaged), [horizon, n], for both modes, and which true trajectories hit the wall."""
  rng = np.random.default_rng(seed)
  X0, _, _ = sample(n, rng)
  s_true = X0[:, :2].copy()
  acts = rng.uniform(-1, 1, (horizon, n, 1))
  sv = torch.as_tensor(np.stack([X0[:, 0], X0[:, 1]], 1).var(0), dtype=torch.float32,
                       device=dev)                              # state variance of the starts
  T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
  s_mean, s_ts = T(s_true), T(s_true)
  pick = rng.integers(0, model.num_members, (horizon, n))
  err_m, err_ts, ever_hit = [], [], np.zeros(n, bool)
  for t in range(horizon):
    s_true, hit = step(s_true, acts[t])
    ever_hit |= hit
    out = []
    for s_cur in (s_mean, s_ts):
      xin = (torch.cat([s_cur, T(acts[t])], 1) - T(mx)) / T(sx)
      mu, _ = split.predict_members(model, xin)              # [M, n, 2], scaled targets
      mu = mu * T(sy) + T(my)
      out.append(mu)
    s_mean = s_mean + out[0].mean(0)
    s_ts = s_ts + out[1][T(pick[t]).long(), torch.arange(n, device=dev)]
    st = T(s_true)
    err_m.append((((s_mean - st) ** 2) / sv).mean(1))
    err_ts.append((((s_ts - st) ** 2) / sv).mean(1))
  c = lambda l: torch.stack(l).cpu().numpy()
  return c(err_m), c(err_ts), ever_hit


@torch.no_grad()
def knn_mean(q, ref, vals, k, chunk=256):
  """Mean of vals over the k nearest rows of ref, for each row of q."""
  out = []
  for i in range(0, len(q), chunk):
    idx = torch.cdist(q[i:i + chunk], ref).topk(k, largest=False).indices
    out.append(vals[idx].mean(1))
  return torch.cat(out)


@torch.no_grad()
def kernel_sums(q, ref, bw, vals=None, chunk=256):
  """sum_j K(q_i, ref_j) (and, with vals, the K-weighted mean of vals) for a Gaussian
  kernel of bandwidth bw with K(x, x) = 1."""
  cnt, avg = [], []
  for i in range(0, len(q), chunk):
    k = torch.exp(-torch.cdist(q[i:i + chunk], ref) ** 2 / (2 * bw * bw))
    cnt.append(k.sum(1))
    if vals is not None:
      avg.append(k @ vals / k.sum(1, keepdim=True))
  return torch.cat(cnt), (torch.cat(avg) if vals is not None else None)


@torch.no_grad()
def count_h(s_bar, n_cnt, floor, trim=0.2, iters=3):
  """h(x) = s(x) - A / N(x), with A [out] from a least-squares fit s = h0 + A / N over the
  points, refit `iters` times on the (1 - trim) of points with the smallest residuals."""
  u = 1.0 / n_cnt
  A = torch.zeros(s_bar.shape[1], device=s_bar.device)
  for j in range(s_bar.shape[1]):
    keep = torch.ones_like(u, dtype=torch.bool)
    for _ in range(iters):
      X = torch.stack([torch.ones_like(u[keep]), u[keep]], 1)
      coef = torch.linalg.lstsq(X, s_bar[keep, j:j + 1]).solution[:, 0]
      r = (s_bar[:, j] - coef[0] - coef[1] * u).abs()
      keep = r <= torch.quantile(r, 1.0 - trim)
    A[j] = coef[1].clamp(min=0.0)
  return torch.maximum(s_bar - A * u[:, None], floor), A


def build(kind, lam, device):
  return PenalizedGaussianMLP(
      in_size=3, out_size=2, device=device, num_layers=3, ensemble_size=7, hid_size=64,
      deterministic=False, propagation_method=None, learn_logvar_bounds=False,
      activation_fn_cfg={'_target_': 'torch.nn.SiLU'}, pen_kind=kind, pen_lam0=lam,
      pen_c=1e30, pen_frac=0.5, obs_size=2, nll_beta=BETA[0]).to(device)


def run(args):
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  X, Y, hit = sample(args.n, rng)
  sn = noise_std(args.noise)
  Y = Y + sn * rng.standard_normal(Y.shape)
  Xt_np, Yt_np, hit_t = sample(args.n_test, np.random.default_rng(10_000 + args.seed),
                               uniform=True)
  mx, sx = X.mean(0), X.std(0)                      # input normalization (training data)
  # robust target scaling (median, MAD): the wall's jumps must not set the scale, or the
  # smooth regions' errors sit below the variance floor and e, h lose resolution there
  my = np.median(Y, 0)
  sy = 1.4826 * np.median(np.abs(Y - my), 0)
  if not args.robust_scale:                         # raw targets (MBRL-Lib's convention)
    my, sy = np.zeros_like(my), np.ones_like(sy)
  Y, Yt_np = (Y - my) / sy, (Yt_np - my) / sy
  T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
  x, y, xt = T((X - mx) / sx), T(Y), T((Xt_np - mx) / sx)
  mask = split.fold_mask(args.n, 7, args.heldout, rng)
  floor = T(np.full(Y.shape[1], args.floor))       # hardness floor, in robust target units
  batch = min(256, max(32, args.n // 8))
  steps = max(args.steps, int(args.epochs * np.ceil(mask[0].sum() / batch)))
  out = dict(vars(args), batch=batch, train_steps=steps)
  # a fixed random half of the training points, with its own folds, for err at N/2
  half = rng.random(args.n) < 0.5
  mask_half = np.zeros_like(mask)
  mask_half[:, half] = split.fold_mask(int(half.sum()), 7, args.heldout, rng)

  def fit(kind, lam, yy, m_mask, probs=None, min_logvar=None):
    m = build(kind, lam, dev)
    m.min_logvar.data.fill_(args.min_logvar if min_logvar is None else min_logvar)          # floor while the means train
    m.max_logvar.data.fill_(args.max_logvar)
    split.train_members(m, x, yy, m_mask, steps, batch, rng=rng, probs=probs)
    return m

  split_half_model, var_in = [None], [None]

  def measure_all():
    m_full = fit('none', 0.0, y, mask)
    var_in[0] = split.predict_members(m_full, x)[1].mean(0)   # in-sample sigma^2, [n, out]
    if args.balance:     # measuring model with density-balanced batches (prob ~ 1 / N_kde)
      nb, _ = kernel_sums(x, x, args.bw)
      m_bal = fit('none', 0.0, y, mask, probs=(1.0 / nb.clamp(min=1.0)).cpu().numpy(),
                  min_logvar=args.meas_min_logvar)
      var_in[0] = split.predict_members(m_bal, x)[1].mean(0)
    split.fit_sigma_heldout(m_full, x, y, mask, args.sigma_steps, batch, rng=rng,
                             min_logvar=args.sigma_min_logvar)
    m_half = fit('none', 0.0, y, mask_half)
    split_half_model[0] = m_half
    split.fit_sigma_heldout(m_half, x, y, mask_half, args.sigma_steps, batch, rng=rng,
                             min_logvar=args.sigma_min_logvar)
    # smooth e(x), h(x): one NLL on both ensembles' held-out squared residuals
    s_full = split.heldout_sq_resid(m_full, x, y, mask)
    s_half = split.heldout_sq_resid(m_half, x, y, mask_half)
    _, eh = split.fit_eh(x, s_full, s_half, floor, args.alpha, steps=args.eh_steps, rng=rng)
    return (m_full, split.measure_curve(m_full, mask, m_half, mask_half, x, floor, args.alpha),
            split.measure(m_full, x, mask, floor), eh(x))

  if args.make_ref:                                 # reference ensemble on all points
    m = fit('none', 0.0, y, np.ones_like(mask))
    pathlib.Path(args.make_ref).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=m.state_dict(), mx=mx, sx=sx, noise=args.noise, n=args.n),
               args.make_ref)
    print('saved reference', args.make_ref, flush=True)
    return

  def oracle(m_full):
    """True e, h at the training points (see the module docstring)."""
    ref = torch.load(args.ref, map_location=dev, weights_only=False)
    assert ref['noise'] == args.noise, 'reference trained with another noise level'
    m_ref = build('none', 0.0, dev)
    m_ref.load_state_dict(ref['state'])
    Xe, Ye, _ = sample(args.n_eval, np.random.default_rng(30_000 + args.seed), uniform=True)
    fe = T(Ye)
    mu_r, _ = split.predict_members(m_ref, T((Xe - ref['mx']) / ref['sx']))
    mu_n, _ = split.predict_members(m_full, T((Xe - mx) / sx))
    nv = T(sn ** 2)
    h_e = ((mu_r - fe) ** 2).mean(0) + nv
    err_e = ((mu_n - fe) ** 2).mean(0) + nv
    xe = T((Xe - mx) / sx)
    h = knn_mean(x, xe, h_e, args.knn)
    errn = knn_mean(x, xe, err_e, args.knn)
    e = (errn - h).clamp(min=0.0)
    h = torch.maximum(h, floor)
    return dict(e=e, h=h, w=e / h / h)

  t0 = time.time()
  dens_kind = args.kind in ('dens_true', 'kde_true', 'kde_est', 'kde_cnt', 'kde_sig',
                            'kde_sigk', 'kde_fexact', 'kde_oob', 'kde_one')
  weighted = (args.kind.startswith('fisher_split') or args.kind.startswith('fisher_h')
              or args.kind.startswith('oracle') or dens_kind)
  if weighted or args.kind == 'none':
    m_full, curve, dis, net = measure_all()
    orc = oracle(m_full) if args.ref else None
  if args.dump and orc is not None:                 # per-point arrays for analyze_h.py
    s_full = split.heldout_sq_resid(m_full, x, y, mask)
    n_kde, _ = kernel_sums(x, x, args.bw)
    s_half = split.heldout_sq_resid(split_half_model[0], x, y, mask_half)
    reach = X[:, 0] + DT * (X[:, 1] + DT * (2 * X[:, 2] - 3 * np.sin(4 * X[:, 0])
                                          * np.cos(1.5 * X[:, 1]) - 0.5 * X[:, 1]))
    # Jacobian of each member's mean w.r.t. the state inputs (normalized), central differences
    eps, jac = 1e-3, []
    for k in range(2):
      dx = torch.zeros_like(x)
      dx[:, k] = eps
      mp, _ = split.predict_members(m_full, x + dx)
      mm, _ = split.predict_members(m_full, x - dx)
      jac.append((mp - mm) / (2 * eps))              # [M, n, out]
    jac = torch.stack(jac, -1)                       # [M, n, out, state]
    c = lambda t: t.cpu().numpy()
    J_mem = c((jac ** 2).sum(-1).mean(0))            # mean over members of |J_d|^2, [n, out]
    J_ens = c((jac.mean(0) ** 2).sum(-1))            # |mean J_d|^2
    pathlib.Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez(pathlib.Path(args.out) / 'points.npz', X=X, Y=Y, hit=hit, reach=reach, xn=c(x),
             s_full=c(s_full), s_half=c(s_half), n_kde=c(n_kde), half=half,
             h_true=c(orc['h']), e_true=c(orc['e']), noise_var=sn ** 2, n=args.n,
             J_mem=J_mem, J_ens=J_ens, var_in=c(var_in[0]),
             var_oob=c(split.heldout_var(m_full, x, mask)))
  if dens_kind:
    # counts: kernel sum over the training inputs, or its expectation from the true density
    n_kde, h_kde = kernel_sums(x, x, args.bw, curve['h'])
    vol = (2 * np.pi) ** 1.5 * args.bw ** 3 * float(np.prod(sx))   # kernel mass, raw units
    n_true = T(density(X[:, 0], args.n) * vol)
    N = n_true if args.kind == 'dens_true' else n_kde
    if args.kind == 'kde_cnt':
      s_full = split.heldout_sq_resid(m_full, x, y, mask)
      _, s_bar = kernel_sums(x, x, args.bw, s_full)
      h_cnt, A = count_h(s_bar, n_kde.clamp(min=1.0), floor)
      out['count_A'] = A.cpu().numpy().tolist()
    h = {'dens_true': orc['h'] if orc else None, 'kde_true': orc['h'] if orc else None,
         'kde_est': h_kde, 'kde_cnt': h_cnt if args.kind == 'kde_cnt' else None,
         'kde_sig': var_in[0],
         'kde_sigk': kernel_sums(x, x, args.hbw, var_in[0])[1] if args.kind == 'kde_sigk'
         else None,
         'kde_fexact': torch.ones_like(var_in[0]),
         'kde_oob': split.heldout_var(m_full, x, mask) if args.kind == 'kde_oob' else None,
         'kde_one': torch.ones_like(var_in[0])}[args.kind]
    N = N.clamp(min=1.0)[:, None]
    h = h.clamp(min=args.dens_hfloor)
    if args.kind == 'kde_true' and args.true_hmin > 0:   # oracle under sigma^2's floor
      h = h.clamp(min=args.true_hmin)
    w = 1.0 / (N * h)
    wq = torch.quantile(w, torch.tensor([0.01, 0.5, 0.9, 0.99, 1.0], device=dev), dim=0)
    out['w_quantiles_per_dim'] = wq.T.cpu().numpy().tolist()
    tr = {'wall': hit}
    for r, name in enumerate(REGIONS):
      tr[name] = (~hit) & (region_of(X[:, 0]) == r)
    nk, nt = n_kde.cpu().numpy(), n_true.cpu().numpy()
    out['counts'] = {c: dict(kde=float(np.median(nk[k])), true=float(np.median(nt[k])))
                     for c, k in tr.items() if k.any()}
    if orc is not None:                              # estimated vs true h, per region and dim
      he, ht = h.cpu().numpy(), orc['h'].cpu().numpy()
      out['h_vs_true'] = {c: dict(est=np.median(he[k], 0).tolist(),
                                  true=np.median(ht[k], 0).tolist())
                          for c, k in tr.items() if k.any()}
    pen = 'fisher_exact_w' if args.kind == 'kde_fexact' else 'fisher_split'
    model = fit(pen, args.lam, torch.cat([y, w], 1), mask)
  elif weighted:
    w = {'fisher_split': curve['w'], 'fisher_split_dis': dis['w'],
         'fisher_h': 1.0 / curve['h'], 'fisher_h_dec': 1.0 / curve['h'],
         'fisher_split_net': net['w'], 'fisher_h_net': 1.0 / net['h'],
         'oracle_split': orc['w'] if orc else None,
         'oracle_h': 1.0 / orc['h'] if orc else None}[args.kind]
    # per-dim normalization by the median of the positive weights: lambda then sets the
    # typical point's weight and the estimator only the shape; then clip to
    # [median / wclip, median * wclip] so a few bad estimates cannot take the whole penalty
    med = torch.stack([w[:, j][w[:, j] > 0].median() if (w[:, j] > 0).any()
                       else w.new_tensor(1.0) for j in range(w.shape[1])])
    w = (w / med).clamp(1.0 / args.wclip, args.wclip)
    if args.kind == 'fisher_h_dec':
      w = w * (args.c / (args.c + args.n))
    wq = torch.quantile(w, torch.tensor([0.5, 0.9, 0.99, 1.0], device=dev), dim=0)
    out['w_quantiles_per_dim'] = wq.T.cpu().numpy().tolist()
    model = fit('fisher_split', args.lam, torch.cat([y, w], 1), mask)
  elif args.kind == 'none':
    model = m_full
  else:
    model = fit(args.kind, args.lam, y, mask)
  mu_t, var_insample = split.predict_members(model, xt)
  split.fit_sigma_heldout(model, x, y, mask, args.sigma_steps, batch, rng=rng,
                             min_logvar=args.sigma_min_logvar)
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
  Xv, Yv, hit_v = sample(args.n_test, np.random.default_rng(20_000 + args.seed))
  Yv = (Yv - my) / sy
  mu_v, _ = split.predict_members(model, T((Xv - mx) / sx))
  ev = (((mu_v.mean(0) - T(Yv)) ** 2) / vt).mean(1).cpu().numpy()
  out['val_err'] = float(ev.mean())
  vc = {'wall': hit_v}
  for r, name in enumerate(REGIONS):
    vc[name] = (~hit_v) & (region_of(Xv[:, 0]) == r)
  out['val_cat'] = {c: float(ev[k].mean()) for c, k in vc.items()}
  # multi-step rollouts: validation starts (for lambda) and test starts, both from the
  # training distribution; mean over steps of the normalized state error, split by whether
  # the true trajectory touched the wall
  if args.horizon > 0:
    for nm, sd in (('rollout_val', 40_000 + args.seed), ('rollout_test', 50_000 + args.seed)):
      em, et, eh = rollout_err(model, args.n_roll, args.horizon, sd, mx, sx, my, sy, dev)
      out[nm] = {mode: dict(all=float(e.mean()), wall=float(e[:, eh].mean()),
                            nowall=float(e[:, ~eh].mean()), final=float(e[-1].mean()),
                            per_step=e.mean(1).tolist(), frac_wall=float(eh.mean()))
                 for mode, e in (('mean', em), ('ts', et))}

  # diagnostics of both splits on the training points (unpenalized measurement)
  if weighted or args.kind == 'none':
    tr = {'wall': hit}
    for r, name in enumerate(REGIONS):
      tr[name] = (~hit) & (region_of(X[:, 0]) == r)
    dens = density(X[:, 0], args.n)
    rk = lambda v: np.argsort(np.argsort(v))
    splits = [('train_split', curve), ('train_split_dis', dis), ('train_split_net', net)]
    if orc is not None:
      splits.append(('train_split_oracle', orc))
    for name, d in splits:
      neff = (d['h'] / d['e'].clamp(min=1e-30)).mean(1).cpu().numpy()
      hh = (d['h'] / floor).mean(1).cpu().numpy()
      ee = (d['e'] / T(Y.var(0))).mean(1).cpu().numpy()
      out[name] = {c: dict(n=int(k.sum()), h_over_floor=float(np.median(hh[k])),
                           e_rel=float(np.median(ee[k])), neff=float(np.median(neff[k])),
                           density=float(np.median(dens[k]))) if k.any() else None
                   for c, k in tr.items()}
      nd = (d['h'] / d['e'].clamp(min=1e-30)).cpu().numpy()   # per dim
      for c, k in tr.items():
        if k.any():
          out[name][c]['neff_per_dim'] = np.median(nd[k], 0).tolist()
      out[name]['spearman_logneff_density_smooth'] = float(
          np.corrcoef(rk(neff[~hit]), rk(dens[~hit]))[0, 1])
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
                  choices=['none', 'gp_exact', 'fisher_full', 'fisher_split',
                           'fisher_split_dis', 'fisher_h', 'fisher_h_dec',
                           'fisher_split_net', 'fisher_h_net', 'oracle_split', 'oracle_h',
                           'dens_true', 'kde_true', 'kde_est', 'kde_cnt', 'kde_sig',
                           'kde_sigk', 'kde_fexact', 'kde_oob', 'kde_one'])
  ap.add_argument('--lam', type=float, default=0.0)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--heldout', type=int, default=2)
  ap.add_argument('--steps', type=int, default=4000)
  ap.add_argument('--epochs', type=int, default=300)
  ap.add_argument('--alpha', type=float, default=1.0, help='learning-curve exponent')
  ap.add_argument('--eh-steps', type=int, default=3000, help='steps for the e/h network')
  ap.add_argument('--wclip', type=float, default=100.0, help='weight clip around the median')
  ap.add_argument('--c', type=float, default=1000.0, help='pseudo-count for fisher_h_dec')
  ap.add_argument('--sigma-steps', type=int, default=1500)
  ap.add_argument('--floor', type=float, default=1e-9,
                  help='hardness floor, in target units')
  ap.add_argument('--min-logvar', type=float, default=-10.0, help='floor while means train')
  ap.add_argument('--sigma-min-logvar', type=float, default=-20.0,
                  help='floor for the held-out sigma measurement')
  ap.add_argument('--max-logvar', type=float, default=0.5)
  ap.add_argument('--robust-scale', type=int, default=0, help='1: MAD-scale targets')
  ap.add_argument('--beta', type=float, default=0.0, help='beta-NLL exponent (0: plain NLL)')
  ap.add_argument('--n-test', type=int, default=20000)
  ap.add_argument('--noise', type=float, default=0.0,
                  help='training-target noise std, as a fraction of the smooth-target std')
  ap.add_argument('--ref', default='', help='reference ensemble (.pt) for the oracle arms')
  ap.add_argument('--make-ref', default='', help='train on --n points, save here, and exit')
  ap.add_argument('--n-eval', type=int, default=100_000, help='dense set for the oracle')
  ap.add_argument('--knn', type=int, default=32, help='neighbours averaged by the oracle')
  ap.add_argument('--bw', type=float, default=0.2, help='kernel bandwidth (normalized inputs)')
  ap.add_argument('--horizon', type=int, default=10, help='rollout length (0: none)')
  ap.add_argument('--n-roll', type=int, default=5000, help='rollout starts')
  ap.add_argument('--true-hmin', type=float, default=0.0,
                  help='kde_true: clip the true h from below (e.g. exp(-10), sigma^2 floor)')
  ap.add_argument('--meas-min-logvar', type=float, default=None,
                  help='logvar floor of the balanced measuring model (default --min-logvar)')
  ap.add_argument('--hbw', type=float, default=0.1, help='kde_sigk: sigma^2 smoothing bandwidth')
  ap.add_argument('--dump', type=int, default=0, help='1: save per-point arrays (points.npz)')
  ap.add_argument('--balance', type=int, default=0,
                  help='1: in-sample sigma^2 from a model trained on density-balanced batches')
  ap.add_argument('--dens-hfloor', type=float, default=1e-7,
                  help='absolute floor on h for the density-count arms')
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  BETA[0] = args.beta
  run(args)


if __name__ == '__main__':
  main()
