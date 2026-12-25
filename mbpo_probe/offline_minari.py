"""Offline model-quality test across MuJoCo tasks on Minari datasets (step A in
notes/running_notes_fisher.md).

Each fit trains MBPO's ensemble (MBRL-Lib defaults per task; PenalizedGaussianMLP) once on
episodes of the *medium* dataset, subsampled to MBPO's data scale, with MBPO's refit
protocol and a constant penalty weight, then scores it on:
  medium_ho  held-out medium episodes (in distribution)
  simple     the slower 'simple' policy's data (where it exists)   } different policies:
  expert     the expert policy's data                               } distribution shift
Metrics per evaluation set: one-step error of the elite-mean prediction (by output group
and contact category), calibration r^2/sigma^2, and open-loop error at h = 1, 5, 10, 15 along
the logged trajectories; plus one-step error under actions perturbed with N(0, (0.3 * half-range)^2) at
medium_ho states, against the simulator. Errors are squared errors divided by the training
variance of each target dimension (delta s one-step, s open-loop), averaged over dims.

Contact categories (flight / stance / switch / body) come from replaying each transition in
MuJoCo: the set of geoms touching the floor at s and after each substep; 'body' if a torso
geom touches. Replays whose next state does not match the dataset (velocities clipped in the
observation, solver warm-start) are flagged and excluded from simulator-based metrics. Pusher
(object velocity not in the observation) and InvertedPendulum (no floor) get no categories.

  python -m mbpo_probe.offline_minari prepare --env ant
  python -m mbpo_probe.offline_minari fit --env ant --kind fisher_joint --lam 1e-5 --seed 0

Density-count arm (Stage 1 of notes/fisher_split_plan.md, from the toy's kde_sig):
  measure     per (env, seed): kernel count N(x) of the training inputs (Gaussian kernel in
              normalized (s, a), bandwidth kbw times the median distance to the 32nd
              neighbour; K(x, x) = 1), and h(x) = in-sample sigma^2 of a measuring model
              trained on a density-balanced resample of its training split (p ~ 1 / N), so
              scarce states are not under-fitted into looking hard. Saved to measure_s*.npz.
  fisher_dens fit with sum_i w_i ||d mu_i / d s||^2, w = 1 / (N h) per point and dim, fixed
              (absolute units, no median scaling), riding in the target (pen fisher_split).
  fisher_cnt  Fisher-full times a tempered, median-normalised count weight per point,
              w = clip((median N / N)^alpha, 0, wmax) (pen fisher_full_w): typical states keep
              Fisher-full's strength, dense ones fade, rare ones get up to wmax times more.
              alpha = 0 is plain Fisher-full through this training path (control).
  python -m mbpo_probe.offline_minari measure --env ant --seed 0
  python -m mbpo_probe.offline_minari fit --env ant --kind fisher_dens --lam 1e-3 --seed 0
"""
import argparse
import json
import os
import pathlib
import time
import types
import warnings

import numpy as np
import torch

warnings.filterwarnings('ignore')
ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / 'runs' / 'mbpo_probe' / 'minari'
OUT = ROOT / 'runs' / 'mbpo' / 'offline_minari'
# nx: leading qpos entries missing from the observation; dobs: observation dims modelled;
# root: root/free-joint velocity dims; ntrain: MBPO's run length (capped at 300k);
# sim: whether the simulator state can be rebuilt from an observation.
ENVS = {
    'hopper': dict(nx=1, dobs=11, root=3, ntrain=125_000, mbpo='hopper', sim=True,
                   sets=['simple', 'medium', 'expert']),
    'walker2d': dict(nx=1, dobs=17, root=3, ntrain=300_000, mbpo='walker2d', sim=True,
                     sets=['simple', 'medium', 'expert']),
    'halfcheetah': dict(nx=1, dobs=17, root=3, ntrain=300_000, mbpo='halfcheetah', sim=True,
                        sets=['simple', 'medium', 'expert']),
    'ant': dict(nx=2, dobs=27, root=6, ntrain=300_000, mbpo='ant', sim=True,
                sets=['simple', 'medium', 'expert']),
    'invertedpendulum': dict(nx=0, dobs=4, root=1, ntrain=20_000, mbpo='inv_pendulum',
                             sim=True, sets=['medium', 'expert']),
    'pusher': dict(nx=None, dobs=23, root=0, ntrain=20_000, mbpo='pusher', sim=False,
                   sets=['medium', 'expert']),
}
N_EVAL, N_HSTEP, H = 3000, 300, 15


def load_sets(env):
  import minari
  os.environ['MINARI_DATASETS_PATH'] = str(DATA)
  cfg, out = ENVS[env], {}
  for q in cfg['sets']:
    d = minari.load_dataset(f'mujoco/{env}/{q}-v0')
    eps = []
    for ep in d.iterate_episodes():
      o = ep.observations[:, :cfg['dobs']].astype(np.float64)
      eps.append(dict(obs=o[:-1], act=ep.actions.astype(np.float64), nxt=o[1:],
                      rew=ep.rewards, term=ep.terminations))
    out[q] = eps
  return out, d


def stack(eps):
  cat = lambda k: np.concatenate([e[k] for e in eps])
  ep_id = np.concatenate([np.full(len(e['act']), i) for i, e in enumerate(eps)])
  t = np.concatenate([np.arange(len(e['act'])) for e in eps])
  return dict(obs=cat('obs'), act=cat('act'), nxt=cat('nxt'), rew=cat('rew'),
              term=cat('term'), ep=ep_id, t=t, eplen=np.array([len(e['act']) for e in eps]))


def split(env, sets):
  """Fixed (data seed 0) split of medium episodes into train (to ntrain) and held-out."""
  rng = np.random.default_rng(0)
  med = sets['medium']
  order = rng.permutation(len(med))
  tr, n = [], 0
  for i in order:
    if n >= ENVS[env]['ntrain']:
      break
    tr.append(i)
    n += len(med[i]['act'])
  ho = [i for i in order if i not in set(tr)]
  ev = {'medium_ho': stack([med[i] for i in ho])}
  for q in ENVS[env]['sets']:
    if q != 'medium':
      ev[q] = stack(sets[q])
  return stack([med[i] for i in tr]), ev


class Sim:
  def __init__(self, env, dataset):
    import mujoco
    self.mj, self.cfg = mujoco, ENVS[env]
    self.u = dataset.recover_environment().unwrapped
    self.u.reset(seed=0)
    self.m, self.d = self.u.model, self.u.data
    self.names = [self.m.geom(i).name for i in range(self.m.ngeom)]
    self.floor = self.names.index('floor') if 'floor' in self.names else None

  def _set(self, s):
    nx, nq, nv = self.cfg['nx'], self.m.nq, self.m.nv
    self.u.set_state(np.concatenate([np.zeros(nx), s[:nq - nx]]), s[nq - nx:nq - nx + nv])

  def _contacts(self):
    if self.floor is None:
      return frozenset()
    out = set()
    for k in range(self.d.ncon):
      c = self.d.contact[k]
      if c.geom1 == self.floor:
        out.add(self.names[c.geom2])
      elif c.geom2 == self.floor:
        out.add(self.names[c.geom1])
    return frozenset(out)

  def step(self, s, a, track=False):
    self._set(s)
    sets = [self._contacts()] if track else None
    self.d.ctrl[:] = a
    for _ in range(self.u.frame_skip):
      self.mj.mj_step(self.m, self.d)
      if track:
        self.mj.mj_forward(self.m, self.d)
        sets.append(self._contacts())
    self.mj.mj_rnePostConstraint(self.m, self.d)
    return self.u._get_obs()[:self.cfg['dobs']].copy(), sets


def categorize(sets):
  if any('torso' in g for s in sets for g in s):
    return 'body'
  if len(set(sets)) > 1:
    return 'switch'
  return 'stance' if sets[0] else 'flight'


def prepare(env):
  """Fix the evaluation samples and compute model-independent labels / ground truth."""
  sets, d = load_sets(env)
  train, ev = split(env, sets)
  cfg = ENVS[env]
  dstd = (train['nxt'] - train['obs']).std(0)
  tol = 0.01 * np.maximum(dstd, 1e-3 * np.median(dstd))
  sim = Sim(env, d) if cfg['sim'] else None
  out = dict(ntrain=len(train['act']))
  rng = np.random.default_rng(1)
  for name, E in ev.items():
    idx = rng.choice(len(E['act']), size=min(N_EVAL, len(E['act'])), replace=False)
    ok_h = (E['t'] + H <= E['eplen'][E['ep']])
    hs = rng.choice(np.flatnonzero(ok_h), size=min(N_HSTEP, ok_h.sum()), replace=False)
    cats, ok = np.full(len(idx), 'na', dtype=object), np.zeros(len(idx), bool)
    noisy, truth = None, None
    if sim is not None:
      for j, t in enumerate(idx):
        s2, ss = sim.step(E['obs'][t], E['act'][t], track=True)
        ok[j] = np.all(np.abs(s2 - E['nxt'][t]) < tol)
        cats[j] = categorize(ss) if sim.floor is not None else 'na'
      if name == 'medium_ho':
        lo, hi = d.action_space.low, d.action_space.high
        noisy = np.clip(E['act'][idx] + 0.3 * (hi - lo) / 2
                        * rng.standard_normal(E['act'][idx].shape), lo, hi)
        truth = np.stack([sim.step(E['obs'][t], noisy[j])[0] for j, t in enumerate(idx)])
    out[name] = dict(idx=idx, hstarts=hs, cats=cats.astype(str), ok=ok, noisy=noisy,
                     truth=truth)
    print(f'{env} {name}: n {len(idx)}, replay ok {ok.mean():.2f}, categories ' +
          str({c: int((cats == c).sum()) for c in set(cats)}), flush=True)
  (OUT / env).mkdir(parents=True, exist_ok=True)
  np.save(OUT / env / 'eval.npy', out, allow_pickle=True)


def build_model(args, cfgE, ds, da, kind, lam, out):
  import mbrl.models
  import mbrl.util.common
  from mbpo_probe import run_mbpo
  ns = types.SimpleNamespace(env=cfgE['mbpo'], kind=kind, lam0=lam, c=1e30, decay='updates',
                             frac=0.5, out=str(out), log_every=500, seed=args.seed,
                             num_steps=0)
  cfg = run_mbpo.build_cfg(ns)
  cfg.dynamics_model.obs_size = ds
  if args.max_epochs:
    cfg.overrides.num_epochs_train_model = args.max_epochs
  dyn = mbrl.util.common.create_one_dim_tr_model(cfg, (ds,), (da,))
  trainer = mbrl.models.ModelTrainer(dyn, optim_lr=cfg.overrides.model_lr,
                                     weight_decay=cfg.overrides.model_wd)
  return cfg, dyn, trainer


def train_ensemble(dyn, trainer, ov, train, seed, probs=None, W=None):
  """MBRL-Lib's train_model_and_save_model_and_data on arrays: shuffled split into train and
  validation (validation_ratio), bootstrap iterator, early stopping on validation. probs:
  resample the training part (same size, with replacement, p ~ probs); validation stays an
  unweighted held-out split. W [n, ds]: per-transition weights appended to the target. The
  transition index rides as an extra last column of obs and next_obs, stripped before the
  model sees the batch (MBRL-Lib's ensemble batching casts 'truncated' to bool, so it cannot
  carry it)."""
  from mbrl.types import TransitionBatch
  from mbrl.util.replay_buffer import BootstrapIterator, TransitionIterator
  n = len(train['act'])
  rng = np.random.default_rng(seed)
  z = np.zeros(n, bool)
  if W is not None:
    col = np.arange(n, dtype=np.float64)[:, None]
    allb = TransitionBatch(np.concatenate([train['obs'], col], 1), train['act'],
                           np.concatenate([train['nxt'], col], 1), train['rew'], z, z)
  else:
    allb = TransitionBatch(train['obs'], train['act'], train['nxt'], train['rew'], z, z)
  perm = rng.permutation(n)
  nval = int(n * ov.validation_ratio)
  tr, va = perm[:n - nval], perm[n - nval:]
  if probs is not None:
    p = probs[tr] / probs[tr].sum()
    tr = rng.choice(tr, size=len(tr), replace=True, p=p)
  ti = BootstrapIterator(allb[tr], ov.model_batch_size, len(dyn), shuffle_each_epoch=True,
                         permute_indices=ov.get('bootstrap_permutes', False), rng=rng)
  vi = (TransitionIterator(allb[va], ov.model_batch_size, shuffle_each_epoch=False, rng=rng)
        if nval > 0 else None)        # None: MBRL-Lib scores on the training set
  orig = dyn._process_batch
  if W is not None:
    Wt = torch.as_tensor(W, dtype=torch.float32, device=dyn.device)

    def with_w(batch, _as_float=False):
      obs, nxt = np.asarray(batch.obs), np.asarray(batch.next_obs)
      idx = obs[..., -1].astype(np.int64)
      assert (nxt[..., -1].astype(np.int64) == idx).all()
      b = TransitionBatch(obs[..., :-1], batch.act, nxt[..., :-1], batch.rewards,
                          batch.terminateds, batch.truncateds)
      mi, tg = orig(b, _as_float)
      return mi, torch.cat([tg, Wt[torch.as_tensor(idx, device=dyn.device)]], -1)
    dyn._process_batch = with_w
    allb_n = TransitionBatch(train['obs'], train['act'], train['nxt'], train['rew'], z, z)
  else:
    allb_n = allb
  dyn.update_normalizer(allb_n)
  try:
    trainer.train(ti, dataset_val=vi, num_epochs=ov.get('num_epochs_train_model', None),
                  patience=ov.get('patience', 1),
                  improvement_threshold=ov.get('improvement_threshold', 0.01))
  finally:
    dyn._process_batch = orig         # callers that retrain (PETS) must not stack wrappers


@torch.no_grad()
def kernel_counts(q, ref, bw, chunk=512):
  """sum_j exp(-|q_i - ref_j|^2 / (2 bw^2)) for each row of q (torch, on ref's device)."""
  out = []
  for i in range(0, len(q), chunk):
    out.append(torch.exp(-torch.cdist(q[i:i + chunk], ref) ** 2 / (2 * bw * bw)).sum(1))
  return torch.cat(out)


def norm_inputs(train):
  x = np.concatenate([train['obs'], train['act']], 1)
  mx, sx = x.mean(0), x.std(0) + 1e-8
  return lambda s, a: (np.concatenate([s, a], 1) - mx) / sx


KBW = (0.5, 1.0, 2.0)


def measure(args):
  """N(x) and the balanced measuring model's in-sample sigma^2 at the training points."""
  env, cfgE = args.env, ENVS[args.env]
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  sets, _ = load_sets(env)
  train, ev = split(env, sets)
  P = np.load(OUT / env / 'eval.npy', allow_pickle=True).item()
  ds, da = train['obs'].shape[1], train['act'].shape[1]
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  t0 = time.time()
  nx = norm_inputs(train)
  X = torch.as_tensor(nx(train['obs'], train['act']), dtype=torch.float32, device=dev)
  rng = np.random.default_rng(1000 + args.seed)
  qi = rng.choice(len(X), size=min(4000, len(X)), replace=False)
  d32 = torch.cat([torch.cdist(X[qi[i:i + 500]], X).topk(33, largest=False).values[:, -1]
                   for i in range(0, len(qi), 500)])
  r32 = float(d32.median())
  E = P['medium_ho']
  Xe = torch.as_tensor(nx(ev['medium_ho']['obs'][E['idx']], ev['medium_ho']['act'][E['idx']]),
                       dtype=torch.float32, device=dev)
  N = {k: kernel_counts(X, X, k * r32).cpu().numpy() for k in KBW}
  Ne = {k: kernel_counts(Xe, X, k * r32).cpu().numpy() for k in KBW}
  t1 = time.time()
  out = OUT / env / f'measure_b{args.balance}_s{args.seed}'
  out.mkdir(parents=True, exist_ok=True)
  cfg, dyn, trainer = build_model(args, cfgE, ds, da, 'none', 0.0, out)
  probs = 1.0 / np.maximum(N[args.kbw], 1.0) if args.balance else None
  train_ensemble(dyn, trainer, cfg.overrides, train, args.seed, probs=probs)
  gm = dyn.model
  gm.eval()
  el = list(gm.elite_models) if gm.elite_models is not None else list(range(len(gm)))

  def sig2(s, a):
    vs = []
    for i in range(0, len(s), 20000):
      with torch.no_grad():
        x = dyn.input_normalizer.normalize(torch.as_tensor(
            np.concatenate([s[i:i + 20000], a[i:i + 20000]], 1), dtype=torch.float32,
            device=dyn.device)).float()
        _, lv = gm.forward(x[None].expand(len(gm), -1, -1).contiguous(),
                           use_propagation=False)
      vs.append(torch.exp(lv[el][..., :ds]).mean(0).cpu().numpy())
    return np.concatenate(vs)
  h = sig2(train['obs'], train['act'])
  he = sig2(ev['medium_ho']['obs'][E['idx']], ev['medium_ho']['act'][E['idx']])
  np.savez(OUT / env / f'measure_b{args.balance}_s{args.seed}.npz', h=h, r32=r32,
           **{f'N{k}': v for k, v in N.items()})
  # diagnostics on held-out medium points by contact category (sigma^2 relative to flight,
  # or to stance where there is no flight)
  cats = E['cats']
  ref = 'flight' if (cats == 'flight').sum() >= 20 else 'stance'
  hn = he / np.median(he[cats == ref], 0)
  diag = dict(env=env, seed=args.seed, balance=args.balance, r32=r32, ref=ref,
              seconds_counts=t1 - t0, seconds_total=time.time() - t0,
              h_train_quantiles=np.quantile(h.mean(1), [0.01, 0.5, 0.99]).tolist())
  for c in sorted(set(cats) - {'na'}) + ['all']:
    m = (cats == c) if c != 'all' else np.ones(len(cats), bool)
    diag[c] = dict(n=int(m.sum()), h_rel=float(np.median(hn[m])),
                   **{f'N{k}': float(np.median(Ne[k][m])) for k in KBW})
  (out / 'measure.json').write_text(json.dumps(diag, indent=1))
  print(json.dumps(diag, indent=1), flush=True)


def fit(args):
  import mbrl.models
  import mbrl.util
  import mbrl.util.common
  from mbpo_probe import run_mbpo
  env, cfgE = args.env, ENVS[args.env]
  tag = args.kind
  if args.kind == 'fisher_dens':
    tag += f'_k{args.kbw}b{args.balance}'
  if args.kind == 'fisher_cnt':
    tag += f'_k{args.kbw}a{args.alpha}c{args.wmax:g}'
  if args.kind == 'fisher_dim':
    tag += f'_{args.dims.replace(",", "-")}x{args.dimw:g}'
  out = OUT / env / f'{tag}_{args.lam}__s{args.seed}'
  if args.dump:                   # diagnostic refit: own dir, keeps the main results intact
    out = OUT / env / '_diag' / f'{tag}_{args.lam}__s{args.seed}'
  out.mkdir(parents=True, exist_ok=True)
  (out / 'penalty.csv').unlink(missing_ok=True)
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  sets, _ = load_sets(env)
  train, ev = split(env, sets)
  P = np.load(OUT / env / 'eval.npy', allow_pickle=True).item()
  ds, da = train['obs'].shape[1], train['act'].shape[1]
  t0 = time.time()
  extra = {}
  if args.kind == 'fisher_dens':
    M = np.load(OUT / env / f'measure_b{args.balance}_s{args.seed}.npz')
    Nc = np.maximum(M[f'N{args.kbw}'], 1.0)[:, None]
    W = 1.0 / (Nc * np.maximum(M['h'], args.hfloor))
    extra = dict(w_quantiles=np.quantile(W, [0.01, 0.5, 0.99], 0).mean(1).tolist(),
                 kbw=args.kbw, balance=args.balance)
    cfg, dyn, trainer = build_model(args, cfgE, ds, da, 'fisher_split', args.lam, out)
    train_ensemble(dyn, trainer, cfg.overrides, train, args.seed, W=W)
  elif args.kind == 'fisher_cnt':
    M = np.load(OUT / env / f'measure_b1_s{args.seed}.npz')
    Nc = np.maximum(M[f'N{args.kbw}'], 1.0)
    w = np.clip((np.median(Nc) / Nc) ** args.alpha, 0.0, args.wmax)
    W = np.repeat(w[:, None], ds, 1)
    extra = dict(w_quantiles=np.quantile(w, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
                 w_mean=float(w.mean()), frac_clipped=float((w >= args.wmax).mean()),
                 kbw=args.kbw, alpha=args.alpha, wmax=args.wmax)
    cfg, dyn, trainer = build_model(args, cfgE, ds, da, 'fisher_full_w', args.lam, out)
    train_ensemble(dyn, trainer, cfg.overrides, train, args.seed, W=W)
  elif args.kind == 'fisher_dim':  # per-output lambda: Fisher-full, output dims in --dims x dimw
    dims = [int(i) for i in args.dims.split(',')]
    W = np.ones((len(train['act']), ds))
    W[:, dims] = args.dimw
    extra = dict(dims=dims, dimw=args.dimw)
    cfg, dyn, trainer = build_model(args, cfgE, ds, da, 'fisher_full_w', args.lam, out)
    train_ensemble(dyn, trainer, cfg.overrides, train, args.seed, W=W)
  else:
    cfg, dyn, trainer = build_model(args, cfgE, ds, da, args.kind, args.lam, out)
    buf = mbrl.util.ReplayBuffer(len(train['act']), (ds,), (da,),
                                 rng=np.random.default_rng(args.seed), obs_type=np.double,
                                 action_type=np.double, reward_type=np.double)
    z = np.zeros(len(train['act']), bool)
    buf.add_batch(train['obs'], train['act'], train['nxt'], train['rew'], z, z)
    mbrl.util.common.train_model_and_save_model_and_data(dyn, trainer, cfg.overrides, buf,
                                                        work_dir=None)
  gm = dyn.model
  gm.eval()
  elites = list(gm.elite_models) if gm.elite_models is not None else list(range(len(gm)))
  dev = gm.mean_and_logvar.weight.device
  el = torch.tensor(elites, device=dev)
  mu = dyn.input_normalizer.mean.to(dev).float()
  sd = dyn.input_normalizer.std.to(dev).float()

  def predict(s, a):
    x = (torch.tensor(np.concatenate([s, a], 1), dtype=torch.float32, device=dev) - mu) / sd
    with torch.no_grad():
      m, lv = gm.forward(x[None].expand(len(gm), -1, -1).contiguous(), use_propagation=False)
    m, v = m[el][..., :ds], torch.exp(lv[el][..., :ds])
    return m.mean(0).cpu().numpy(), m.cpu().numpy(), v.cpu().numpy()

  floor = lambda v: np.maximum(v, 1e-3 * np.median(v))
  dvar = floor((train['nxt'] - train['obs']).var(0))
  svar = floor(train['obs'].var(0))
  if cfgE['nx'] is None:
    groups = {'arm_pos': list(range(7)), 'arm_vel': list(range(7, 14)),
              'extra': list(range(14, ds))}
  else:
    npos = {'hopper': 5, 'walker2d': 8, 'halfcheetah': 8, 'ant': 13,
            'invertedpendulum': 2}[env]
    groups = {'pos': list(range(npos)), 'root_vel': list(range(npos, npos + cfgE['root'])),
              'joint_vel': list(range(npos + cfgE['root'], ds))}
  grp = lambda e: {'all': float(e.mean()), **{g: float(e[..., gi].mean())
                                              for g, gi in groups.items() if gi}}
  res = dict(env=env, kind=args.kind, lam=args.lam, seed=args.seed,
             fit=dict(seconds=time.time() - t0, updates=gm.n_updates, elites=[int(e) for e in elites]),
             ntrain=len(train['act']), **extra)
  dump = {}
  for name, E in ev.items():
    p = P[name]
    idx, cats = p['idx'], p['cats']
    s, a, s2 = E['obs'][idx], E['act'][idx], E['nxt'][idx]
    pm, m, v = predict(s, a)
    err = (pm - (s2 - s)) ** 2 / dvar
    z2 = (((m - (s2 - s)[None]) ** 2) / v).mean(0)
    r = dict(onestep={'all': grp(err)}, calib={'all': grp(z2)})
    for c in sorted(set(cats) - {'na'}):
      r['onestep'][c] = grp(err[cats == c])
      r['calib'][c] = grp(z2[cats == c])
    hs = p['hstarts']
    cur = E['obs'][hs].copy()
    hst, hdim = [], []
    for h in range(H):
      pm3, m3, v3 = predict(cur, E['act'][hs + h])
      cur = cur + pm3
      e3 = (cur - E['nxt'][hs + h]) ** 2 / svar
      hst.append(float(e3.mean()))
      if args.dump:
        hdim.append(np.stack([e3, (m3.std(0) ** 2) / svar, v3.mean(0) / svar], 0))
    if args.dump:                 # per start: error / ensemble spread / aleatoric var, per dim
      import torch as _t
      Md = np.load(OUT / env / f'measure_b1_s{args.seed}.npz')
      nx = norm_inputs(train)
      dv = 'cuda' if _t.cuda.is_available() else 'cpu'
      X = _t.as_tensor(nx(train['obs'], train['act']), dtype=_t.float32, device=dv)
      q = lambda s_, a_: kernel_counts(_t.as_tensor(nx(s_, a_), dtype=_t.float32, device=dv),
                                       X, float(Md['r32'])).cpu().numpy()
      dump[name] = dict(h=np.array(hdim, np.float32), N_start=q(E['obs'][hs], E['act'][hs]),
                        one=err.astype(np.float32), N_one=q(s, a), cats=np.asarray(cats))
    r['hstep'] = {str(h): hst[h - 1] for h in (1, 5, 10, 15)}
    if p['noisy'] is not None:
      ok = p['ok']
      pm2, _, _ = predict(s, p['noisy'])
      e2 = (pm2 - (p['truth'] - s)) ** 2 / dvar
      r['noise0.3'] = {'all': grp(e2[ok]), **{c: grp(e2[ok & (cats == c)])
                                              for c in sorted(set(cats) - {'na'})
                                              if (ok & (cats == c)).any()}}
    res[name] = r
  (out / 'metrics.json').write_text(json.dumps(res, indent=1))
  if args.dump:
    np.savez_compressed(out / 'diag.npz', groups=json.dumps(groups),
                        **{f'{k}__{f}': v for k, d in dump.items() for f, v in d.items()})
  print(json.dumps({k: (res[k]['onestep']['all']['all'] if isinstance(res[k], dict)
                        and 'onestep' in res[k] else res[k])
                    for k in res}, indent=1))


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('mode', choices=['prepare', 'fit', 'measure'])
  ap.add_argument('--env', required=True, choices=list(ENVS))
  ap.add_argument('--kind', default='none',
                  choices=['none', 'gp_exact', 'fisher_exact', 'fisher_joint', 'fisher_full',
                           'fisher_dens', 'fisher_cnt', 'fisher_dim'])
  ap.add_argument('--dims', default='0,1,2,3,4,16,17,18',
                  help="fisher_dim: output dims with the larger weight (default: Ant torso "
                       "height, orientation quaternion and angular velocity)")
  ap.add_argument('--dimw', type=float, default=100.0, help='fisher_dim: weight on --dims')
  ap.add_argument('--lam', type=float, default=0.0)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--max-epochs', type=int, default=0)
  ap.add_argument('--dump', action='store_true',
                  help='fit: write per-rollout, per-dim errors and start counts (diag.npz) '
                       'to OUT/env/_diag/')
  ap.add_argument('--balance', type=int, default=1, help='measure: density-balanced resample')
  ap.add_argument('--kbw', type=float, default=1.0,
                  help='kernel bandwidth / median 32nd-neighbour distance (one of 0.5, 1, 2)')
  ap.add_argument('--alpha', type=float, default=0.5, help='fisher_cnt: count exponent')
  ap.add_argument('--wmax', type=float, default=10.0, help='fisher_cnt: weight clip')
  ap.add_argument('--hfloor', type=float, default=1e-8, help='fisher_dens: floor on h')
  args = ap.parse_args()
  if args.mode == 'prepare':
    prepare(args.env)
  elif args.mode == 'measure':
    measure(args)
  else:
    fit(args)


if __name__ == '__main__':
  main()
