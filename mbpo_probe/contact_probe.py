"""Where do GP and Fisher put their weight around contacts? Static probe on a trained MBPO model.

For real transitions (s, a, s') from an MBPO run's replay buffer:
  1. Contacts: load s into MuJoCo (x-position set to 0; the floor is flat), apply a for the
     env's frame_skip substeps and record which geoms touch the floor at s and after each
     substep. A transition is a 'switch' if the set of feet on the floor changes, 'stance'
     if a foot touches throughout, 'flight' if none does; 'body' if a non-foot geom touches.
  2. True sensitivity: central finite differences of the simulator's one-step map, at a
     step of eps * (data std) per input, giving d(delta s)/d(input) in the model's
     normalized-input units, for state inputs and action inputs.
  3. Model: per member, the exact Jacobian of the predicted mean state change with respect
     to the normalized inputs and the predicted sigma, giving per output dimension i the
     GP term ||J_i||^2 and the Fisher term ||J_i||^2 / sigma_i^2 (state and action columns
     separately), plus the ensemble-mean prediction error against the buffer's s'.

Summaries by transition category and output group (positions, body velocities vx/vz/w_torso,
limb velocities): sigma; each penalty's share of mass against the category's share of data;
model vs true sensitivity and the share of each penalty's mass on entries where the model is
more sensitive than the simulator ('excess', what a smoothness penalty should remove) as
opposed to less ('real sensitivity', which a penalty would push further from the truth);
and normalized one-step error.

  python -m mbpo_probe.contact_probe --run ../runs/mbpo/hopper_pilot/none_0__s0 \
      --out ../runs/mbpo/contact_probe/hopper
"""
import argparse
import json
import pathlib
import warnings

import numpy as np
import omegaconf
import torch
import torch.nn.functional as F

warnings.filterwarnings('ignore')

ENVS = {'hopper': 'Hopper-v4', 'walker2d': 'Walker2d-v4'}


def load_model(run, obs_dim, act_dim):
  import mbrl.util.common
  cfg = omegaconf.OmegaConf.load(run / 'config.yaml')
  cfg.dynamics_model.pen_log = None
  cfg.device = 'cpu'
  # Our own MBPO checkpoints: weights saved from GPU and a numpy scalar in the dict.
  torch.serialization.add_safe_globals(
      [np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64)),
       type(np.dtype(np.float32)), type(np.dtype(np.int64))])
  load = torch.load
  torch.load = lambda *a, **k: load(*a, **{**k, 'map_location': 'cpu'})
  try:
    dyn = mbrl.util.common.create_one_dim_tr_model(cfg, (obs_dim,), (act_dim,), model_dir=run)
  finally:
    torch.load = load
  return cfg, dyn


def full_jacobian(gm, x):
  """x [E, B, Din] normalized -> J [E, B, Din, ds_out] of the mean state change, and the
  state-output log-variance [E, B, ds]."""
  ds = gm.ds
  layers = gm._layers()
  h, T = x, None
  for i, (W, b) in enumerate(layers):
    pre = torch.baddbmm(b, h, W)
    dpre = (W[:, None].expand(-1, x.shape[1], -1, -1) if T is None
            else torch.einsum('ebdh,ehk->ebdk', T, W))
    if i < len(layers) - 1:
      h = F.silu(pre)
      s = torch.sigmoid(pre)
      T = dpre * (s * (1 + pre * (1 - s)))[:, :, None, :]
    else:
      J, out = dpre[..., :ds], pre
  lv = out[..., gm.out_size:]
  lv = gm.max_logvar - F.softplus(gm.max_logvar - lv)
  lv = gm.min_logvar + F.softplus(lv - gm.min_logvar)
  return J, lv[..., :ds]


class Sim:
  def __init__(self, env_id):
    import gymnasium as gym
    import mujoco
    self.mj = mujoco
    self.env = gym.make(env_id).unwrapped
    self.env.reset(seed=0)
    self.m, self.d = self.env.model, self.env.data
    self.nq = self.m.nq
    self.names = [self.m.geom(i).name for i in range(self.m.ngeom)]
    self.floor = self.names.index('floor')

  def _set(self, s):
    qpos = np.concatenate([[0.0], s[:self.nq - 1]])
    qvel = s[self.nq - 1:]
    self.env.set_state(qpos, qvel)

  def _contacts(self):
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
    for _ in range(self.env.frame_skip):
      self.mj.mj_step(self.m, self.d)
      if track:
        self.mj.mj_forward(self.m, self.d)
        sets.append(self._contacts())
    self.mj.mj_rnePostConstraint(self.m, self.d)
    return self.env._get_obs().copy(), sets


def categorize(sets):
  feet = [frozenset(g for g in s if 'foot' in g) for s in sets]
  body = any(g for s in sets for g in s if 'foot' not in g)
  if body:
    return 'body'
  if len(set(feet)) > 1:
    return 'switch'
  return 'stance' if feet[0] else 'flight'


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--run', required=True)
  ap.add_argument('--data', default=None,
                  help='run dir whose replay buffer to probe (default: --run; another seed '
                       "gives held-out data, since a run's model was trained on its own buffer)")
  ap.add_argument('--out', required=True)
  ap.add_argument('--n', type=int, default=3000)
  ap.add_argument('--eps', type=float, default=0.02, help='FD step, fraction of data std')
  ap.add_argument('--seed', type=int, default=0)
  args = ap.parse_args()
  run, out = pathlib.Path(args.run), pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  cfg = omegaconf.OmegaConf.load(run / 'config.yaml')
  env = {'gym___Hopper-v4': 'hopper', 'gym___Walker2d-v4': 'walker2d'}[cfg.overrides.env]
  sim = Sim(ENVS[env])
  data = pathlib.Path(args.data) if args.data else run
  buf = np.load(data / 'replay_buffer.npz')
  S, A, S2 = buf['obs'], buf['action'], buf['next_obs']
  ds, da = S.shape[1], A.shape[1]
  npos = sim.nq - 1
  _, dyn = load_model(run, ds, da)
  gm = dyn.model
  mu = dyn.input_normalizer.mean.cpu().numpy().ravel()
  sd = dyn.input_normalizer.std.cpu().numpy().ravel()

  rng = np.random.default_rng(args.seed)
  idx = rng.choice(len(S), size=min(args.n, len(S)), replace=False)
  cats, Jt, rep, keep = [], [], [], []
  for t in idx:
    s, a = S[t].astype(np.float64), A[t].astype(np.float64)
    s2, sets = sim.step(s, a, track=True)
    rep.append(np.abs(s2 - S2[t]).max())
    cats.append(categorize(sets))
    J = np.zeros((ds + da, ds))
    for j in range(ds + da):
      e = args.eps * sd[j]
      up, dn = s.copy(), s.copy()
      au, ad = a.copy(), a.copy()
      if j < ds:
        up[j] += e; dn[j] -= e
      else:
        au[j - ds] += e; ad[j - ds] -= e
      fu, _ = sim.step(up, au)
      fd, _ = sim.step(dn, ad)
      dsp = (fu - fd) / (2 * e)                 # d s' / d input_j (raw)
      if j < ds:
        dsp[j] -= 1.0                           # delta s = s' - s
      J[j] = dsp * sd[j]                        # per unit of normalized input
    Jt.append(J)
  rep = np.array(rep)
  ok = rep < 1e-6 * (1 + np.abs(S2[idx]).max(1))
  cats = np.array(cats)
  Jt = np.stack(Jt)                              # [n, Din, ds]

  x = np.concatenate([S[idx], A[idx]], 1)
  xn = torch.tensor((x - mu) / sd, dtype=torch.float32)
  E = len(gm)
  with torch.no_grad():
    J, lv = full_jacobian(gm, xn[None].expand(E, -1, -1).contiguous())
    mean, _ = gm.forward(xn[None].expand(E, -1, -1).contiguous(), use_propagation=False)
  J, var = J.numpy(), np.exp(lv.numpy())         # [E, n, Din, ds], [E, n, ds]
  pred = mean.numpy()[..., :ds].mean(0)
  err = (pred - (S2[idx] - S[idx])) ** 2 / (S2 - S).var(0)

  cols = {'state': slice(0, ds), 'action': slice(ds, ds + da)}
  groups = {'pos': list(range(npos)), 'body_vel': list(range(npos, npos + 3)),
            'limb_vel': list(range(npos + 3, ds))}
  res = dict(env=env, run=str(run), data=str(data), n=int(len(idx)), n_ok=int(ok.sum()),
             reproduction_max_err_median=float(np.median(rep)), eps=args.eps)
  cat_names = ['flight', 'stance', 'switch', 'body']
  res['category_share'] = {c: float(np.mean(cats[ok] == c)) for c in cat_names}
  res['sigma_median'] = {c: {g: float(np.median(np.sqrt(var[:, ok & (cats == c)][..., gi])))
                             for g, gi in groups.items()}
                         for c in cat_names if (ok & (cats == c)).any()}
  for cname, cs in cols.items():
    rm = (J[:, :, cs, :] ** 2).sum(2)            # [E, n, ds] model row norms^2
    gp, fi = rm.mean(0), (rm / var).mean(0)      # [n, ds]
    tr = (Jt[:, cs, :] ** 2).sum(1)              # [n, ds] true row norms^2
    over = rm.mean(0) > tr
    blk = {}
    for name, pen in (('gp', gp), ('fisher', fi)):
      pk = pen[ok]
      blk[name] = {
          'mass_share_by_category': {c: float(pk[cats[ok] == c].sum() / pk.sum())
                                     for c in cat_names},
          'mass_share_by_group': {g: float(pk[:, gi].sum() / pk.sum())
                                  for g, gi in groups.items()},
          'mass_on_excess': float(pk[over[ok]].sum() / pk.sum()),
          'mass_on_excess_by_category': {
              c: float(pk[(cats[ok] == c)[:, None] & over[ok]].sum()
                       / max(pk[cats[ok] == c].sum(), 1e-30)) for c in cat_names},
      }
    blk['model_over_true_median'] = {
        c: {g: float(np.median((rm.mean(0) / np.maximum(tr, 1e-12))[ok & (cats == c)][:, gi]))
            for g, gi in groups.items()}
        for c in cat_names if (ok & (cats == c)).any()}
    blk['true_sens_median'] = {
        c: {g: float(np.median(tr[ok & (cats == c)][:, gi])) for g, gi in groups.items()}
        for c in cat_names if (ok & (cats == c)).any()}
    res[cname] = blk
  res['error_norm_mean'] = {
      c: {g: float(err[ok & (cats == c)][:, gi].mean()) for g, gi in groups.items()}
      for c in cat_names if (ok & (cats == c)).any()}
  (out / 'summary.json').write_text(json.dumps(res, indent=1))
  np.savez_compressed(out / 'arrays.npz', idx=idx, cats=cats, ok=ok, Jt=Jt, J=J, var=var,
                      err=err, rep=rep)
  print(json.dumps(res, indent=1))


if __name__ == '__main__':
  main()
