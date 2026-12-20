"""Offline test: does a penalty give MBPO a more accurate world model? (step 4 in
notes/running_notes_fisher.md)

Fits MBPO's ensemble (PenalizedGaussianMLP) once on a fixed replay buffer with MBPO's own
refit protocol (MBRL-Lib's train_model_and_save_model_and_data: 20% validation split,
early stopping, elites), with a constant penalty weight, then evaluates it on held-out real
transitions that the contact probe labelled and differentiated (contact_probe/arrays.npz):

  onestep   normalized one-step error of the elite-mean prediction, by contact category
            (flight/stance/switch/body) and output group (pos, body_vel, limb_vel)
  calib     mean r^2/sigma^2 over elites (1 = calibrated) and median sigma, same split
  sens      median model / true state sensitivity (row norms), same split
  offdata   one-step error at held-out states with off-data actions, against the simulator:
            actions + N(0, 0.1^2) and N(0, 0.3^2) (clipped), and actions sampled from a SAC
            policy trained in another run
  hstep     open-loop error of the chained elite-mean prediction along held-out
            trajectories with the logged actions, h = 1..15

Errors are squared errors divided by the training variance of each target dimension (one-
step: delta s; h-step: s), averaged over the dimensions of a group.

  python -m mbpo_probe.offline_fit --env hopper --kind fisher_joint --lam 1e-5 --seed 0 \
      --out ../runs/mbpo/offline/hopper/fisher_joint_1e-5__s0
"""
import argparse
import json
import pathlib
import time
import warnings

import numpy as np
import omegaconf
import torch

warnings.filterwarnings('ignore')
ROOT = pathlib.Path(__file__).resolve().parents[2] / 'runs' / 'mbpo'
SETUP = {  # training buffer, held-out probe (contact_probe output), SAC policy for offdata
    'hopper': dict(train=ROOT / 'hopper_pilot/none_0__s0',
                   probe=ROOT / 'contact_probe/hopper_heldout',
                   heldout=ROOT / 'hopper_pilot/none_0__s1',
                   sac=ROOT / 'hopper_pilot/gp_exact_1e-4__s1'),
    'walker2d': dict(train=ROOT / 'walker_pilot/none_0_c1000__s0',
                     probe=ROOT / 'contact_probe/walker_heldout',
                     heldout=ROOT / 'walker_pilot/gp_exact_1e-4_c60000__s1',
                     sac=ROOT / 'walker_pilot/fisher_exact_1e-6_c1000__s2'),
}
CATS = ['flight', 'stance', 'switch', 'body']


def allow_numpy_in_checkpoints():
  torch.serialization.add_safe_globals(
      [np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64)),
       type(np.dtype(np.float32)), type(np.dtype(np.int64))])


def make_cfg(train_run, args, out):
  cfg = omegaconf.OmegaConf.load(train_run / 'config.yaml')
  dm = cfg.dynamics_model
  dm.pen_kind, dm.pen_lam0 = args.kind, args.lam
  dm.pen_c = 1e30                            # constant weight in a single fit
  dm.pen_frac = 0.5
  dm.pen_log = str(out / 'penalty.csv')
  dm.pen_log_every = 500
  cfg.seed = args.seed
  cfg.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
  if args.max_epochs:
    cfg.overrides.num_epochs_train_model = args.max_epochs
  return cfg


def load_sac(run, env):
  import hydra
  import mbrl.planning
  cfg = omegaconf.OmegaConf.load(run / 'config.yaml')
  mbrl.planning.complete_agent_cfg(env, cfg.algorithm.agent)
  cfg.algorithm.agent.args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
  agent = hydra.utils.instantiate(cfg.algorithm.agent)
  ck = torch.load(run / 'sac.pth', map_location=cfg.algorithm.agent.args.device)
  agent.policy.load_state_dict(ck['policy_state_dict'])
  return agent


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--env', required=True, choices=list(SETUP))
  ap.add_argument('--kind', default='none',
                  choices=['none', 'gp_exact', 'fisher_exact', 'fisher_joint', 'fisher_full'])
  ap.add_argument('--lam', type=float, default=0.0)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', required=True)
  ap.add_argument('--max-epochs', type=int, default=0, help='cap (tests); 0 = until early stop')
  ap.add_argument('--n-hstep', type=int, default=300)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  (out / 'penalty.csv').unlink(missing_ok=True)
  allow_numpy_in_checkpoints()
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)

  import mbrl.util.common
  import mbrl.models
  from mbpo_probe.contact_probe import Sim, full_jacobian
  S = SETUP[args.env]
  tb = np.load(S['train'] / 'replay_buffer.npz')
  ds, da = tb['obs'].shape[1], tb['action'].shape[1]
  cfg = make_cfg(S['train'], args, out)
  cfg.dynamics_model.obs_size = ds
  dyn = mbrl.util.common.create_one_dim_tr_model(cfg, (ds,), (da,))
  rng = np.random.default_rng(args.seed)
  buf = mbrl.util.ReplayBuffer(len(tb['obs']), (ds,), (da,), rng=rng,
                               obs_type=np.double, action_type=np.double, reward_type=np.double)
  buf.add_batch(tb['obs'], tb['action'], tb['next_obs'], tb['reward'], tb['terminated'],
                tb['truncated'])
  trainer = mbrl.models.ModelTrainer(dyn, optim_lr=cfg.overrides.model_lr,
                                     weight_decay=cfg.overrides.model_wd)
  t0 = time.time()
  mbrl.util.common.train_model_and_save_model_and_data(dyn, trainer, cfg.overrides, buf,
                                                      work_dir=None)
  gm = dyn.model
  fit = dict(seconds=time.time() - t0, updates=gm.n_updates,
             elites=[int(e) for e in (gm.elite_models if gm.elite_models is not None
                                      else range(len(gm)))])
  print(f'fit: {fit}', flush=True)
  gm.eval()
  dev = gm.mean_and_logvar.weight.device
  el = torch.tensor(fit['elites'], device=dev)
  mu = dyn.input_normalizer.mean.to(dev).float()
  sd = dyn.input_normalizer.std.to(dev).float()
  E = len(gm)

  def predict(s, a):
    """raw s [n, ds], a [n, da] -> elite mean of delta-s means, elite means, variances."""
    x = (torch.tensor(np.concatenate([s, a], 1), dtype=torch.float32, device=dev) - mu) / sd
    with torch.no_grad():
      m, lv = gm.forward(x[None].expand(E, -1, -1).contiguous(), use_propagation=False)
    m, v = m[el][..., :ds], torch.exp(lv[el][..., :ds])
    return m.mean(0).cpu().numpy(), m.cpu().numpy(), v.cpu().numpy()

  dvar = (tb['next_obs'] - tb['obs']).var(0)
  svar = tb['obs'].var(0)
  npos = {'hopper': 5, 'walker2d': 8}[args.env]
  groups = {'pos': list(range(npos)), 'body_vel': list(range(npos, npos + 3)),
            'limb_vel': list(range(npos + 3, ds))}
  grp = lambda e: {g: float(e[..., gi].mean()) for g, gi in groups.items()}

  # Held-out probe transitions (contact-labelled, with finite-difference truth).
  P = np.load(S['probe'] / 'arrays.npz')
  hb = np.load(S['heldout'] / 'replay_buffer.npz')
  ok = P['ok']
  idx, cats, Jt = P['idx'][ok], P['cats'][ok], P['Jt'][ok]
  s, a, s2 = hb['obs'][idx], hb['action'][idx], hb['next_obs'][idx]
  pm, m, v = predict(s, a)
  err = (pm - (s2 - s)) ** 2 / dvar
  z2 = (((m - (s2 - s)[None]) ** 2) / v).mean(0)
  res = dict(env=args.env, kind=args.kind, lam=args.lam, seed=args.seed, fit=fit,
             n_probe=int(len(idx)))
  res['onestep'] = {'all': grp(err), **{c: grp(err[cats == c]) for c in CATS
                                        if (cats == c).any()}}
  res['calib_z2'] = {'all': grp(z2), **{c: grp(z2[cats == c]) for c in CATS
                                        if (cats == c).any()}}
  res['sigma_median'] = {c: {g: float(np.median(np.sqrt(v[:, cats == c][..., gi])))
                             for g, gi in groups.items()} for c in CATS if (cats == c).any()}
  x = (torch.tensor(np.concatenate([s, a], 1), dtype=torch.float32, device=dev) - mu) / sd
  with torch.no_grad():
    J, _ = full_jacobian(gm, x[None].expand(E, -1, -1).contiguous())
  rm = (J[el][:, :, :ds, :] ** 2).sum(2).mean(0).cpu().numpy()       # [n, ds]
  tr = (Jt[:, :ds, :] ** 2).sum(1)
  ratio = rm / np.maximum(tr, 1e-12)
  res['sens_ratio_median'] = {c: {g: float(np.median(ratio[cats == c][:, gi]))
                                  for g, gi in groups.items()}
                              for c in CATS if (cats == c).any()}

  # Off-data actions, simulator ground truth.
  env_id = {'hopper': 'Hopper-v4', 'walker2d': 'Walker2d-v4'}[args.env]
  sim = Sim(env_id)
  rngo = np.random.default_rng(1000 + args.seed)
  sac = load_sac(S['sac'], sim.env)
  with torch.no_grad():
    a_sac = sac.select_action(s.astype(np.float32), batched=True, evaluate=False)
  a_sac = np.asarray(a_sac).reshape(len(s), da)
  res['offdata'] = {}
  for name, aa in (('noise0.1', np.clip(a + 0.1 * rngo.standard_normal(a.shape), -1, 1)),
                   ('noise0.3', np.clip(a + 0.3 * rngo.standard_normal(a.shape), -1, 1)),
                   ('sac', np.clip(a_sac, -1, 1))):
    truth = np.stack([sim.step(s[i].astype(np.float64), aa[i].astype(np.float64))[0]
                      for i in range(len(s))])
    pm2, _, _ = predict(s, aa)
    e2 = (pm2 - (truth - s)) ** 2 / dvar
    res['offdata'][name] = {'all': grp(e2), **{c: grp(e2[cats == c]) for c in CATS
                                               if (cats == c).any()}}

  # H-step open loop along held-out trajectories with logged actions.
  H = 15
  O, A2, N2 = hb['obs'], hb['action'], hb['next_obs']
  done = hb['terminated'] | hb['truncated']
  contig = np.all(np.isclose(N2[:-1], O[1:]), 1) & ~done[:-1]
  run_ok = np.convolve(contig.astype(int), np.ones(H - 1, int), 'valid') == H - 1
  starts = np.flatnonzero(run_ok)
  starts = rngo.choice(starts, size=min(args.n_hstep, len(starts)), replace=False)
  cur = O[starts].astype(np.float64)
  hstep = []
  for h in range(H):
    pm3, _, _ = predict(cur, A2[starts + h])
    cur = cur + pm3
    e3 = (cur - N2[starts + h]) ** 2 / svar
    hstep.append(grp(e3) | {'all': float(e3.mean())})
  res['hstep'] = hstep
  (out / 'metrics.json').write_text(json.dumps(res, indent=1))
  print(json.dumps({k: res[k] for k in ('fit', 'onestep')}, indent=1))
  print('hstep all:', [round(h['all'], 4) for h in hstep])


if __name__ == '__main__':
  main()
