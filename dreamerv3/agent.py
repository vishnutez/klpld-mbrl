import re

import chex
import elements
import embodied.jax
import embodied.jax.nets as nn
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax

from . import rssm

f32 = jnp.float32
i32 = jnp.int32
sg = lambda xs, skip=False: xs if skip else jax.lax.stop_gradient(xs)
sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)
prefix = lambda xs, p: {f'{p}/{k}': v for k, v in xs.items()}
concat = lambda xs, a: jax.tree.map(lambda *x: jnp.concatenate(x, a), *xs)
isimage = lambda s: s.dtype == np.uint8 and len(s.shape) == 3


def _apply_decay(base_lam, step, reg_config):
  """
  Apply decay schedule to base_lam at the given (already-shifted) step.
  This is the original decay logic, now factored out so that
  compute_decayed_lambda() can shift the step before calling it.
  """
  decay_type = reg_config.get('decay', 'none')

  if decay_type == 'none' or base_lam <= 0:
    return base_lam

  decay_steps = reg_config.get('decay_steps', 100000)
  min_lam = reg_config.get('min_lam', 0.0)

  if decay_type == 'linear':
    progress = jnp.minimum(f32(step) / f32(decay_steps), 1.0)
    decay_factor = 1.0 - progress
    decayed_lam = min_lam + (base_lam - min_lam) * decay_factor

  elif decay_type == 'exponential':
    progress = jnp.minimum(f32(step) / f32(decay_steps), 1.0)
    decay_factor = jnp.exp(-5.0 * progress)
    decayed_lam = min_lam + (base_lam - min_lam) * decay_factor

  elif decay_type == 'cosine':
    progress = jnp.minimum(f32(step) / f32(decay_steps), 1.0)
    decay_factor = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
    decayed_lam = min_lam + (base_lam - min_lam) * decay_factor

  elif decay_type == 'step':
    decay_interval = reg_config.get('decay_interval', 5000)
    decay_factor = reg_config.get('decay_factor', 0.9)
    num_decays = step // decay_interval
    decayed_lam = base_lam * jnp.power(f32(decay_factor), f32(num_decays))
    decayed_lam = jnp.maximum(decayed_lam, min_lam)

  elif decay_type == 'sqrt_time':
    decayed_lam = base_lam / jnp.sqrt(f32(step) / 1000 + 1.0)
    decayed_lam = jnp.maximum(decayed_lam, min_lam)

  elif decay_type == 'custom':
    schedule_steps = reg_config.get('schedule_steps', [0])
    schedule_values = reg_config.get('schedule_values', [0.0])

    is_placeholder = (
        len(schedule_steps) == 1 and schedule_steps[0] == 0 and
        len(schedule_values) == 1 and schedule_values[0] == 0.0
    )

    if is_placeholder:
      decayed_lam = base_lam
    else:
      steps_arr = jnp.array(schedule_steps, dtype=f32)
      values_arr = jnp.array(schedule_values, dtype=f32)
      values_with_base = jnp.concatenate([jnp.array([base_lam]), values_arr])
      idx = jnp.searchsorted(steps_arr, f32(step), side='right')
      idx = jnp.minimum(idx, len(values_with_base) - 1)
      decayed_lam = values_with_base[idx]
      decayed_lam = jnp.maximum(decayed_lam, min_lam)

  else:
    decayed_lam = base_lam

  return decayed_lam


def compute_decayed_lambda(base_lam, step, reg_config, env_to_opt_ratio=1.0):
  """
  Compute a regularizer lambda with optional delayed activation and decay.

  Args:
    base_lam: Base lambda value from config (e.g. prior_lam or post_lam).
    step: Current optimizer step (self.opt.step).
    reg_config: Config dict for the active regularizer arm (gp, fisher,
      vat or noise). All three carry the same schedule key names. Uses 'start_step' (in env steps) to gate
      activation: lambda is 0 before start_step, then jumps to base_lam
      and any configured decay schedule runs from that point onward.
    env_to_opt_ratio: Conversion factor = train_ratio / (batch_size * batch_length).
      Used to convert the env-step-based start_step to optimizer steps.

  Returns:
    Effective lambda value (JAX scalar).
  """
  if base_lam <= 0:
    return base_lam

  start_env = reg_config.get('start_step', 0)
  start_opt = f32(start_env) * f32(env_to_opt_ratio)
  fstep = f32(step)

  effective_step = jnp.maximum(fstep - start_opt, 0)
  decayed_lam = _apply_decay(base_lam, effective_step, reg_config)

  return jnp.where(fstep >= start_opt, decayed_lam, 0.0)


def _lam_key(loss_name):
  """Map a regularizer loss name to the config key holding its lambda."""
  assert loss_name.endswith(('_prior', '_post')), loss_name
  return 'prior_lam' if loss_name.endswith('_prior') else 'post_lam'


def reg_loss_names(reg_typ, reg_config):
  """Loss names the configured regularizer arm contributes to the loss dict.

  Empty for 'none' and for 'sn' (a reparameterization, not a loss), and also
  for the noise arm in 'injection' mode, which perturbs the forward pass
  instead of adding a penalty.
  """
  names = rssm.RSSM.REG_LOSSES[reg_typ]
  if reg_typ == 'noise' and reg_config.get('mode', 'consistency') != (
      'consistency'):
    return ()
  return names


class Agent(embodied.jax.Agent):

  banner = [
      r"---  ___                           __   ______ ---",
      r"--- |   \ _ _ ___ __ _ _ __  ___ _ \ \ / /__ / ---",
      r"--- | |) | '_/ -_) _` | '  \/ -_) '/\ V / |_ \ ---",
      r"--- |___/|_| \___\__,_|_|_|_\___|_|  \_/ |___/ ---",
  ]

  def __init__(self, obs_space, act_space, config):
    self.obs_space = obs_space
    self.act_space = act_space
    self.config = config

    exclude = ('is_first', 'is_last', 'is_terminal', 'reward')
    enc_space = {k: v for k, v in obs_space.items() if k not in exclude}
    dec_space = {k: v for k, v in obs_space.items() if k not in exclude}
    self.enc = {
        'simple': rssm.Encoder,
    }[config.enc.typ](enc_space, **config.enc[config.enc.typ], name='enc')
    self.dyn = {
        'rssm': rssm.RSSM,
    }[config.dyn.typ](act_space, **config.dyn[config.dyn.typ], name='dyn')
    self.dec = {
        'simple': rssm.Decoder,
    }[config.dec.typ](dec_space, **config.dec[config.dec.typ], name='dec')

    self.feat2tensor = lambda x: jnp.concatenate([
        nn.cast(x['deter']),
        nn.cast(x['stoch'].reshape((*x['stoch'].shape[:-2], -1)))], -1)

    scalar = elements.Space(np.float32, ())
    binary = elements.Space(bool, (), 0, 2)
    self.rew = embodied.jax.MLPHead(scalar, **config.rewhead, name='rew')
    self.con = embodied.jax.MLPHead(binary, **config.conhead, name='con')

    d1, d2 = config.policy_dist_disc, config.policy_dist_cont
    outs = {k: d1 if v.discrete else d2 for k, v in act_space.items()}
    self.pol = embodied.jax.MLPHead(
        act_space, outs, **config.policy, name='pol')

    self.val = embodied.jax.MLPHead(scalar, **config.value, name='val')
    self.slowval = embodied.jax.SlowModel(
        embodied.jax.MLPHead(scalar, **config.value, name='slowval'),
        source=self.val, **config.slowvalue)

    self.retnorm = embodied.jax.Normalize(**config.retnorm, name='retnorm')
    self.valnorm = embodied.jax.Normalize(**config.valnorm, name='valnorm')
    self.advnorm = embodied.jax.Normalize(**config.advnorm, name='advnorm')

    self.modules = [
        self.dyn, self.enc, self.dec, self.rew, self.con, self.pol, self.val]
    self.opt = embodied.jax.Optimizer(
        self.modules, self._make_opt(**config.opt), summary_depth=1,
        name='opt')

    scales = self.config.loss_scales.copy()
    rec = scales.pop('rec')
    scales.update({k: rec for k in dec_space})
    # Store the active smoothness regularizer's config for dynamic lambda
    # computation. Exactly one arm can be active; rssm.RSSM._check_exclusive
    # enforces that at construction, so this only has to find the live one.
    dyncfg = config.dyn.get(config.dyn.typ, {})
    self.reg_typ = dyncfg.get('reg', {}).get('typ', 'gp')
    self.reg_config = dyncfg.get(self.reg_typ, {})
    self._reg_losses = reg_loss_names(self.reg_typ, self.reg_config)
    # Kept as an alias so anything still reaching for the GP config works.
    self.gp_config = dyncfg.get('gp', {})
    batch_steps = config.batch_size * config.batch_length
    self._env_to_opt_ratio = config.train_ratio / batch_steps
    # Seed the regularizer scales from config. They are recomputed each step in
    # loss() so that start_step gating and the decay schedules apply.
    for name in self._reg_losses:
      lam = float(self.reg_config.get(_lam_key(name), 0.0))
      if name not in scales and lam > 0:
        scales[name] = lam
    self.scales = scales

  @property
  def policy_keys(self):
    return '^(enc|dyn|dec|pol)/'

  @property
  def ext_space(self):
    spaces = {}
    spaces['consec'] = elements.Space(np.int32)
    spaces['stepid'] = elements.Space(np.uint8, 20)
    if self.config.replay_context:
      spaces.update(elements.tree.flatdict(dict(
          enc=self.enc.entry_space,
          dyn=self.dyn.entry_space,
          dec=self.dec.entry_space)))
    return spaces

  def init_policy(self, batch_size):
    zeros = lambda x: jnp.zeros((batch_size, *x.shape), x.dtype)
    return (
        self.enc.initial(batch_size),
        self.dyn.initial(batch_size),
        self.dec.initial(batch_size),
        jax.tree.map(zeros, self.act_space))

  def init_train(self, batch_size):
    return self.init_policy(batch_size)

  def init_report(self, batch_size):
    return self.init_policy(batch_size)

  def policy(self, carry, obs, mode='train'):
    (enc_carry, dyn_carry, dec_carry, prevact) = carry
    kw = dict(training=False, single=True)
    reset = obs['is_first']
    enc_carry, enc_entry, tokens = self.enc(enc_carry, obs, reset, **kw)
    dyn_carry, dyn_entry, feat = self.dyn.observe(
        dyn_carry, tokens, prevact, reset, **kw)
    dec_entry = {}
    if dec_carry:
      dec_carry, dec_entry, recons = self.dec(dec_carry, feat, reset, **kw)
    policy = self.pol(self.feat2tensor(feat), bdims=1)
    act = sample(policy)
    out = {}
    out['finite'] = elements.tree.flatdict(jax.tree.map(
        lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
        dict(obs=obs, carry=carry, tokens=tokens, feat=feat, act=act)))
    carry = (enc_carry, dyn_carry, dec_carry, act)
    if self.config.replay_context:
      out.update(elements.tree.flatdict(dict(
          enc=enc_entry, dyn=dyn_entry, dec=dec_entry)))
    return carry, act, out

  def train(self, carry, data):
    carry, obs, prevact, stepid = self._apply_replay_context(carry, data)
    metrics, (carry, entries, outs, mets) = self.opt(
        self.loss, carry, obs, prevact, training=True, has_aux=True)
    metrics.update(mets)
    self.slowval.update()
    outs = {}
    if self.config.replay_context:
      updates = elements.tree.flatdict(dict(
          stepid=stepid, enc=entries[0], dyn=entries[1], dec=entries[2]))
      B, T = obs['is_first'].shape
      assert all(x.shape[:2] == (B, T) for x in updates.values()), (
          (B, T), {k: v.shape for k, v in updates.items()})
      outs['replay'] = updates
    # if self.config.replay.fracs.priority > 0:
    #   outs['replay']['priority'] = losses['model']
    carry = (*carry, {k: data[k][:, -1] for k in self.act_space})
    return carry, outs, metrics

  def loss(self, carry, obs, prevact, training):
    enc_carry, dyn_carry, dec_carry = carry
    reset = obs['is_first']
    B, T = reset.shape
    losses = {}
    metrics = {}

    # World model
    enc_carry, enc_entries, tokens = self.enc(
        enc_carry, obs, reset, training)
    dyn_carry, dyn_entries, los, repfeat, mets = self.dyn.loss(
        dyn_carry, tokens, prevact, reset, training)
    losses.update(los)
    metrics.update(mets)
    dec_carry, dec_entries, recons = self.dec(
        dec_carry, repfeat, reset, training)
    inp = sg(self.feat2tensor(repfeat), skip=self.config.reward_grad)
    losses['rew'] = self.rew(inp, 2).loss(obs['reward'])
    con = f32(~obs['is_terminal'])
    if self.config.contdisc:
      con *= 1 - 1 / self.config.horizon
    losses['con'] = self.con(self.feat2tensor(repfeat), 2).loss(con)
    for key, recon in recons.items():
      space, value = self.obs_space[key], obs[key]
      assert value.dtype == space.dtype, (key, space, value.dtype)
      target = f32(value) / 255 if isimage(space) else value
      losses[key] = recon.loss(sg(target))

    B, T = reset.shape
    shapes = {k: v.shape for k, v in losses.items()}
    assert all(x == (B, T) for x in shapes.values()), ((B, T), shapes)

    # Imagination
    K = min(self.config.imag_last or T, T)
    H = self.config.imag_length
    starts = self.dyn.starts(dyn_entries, dyn_carry, K)
    policyfn = lambda feat: sample(self.pol(self.feat2tensor(feat), 1))
    _, imgfeat, imgprevact = self.dyn.imagine(starts, policyfn, H, training)
    first = jax.tree.map(
        lambda x: x[:, -K:].reshape((B * K, 1, *x.shape[2:])), repfeat)
    imgfeat = concat([sg(first, skip=self.config.ac_grads), sg(imgfeat)], 1)
    lastact = policyfn(jax.tree.map(lambda x: x[:, -1], imgfeat))
    lastact = jax.tree.map(lambda x: x[:, None], lastact)
    imgact = concat([imgprevact, lastact], 1)
    assert all(x.shape[:2] == (B * K, H + 1) for x in jax.tree.leaves(imgfeat))
    assert all(x.shape[:2] == (B * K, H + 1) for x in jax.tree.leaves(imgact))
    inp = self.feat2tensor(imgfeat)
    los, imgloss_out, mets = imag_loss(
        imgact,
        self.rew(inp, 2).pred(),
        self.con(inp, 2).prob(1),
        self.pol(inp, 2),
        self.val(inp, 2),
        self.slowval(inp, 2),
        self.retnorm, self.valnorm, self.advnorm,
        update=training,
        contdisc=self.config.contdisc,
        horizon=self.config.horizon,
        **self.config.imag_loss)
    losses.update({k: v.mean(1).reshape((B, K)) for k, v in los.items()})
    metrics.update(mets)

    # Replay
    if self.config.repval_loss:
      feat = sg(repfeat, skip=self.config.repval_grad)
      last, term, rew = [obs[k] for k in ('is_last', 'is_terminal', 'reward')]
      boot = imgloss_out['ret'][:, 0].reshape(B, K)
      feat, last, term, rew, boot = jax.tree.map(
          lambda x: x[:, -K:], (feat, last, term, rew, boot))
      inp = self.feat2tensor(feat)
      los, reploss_out, mets = repl_loss(
          last, term, rew, boot,
          self.val(inp, 2),
          self.slowval(inp, 2),
          self.valnorm,
          update=training,
          horizon=self.config.horizon,
          **self.config.repl_loss)
      losses.update(los)
      metrics.update(prefix(mets, 'reploss'))

    # Gradient penalty losses are optional, so we check subset relationship
    missing_losses = set(losses.keys()) - set(self.scales.keys())
    missing_scales = set(self.scales.keys()) - set(losses.keys())
    # Filter out the optional regularizer losses from missing scales. Every
    # arm's names are optional, not just the active one's, so that switching
    # arms cannot trip the assert.
    optional_losses = {
        n for names in rssm.RSSM.REG_LOSSES.values() for n in names}
    missing_scales_required = missing_scales - optional_losses
    assert not missing_losses, f"Unexpected losses: {missing_losses}"
    assert not missing_scales_required, f"Missing required losses: {missing_scales_required}"
    
    # Compute dynamic scales for GP losses based on current step
    current_step = self.opt.step.read()
    dynamic_scales = dict(self.scales)  # Copy base scales
    
    # Apply the start_step gate and decay schedule to the active arm's lambdas
    for name in self._reg_losses:
      if name in dynamic_scales:
        base_lam = self.reg_config.get(_lam_key(name), 0.0)
        dynamic_scales[name] = compute_decayed_lambda(
            base_lam, current_step, self.reg_config, self._env_to_opt_ratio)

    # Log decayed lambda values for monitoring
    for name in self._reg_losses:
      if name in losses:
        metrics[f'{name}_lam'] = dynamic_scales.get(name, 0.0)
    
    metrics.update({f'loss/{k}': v.mean() for k, v in losses.items()})
    loss = sum([v.mean() * dynamic_scales[k] for k, v in losses.items() if k in dynamic_scales])

    carry = (enc_carry, dyn_carry, dec_carry)
    entries = (enc_entries, dyn_entries, dec_entries)
    outs = {'tokens': tokens, 'repfeat': repfeat, 'losses': losses}
    return loss, (carry, entries, outs, metrics)

  def report(self, carry, data):
    if not self.config.report:
      return carry, {}

    carry, obs, prevact, _ = self._apply_replay_context(carry, data)
    (enc_carry, dyn_carry, dec_carry) = carry
    B, T = obs['is_first'].shape
    RB = min(6, B)
    metrics = {}

    # Train metrics
    _, (new_carry, entries, outs, mets) = self.loss(
        carry, obs, prevact, training=False)
    metrics.update(mets)

    # Exact per-class sensitivities for comparing the GP and Fisher penalties
    # offline (score_ckpts.py penalties). Off by default: it costs one backward
    # pass per categorical entry.
    probe = int(self.config.get('report_penprobe', 0))
    if probe:
      metrics.update(self.dyn.penalty_probe(
          entries[1]['deter'], outs['tokens'], probe))

    # Branch comparison (branch_wm.py): posterior and prior logits, latent
    # features and the exact posterior penalties at fixed held-out points.
    dump = int(self.config.get('report_dump', 0))
    if dump:
      dd, dt = self.dyn._probe_points(entries[1]['deter'], outs['tokens'], dump)
      metrics['dump/post_logit'] = self.dyn._log_probs(
          self.dyn._post_logits(dd, dt)).astype(f32)
      metrics['dump/prior_logit'] = self.dyn._log_probs(
          self.dyn._prior(dd)).astype(f32)
      metrics['dump/deter'] = dd.astype(f32)
      metrics['dump/tokens'] = dt.astype(f32)
      for kind in ('gp', 'fisher'):
        metrics[f'dump/pen_{kind}'] = self.dyn.penalty_value(
            sg(dd), sg(dt), 'post', kind)

    # Full per-step trace (contact_sep.py): posterior and prior log-probs,
    # deter and tokens at every (batch, time) point, with the observations
    # they came from. Off by default.
    if self.config.get('report_trace', False):
      deter = entries[1]['deter']
      metrics['trace/post_logp'] = self.dyn._log_probs(
          self.dyn._post_logits(deter, outs['tokens'])).astype(f32)
      metrics['trace/prior_logp'] = self.dyn._log_probs(
          self.dyn._prior(deter)).astype(f32)
      metrics['trace/deter'] = deter.astype(f32)
      metrics['trace/tokens'] = outs['tokens'].reshape(
          (B, T, -1)).astype(f32)
      for k, v in obs.items():
        metrics[f'trace/obs/{k}'] = v

    # Parameter-gradient agreement of the exact GP and Fisher penalties
    # (score_ckpts.py penalties --grads). Off by default; second order.
    gprobe = int(self.config.get('report_gradprobe', 0))
    if gprobe:
      pd, pt = self.dyn._probe_points(entries[1]['deter'], outs['tokens'], gprobe)
      pd, pt = sg(pd), sg(pt)
      kinds = ('gp', 'fisher', 'fisher_semi')
      for head in ('prior', 'post'):
        grads = {}
        for kind in kinds:
          fn = lambda d, t, head=head, kind=kind: self.dyn.penalty_value(
              d, t, head, kind)
          # Only the head's own layers enter the penalty on fixed inputs.
          sub = {'prior': 'prior', 'post': 'obs'}[head]
          target = f'{self.dyn.path}/{sub}[^/]*'
          grads[kind] = jax.tree.leaves(nj.grad(fn, [target])(pd, pt)[-1])
        dot = lambda a, b: sum(jnp.sum(x.astype(f32) * y.astype(f32))
                               for x, y in zip(a, b))
        norm = {k: jnp.sqrt(dot(v, v)) for k, v in grads.items()}
        for i, a in enumerate(kinds):
          metrics[f'gradprobe/{head}_norm_{a}'] = norm[a]
          for b in kinds[i + 1:]:
            metrics[f'gradprobe/{head}_cos_{a}__{b}'] = (
                dot(grads[a], grads[b]) / (norm[a] * norm[b] + 1e-30))
        # One-probe training estimators against the exact gradients, on the
        # same points: per draw, the cosine with exact GP and exact Fisher and
        # the relative squared error to Fisher (GP for gp_hutch); plus the
        # cosine of the draw-averaged gradient. report_estprobe = draws.
        ndraw = int(self.config.get('report_estprobe', 0))
        for est in (('gp_hutch', 'score', 'weighted', 'logit') if ndraw else ()):
          ref = 'gp' if est == 'gp_hutch' else 'fisher'
          cg, cf, rel, acc = [], [], [], None
          for d in range(ndraw):
            key = jax.random.PRNGKey(7919 * d + 1)
            fn = lambda dd, tt, head=head, est=est, key=key: (
                self.dyn.estimator_value(dd, tt, head, est, key))
            g = jax.tree.leaves(nj.grad(fn, [target])(pd, pt)[-1])
            n = jnp.sqrt(dot(g, g))
            cg.append(dot(g, grads['gp']) / (n * norm['gp'] + 1e-30))
            cf.append(dot(g, grads['fisher']) / (n * norm['fisher'] + 1e-30))
            diff = [x.astype(f32) - y.astype(f32) for x, y in zip(g, grads[ref])]
            rel.append(dot(diff, diff) / (norm[ref] ** 2 + 1e-30))
            acc = g if acc is None else [x + y for x, y in zip(acc, g)]
          na = jnp.sqrt(dot(acc, acc))
          pre = f'gradprobe/{head}_est_{est}'
          metrics[f'{pre}_cos_gp'] = jnp.mean(jnp.stack(cg))
          metrics[f'{pre}_cos_fisher'] = jnp.mean(jnp.stack(cf))
          metrics[f'{pre}_relerr'] = jnp.mean(jnp.stack(rel))
          metrics[f'{pre}_avgcos_gp'] = dot(acc, grads['gp']) / (na * norm['gp'] + 1e-30)
          metrics[f'{pre}_avgcos_fisher'] = (
              dot(acc, grads['fisher']) / (na * norm['fisher'] + 1e-30))

    # Grad norms
    if self.config.report_gradnorms:
      for key in self.scales:
        try:
          lossfn = lambda data, carry: self.loss(
              carry, obs, prevact, training=False)[1][2]['losses'][key].mean()
          grad = nj.grad(lossfn, self.modules)(data, carry)[-1]
          metrics[f'gradnorm/{key}'] = optax.global_norm(grad)
        except KeyError:
          print(f'Skipping gradnorm summary for missing loss: {key}')

    # Open loop. The rollout below is the expensive part of report(): an
    # observe over the first half, an imagine over the second, and two decoder
    # passes. It feeds both the open-loop metrics and the video summaries, so
    # it is skipped only when neither is wanted. report_openloop is on by
    # default (held-out model error at every eval, about one extra forward pass;
    # set agent.report_openloop=False to skip it).
    openloop = self.config.get('report_openloop', True)
    if not (openloop or self.dec.imgkeys):
      carry = (*new_carry, {k: data[k][:, -1] for k in self.act_space})
      return carry, metrics

    firsthalf = lambda xs: jax.tree.map(lambda x: x[:, :T // 2], xs)
    secondhalf = lambda xs: jax.tree.map(lambda x: x[:, T // 2:], xs)
    dyn_carry, _, obsfeat = self.dyn.observe(
        dyn_carry, firsthalf(outs['tokens']), firsthalf(prevact),
        firsthalf(obs['is_first']), training=False)
    _, imgfeat, _ = self.dyn.imagine(
        dyn_carry, secondhalf(prevact), length=T - T // 2, training=False)
    dec_carry, _, obsrecons = self.dec(
        dec_carry, obsfeat, firsthalf(obs['is_first']), training=False)
    dec_carry, _, imgrecons = self.dec(
        dec_carry, imgfeat, jnp.zeros_like(secondhalf(obs['is_first'])),
        training=False)

    def add_report_metric(name, value, max_items=128):
      value = jnp.asarray(value)
      if value.shape == ():
        metrics[name] = value
      elif value.size == 1:
        metrics[name] = value.reshape(())
      elif value.size <= max_items:
        for index in np.ndindex(value.shape):
          suffix = '/'.join(map(str, index))
          metrics[f'{name}/{suffix}'] = value[index]
      else:
        metrics[f'{name}/mean'] = value.mean()
        metrics[f'{name}/std'] = value.std()
        metrics[f'{name}/min'] = value.min()
        metrics[f'{name}/max'] = value.max()

    def add_scalar_sequence_metrics(base, key, error):
      error = error.reshape((*error.shape[:2], -1))
      metrics[f'{base}/{key}'] = error.mean()
      metrics[f'{base}_by_horizon/{key}'] = error.mean((0, 2))
      if error.size <= 10000:
        metrics[f'{base}_by_sample_horizon_dim/{key}'] = error
      else:
        add_report_metric(f'{base}_by_sample_horizon_dim/{key}', error)

    # Vector open-loop prediction errors over the imagined second half.
    for key in (self.dec.veckeys if openloop else []):
      space, value = self.obs_space[key], secondhalf(obs[key])
      target = f32(value) / 255 if isimage(space) else value
      loss = imgrecons[key].loss(sg(target))
      loss = loss.reshape((*loss.shape[:2], -1))
      metrics[f'openloop_loss/{key}'] = loss.mean()
      add_report_metric(
          f'openloop_loss_by_horizon/{key}', loss.mean((0, 2)))
      add_report_metric(
          f'openloop_loss_by_dim/{key}', loss.mean((0, 1)))
      add_report_metric(
          f'openloop_loss_by_horizon_dim/{key}', loss.mean(0))
      add_report_metric(
          f'openloop_loss_by_sample_horizon_dim/{key}', loss)
      if jnp.issubdtype(value.dtype, jnp.floating):
        pred = imgrecons[key].pred()
        pred = nn.symexp(pred) if self.dec.symlog else pred
        error = jnp.square(pred - f32(value))
        error = error.reshape((*error.shape[:2], -1))
        metrics[f'openloop_mse/{key}'] = error.mean()
        add_report_metric(
            f'openloop_mse_by_horizon/{key}', error.mean((0, 2)))
        add_report_metric(
            f'openloop_mse_by_dim/{key}', error.mean((0, 1)))
        add_report_metric(
            f'openloop_mse_by_horizon_dim/{key}', error.mean(0))
        add_report_metric(
            f'openloop_mse_by_sample_horizon_dim/{key}', error)

    # Reward, continuation and latent-drift diagnostics over the imagined
    # second half. Only computed when open-loop reporting is enabled.
    if openloop:
      reward_target = f32(secondhalf(obs['reward']))
      reward_dist = self.rew(self.feat2tensor(imgfeat), 2)
      reward_loss = reward_dist.loss(sg(reward_target))
      reward_pred = reward_dist.pred()
      reward_error = jnp.square(reward_pred - reward_target)
      metrics['openloop_loss/reward'] = reward_loss.mean()
      metrics['openloop_loss_by_horizon/reward'] = reward_loss.mean(0)
      add_scalar_sequence_metrics('openloop_mse', 'reward', reward_error)
      reward_return_error = jnp.square(
          jnp.cumsum(reward_pred, 1) - jnp.cumsum(reward_target, 1))
      metrics['openloop_return_mse/reward'] = reward_return_error.mean()
      metrics['openloop_return_mse_by_horizon/reward'] = (
          reward_return_error.mean(0))

      continuation_target = f32(~secondhalf(obs['is_terminal']))
      if self.config.contdisc:
        continuation_target *= 1 - 1 / self.config.horizon
      continuation_dist = self.con(self.feat2tensor(imgfeat), 2)
      continuation_loss = continuation_dist.loss(sg(continuation_target))
      continuation_pred = continuation_dist.prob(1)
      continuation_error = jnp.square(continuation_pred - continuation_target)
      metrics['openloop_loss/continuation'] = continuation_loss.mean()
      metrics['openloop_loss_by_horizon/continuation'] = (
          continuation_loss.mean(0))
      add_scalar_sequence_metrics(
          'openloop_mse', 'continuation', continuation_error)

      # Latent open-loop drift against this model's posterior on the true future.
      postfeat = secondhalf(outs['repfeat'])
      deter_error = jnp.square(imgfeat['deter'] - postfeat['deter'])
      metrics['openloop_latent_deter_mse'] = deter_error.mean()
      metrics['openloop_latent_deter_mse_by_horizon'] = (
          deter_error.mean((0, 2)))
      add_report_metric(
          'openloop_latent_deter_mse_by_sample_horizon_dim', deter_error)
      stoch_kl = self.dyn._dist(sg(postfeat['logit'])).kl(
          self.dyn._dist(imgfeat['logit']))
      metrics['openloop_latent_stoch_kl/post_prior'] = stoch_kl.mean()
      metrics['openloop_latent_stoch_kl_by_horizon/post_prior'] = (
          stoch_kl.mean(0))
      metrics['openloop_latent_stoch_kl_by_sample_horizon/post_prior'] = (
          stoch_kl)
      post_entropy = self.dyn._dist(postfeat['logit']).entropy()
      prior_entropy = self.dyn._dist(imgfeat['logit']).entropy()
      metrics['openloop_latent_stoch_entropy/post'] = post_entropy.mean()
      metrics['openloop_latent_stoch_entropy/prior'] = prior_entropy.mean()
      metrics['openloop_latent_stoch_entropy_by_horizon/post'] = (
          post_entropy.mean(0))
      metrics['openloop_latent_stoch_entropy_by_horizon/prior'] = (
          prior_entropy.mean(0))

    # Video preds
    for key in self.dec.imgkeys:
      assert obs[key].dtype == jnp.uint8
      true = obs[key][:RB]
      pred = jnp.concatenate([
          obsrecons[key].pred()[:RB], imgrecons[key].pred()[:RB]], 1)
      pred = jnp.clip(pred * 255, 0, 255).astype(jnp.uint8)
      error = ((i32(pred) - i32(true) + 255) / 2).astype(np.uint8)
      video = jnp.concatenate([true, pred, error], 2)

      video = jnp.pad(video, [[0, 0], [0, 0], [2, 2], [2, 2], [0, 0]])
      mask = jnp.zeros(video.shape, bool).at[:, :, 2:-2, 2:-2, :].set(True)
      border = jnp.full((T, 3), jnp.array([0, 255, 0]), jnp.uint8)
      border = border.at[T // 2:].set(jnp.array([255, 0, 0], jnp.uint8))
      video = jnp.where(mask, video, border[None, :, None, None, :])
      video = jnp.concatenate([video, 0 * video[:, :10]], 1)

      B, T, H, W, C = video.shape
      grid = video.transpose((1, 2, 0, 3, 4)).reshape((T, H, B * W, C))
      metrics[f'openloop/{key}'] = grid

    carry = (*new_carry, {k: data[k][:, -1] for k in self.act_space})
    return carry, metrics

  def _apply_replay_context(self, carry, data):
    (enc_carry, dyn_carry, dec_carry, prevact) = carry
    carry = (enc_carry, dyn_carry, dec_carry)
    stepid = data['stepid']
    obs = {k: data[k] for k in self.obs_space}
    prepend = lambda x, y: jnp.concatenate([x[:, None], y[:, :-1]], 1)
    prevact = {k: prepend(prevact[k], data[k]) for k in self.act_space}
    if not self.config.replay_context:
      return carry, obs, prevact, stepid

    K = self.config.replay_context
    nested = elements.tree.nestdict(data)
    entries = [nested.get(k, {}) for k in ('enc', 'dyn', 'dec')]
    lhs = lambda xs: jax.tree.map(lambda x: x[:, :K], xs)
    rhs = lambda xs: jax.tree.map(lambda x: x[:, K:], xs)
    rep_carry = (
        self.enc.truncate(lhs(entries[0]), enc_carry),
        self.dyn.truncate(lhs(entries[1]), dyn_carry),
        self.dec.truncate(lhs(entries[2]), dec_carry))
    rep_obs = {k: rhs(data[k]) for k in self.obs_space}
    rep_prevact = {k: data[k][:, K - 1: -1] for k in self.act_space}
    rep_stepid = rhs(stepid)

    first_chunk = (data['consec'][:, 0] == 0)
    carry, obs, prevact, stepid = jax.tree.map(
        lambda normal, replay: nn.where(first_chunk, replay, normal),
        (carry, rhs(obs), rhs(prevact), rhs(stepid)),
        (rep_carry, rep_obs, rep_prevact, rep_stepid))
    return carry, obs, prevact, stepid

  def _make_opt(
      self,
      lr: float = 4e-5,
      agc: float = 0.3,
      eps: float = 1e-20,
      beta1: float = 0.9,
      beta2: float = 0.999,
      momentum: bool = True,
      nesterov: bool = False,
      wd: float = 0.0,
      wdregex: str = r'/kernel$',
      schedule: str = 'const',
      warmup: int = 1000,
      anneal: int = 0,
  ):
    chain = []
    chain.append(embodied.jax.opt.clip_by_agc(agc))
    chain.append(embodied.jax.opt.scale_by_rms(beta2, eps))
    chain.append(embodied.jax.opt.scale_by_momentum(beta1, nesterov))
    if wd:
      assert not wdregex[0].isnumeric(), wdregex
      pattern = re.compile(wdregex)
      wdmask = lambda params: {k: bool(pattern.search(k)) for k in params}
      chain.append(optax.add_decayed_weights(wd, wdmask))
    assert anneal > 0 or schedule == 'const'
    if schedule == 'const':
      sched = optax.constant_schedule(lr)
    elif schedule == 'linear':
      sched = optax.linear_schedule(lr, 0.1 * lr, anneal - warmup)
    elif schedule == 'cosine':
      sched = optax.cosine_decay_schedule(lr, anneal - warmup, 0.1 * lr)
    else:
      raise NotImplementedError(schedule)
    if warmup:
      ramp = optax.linear_schedule(0.0, lr, warmup)
      sched = optax.join_schedules([ramp, sched], [warmup])
    chain.append(optax.scale_by_learning_rate(sched))
    return optax.chain(*chain)


def imag_loss(
    act, rew, con,
    policy, value, slowvalue,
    retnorm, valnorm, advnorm,
    update,
    contdisc=True,
    slowtar=True,
    horizon=333,
    lam=0.95,
    actent=3e-4,
    slowreg=1.0,
):
  losses = {}
  metrics = {}

  voffset, vscale = valnorm.stats()
  val = value.pred() * vscale + voffset
  slowval = slowvalue.pred() * vscale + voffset
  tarval = slowval if slowtar else val
  disc = 1 if contdisc else 1 - 1 / horizon
  weight = jnp.cumprod(disc * con, 1) / disc
  last = jnp.zeros_like(con)
  term = 1 - con
  ret = lambda_return(last, term, rew, tarval, tarval, disc, lam)

  roffset, rscale = retnorm(ret, update)
  adv = (ret - tarval[:, :-1]) / rscale
  aoffset, ascale = advnorm(adv, update)
  adv_normed = (adv - aoffset) / ascale
  logpi = sum([v.logp(sg(act[k]))[:, :-1] for k, v in policy.items()])
  ents = {k: v.entropy()[:, :-1] for k, v in policy.items()}
  policy_loss = sg(weight[:, :-1]) * -(
      logpi * sg(adv_normed) + actent * sum(ents.values()))
  losses['policy'] = policy_loss

  voffset, vscale = valnorm(ret, update)
  tar_normed = (ret - voffset) / vscale
  tar_padded = jnp.concatenate([tar_normed, 0 * tar_normed[:, -1:]], 1)
  losses['value'] = sg(weight[:, :-1]) * (
      value.loss(sg(tar_padded)) +
      slowreg * value.loss(sg(slowvalue.pred())))[:, :-1]

  ret_normed = (ret - roffset) / rscale
  metrics['adv'] = adv.mean()
  metrics['adv_std'] = adv.std()
  metrics['adv_mag'] = jnp.abs(adv).mean()
  metrics['rew'] = rew.mean()
  metrics['con'] = con.mean()
  metrics['ret'] = ret_normed.mean()
  metrics['val'] = val.mean()
  metrics['tar'] = tar_normed.mean()
  metrics['weight'] = weight.mean()
  metrics['slowval'] = slowval.mean()
  metrics['ret_min'] = ret_normed.min()
  metrics['ret_max'] = ret_normed.max()
  metrics['ret_rate'] = (jnp.abs(ret_normed) >= 1.0).mean()
  for k in act:
    metrics[f'ent/{k}'] = ents[k].mean()
    if hasattr(policy[k], 'minent'):
      lo, hi = policy[k].minent, policy[k].maxent
      metrics[f'rand/{k}'] = (ents[k].mean() - lo) / (hi - lo)

  outs = {}
  outs['ret'] = ret
  return losses, outs, metrics


def repl_loss(
    last, term, rew, boot,
    value, slowvalue, valnorm,
    update=True,
    slowreg=1.0,
    slowtar=True,
    horizon=333,
    lam=0.95,
):
  losses = {}

  voffset, vscale = valnorm.stats()
  val = value.pred() * vscale + voffset
  slowval = slowvalue.pred() * vscale + voffset
  tarval = slowval if slowtar else val
  disc = 1 - 1 / horizon
  weight = f32(~last)
  ret = lambda_return(last, term, rew, tarval, boot, disc, lam)

  voffset, vscale = valnorm(ret, update)
  ret_normed = (ret - voffset) / vscale
  ret_padded = jnp.concatenate([ret_normed, 0 * ret_normed[:, -1:]], 1)
  losses['repval'] = weight[:, :-1] * (
      value.loss(sg(ret_padded)) +
      slowreg * value.loss(sg(slowvalue.pred())))[:, :-1]

  outs = {}
  outs['ret'] = ret
  metrics = {}

  return losses, outs, metrics


def lambda_return(last, term, rew, val, boot, disc, lam):
  chex.assert_equal_shape((last, term, rew, val, boot))
  rets = [boot[:, -1]]
  live = (1 - f32(term))[:, 1:] * disc
  cont = (1 - f32(last))[:, 1:] * lam
  interm = rew[:, 1:] + (1 - cont) * live * boot[:, 1:]
  for t in reversed(range(live.shape[1])):
    rets.append(interm[:, t] + live[:, t] * cont[:, t] * rets[-1])
  return jnp.stack(list(reversed(rets))[:-1], 1)
