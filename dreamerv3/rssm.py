import math

import einops
import elements
import embodied.jax
import embodied.jax.nets as nn
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

f32 = jnp.float32
sg = jax.lax.stop_gradient


# Defaults for the smoothness-regularizer config blocks. configs.yaml supplies
# all of these; the copies here keep the module constructible on its own (tests,
# analysis scripts) and document the expected keys in one place.
DEFAULT_GP = dict(
    prior_lam=0.0, post_lam=0.0, sample_frac=0.25, every=1, rng_stream='gp',
    use_logits=True, gp_rows=32, gp_rows_random=False, gp_probes=1,
    gp_probe_unroll=True)

DEFAULT_REG = dict(typ='gp')

# coeff_out is the ONLY knob that constrains the function. Measured on trained
# size12m proprio weights: scaling dyn/obs0/kernel by 0.1x or 10x changes the
# posterior logits by < 5e-4 relative, because obs0 is followed immediately by
# RMSNorm, which is scale-invariant (RMSNorm(a*z) == RMSNorm(z)). So spectral
# normalization of any hidden layer is vacuous here -- it alters optimizer
# dynamics only. obslogit has no norm after it, so its scale survives: halving
# it moves the logits by 0.5 relative.
#
# coeff (hidden layers) is kept only for the appendix control that demonstrates
# that vacuity, and requires allow_hidden_only to run without coeff_out.
# The gain clip is the second real lever: sigma(W) bounds nothing if the
# RMSNorm gain right after it can grow past 1.
#
# The two caps are separate because the layers sit at very different scales in
# a trained model (sigma(obs0) ~ 4-5, sigma(obslogit) ~ 110-150). The logit
# layer's scale is also the softmax temperature, so forcing it to 1 (Miyato's
# c=1) would confound smoothness with sharpness -- the confound the entropy
# diagnostics exist to separate.
# project=True (default) is the Gouk projection: cap only, so the constraint
# activates only when sigma exceeds the coefficient. project=False is Miyato's
# always-divide, which pins sigma but multiplies init weights by 8-50x here
# (sigma(obslogit) ~2.4 at init vs ~111 trained) and starts training with
# saturated posteriors; appendix only. See nets.SNLinear.
DEFAULT_SN = dict(
    coeff=0.0, coeff_out=0.0, iters=32, project=True, prior=False, post=True,
    clip_norm_scale=True, norm_scale_lo=0.0, allow_hidden_only=False,
    eps=1e-12)

# The schedule keys (start_step, decay, ...) are named exactly as in the gp
# block so that agent.compute_decayed_lambda() works unchanged for every arm.
_SCHEDULE = dict(
    start_step=0, decay='none', decay_steps=100000, min_lam=0.0,
    decay_interval=5000, decay_factor=0.9, schedule_steps=[0],
    schedule_values=[0.0])

DEFAULT_VAT = dict(
    prior_lam=0.0, post_lam=0.0, eps=1.0, eps_mode='relative', mode='finite_diff',
    xi=0.3, xi_mode='relative_to_x', power_iters=1, sample_frac=0.25, **_SCHEDULE)

DEFAULT_NOISE = dict(
    mode='consistency', prior_lam=0.0, post_lam=0.0, prior=True, post=True,
    sigma=0.1,
    sigma_mode='relative', perturb_imagine=False, sample_frac=0.25,
    **_SCHEDULE)

# Fisher-weighted Jacobian penalty: the small-perturbation limit of the KL
# between neighboring posteriors (see RSSM._fisher_penalty). estimator='score'
# uses the categorical score as the probe; 'weighted' uses Rademacher probes
# scaled by 1/sqrt(p); 'logit' uses bounded Rademacher probes on the logits
# (exact gradient, low variance; see RSSM._fisher_energies). weight_grad affects
# 'weighted' and 'logit': True gives the
# exact gradient of the penalty, False stops the gradient through 1/sqrt(p).
DEFAULT_FISHER = dict(
    prior_lam=0.0, post_lam=0.0, sample_frac=0.25, estimator='score',
    rows=32, probes=1, probe_unroll=True, weight_grad=True, **_SCHEDULE)


class RSSM(nj.Module):

  deter: int = 4096
  hidden: int = 2048
  stoch: int = 32
  classes: int = 32
  norm: str = 'rms'
  act: str = 'gelu'
  unroll: bool = False
  unimix: float = 0.01
  outscale: float = 1.0
  imglayers: int = 2
  obslayers: int = 1
  dynlayers: int = 1
  absolute: bool = False
  blocks: int = 8
  free_nats: float = 1.0
  gp: dict = {}
  reg: dict = {}
  sn: dict = {}
  vat: dict = {}
  noise: dict = {}
  fisher: dict = {}

  # Loss names contributed by each regularizer arm. 'sn' is absent because
  # spectral normalization is a reparameterization, not a loss term.
  REG_LOSSES = {
      'none': (),
      'gp': ('gp_prior', 'gp_post'),
      'sn': (),
      'vat': ('vat_prior', 'vat_post'),
      'noise': ('noise_prior', 'noise_post'),
      'fisher': ('fisher_prior', 'fisher_post'),
  }

  def __init__(self, act_space, **kw):
    assert self.deter % self.blocks == 0
    self.act_space = act_space
    self.kw = kw
    # Module fields are read-only properties, so the arm configs are
    # normalized into private attributes rather than assigned back.
    fill = lambda defaults, given: {**defaults, **(given or {})}
    self._gp = fill(DEFAULT_GP, self.gp)
    self._reg = fill(DEFAULT_REG, self.reg)
    self._sn = fill(DEFAULT_SN, self.sn)
    self._vat = fill(DEFAULT_VAT, self.vat)
    self._noise = fill(DEFAULT_NOISE, self.noise)
    self._fisher = fill(DEFAULT_FISHER, self.fisher)
    # Spectral normalization is a reparameterization, so like injection it is
    # resolved once here into Python bools. When the arm is off these are
    # False, no SNLinear is ever constructed, and the params tree, RNG stream
    # and traced graph are identical to a run without this code.
    sn_on = (
        self._reg.get('typ') == 'sn' and (
            float(self._sn['coeff']) > 0 or float(self._sn['coeff_out']) > 0))
    self._sn_prior = sn_on and bool(self._sn['prior'])
    self._sn_post = sn_on and bool(self._sn['post'])
    # Injection perturbs the forward pass, so resolve its targets once here
    # rather than per step. These are Python bools, so when the arm is off the
    # perturbation sites below compile away entirely.
    inject = (
        self._reg.get('typ') == 'noise' and
        self._noise['mode'] == 'injection' and
        float(self._noise['sigma']) > 0)
    self._inject_prior = inject and bool(self._noise['prior'])
    self._inject_post = inject and bool(self._noise['post'])
    self._check_exclusive()

  def _check_exclusive(self):
    """Exactly one smoothness regularizer may be active at a time.

    Raises at construction rather than at the first training step, so a
    misconfigured launch dies in seconds instead of hours in.
    """
    lams = lambda cfg: (
        float(cfg.get('prior_lam', 0.0)) > 0 or
        float(cfg.get('post_lam', 0.0)) > 0)
    active = {
        'gp': lams(self._gp),
        'vat': lams(self._vat),
        'fisher': lams(self._fisher),
        'noise': (
            lams(self._noise) if self._noise['mode'] == 'consistency' else (
                float(self._noise['sigma']) > 0 and
                bool(self._noise['prior'] or self._noise['post']))),
        'sn': (
            (float(self._sn.get('coeff', 0.0)) > 0 or
             float(self._sn.get('coeff_out', 0.0)) > 0) and
            bool(self._sn.get('prior', False) or self._sn.get('post', True))),
    }
    live = sorted(k for k, v in active.items() if v)
    if len(live) > 1:
      raise ValueError(
          'Only one smoothness regularizer may be active at a time, but '
          f'{live} are all configured. Zero the lambdas (or sn.coeff) of the '
          'arms you are not using.')

    typ = self._reg['typ']
    if typ not in self.REG_LOSSES:
      raise ValueError(
          f"Unknown reg.typ {typ!r}; expected one of "
          f'{sorted(self.REG_LOSSES)}.')
    if live and live != [typ]:
      raise ValueError(
          f"reg.typ is {typ!r} but {live[0]!r} is the arm that is actually "
          f'configured. Set reg.typ to {live[0]!r}, or zero the {live[0]} '
          'settings.')
    if typ == 'fisher':
      estimator = self._fisher.get('estimator', 'score')
      if estimator not in ('score', 'weighted', 'logit'):
        raise ValueError(
            f"Unknown fisher.estimator {estimator!r}; expected 'score', "
            "'weighted' or 'logit'.")
    if typ == 'sn':
      has_out = float(self._sn.get('coeff_out', 0.0)) > 0
      has_hidden = float(self._sn.get('coeff', 0.0)) > 0
      if not (has_out or has_hidden):
        raise ValueError(
            'reg.typ=sn but both sn.coeff and sn.coeff_out are 0, so no layer '
            'would be normalized and this would run as a silently '
            'unregularized baseline. Set sn.coeff_out.')
      if not has_out and not bool(self._sn.get('allow_hidden_only', False)):
        raise ValueError(
            'reg.typ=sn with only sn.coeff set constrains nothing: every '
            'hidden layer is followed by RMSNorm, which is scale-invariant, '
            'so the posterior logits are unchanged to < 5e-4 relative when '
            'the hidden kernel is scaled by 10x. Set sn.coeff_out, or set '
            'sn.allow_hidden_only=True to run this deliberately as the '
            'appendix control.')
    self._reg_typ = typ

  @property
  def entry_space(self):
    return dict(
        deter=elements.Space(np.float32, self.deter),
        stoch=elements.Space(np.float32, (self.stoch, self.classes)))

  def initial(self, bsize):
    carry = nn.cast(dict(
        deter=jnp.zeros([bsize, self.deter], f32),
        stoch=jnp.zeros([bsize, self.stoch, self.classes], f32)))
    return carry

  def truncate(self, entries, carry=None):
    assert entries['deter'].ndim == 3, entries['deter'].shape
    carry = jax.tree.map(lambda x: x[:, -1], entries)
    return carry

  def starts(self, entries, carry, nlast):
    B = len(jax.tree.leaves(carry)[0])
    return jax.tree.map(
        lambda x: x[:, -nlast:].reshape((B * nlast, *x.shape[2:])), entries)

  def observe(self, carry, tokens, action, reset, training, single=False):
    carry, tokens, action = nn.cast((carry, tokens, action))
    if single:
      carry, (entry, feat) = self._observe(
          carry, tokens, action, reset, training)
      return carry, entry, feat
    else:
      unroll = jax.tree.leaves(tokens)[0].shape[1] if self.unroll else 1
      carry, (entries, feat) = nj.scan(
          lambda carry, inputs: self._observe(
              carry, *inputs, training),
          carry, (tokens, action, reset), unroll=unroll, axis=1)
      return carry, entries, feat

  def _observe(self, carry, tokens, action, reset, training):
    deter, stoch, action = nn.mask(
        (carry['deter'], carry['stoch'], action), ~reset)
    action = nn.DictConcat(self.act_space, 1)(action)
    action = nn.mask(action, ~reset)
    deter = self._core(deter, stoch, action)
    tokens = tokens.reshape((*deter.shape[:-1], -1))
    post_in = (deter, tokens)
    if training and self._inject_post:
      post_in = self._inject(post_in)
    logit = self._post_logits(*post_in)
    stoch = nn.cast(self._dist(logit).sample(seed=nj.seed()))
    carry = dict(deter=deter, stoch=stoch)
    feat = dict(deter=deter, stoch=stoch, logit=logit)
    entry = dict(deter=deter, stoch=stoch)
    assert all(x.dtype == nn.COMPUTE_DTYPE for x in (deter, stoch, logit))
    return carry, (entry, feat)

  def imagine(self, carry, policy, length, training, single=False):
    if single:
      action = policy(sg(carry)) if callable(policy) else policy
      actemb = nn.DictConcat(self.act_space, 1)(action)
      deter = self._core(carry['deter'], carry['stoch'], actemb)
      prior_in = (deter,)
      if training and self._inject_prior and self._noise['perturb_imagine']:
        prior_in = self._inject(prior_in)
      logit = self._prior(*prior_in)
      stoch = nn.cast(self._dist(logit).sample(seed=nj.seed()))
      carry = nn.cast(dict(deter=deter, stoch=stoch))
      feat = nn.cast(dict(deter=deter, stoch=stoch, logit=logit))
      assert all(x.dtype == nn.COMPUTE_DTYPE for x in (deter, stoch, logit))
      return carry, (feat, action)
    else:
      unroll = length if self.unroll else 1
      if callable(policy):
        carry, (feat, action) = nj.scan(
            lambda c, _: self.imagine(c, policy, 1, training, single=True),
            nn.cast(carry), (), length, unroll=unroll, axis=1)
      else:
        carry, (feat, action) = nj.scan(
            lambda c, a: self.imagine(c, a, 1, training, single=True),
            nn.cast(carry), nn.cast(policy), length, unroll=unroll, axis=1)
      # We can also return all carry entries but it might be expensive.
      # entries = dict(deter=feat['deter'], stoch=feat['stoch'])
      # return carry, entries, feat, action
      return carry, feat, action

  def loss(self, carry, tokens, acts, reset, training):
    metrics = {}
    carry, entries, feat = self.observe(carry, tokens, acts, reset, training)
    prior_in = (feat['deter'],)
    if training and self._inject_prior:
      prior_in = self._inject(prior_in)
    prior = self._prior(*prior_in)
    post = feat['logit']
    dyn = self._dist(sg(post)).kl(self._dist(prior))
    rep = self._dist(post).kl(self._dist(sg(prior)))
    if self.free_nats:
      dyn = jnp.maximum(dyn, self.free_nats)
      rep = jnp.maximum(rep, self.free_nats)
    losses = {'dyn': dyn, 'rep': rep}
    metrics['dyn_ent'] = self._dist(prior).entropy().mean()
    metrics['rep_ent'] = self._dist(post).entropy().mean()
    
    # Smoothness regularizer. At most one arm is active, enforced at
    # construction by _check_exclusive(). Spectral normalization contributes
    # no loss term and so never appears here.
    if training:
      metrics.update(self._sn_metrics())
      reg_losses, reg_metrics = self._regularizer(
          feat['deter'], tokens, acts, reset, training)
      losses.update(reg_losses)
      metrics.update(reg_metrics)
    
    return carry, entries, losses, feat, metrics

  def _core(self, deter, stoch, action):
    stoch = stoch.reshape((stoch.shape[0], -1))
    action /= sg(jnp.maximum(1, jnp.abs(action)))
    g = self.blocks
    flat2group = lambda x: einops.rearrange(x, '... (g h) -> ... g h', g=g)
    group2flat = lambda x: einops.rearrange(x, '... g h -> ... (g h)', g=g)
    x0 = self.sub('dynin0', nn.Linear, self.hidden, **self.kw)(deter)
    x0 = nn.act(self.act)(self.sub('dynin0norm', nn.Norm, self.norm)(x0))
    x1 = self.sub('dynin1', nn.Linear, self.hidden, **self.kw)(stoch)
    x1 = nn.act(self.act)(self.sub('dynin1norm', nn.Norm, self.norm)(x1))
    x2 = self.sub('dynin2', nn.Linear, self.hidden, **self.kw)(action)
    x2 = nn.act(self.act)(self.sub('dynin2norm', nn.Norm, self.norm)(x2))
    x = jnp.concatenate([x0, x1, x2], -1)[..., None, :].repeat(g, -2)
    x = group2flat(jnp.concatenate([flat2group(deter), x], -1))
    for i in range(self.dynlayers):
      x = self.sub(f'dynhid{i}', nn.BlockLinear, self.deter, g, **self.kw)(x)
      x = nn.act(self.act)(self.sub(f'dynhid{i}norm', nn.Norm, self.norm)(x))
    x = self.sub('dyngru', nn.BlockLinear, 3 * self.deter, g, **self.kw)(x)
    gates = jnp.split(flat2group(x), 3, -1)
    reset, cand, update = [group2flat(x) for x in gates]
    reset = jax.nn.sigmoid(reset)
    cand = jnp.tanh(reset * cand)
    update = jax.nn.sigmoid(update - 1)
    deter = update * cand + (1 - update) * deter
    return deter

  def _linear(self, sn, out=False):
    """Layer class and kwargs, swapping in SNLinear where the sn arm applies.

    Returns plain nn.Linear whenever the arm is off, so the default path is
    unchanged rather than merely equivalent.
    """
    kw = dict(**self.kw, outscale=self.outscale) if out else dict(self.kw)
    coeff = float(self._sn['coeff_out'] if out else self._sn['coeff'])
    if not sn or coeff <= 0:
      return nn.Linear, kw
    kw.update(
        coeff=coeff, iters=int(self._sn['iters']),
        eps=float(self._sn['eps']), project=bool(self._sn['project']))
    return nn.SNLinear, kw

  def _normkw(self, sn):
    """Norm kwargs: clip the learnable gain when spectral norm is active.

    Only the upper bound does any work: a gain above 1 multiplies the layer's
    Lipschitz constant and undoes the spectral cap. A gain BELOW 1 can only
    lower it, so norm_scale_lo defaults to 0 -- a floor would forbid the model
    from down-weighting a unit, which is capacity the other arms keep and
    which no Lipschitz claim needs.
    """
    if not sn or not self._sn['clip_norm_scale']:
      return {}
    return dict(clip=(float(self._sn['norm_scale_lo']), 1.0))

  def _sn_metrics(self):
    """sigma(W) of each spectrally normalized layer, plus whether it binds.

    Empty for every other arm, so the metrics dict is untouched when sn is off.
    The logit layers are the ones that matter; hidden layers appear only in the
    appendix hidden-only configuration, where their sigma is not identifiable
    anyway (RMSNorm is scale-invariant) and is logged for completeness.
    """
    out = {}
    heads = []
    if self._sn_post:
      heads.append(('post', 'obslogit', self._sn_post))
    if self._sn_prior:
      heads.append(('prior', 'priorlogit', self._sn_prior))
    for tag, name, on in heads:
      cls, kw = self._linear(on, out=True)
      if cls is not nn.SNLinear:
        continue
      lin = self.sub(name, cls, self.stoch * self.classes, **kw)
      for key, value in lin.report(self.hidden).items():
        out[f'sn_{tag}_{key}'] = value
    return out

  def _prior(self, feat):
    x = feat
    cls, kw = self._linear(self._sn_prior)
    normkw = self._normkw(self._sn_prior)
    for i in range(self.imglayers):
      x = self.sub(f'prior{i}', cls, self.hidden, **kw)(x)
      x = nn.act(self.act)(self.sub(
          f'prior{i}norm', nn.Norm, self.norm, **normkw)(x))
    return self._logit('priorlogit', x, self._sn_prior)

  def _logit(self, name, x, sn=False):
    cls, kw = self._linear(sn, out=True)
    x = self.sub(name, cls, self.stoch * self.classes, **kw)(x)
    return x.reshape(x.shape[:-1] + (self.stoch, self.classes))

  def _dist(self, logits):
    out = embodied.jax.outs.OneHot(logits, self.unimix)
    out = embodied.jax.outs.Agg(out, 1, jnp.sum)
    return out

  def _post_logits(self, deter, tokens):
    """Posterior head q(z | h, e). Single definition shared by _observe() and
    the gradient penalty, so the penalized map is the trained map."""
    x = tokens if self.absolute else jnp.concatenate([deter, tokens], -1)
    cls, kw = self._linear(self._sn_post)
    normkw = self._normkw(self._sn_post)
    for i in range(self.obslayers):
      x = self.sub(f'obs{i}', cls, self.hidden, **kw)(x)
      x = nn.act(self.act)(self.sub(
          f'obs{i}norm', nn.Norm, self.norm, **normkw)(x))
    return self._logit('obslogit', x, self._sn_post)

  def _probs(self, logits):
    """Categorical probabilities after unimix -- the map the GP penalizes."""
    cat = embodied.jax.outs.Categorical(logits, self.unimix)
    return jax.nn.softmax(cat.logits, axis=-1)

  def _prior_probs(self, deter):
    return self._probs(self._prior(deter))

  def _post_probs(self, deter, tokens):
    return self._probs(self._post_logits(deter, tokens))

  def _row_energies(self, probs_fn, primals, rows, eps, unroll=False):
    """Hutchinson estimates of the per-row Jacobian energy ||J_i||_F^2.

    Args:
      probs_fn: maps primals to probabilities [sample, stoch, classes].
      primals: tuple of inputs to differentiate with respect to.
      rows: stochastic rows to penalize, shape [num_rows].
      eps: Rademacher probes, [num_rows, num_probes, sample, classes].
      unroll: vmap the probe axis instead of scanning it. Faster, but holds
        all num_probes cotangents live at once.

    Returns:
      Per-probe energies, [num_rows, num_probes, sample]. Averaging the probe
      axis gives the m-probe estimate; its spread is the estimator variance.

    The primal forward does not depend on the row index, so JAX keeps it
    unbatched under the row vmap and reuses one linearization for every probe:
    one forward pass, num_rows * num_probes backward passes.
    """
    def per_row(row, eps_row):
      fn = lambda *xs: probs_fn(*xs)[:, row, :]
      _, vjp = jax.vjp(fn, *primals)
      one_probe = lambda e: sum(
          jnp.sum(jnp.square(g), axis=-1) for g in vjp(e))
      if unroll or eps_row.shape[0] == 1:
        return jax.vmap(one_probe)(eps_row)
      return jax.lax.map(one_probe, eps_row)
    return jax.vmap(per_row)(rows, eps)

  def _sample_points(self, deter, tokens, reset, frac):
    """Draw the subsample of (batch, time) points a penalty is evaluated on.

    Shared by every loss-based arm so that `sample_frac` means the same thing
    in each, which the ablation depends on.

    nj.seed() pops from a shared reserve, so every extra call shifts the RNG
    stream of all other modules in this step. Exactly one seed is drawn here
    and callers derive what they need with jax.random.fold_in.
    """
    B, T = reset.shape
    total_size = B * T
    sample_size = max(1, int(total_size * frac))
    rng = nj.seed()
    indices = jax.random.choice(rng, total_size, (sample_size,), replace=False)
    return dict(
        shape=(B, T), total_size=total_size, sample_size=sample_size,
        deter=deter.reshape((total_size, -1)),
        tokens=tokens.reshape((total_size, -1)),
        rng=rng, indices=indices, sample_norm=total_size / sample_size)

  def _scatter(self, per_sample, pts):
    """Place per-sample penalties back into a [B, T] tensor.

    Scaled by sample_norm so the mean over [B, T] is an unbiased estimate of
    the penalty over the full batch rather than of the subsample.
    """
    full = jnp.zeros((pts['total_size'],), dtype=per_sample.dtype)
    full = full.at[pts['indices']].set(per_sample * pts['sample_norm'])
    return full.reshape(pts['shape'])

  def _norms(self, xs):
    """Per-example L2 norm over the concatenation of xs, shape [sample]."""
    return jnp.sqrt(sum(
        jnp.sum(jnp.square(f32(x)), axis=-1) for x in xs) + 1e-12)

  def _unit(self, ds):
    """Scale ds so their concatenation has unit L2 norm per example."""
    inv = 1.0 / self._norms(ds)
    return tuple((f32(d) * inv[:, None]).astype(d.dtype) for d in ds)

  def _radius(self, xs, base, mode):
    """Perturbation radius per example: relative to ||x||, or absolute."""
    if mode == 'relative':
      return base * self._norms(xs)
    return jnp.full((xs[0].shape[0],), base, f32)

  def _offset(self, xs, ds, radius):
    """x + radius * d, with d already unit norm over the concatenation."""
    return tuple(
        (f32(x) + radius[:, None] * f32(d)).astype(x.dtype)
        for x, d in zip(xs, ds))

  def _kl(self, clean_logits, pert_logits):
    """KL[ sg p(z|x) || p(z|x+r) ], summed over the stoch axis.

    The same Agg-summed OneHot KL used for the dyn and rep losses, so the
    perturbation penalties are measured in the units those losses already use
    and unimix is handled identically.
    """
    return self._dist(sg(clean_logits)).kl(self._dist(pert_logits))

  def _arm_heads(self, cfg, pts):
    """Yield (loss_name, logits_fn, primals, rng) for each active head."""
    idx = pts['indices']
    if float(cfg.get('prior_lam', 0.0)) > 0:
      yield ('prior', self._prior, (pts['deter'][idx],),
             jax.random.fold_in(pts['rng'], 0))
    if float(cfg.get('post_lam', 0.0)) > 0:
      yield ('post', self._post_logits,
             (pts['deter'][idx], pts['tokens'][idx]),
             jax.random.fold_in(pts['rng'], 1))

  def _noise_penalty(self, deter, tokens, acts, reset, training):
    """Consistency penalty against a random perturbation (the VAT paper's RPT).

    KL[ sg p(z|x) || p(z|x+r) ] with r drawn uniformly on the sphere of radius
    sigma*||x||. Identical to the VAT penalty except that the direction is
    random rather than adversarial, which is what makes it VAT's ablation.
    """
    cfg = self._noise
    losses, metrics = {}, {}
    pts = self._sample_points(deter, tokens, reset, cfg['sample_frac'])
    for head, logits_fn, primals, key in self._arm_heads(cfg, pts):
      name = f'noise_{head}'
      radius = self._radius(primals, cfg['sigma'], cfg['sigma_mode'])
      keys = jax.random.split(key, len(primals))
      ds = self._unit([
          jax.random.normal(k, x.shape, x.dtype)
          for x, k in zip(primals, keys)])
      kl = self._kl(logits_fn(*primals), logits_fn(*self._offset(
          primals, ds, radius)))
      losses[name] = self._scatter(kl, pts)
      metrics[name] = kl.mean()
      metrics[f'{name}_radius'] = radius.mean()
    return losses, metrics

  def _vat_penalty(self, deter, tokens, acts, reset, training):
    """Virtual adversarial training (Miyato et al. 2018).

    KL[ sg p(z|x) || p(z|x+r_adv) ] where r_adv is the worst-case perturbation
    of norm eps*||x||, found by power iteration and then stop-gradiented: VAT
    treats the direction as a constant, so the outer gradient does not
    differentiate through the iteration that produced it.

    Two schemes are available, selected by vat.mode.

    'finite_diff' (default) is the paper's: d <- grad_r KL at r = xi*||x||*d.
    xi is RELATIVE, so it is directly comparable to the compute dtype's unit
    roundoff -- below that the step cannot survive the cast at the layer
    boundary, and since the corruption is invisible in the loss the code
    refuses to run there rather than produce plausible garbage. The realized
    step's cosine against the intended one is logged as *_fd_fidelity.

    'hvp' computes the exact Hessian-vector product of the KL at r=0 by
    reverse-over-reverse (forward mode is unavailable: nets.ensure_dtypes is a
    custom_vjp, which JAX cannot push a jvp through). This is what the finite
    difference approximates in the limit, and the Hessian at r=0 is the Fisher
    information matrix, so it is power iteration in the Fisher metric.

    The exact version is NOT the better one, which is worth stating plainly
    because it is counterintuitive. VAT maximizes KL at a finite radius eps,
    and the KL surface there is not quadratic, so the Hessian's top eigenvector
    is optimal only in the infinitesimal limit. A probe at finite xi captures
    the higher-order structure and finds a genuinely more adversarial
    direction. Measured at size12m geometry (tests/bench_vat_direction.py), KL
    achieved at radius eps=0.1, one power iteration:

        hvp (exact)          1.653     finite_diff xi=0.3   1.907
        finite_diff xi=0.01  1.689     finite_diff xi=1.0   1.789
        finite_diff xi=0.1   1.760     finite_diff xi=3.0   1.261

    An interior optimum near xi ~ 3*eps, and float32 reproduces it to within
    0.1%, so this is not a low-precision artifact. With power_iters=3 the
    optimum moves to xi ~ eps (2.849 vs the exact HVP's 2.234): the more
    iterations, the smaller the useful probe. Re-run the benchmark if eps or
    the geometry changes.

    Instead the iteration uses the exact Hessian-vector product of the KL at
    r=0, which is what the finite difference was approximating in the first
    place. The Hessian there is the Fisher information matrix, so this is
    ordinary power iteration on the Fisher metric. It is dtype-robust because
    no small step is ever taken in the forward pass: the cast's derivative is
    exact even where its forward value rounds.

    Where the GP penalizes the Frobenius energy of the Jacobian (all directions
    equally, in probability space), this penalizes only the top direction, and
    measures it in KL rather than Euclidean distance.
    """
    cfg = self._vat
    losses, metrics = {}, {}
    pts = self._sample_points(deter, tokens, reset, cfg['sample_frac'])
    iters = max(1, int(cfg['power_iters']))
    mode = cfg.get('mode', 'hvp')
    assert mode in ('hvp', 'finite_diff'), mode
    xi = float(cfg.get('xi', 0.05))
    # xi is instrumentation, not a scientific knob: its only correct value is
    # the one maximizing the KL achieved at radius eps, and that optimum TRACKS
    # eps (see the docstring table). Left absolute, every change to eps quietly
    # degrades the adversarial direction with no error and no metric moving --
    # the arm just becomes a worse VAT. xi_mode='relative_to_eps' makes xi a
    # multiplier on eps so the coupling is enforced rather than remembered.
    # Default stays 'relative_to_x', so existing configs are unaffected.
    xi_mode = cfg.get('xi_mode', 'relative_to_x')
    assert xi_mode in ('relative_to_x', 'relative_to_eps'), xi_mode
    if xi_mode == 'relative_to_eps':
      # Both are relative to ||x||, so xi_eff = xi * eps makes the probe step
      # exactly xi times the evaluation radius. That identity breaks if eps is
      # absolute while xi is relative, so refuse the mixed-units case.
      assert cfg.get('eps_mode', 'relative') == 'relative', (
          "vat.xi_mode='relative_to_eps' requires vat.eps_mode='relative'; "
          f"got eps_mode={cfg.get('eps_mode')!r}. With an absolute eps the "
          'probe step and the radius are in different units.')
      xi = xi * float(cfg['eps'])
    if mode == 'finite_diff':
      # Below the compute dtype's unit roundoff the step cannot survive the
      # cast at the layer boundary at all, and the corruption is invisible in
      # the loss. Refuse rather than produce plausible garbage.
      roundoff = float(jnp.finfo(nn.COMPUTE_DTYPE).eps) / 2
      assert xi > roundoff, (
          f'vat.xi={xi} is below the {nn.COMPUTE_DTYPE.__name__} unit roundoff '
          f'{roundoff:.2e}; the finite-difference step would be destroyed by '
          'rounding. Raise xi or use vat.mode=hvp.')

    for head, logits_fn, primals, key in self._arm_heads(cfg, pts):
      name = f'vat_{head}'
      clean = sg(logits_fn(*primals))

      # Perturbations are carried in f32 and only cast at the layer boundary.
      shift = lambda rs: logits_fn(*[
          (f32(x) + r).astype(x.dtype) for x, r in zip(primals, rs)])
      energy = lambda rs: self._kl(clean, shift(rs)).sum()
      zeros = tuple(jnp.zeros(x.shape, f32) for x in primals)

      def hvp(ds):
        # Reverse-over-reverse: grad of <grad energy, d> is H @ d. Forward mode
        # is unavailable because nets.ensure_dtypes is a custom_vjp, which JAX
        # cannot push a jvp through; the gradient penalty already relies on the
        # same reverse-over-reverse pattern through these layers.
        inner = lambda rs: sum(
            jnp.sum(g * d_) for g, d_ in zip(jax.grad(energy)(rs), ds))
        return jax.grad(inner)(zeros)

      def finite_diff(ds):
        # The paper's update: d <- grad_r KL at r = xi*||x||*d. xi is relative,
        # so it IS the relative perturbation size and can be compared directly
        # against the compute dtype's unit roundoff.
        step = xi * self._norms(primals)
        return jax.grad(energy)(tuple(step[:, None] * d_ for d_ in ds))

      iterate = finite_diff if mode == 'finite_diff' else hvp

      keys = jax.random.split(key, len(primals))
      d = self._unit([
          f32(jax.random.normal(k, x.shape, f32))
          for x, k in zip(primals, keys)])
      d0 = d
      for _ in range(iters):
        d = self._unit(iterate(d))
      d = sg(d)

      if mode == 'finite_diff':
        # Measure, rather than assume, how much of the step survives the cast
        # to COMPUTE_DTYPE: cosine between the step we asked for and the one
        # the layer actually saw. Well below 1 means rounding is corrupting
        # the direction and this arm is drifting toward a random perturbation.
        step = xi * self._norms(primals)
        want = tuple(step[:, None] * di for di in d0)
        got = tuple(
            f32((f32(x) + r).astype(x.dtype)) - f32(x.astype(x.dtype))
            for x, r in zip(primals, want))
        num = sum(jnp.sum(a * b, axis=-1) for a, b in zip(want, got))
        den = self._norms(want) * self._norms(got)
        metrics[f'{name}_fd_fidelity'] = (num / den).mean()

      radius = self._radius(primals, cfg['eps'], cfg['eps_mode'])
      kl = self._kl(clean, shift(tuple(radius[:, None] * di for di in d)))
      losses[name] = self._scatter(kl, pts)
      metrics[name] = kl.mean()
      metrics[f'{name}_radius'] = radius.mean()
      # |cos| between the random init and the converged adversarial direction.
      # Near 1 means the iteration never moved, which is what a degenerate
      # power iteration looks like; it should sit well below 1.
      cos = sum(jnp.sum(a * b, axis=-1) for a, b in zip(d0, d))
      metrics[f'{name}_dir_cos_init'] = jnp.abs(cos).mean()

    return losses, metrics

  def _inject(self, xs):
    """Additive Gaussian noise on head inputs (noise.mode='injection').

    Unlike every penalty arm this perturbs the forward pass itself: the noisy
    logits produce a noisy stoch that lands in the carry and feeds _core at the
    next step, so the perturbation compounds through the recurrence and the
    dyn/rep KLs see it. It therefore covers the whole batch -- sample_frac does
    not apply and sigma alone sets the dose. In 'relative' mode sigma is scaled
    by the per-example RMS of the input, elementwise, as is standard for noise
    injection; the consistency mode instead uses a fixed-radius direction to
    match VAT's geometry.
    """
    cfg = self._noise
    keys = jax.random.split(nj.seed(), len(xs))
    out = []
    for x, k in zip(xs, keys):
      d = jax.random.normal(k, x.shape, x.dtype)
      if cfg['sigma_mode'] == 'relative':
        scale = cfg['sigma'] * jnp.sqrt(jnp.mean(
            jnp.square(f32(x)), axis=-1, keepdims=True))
      else:
        scale = jnp.asarray(cfg['sigma'], f32)
      out.append((f32(x) + scale * f32(d)).astype(x.dtype))
    return tuple(out)

  def _regularizer(self, deter, tokens, acts, reset, training):
    """Dispatch to the configured smoothness regularizer.

    Returns empty dicts when the selected arm is inactive, which is the case
    for reg.typ 'none', for 'sn' (a reparameterization, handled inside the
    layers), and for any arm whose lambdas are zero. Consuming no RNG on that
    path matters: nj.seed() pops from a shared reserve, so an extra draw here
    would shift the key every later module receives in the same step.
    """
    typ = self._reg_typ
    lam = lambda cfg: (
        float(cfg.get('prior_lam', 0.0)) > 0 or
        float(cfg.get('post_lam', 0.0)) > 0)

    if typ == 'gp' and lam(self._gp):
      return self._gradient_penalty(deter, tokens, acts, reset, training)

    if typ == 'noise' and self._noise['mode'] == 'consistency' and lam(
        self._noise):
      return self._noise_penalty(deter, tokens, acts, reset, training)

    if typ == 'vat' and lam(self._vat):
      return self._vat_penalty(deter, tokens, acts, reset, training)

    if typ == 'fisher' and lam(self._fisher):
      return self._fisher_penalty(deter, tokens, acts, reset, training)

    return {}, {}

  def _gradient_penalty(self, deter, tokens, acts, reset, training):
    """Lipschitz smoothness constraint via the Hutchinson estimator.

    Penalizes the Frobenius energy of the Jacobian of the categorical
    PROBABILITIES (after unimix), not the raw logits, so the smoothed object is
    the distribution the model actually outputs.

    Each of the `stoch` independent categoricals is estimated separately with
    its own probes and the results are averaged over the selected rows:

      GP = (1 / num_rows) * sum_i ||J_i||_F^2

    With `gp_probes = m > 1` each row averages m independent Rademacher probes.
    The estimate stays unbiased and its variance is divided by exactly m.

    Prior:     d probs(h) / d h
    Posterior: d probs(h, e) / d (h, e), with both contributions summed.
    """
    losses = {}
    metrics = {}

    pts = self._sample_points(deter, tokens, reset, self._gp['sample_frac'])
    B, T = pts['shape']
    total_size = pts['total_size']
    sample_size = pts['sample_size']
    deter_flat, tokens_flat = pts['deter'], pts['tokens']
    rng, indices = pts['rng'], pts['indices']
    sample_norm = pts['sample_norm']

    rng_prior = jax.random.fold_in(rng, 0)
    rng_post = jax.random.fold_in(rng, 1)
    rng_rows = jax.random.fold_in(rng, 2)

    gp_rows_cfg = self._gp.get('gp_rows', 32)
    gp_rows_random = self._gp.get('gp_rows_random', False)
    num_probes = max(1, int(self._gp.get('gp_probes', 1)))
    # True vmaps the probe axis, False scans it with lax.map. True is the
    # default because it measured faster *and* smaller: the penalty is a double
    # backprop, and reverse mode through a scan retains every iteration's
    # residuals anyway, so scanning saves no memory and only adds bookkeeping.
    # Measured on dmc_proprio size12m: 1.21x faster at m=4 and 1.54x at m=16,
    # using 0.6 GB and 2.4 GB less. No effect at m=1, which vmaps either way.
    probe_unroll = bool(self._gp.get('gp_probe_unroll', True))

    def _select_row_indices(stoch_dim, rng_key):
      """Return (selected_indices, num_rows) for the GP computation."""
      num_rows = min(int(gp_rows_cfg), stoch_dim)
      num_rows = max(num_rows, 1)
      if gp_rows_random:
        selected = jax.random.choice(
            rng_key, stoch_dim, (num_rows,), replace=False)
        return selected, num_rows
      else:
        return jnp.arange(num_rows), num_rows

    def _probes(rng_key, num_rows, classes_dim, dtype):
      """Rademacher probes, [num_rows, num_probes, sample_size, classes]."""
      keys = jax.random.split(rng_key, num_rows)
      if num_probes == 1:
        # Keep the historical single-probe draw exactly, so that gp_probes=1
        # reproduces pre-existing runs bit for bit.
        return jax.vmap(lambda k: jax.random.rademacher(
            k, (sample_size, classes_dim), dtype=dtype))(keys)[:, None]
      return jax.vmap(lambda k: jax.random.rademacher(
          k, (num_probes, sample_size, classes_dim), dtype=dtype))(keys)

    def _penalty(probs_fn, primals, rng_eps, rng_row):
      probs = probs_fn(*primals)
      stoch_dim, classes_dim = probs.shape[1], probs.shape[2]
      rows, num_rows = _select_row_indices(stoch_dim, rng_row)
      eps = _probes(rng_eps, num_rows, classes_dim, probs.dtype)
      return self._row_energies(
          probs_fn, primals, rows, eps, unroll=probe_unroll), num_rows

    def _record(prefix, energies, num_rows):
      """Reduce [num_rows, num_probes, sample] energies to loss and metrics."""
      per_row = energies.mean(axis=1)     # probe average: the m-probe estimate
      per_sample = per_row.mean(axis=0)   # average over the selected rows
      total = per_row.sum(axis=0)
      losses[prefix] = self._scatter(per_sample, pts)
      metrics[prefix] = per_sample.mean()
      metrics[f'{prefix}_total'] = total.mean()
      metrics[f'{prefix}_row_mean'] = jnp.mean(per_row)
      metrics[f'{prefix}_row_std'] = jnp.std(jnp.mean(per_row, axis=1))
      metrics[f'{prefix}_rows_used'] = num_rows
      metrics[f'{prefix}_probes_used'] = num_probes

    # Prior gradient penalty: gradient of categorical probs w.r.t. h
    if self._gp['prior_lam'] > 0:
      energies, num_rows = _penalty(
          self._prior_probs, (deter_flat[indices],),
          rng_prior, jax.random.fold_in(rng_rows, 0))
      _record('gp_prior', energies, num_rows)

    # Posterior gradient penalty: gradient of categorical probs w.r.t. [h, e]
    if self._gp['post_lam'] > 0:
      energies, num_rows = _penalty(
          self._post_probs, (deter_flat[indices], tokens_flat[indices]),
          rng_post, jax.random.fold_in(rng_rows, 1))
      _record('gp_post', energies, num_rows)

    return losses, metrics

  def _probe_points(self, deter, tokens, num):
    B, T = deter.shape[:2]
    idx = jnp.linspace(0, B * T - 1, num).astype(jnp.int32)
    return deter.reshape((B * T, -1))[idx], tokens.reshape((B * T, -1))[idx]

  def _class_sens(self, head, deter, tokens):
    """log p after unimix and g_k = ||d log p_k / d u||^2 for every class k,
    both [points, stoch, classes]; u is the penalized input (prior: deter;
    posterior: deter and tokens, both blocks summed, as in the penalties).
    One vector-Jacobian product per output entry. Differentiable in the
    parameters, so penalty_grads can take gradients through it."""
    if head == 'prior':
      fn, primals = (lambda d: self._log_probs(self._prior(d))), (deter,)
    else:
      fn = lambda d, t: self._log_probs(self._post_logits(d, t))
      primals = (deter, tokens)
    logp, vjp = jax.vjp(fn, *primals)
    num, S, K = logp.shape
    def one(k):
      e = jax.nn.one_hot(k, S * K, dtype=logp.dtype).reshape(S, K)
      e = jnp.broadcast_to(e, logp.shape)
      return sum(jnp.sum(jnp.square(g.astype(f32)), -1) for g in vjp(e))
    g = jax.lax.map(one, jnp.arange(S * K))            # [S*K, num]
    return logp.astype(f32), g.T.reshape(num, S, K)

  def penalty_probe(self, deter, tokens, num):
    """Exact per-class input sensitivities of the prior and posterior, for analysis.

    For `num` points spread evenly over the flattened (batch, time) axis, returns
    log p and g (see _class_sens). Both penalties follow exactly, row by row:
      GP     = ||d p / d u||_F^2       = sum_k p_k^2 g_k
      Fisher = tr F = E_{k~p} g_k      = sum_k p_k   g_k
    Far costlier than the training estimators; report-only.
    """
    deter, tokens = self._probe_points(deter, tokens, num)
    out = {}
    for head in ('prior', 'post'):
      logp, g = self._class_sens(head, deter, tokens)
      out[f'penprobe/{head}_g'] = g
      out[f'penprobe/{head}_logp'] = logp
    return out

  def penalty_value(self, deter, tokens, head, kind):
    """Exact penalty on the given points, averaged over points and rows.
    kind: 'gp' (sum p^2 g), 'fisher' (sum p g), or 'fisher_semi' (sum sg(p) g),
    whose parameter gradient is the expected gradient of the 'score' training
    estimator, which samples the class with a stop-gradient."""
    logp, g = self._class_sens(head, deter, tokens)
    p = jnp.exp(logp)
    w = {'gp': p ** 2, 'fisher': p, 'fisher_semi': sg(p)}[kind]
    return (w * g).sum(-1).mean()

  def _log_probs(self, logits):
    """Normalized log of the categorical probabilities after unimix."""
    cat = embodied.jax.outs.Categorical(logits, self.unimix)
    return jax.nn.log_softmax(cat.logits, axis=-1)

  def _fisher_energies(self, estimator, logits_fn, primals, row_logp, rows,
                       keys, num_probes, weight_grad, unroll):
    """Per-probe estimates of tr F_i, [num_rows, num_probes, sample].

    row_logp: log p after unimix of the selected rows, [rows, sample, cls],
    computed from primals (not stop-gradiented). See _fisher_penalty for
    'score' and 'weighted'. 'logit' probes the raw logits l (s = softmax(l),
    p = (1 - u) s + u / C). With S = diag(s) - s s^T, dp/dl = (1 - u) S, so

      tr F_i = (1 - u)^2 tr(J_l^T S diag(1/p) S J_l) = E_xi ||J_l^T w||^2,
      w = (1 - u) S diag(p)^(-1/2) xi = (1 - u) (s * a - s (s . a)),
      a = xi / sqrt(p), xi ~ Rademacher.

    Since p >= (1 - u) s, every s_k / sqrt(p_k) <= sqrt(s_k / (1 - u)), so the
    probe stays O(1) where 'weighted' reaches sqrt(C / u). w is a smooth
    function of the parameters and keeps its gradient (weight_grad=True), so
    the parameter gradient is exact and unbiased, like 'weighted'.
    """
    sample_size, classes_dim = row_logp.shape[1], row_logp.shape[2]
    num_rows = row_logp.shape[0]
    logp_fn = lambda *xs, f=logits_fn: self._log_probs(f(*xs))
    if estimator == 'score':
      def draw(k, lp):
        y = jax.random.categorical(
            k, sg(lp), axis=-1, shape=(num_probes, sample_size))
        return jax.nn.one_hot(y, classes_dim, dtype=lp.dtype)
      eps = jax.vmap(draw)(keys, row_logp)              # [rows, probes, s, c]
      fn = logp_fn
    elif estimator == 'weighted':
      xi = jax.vmap(lambda k: jax.random.rademacher(
          k, (num_probes, sample_size, classes_dim), dtype=row_logp.dtype))(keys)
      weight = jnp.exp(-0.5 * row_logp)                 # 1 / sqrt(p)
      if not weight_grad:
        weight = sg(weight)
      eps = xi * weight[:, None]                        # [rows, probes, s, c]
      fn = lambda *xs, f=logp_fn: jnp.exp(f(*xs))
    elif estimator == 'logit':
      fn = lambda *xs, f=logits_fn: f32(f(*xs))
      raw = jnp.moveaxis(fn(*primals)[:, :num_rows], 1, 0)  # [rows, s, c]
      s = jax.nn.softmax(raw, -1)
      xi = jax.vmap(lambda k: jax.random.rademacher(
          k, (num_probes, sample_size, classes_dim), dtype=s.dtype))(keys)
      a = xi * jnp.exp(-0.5 * row_logp)[:, None]        # xi / sqrt(p)
      sb = s[:, None]
      w = (1 - self.unimix) * (sb * a - sb * (sb * a).sum(-1, keepdims=True))
      eps = w if weight_grad else sg(w)
    else:
      raise ValueError(estimator)
    return self._row_energies(fn, primals, rows, eps, unroll=unroll)

  def estimator_value(self, deter, tokens, head, estimator, key):
    """One-probe training estimate of a penalty on fixed points, averaged over
    points and all rows; for comparing estimator gradients (agent.report
    report_estprobe). estimator: 'gp_hutch' (GP's Hutchinson probe on the
    probabilities) or a fisher.estimator."""
    if head == 'prior':
      logits_fn, primals = self._prior, (deter,)
    else:
      logits_fn, primals = self._post_logits, (deter, tokens)
    logp = self._log_probs(logits_fn(*primals))
    num_rows = logp.shape[1]
    rows = jnp.arange(num_rows)
    keys = jax.random.split(key, num_rows)
    if estimator == 'gp_hutch':
      xi = jax.vmap(lambda k: jax.random.rademacher(
          k, (1,) + logp.shape[:1] + logp.shape[2:], dtype=logp.dtype))(keys)
      e = self._row_energies(lambda *xs: jnp.exp(self._log_probs(logits_fn(*xs))),
                             primals, rows, xi)
    else:
      e = self._fisher_energies(estimator, logits_fn, primals,
                                jnp.moveaxis(logp, 1, 0), rows, keys, 1, True, True)
    return e.mean()

  def _fisher_penalty(self, deter, tokens, acts, reset, training):
    """Fisher-weighted Jacobian penalty on the categorical rows.

    The small-perturbation limit of the KL between neighboring posteriors:
    KL(p(u + h v) || p(u)) = (h^2 / 2) v^T F(u) v + O(h^3), where for row i

      F_i = J_i^T diag(1 / p_i) J_i,   J_i = d p_i / d u,

    and p_i is the i-th row's probabilities after unimix. Averaging over
    directions gives tr F_i, so the penalty per sampled state is

      FISHER = (1 / num_rows) * sum_i tr F_i
             = (1 / num_rows) * sum_i ||diag(p_i)^(-1/2) J_i||_F^2.

    This is the GP penalty with each output row of J_i rescaled by 1/sqrt(p):
    in logit coordinates GP is tr(J_l^T S^2 J_l) and this is tr(J_l^T S J_l),
    with S = diag(p) - p p^T. Since S^2 <= S/2, it is at least twice the GP
    energy at the same weights, so lambda needs retuning rather than reusing.

    Two unbiased estimators of tr F_i, each one vector-Jacobian product per
    row and probe, the same cost as GP:

      'score'    : y ~ p_i, g = grad_u log p_i(y | u). tr F_i = E_y ||g||^2
                   is the definition of the Fisher trace. No 1/p appears, so
                   it is numerically safe. y is drawn with a stop-gradient, so
                   the parameter gradient omits the term from y's own
                   distribution depending on the parameters (a semi-gradient).
      'weighted' : xi ~ Rademacher, g = J_i^T (xi / sqrt(p_i)). With
                   weight_grad=True the parameter gradient is exact. The
                   probe weights reach sqrt(C / unimix) (40 at C=16, 1%
                   unimix), which raises the estimator's variance.

    Like GP: prior is d p(h) / d h, posterior is d p(h, e) / d (h, e) with both
    blocks summed, and inputs are NOT stop-gradiented, so the penalty also
    trains the recurrent core and the encoder.
    """
    cfg = self._fisher
    losses, metrics = {}, {}
    pts = self._sample_points(deter, tokens, reset, cfg['sample_frac'])
    sample_size = pts['sample_size']
    estimator = cfg['estimator']
    num_probes = max(1, int(cfg['probes']))
    unroll = bool(cfg['probe_unroll'])

    for head, logits_fn, primals, key in self._arm_heads(cfg, pts):
      name = f'fisher_{head}'
      logp_fn = lambda *xs, f=logits_fn: self._log_probs(f(*xs))
      logp = logp_fn(*primals)                          # [sample, stoch, cls]
      stoch_dim, classes_dim = logp.shape[1], logp.shape[2]
      num_rows = max(1, min(int(cfg['rows']), stoch_dim))
      rows = jnp.arange(num_rows)
      keys = jax.random.split(key, num_rows)
      row_logp = jnp.moveaxis(logp[:, :num_rows], 1, 0)  # [rows, sample, cls]

      energies = self._fisher_energies(
          estimator, logits_fn, primals, row_logp, rows, keys, num_probes,
          cfg['weight_grad'], unroll)
      per_row = energies.mean(axis=1)     # probe average
      per_sample = per_row.mean(axis=0)   # average over the selected rows
      losses[name] = self._scatter(per_sample, pts)
      metrics[name] = per_sample.mean()
      metrics[f'{name}_total'] = per_row.sum(axis=0).mean()
      metrics[f'{name}_row_std'] = jnp.std(per_row.mean(axis=1))
      metrics[f'{name}_min_prob'] = jnp.exp(row_logp.min())

    return losses, metrics


class Encoder(nj.Module):

  units: int = 1024
  norm: str = 'rms'
  act: str = 'gelu'
  depth: int = 64
  mults: tuple = (2, 3, 4, 4)
  layers: int = 3
  kernel: int = 5
  symlog: bool = True
  outer: bool = False
  strided: bool = False

  def __init__(self, obs_space, **kw):
    assert all(len(s.shape) <= 3 for s in obs_space.values()), obs_space
    self.obs_space = obs_space
    self.veckeys = [k for k, s in obs_space.items() if len(s.shape) <= 2]
    self.imgkeys = [k for k, s in obs_space.items() if len(s.shape) == 3]
    self.depths = tuple(self.depth * mult for mult in self.mults)
    self.kw = kw

  @property
  def entry_space(self):
    return {}

  def initial(self, batch_size):
    return {}

  def truncate(self, entries, carry=None):
    return {}

  def __call__(self, carry, obs, reset, training, single=False):
    bdims = 1 if single else 2
    outs = []
    bshape = reset.shape

    if self.veckeys:
      vspace = {k: self.obs_space[k] for k in self.veckeys}
      vecs = {k: obs[k] for k in self.veckeys}
      squish = nn.symlog if self.symlog else lambda x: x
      x = nn.DictConcat(vspace, 1, squish=squish)(vecs)
      x = x.reshape((-1, *x.shape[bdims:]))
      for i in range(self.layers):
        x = self.sub(f'mlp{i}', nn.Linear, self.units, **self.kw)(x)
        x = nn.act(self.act)(self.sub(f'mlp{i}norm', nn.Norm, self.norm)(x))
      outs.append(x)

    if self.imgkeys:
      K = self.kernel
      imgs = [obs[k] for k in sorted(self.imgkeys)]
      assert all(x.dtype == jnp.uint8 for x in imgs)
      x = nn.cast(jnp.concatenate(imgs, -1), force=True) / 255 - 0.5
      x = x.reshape((-1, *x.shape[bdims:]))
      for i, depth in enumerate(self.depths):
        if self.outer and i == 0:
          x = self.sub(f'cnn{i}', nn.Conv2D, depth, K, **self.kw)(x)
        elif self.strided:
          x = self.sub(f'cnn{i}', nn.Conv2D, depth, K, 2, **self.kw)(x)
        else:
          x = self.sub(f'cnn{i}', nn.Conv2D, depth, K, **self.kw)(x)
          B, H, W, C = x.shape
          x = x.reshape((B, H // 2, 2, W // 2, 2, C)).max((2, 4))
        x = nn.act(self.act)(self.sub(f'cnn{i}norm', nn.Norm, self.norm)(x))
      assert 3 <= x.shape[-3] <= 16, x.shape
      assert 3 <= x.shape[-2] <= 16, x.shape
      x = x.reshape((x.shape[0], -1))
      outs.append(x)

    x = jnp.concatenate(outs, -1)
    tokens = x.reshape((*bshape, *x.shape[1:]))
    entries = {}
    return carry, entries, tokens


class Decoder(nj.Module):

  units: int = 1024
  norm: str = 'rms'
  act: str = 'gelu'
  outscale: float = 1.0
  depth: int = 64
  mults: tuple = (2, 3, 4, 4)
  layers: int = 3
  kernel: int = 5
  symlog: bool = True
  bspace: int = 8
  outer: bool = False
  strided: bool = False

  def __init__(self, obs_space, **kw):
    assert all(len(s.shape) <= 3 for s in obs_space.values()), obs_space
    self.obs_space = obs_space
    self.veckeys = [k for k, s in obs_space.items() if len(s.shape) <= 2]
    self.imgkeys = [k for k, s in obs_space.items() if len(s.shape) == 3]
    self.depths = tuple(self.depth * mult for mult in self.mults)
    self.imgdep = sum(obs_space[k].shape[-1] for k in self.imgkeys)
    self.imgres = self.imgkeys and obs_space[self.imgkeys[0]].shape[:-1]
    self.kw = kw

  @property
  def entry_space(self):
    return {}

  def initial(self, batch_size):
    return {}

  def truncate(self, entries, carry=None):
    return {}

  def __call__(self, carry, feat, reset, training, single=False):
    assert feat['deter'].shape[-1] % self.bspace == 0
    K = self.kernel
    recons = {}
    bshape = reset.shape
    inp = [nn.cast(feat[k]) for k in ('stoch', 'deter')]
    inp = [x.reshape((math.prod(bshape), -1)) for x in inp]
    inp = jnp.concatenate(inp, -1)

    if self.veckeys:
      spaces = {k: self.obs_space[k] for k in self.veckeys}
      o1, o2 = 'categorical', ('symlog_mse' if self.symlog else 'mse')
      outputs = {k: o1 if v.discrete else o2 for k, v in spaces.items()}
      kw = dict(**self.kw, act=self.act, norm=self.norm)
      x = self.sub('mlp', nn.MLP, self.layers, self.units, **kw)(inp)
      x = x.reshape((*bshape, *x.shape[1:]))
      kw = dict(**self.kw, outscale=self.outscale)
      outs = self.sub('vec', embodied.jax.DictHead, spaces, outputs, **kw)(x)
      recons.update(outs)

    if self.imgkeys:
      factor = 2 ** (len(self.depths) - int(bool(self.outer)))
      minres = [int(x // factor) for x in self.imgres]
      assert 3 <= minres[0] <= 16, minres
      assert 3 <= minres[1] <= 16, minres
      shape = (*minres, self.depths[-1])
      if self.bspace:
        u, g = math.prod(shape), self.bspace
        x0, x1 = nn.cast((feat['deter'], feat['stoch']))
        x1 = x1.reshape((*x1.shape[:-2], -1))
        x0 = x0.reshape((-1, x0.shape[-1]))
        x1 = x1.reshape((-1, x1.shape[-1]))
        x0 = self.sub('sp0', nn.BlockLinear, u, g, **self.kw)(x0)
        x0 = einops.rearrange(
            x0, '... (g h w c) -> ... h w (g c)',
            h=minres[0], w=minres[1], g=g)
        x1 = self.sub('sp1', nn.Linear, 2 * self.units, **self.kw)(x1)
        x1 = nn.act(self.act)(self.sub('sp1norm', nn.Norm, self.norm)(x1))
        x1 = self.sub('sp2', nn.Linear, shape, **self.kw)(x1)
        x = nn.act(self.act)(self.sub('spnorm', nn.Norm, self.norm)(x0 + x1))
      else:
        x = self.sub('space', nn.Linear, shape, **kw)(inp)
        x = nn.act(self.act)(self.sub('spacenorm', nn.Norm, self.norm)(x))
      for i, depth in reversed(list(enumerate(self.depths[:-1]))):
        if self.strided:
          kw = dict(**self.kw, transp=True)
          x = self.sub(f'conv{i}', nn.Conv2D, depth, K, 2, **kw)(x)
        else:
          x = x.repeat(2, -2).repeat(2, -3)
          x = self.sub(f'conv{i}', nn.Conv2D, depth, K, **self.kw)(x)
        x = nn.act(self.act)(self.sub(f'conv{i}norm', nn.Norm, self.norm)(x))
      if self.outer:
        kw = dict(**self.kw, outscale=self.outscale)
        x = self.sub('imgout', nn.Conv2D, self.imgdep, K, **kw)(x)
      elif self.strided:
        kw = dict(**self.kw, outscale=self.outscale, transp=True)
        x = self.sub('imgout', nn.Conv2D, self.imgdep, K, 2, **kw)(x)
      else:
        x = x.repeat(2, -2).repeat(2, -3)
        kw = dict(**self.kw, outscale=self.outscale)
        x = self.sub('imgout', nn.Conv2D, self.imgdep, K, **kw)(x)
      x = jax.nn.sigmoid(x)
      x = x.reshape((*bshape, *x.shape[1:]))
      split = np.cumsum(
          [self.obs_space[k].shape[-1] for k in self.imgkeys][:-1])
      for k, out in zip(self.imgkeys, jnp.split(x, split, -1)):
        out = embodied.jax.outs.MSE(out)
        out = embodied.jax.outs.Agg(out, 3, jnp.sum)
        recons[k] = out

    entries = {}
    return carry, entries, recons
