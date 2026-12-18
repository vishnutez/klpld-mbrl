"""Self-contained checks for the smoothness-regularizer arms.

No git history, no GPU, no pytest -- runs in seconds on CPU so a fresh clone
(or a Colab session) can verify the arms before spending compute:

  python tests/test_arms_selfcheck.py

Checks:
  1. every arm constructs and produces its expected loss terms
  2. the exclusivity and fail-fast guards reject useless configurations
  3. spectral normalization with an unreachable cap is BITWISE identical to
     reg.typ=none -- the guarantee that adding SN left the other arms alone
  4. a binding spectral cap leaves sigma(W) at coeff_out and logs that it binds
  5. injection changes the forward pass without adding a loss term
  6. both Fisher estimators match the exact Fisher trace, with finite gradients
"""

import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import ninjax as nj

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import elements
import embodied.jax.nets as nn

nn.COMPUTE_DTYPE = jnp.float32          # pin dtype so results are comparable

from dreamerv3 import rssm as rssm_mod  # noqa: E402  (after the dtype pin)

ACT_SPACE = {'action': elements.Space(np.float32, (6,), -1, 1)}
DIMS = dict(deter=128, hidden=32, stoch=8, classes=4, blocks=8, imglayers=1,
            obslayers=1, dynlayers=1)
B, T, TOKENS = 2, 4, 16


def inputs():
  rng = np.random.default_rng(0)
  tokens = jnp.asarray(rng.normal(size=(B, T, TOKENS)), jnp.float32)
  acts = {'action': jnp.asarray(rng.normal(size=(B, T, 6)), jnp.float32)}
  reset = jnp.asarray(np.zeros((B, T), bool))
  return tokens, acts, reset


def run(params=None, **modkw):
  """One training-mode loss() call; returns (params, losses, metrics)."""
  def fn(tokens, acts, reset):
    dyn = rssm_mod.RSSM(ACT_SPACE, **DIMS, name='dyn', **modkw)
    _, _, losses, _, metrics = dyn.loss(
        dyn.initial(B), tokens, acts, reset, training=True)
    return losses, metrics
  args = inputs()
  key = jax.random.PRNGKey(0)
  if params is None:
    params, _ = nj.pure(fn)({}, *args, seed=key, create=True)
  state, (losses, metrics) = nj.pure(fn)(params, *args, seed=key, create=False)
  del state
  return params, losses, metrics


def expect_error(fragment, **modkw):
  try:
    run(**modkw)
  except ValueError as e:
    assert fragment in str(e), (fragment, str(e))
    return
  raise AssertionError(f'expected ValueError containing {fragment!r}')


def test_arms_produce_their_losses():
  cases = [
      ('baseline', dict(reg=dict(typ='none')), set()),
      ('gpld', dict(reg=dict(typ='gp'),
                    gp=dict(post_lam=0.5, sample_frac=0.5)), {'gp_post'}),
      ('fisher-score', dict(reg=dict(typ='fisher'),
                            fisher=dict(post_lam=0.5, sample_frac=0.5)),
       {'fisher_post'}),
      ('fisher-weighted', dict(reg=dict(typ='fisher'),
                               fisher=dict(post_lam=0.5, sample_frac=0.5,
                                           estimator='weighted')),
       {'fisher_post'}),
      ('vat', dict(reg=dict(typ='vat'),
                   vat=dict(post_lam=0.25, eps=0.1, xi=3.0,
                            xi_mode='relative_to_eps')), {'vat_post'}),
      ('noise-consistency', dict(reg=dict(typ='noise'),
                                 noise=dict(mode='consistency', post_lam=1.0)),
       {'noise_post'}),
      ('noise-injection', dict(reg=dict(typ='noise'),
                               noise=dict(mode='injection', sigma=0.1,
                                          prior=False, post=True)), set()),
      ('sn', dict(reg=dict(typ='sn'), sn=dict(coeff_out=1.0)), set()),
  ]
  for label, kw, expected in cases:
    _, losses, _ = run(**kw)
    extra = set(losses) - {'dyn', 'rep'}
    assert extra == expected, (label, extra, expected)
    for key, value in losses.items():
      assert np.isfinite(np.asarray(value)).all(), (label, key)
    print(f'  {label:18s} losses={sorted(losses)}')


def test_guards_reject_useless_configs():
  expect_error('Only one smoothness regularizer',
               reg=dict(typ='gp'), gp=dict(post_lam=0.5),
               vat=dict(post_lam=0.5))
  expect_error('is the arm that is actually',
               reg=dict(typ='none'), gp=dict(post_lam=0.5))
  expect_error('Only one smoothness regularizer',
               reg=dict(typ='fisher'), fisher=dict(post_lam=0.5),
               gp=dict(post_lam=0.5))
  expect_error('Unknown fisher.estimator',
               reg=dict(typ='fisher'),
               fisher=dict(post_lam=0.5, estimator='exact'))
  expect_error('both sn.coeff and sn.coeff_out are 0',
               reg=dict(typ='sn'), sn=dict(coeff=0.0, coeff_out=0.0))
  expect_error('constrains nothing',
               reg=dict(typ='sn'), sn=dict(coeff=1.0, coeff_out=0.0))
  print('  two-arm, mismatched-selector, zero-cap and hidden-only all refused')


def test_sn_inactive_is_bitwise_baseline():
  params, none_losses, none_mets = run(reg=dict(typ='none'))
  _, sn_losses, sn_mets = run(
      params=params, reg=dict(typ='sn'),
      sn=dict(coeff_out=1e6, project=True))
  assert set(none_losses) == set(sn_losses)
  for key in none_losses:
    a, b = np.asarray(none_losses[key]), np.asarray(sn_losses[key])
    assert np.array_equal(a, b), (key, np.abs(a - b).max())
  extra = set(sn_mets) - set(none_mets)
  assert all(k.startswith('sn_') for k in extra), extra
  print(f'  sn(project, cap=1e6) == baseline bitwise; {len(extra)} sn_* metrics')


def test_sn_binding_cap_hits_its_target():
  params, _, mets = run(reg=dict(typ='sn'), sn=dict(coeff_out=0.5))
  w = np.asarray(params['dyn/obslogit/kernel'], np.float64)
  true = np.linalg.svd(w, compute_uv=False)[0]
  logged = float(np.asarray(mets['sn_post_sigma']))
  assert abs(logged - true) / true < 0.01, (logged, true)
  assert abs(0.5 * true / logged - 0.5) / 0.5 < 0.01
  assert float(np.asarray(mets['sn_post_binding'])) == 1.0
  print(f'  sn: sigma logged within {abs(logged-true)/true:.1e} of true, '
        f'realized sigma == coeff_out, binding flag set')


def test_injection_changes_forward_without_a_loss():
  params, base_losses, _ = run(reg=dict(typ='none'))
  _, inj_losses, _ = run(
      params=params, reg=dict(typ='noise'),
      noise=dict(mode='injection', sigma=0.5, prior=False, post=True))
  assert set(inj_losses) == set(base_losses), 'injection must add no loss'
  moved = any(
      not np.array_equal(np.asarray(base_losses[k]), np.asarray(inj_losses[k]))
      for k in base_losses)
  assert moved, 'injection did not perturb the forward pass'
  print('  injection: no new loss term, forward pass changed')


def test_fisher_estimators_match_exact():
  """Both estimators average to the exact (1/K) sum_i tr F_i, and the
  penalty's parameter gradient is finite.

  tr F_i = sum_y ||d p_i(y) / d u||^2 / p_i(y), computed with a full Jacobian
  (jacrev) on every batch point. With sample_frac=1 the logged metric is the
  estimator averaged over all points, so with many probes it must land within
  Monte Carlo error of the exact value.
  """
  tokens, acts, reset = inputs()
  probes = 20000

  def make(estimator):
    return rssm_mod.RSSM(
        ACT_SPACE, **DIMS, name='dyn', reg=dict(typ='fisher'),
        fisher=dict(post_lam=1.0, sample_frac=1.0, estimator=estimator,
                    probes=probes))

  def fn(estimator):
    def inner(tokens, acts, reset):
      dyn = make(estimator)
      _, _, losses, feat, metrics = dyn.loss(
          dyn.initial(B), tokens, acts, reset, training=True)
      deter = feat['deter'].reshape((B * T, -1))
      toks = tokens.reshape((B * T, -1))
      def trace_f(d, t):
        probs = lambda d, t: dyn._probs(dyn._post_logits(d[None], t[None]))[0]
        jd, jt = jax.jacrev(probs, argnums=(0, 1))(d, t)   # [K, C, D] each
        sq = jnp.sum(jd ** 2, -1) + jnp.sum(jt ** 2, -1)    # [K, C]
        return jnp.mean(jnp.sum(sq / probs(d, t), -1))      # mean over rows
      exact = jax.vmap(trace_f)(deter, toks).mean()
      return metrics['fisher_post'], exact, losses['fisher_post'].mean()
    return inner

  key = jax.random.PRNGKey(0)
  params, _ = nj.pure(fn('score'))({}, tokens, acts, reset,
                                   seed=key, create=True)
  for estimator in ('score', 'weighted'):
    _, (est, exact, _) = nj.pure(fn(estimator))(
        params, tokens, acts, reset, seed=key, create=False)
    est, exact = float(est), float(exact)
    rel = abs(est - exact) / exact
    assert rel < 0.03, (estimator, est, exact, rel)
    print(f'  fisher-{estimator:8s} estimate {est:.5f} vs exact {exact:.5f} '
          f'(rel err {rel:.1e}, {probes} probes)')

  def penalty(params):
    _, (_, _, loss) = nj.pure(fn('weighted'))(
        params, tokens, acts, reset, seed=key, create=False)
    return loss
  grads = jax.grad(penalty)(params)
  leaves = [np.asarray(g) for g in jax.tree.leaves(grads)]
  assert all(np.isfinite(g).all() for g in leaves)
  assert any(np.abs(g).max() > 0 for g in leaves), 'penalty has no gradient'
  print(f'  fisher-weighted gradient finite and nonzero over '
        f'{len(leaves)} parameter tensors')


if __name__ == '__main__':
  tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
  for fn in tests:
    print(f'{fn.__name__}:')
    fn()
  print(f'\nAll {len(tests)} checks passed.')
