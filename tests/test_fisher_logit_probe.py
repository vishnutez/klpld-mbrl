"""The 'logit' Fisher probe: E ||J_l^T w||^2 = tr F with unimix, exactly (closed form)."""
import jax
import jax.numpy as jnp
import numpy as np


def test_logit_probe_matches_fisher_trace():
  key = jax.random.PRNGKey(0)
  C, D, u = 16, 7, 0.01
  for trial in range(5):
    k1, k2, key = jax.random.split(key, 3)
    J = jax.random.normal(k1, (C, D))                       # d logits / d input
    l = 3.0 * jax.random.normal(k2, (C,))                   # peaked logits
    s = jax.nn.softmax(l)
    p = (1 - u) * s + u / C
    S = jnp.diag(s) - jnp.outer(s, s)
    Jp = (1 - u) * S @ J
    trF = jnp.trace(Jp.T @ jnp.diag(1 / p) @ Jp)
    # E_xi ||J^T w||^2 = tr(J^T Cov(w) J), Cov(w) = M M^T with w = M xi
    M = (1 - u) * S @ jnp.diag(p ** -0.5)
    est = jnp.trace(J.T @ M @ M.T @ J)
    np.testing.assert_allclose(est, trF, rtol=1e-4)
    # the probe formula used in rssm.py equals M xi for every sign vector
    xi = jnp.where(jax.random.bernoulli(k1, 0.5, (C,)), 1.0, -1.0)
    a = xi / jnp.sqrt(p)
    w = (1 - u) * (s * a - s * (s * a).sum())
    np.testing.assert_allclose(w, M @ xi, rtol=1e-4, atol=1e-6)
    assert float(jnp.abs(M).max()) <= 1.0 + 1e-6            # bounded probe weights


if __name__ == '__main__':
  test_logit_probe_matches_fisher_trace()
  print('ok')
