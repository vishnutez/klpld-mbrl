"""Held-out variance split for the penalty weight (notes/fisher_split_plan.md).

Every transition is held out, permanently, from H of the M ensemble members (fold_mask). The
members train their means only on the points they hold in; afterwards fit_sigma_heldout fits
each member's log-variance head (trunk and mean outputs frozen) on the points it never saw,
so sigma^2 estimates the error on new data. measure() then splits that held-out error into

  e(x) = mean over held-out members k of (mu_k(x) - mu_in(x))^2     epistemic (shrinks with data)
  h(x) = max(sigma^2_heldout(x) - e(x), floor)                      hardness (does not)

with mu_in the mean of the members that trained on x, and returns the fisher_split weights
w = (e / h) / h, per point and output dim: Fisher geometry with the hardness only, times the
per-state shrinkage 1 / N_eff = e / h. Points no member trained on (new data) use all
members for both e and sigma^2.
"""
import numpy as np
import torch


def fold_mask(n, num_members=7, num_heldout=2, rng=None):
  """[M, n] bool, True where member m trains on point i. Each point is held out from
  `num_heldout` members drawn at random; call once per point and keep the result."""
  rng = rng if rng is not None else np.random.default_rng()
  ho = np.argsort(rng.random((n, num_members)), axis=1)[:, :num_heldout]
  mask = np.ones((num_members, n), dtype=bool)
  for j in range(num_heldout):
    mask[ho[:, j], np.arange(n)] = False
  return mask


def member_batches(mask, batch_size, rng):
  """Endless [M, B] index batches; member m only draws points with mask[m]. Each member
  cycles through its own shuffled points (an epoch per member)."""
  pools = [np.flatnonzero(m) for m in mask]
  orders = [rng.permutation(p) for p in pools]
  pos = [0] * len(pools)
  while True:
    out = np.empty((len(pools), batch_size), dtype=np.int64)
    for m, p in enumerate(pools):
      take = []
      while len(take) < batch_size:
        if pos[m] >= len(p):
          orders[m], pos[m] = rng.permutation(p), 0
        k = min(batch_size - len(take), len(p) - pos[m])
        take.extend(orders[m][pos[m]:pos[m] + k])
        pos[m] += k
      out[m] = take
    yield out


def train_members(model, x, y, mask, steps, batch_size, lr=1e-3, weight_decay=1e-5,
                  rng=None):
  """Adam steps of model.update on per-member batches that respect the fold mask.
  x [n, in], y [n, out(+ds weights)] tensors on the model's device."""
  rng = rng if rng is not None else np.random.default_rng()
  opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
  it = member_batches(mask, batch_size, rng)
  for _ in range(steps):
    idx = torch.as_tensor(next(it), device=x.device)
    model.update(x[idx], opt, y[idx])


def fit_sigma_heldout(model, x, y, mask, steps, batch_size, lr=1e-3, rng=None,
                      min_logvar=None):
  """Fit each member's log-variance outputs on its held-out points (mask False), with the
  hidden layers and the mean outputs frozen, so the means do not change. min_logvar, if
  given, lowers the variance floor for this phase (and after it): the floor then limits
  only the measurement's resolution, while the means trained under the usual floor."""
  rng = rng if rng is not None else np.random.default_rng()
  if min_logvar is not None:
    model.min_logvar.data.fill_(min_logvar)
  last = model.mean_and_logvar
  out = model.out_size
  frozen = [p for p in model.parameters() if p.requires_grad]
  for p in frozen:
    p.requires_grad_(False)
  last.weight.requires_grad_(True)
  last.bias.requires_grad_(True)
  keep = torch.zeros_like(last.weight)
  keep[..., out:] = 1.0
  keep_b = torch.zeros_like(last.bias)
  keep_b[..., out:] = 1.0
  opt = torch.optim.Adam([last.weight, last.bias], lr=lr)
  it = member_batches(~mask, batch_size, rng)
  model.train()
  try:
    for _ in range(steps):
      idx = torch.as_tensor(next(it), device=x.device)
      opt.zero_grad()
      loss = model._nll_loss(x[idx], y[idx])
      loss.backward()
      last.weight.grad *= keep
      last.bias.grad *= keep_b
      opt.step()
  finally:
    for p in model.parameters():
      p.requires_grad_(False)
    for p in frozen:
      p.requires_grad_(True)


@torch.no_grad()
def predict_members(model, x, chunk=65536):
  """x [n, in] -> mean, var [M, n, out] for every member."""
  model.eval()
  mus, vs = [], []
  for i in range(0, len(x), chunk):
    xb = x[i:i + chunk]
    mu, lv = model.forward(xb[None].expand(len(model), -1, -1).contiguous(),
                           use_propagation=False)
    mus.append(mu)
    vs.append(lv.exp())
  return torch.cat(mus, 1), torch.cat(vs, 1)


@torch.no_grad()
def measure(model, x, mask=None, floor=None):
  """e, h, sigma^2_heldout, w [n, out] for points x [n, in]; mask [M, n] (None: no member
  trained on any point). floor: per-dim minimum hardness [out] (tensor) or None."""
  mu, var = predict_members(model, x)
  M, n, _ = mu.shape
  if mask is None:
    mask = np.zeros((M, n), dtype=bool)
  tin = torch.as_tensor(mask, device=x.device, dtype=mu.dtype)[..., None]   # [M, n, 1]
  held = 1.0 - tin
  none_in = tin.sum(0) == 0                                                 # [n, 1]
  mu_in = torch.where(none_in, mu.mean(0), (mu * tin).sum(0) / tin.sum(0).clamp(min=1))
  e = (((mu - mu_in) ** 2) * held).sum(0) / held.sum(0).clamp(min=1)
  s2 = (var * held).sum(0) / held.sum(0).clamp(min=1)
  h = s2 - e
  h = torch.maximum(h, floor) if floor is not None else h.clamp(min=1e-12)
  return dict(e=e, h=h, s2=s2, w=e / h / h)


@torch.no_grad()
def heldout_var(model, x, mask):
  """Held-out sigma^2 [n, out] at points x: the mean predicted variance of the members that did
  not train on each point (mask[m, i] False); all members where every member did."""
  _, var = predict_members(model, x)
  held = 1.0 - torch.as_tensor(mask, device=x.device, dtype=var.dtype)[..., None]
  cnt = held.sum(0)
  return torch.where(cnt > 0, (var * held).sum(0) / cnt.clamp(min=1), var.mean(0))


@torch.no_grad()
def measure_curve(model_full, mask_full, model_half, mask_half, x, floor, alpha=1.0):
  """Learning-curve split. err_n(x) = h(x) + A(x) / n^alpha, measured by held-out sigma^2 of
  an ensemble trained on all N points (model_full) and one trained on a fixed half
  (model_half; mask_half[m, i] True where its member m trains on point i):

    e = (err_{N/2} - err_N) / (2^alpha - 1)    the part more data removes (epistemic)
    h = err_N - e                              the part it does not (hardness)

  clamped to e >= 0, h >= floor. Returns e, h, err_full, err_half and w = (e / h) / h."""
  err_f = heldout_var(model_full, x, mask_full)
  err_h = heldout_var(model_half, x, mask_half)
  e = ((err_h - err_f) / (2.0 ** alpha - 1.0)).clamp(min=0.0)
  h = torch.maximum(err_f - e, floor)
  return dict(e=e, h=h, err_full=err_f, err_half=err_h, w=e / h / h)
