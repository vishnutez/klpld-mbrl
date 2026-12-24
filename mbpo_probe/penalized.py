"""MBRL-Lib GaussianMLP with a smoothness penalty on the state block of its input.

Plugged in through the Hydra config (`dynamics_model._target_`), so MBRL-Lib is unmodified.
The model's input is the normalized [obs, action] and its output the mean and log-variance
of [next_obs - obs, reward]; the penalty is taken with respect to the first `ds` inputs
(the normalized state) of the first `ds` mean outputs (the predicted state change), on a
fraction `pen_frac` of each model batch, per ensemble member.

kind
  none          no penalty (still logs the monitors)
  gp_hutch      GPLD's MBPO port (ICLR App. P): ||J_mu^T eps||^2, eps Rademacher, one probe
  gp_exact      ||J_mu||_F^2, exact
  fisher_exact  sum_i ||d mu_i/d s||^2 / sg(sigma_i^2), exact (mean part of the Gaussian
                Fisher trace; the weights are stop-gradient so the penalty cannot be lowered
                by inflating the predicted variance)
  fisher_joint  sum_i ||d mu_i/d s||^2 / sigma_i^2, gradient reaches sigma (with the NLL this
                sets sigma^2 ~ r^2 + k*lam*||J_i||^2, so the penalty saturates at sharp spots)
  fisher_full   fisher_joint + 1/2 sum_i ||d log sigma_i^2 / d s||^2: the full Fisher trace of
                the Gaussian, i.e. KL-smoothness of the whole predictive distribution
  fisher_exact_w  fisher_exact times fixed per-point weights w_i(x) (e.g. 1 / N_kde(x)),
                riding in the target like fisher_split
  fisher_full_w fisher_full with both parts times fixed per-point weights w_i(x) (e.g. a
                tempered, median-normalised count weight), riding in the target
  fisher_split  sum_i w_i(x) ||d mu_i/d s||^2 with fixed per-point weights w_i = (e_i/h_i)/h_i
                from held-out members (see split.py and notes/fisher_split_plan.md): Fisher
                geometry with the hardness h only, times the per-state shrinkage 1/N_eff = e/h.
                The weights ride in the target as `ds` extra columns ([y, w]); they carry no
                gradient.

loss = NLL + lam(n) * pen, lam(n) = lam0 / sqrt(1 + n / c), n = model gradient updates.
pen follows the NLL's convention: mean over points, summed over ensemble members.

The exact Jacobian is propagated forward through the MLP (ds columns at a time), which is
exact, differentiable and costs about ds forward passes of the hidden layers.
"""
import csv
import math
import os
from typing import Optional

import torch
import torch.nn.functional as F

from mbrl.models import GaussianMLP


def _silu_grad(z):
  s = torch.sigmoid(z)
  return s * (1 + z * (1 - s))


class PenalizedGaussianMLP(GaussianMLP):

  def __init__(self, *args, pen_kind: str = 'none', pen_lam0: float = 0.0,
               pen_c: float = 1000.0, pen_frac: float = 0.5, obs_size: int = 0,
               pen_log: Optional[str] = None, pen_log_every: int = 250,
               pen_decay: str = 'updates', nll_beta: float = 0.0, **kwargs):
    super().__init__(*args, **kwargs)
    assert pen_decay in ('updates', 'data'), pen_decay
    assert pen_kind in ('none', 'gp_hutch', 'gp_exact', 'fisher_exact', 'fisher_joint',
                        'fisher_full', 'fisher_split', 'fisher_exact_w',
                        'fisher_full_w'), pen_kind
    self.pen_kind, self.pen_lam0, self.pen_c = pen_kind, pen_lam0, pen_c
    self.pen_frac, self.ds = pen_frac, obs_size
    self.pen_log, self.pen_log_every = pen_log, pen_log_every
    self.n_updates = 0
    self.pen_decay = pen_decay
    self.pen_ndata = 0          # transitions in the training data; set by the caller ('data')
    # beta-NLL (Seitzer et al., 2022): each element's NLL times sg(sigma^2)^beta. beta = 0 is
    # MBRL-Lib's NLL; beta = 1 gives the mean plain squared-error gradients, so a small sigma
    # on easy points no longer takes the weight off hard or sparse ones.
    self.nll_beta = nll_beta
    self._acc = {}

  # ---------------------------------------------------------------- Jacobian
  def _layers(self):
    lins = [seq[0] for seq in self.hidden_layers] + [self.mean_and_logvar]
    return [(l.weight, l.bias) for l in lins]

  def exact_jacobian(self, x, with_logvar=False):
    """x [E, B, Id] -> J [E, B, ds_in, ds_out] (d mean_state / d input_state), logvar of
    the state outputs [E, B, ds]; with_logvar also returns d logvar_state / d input_state
    [E, B, ds_in, ds_out] (through the soft log-variance bounds)."""
    ds = self.ds
    layers = self._layers()
    h, T = x, None
    for i, (W, b) in enumerate(layers):
      pre = torch.baddbmm(b, h, W)
      if T is None:                                 # d pre / d s = W[:ds] per point
        dpre = W[:, None, :ds, :].expand(-1, x.shape[1], -1, -1)
      else:
        dpre = torch.einsum('ebdh,ehk->ebdk', T, W)
      if i < len(layers) - 1:
        h = F.silu(pre)
        T = dpre * _silu_grad(pre)[:, :, None, :]
      else:
        out = pre
        J = dpre[..., :ds]
        Jraw = dpre[..., self.out_size:self.out_size + ds]
    raw = out[..., self.out_size:]
    lv1 = self.max_logvar - F.softplus(self.max_logvar - raw)
    lv = self.min_logvar + F.softplus(lv1 - self.min_logvar)
    if not with_logvar:
      return J, lv[..., :ds]
    dlv = (torch.sigmoid(self.max_logvar - raw) * torch.sigmoid(lv1 - self.min_logvar))[..., :ds]
    return J, lv[..., :ds], Jraw * dlv[:, :, None, :]

  def _penalty(self, x, w=None):
    """x [E, b, Id] (w [E, b, ds] for fisher_split) -> pen scalar used in the loss."""
    kind = self.pen_kind
    if kind == 'fisher_split':
      J, _ = self.exact_jacobian(x)
      return ((J ** 2).sum(2) * w).sum(-1).mean(1).sum()
    if kind == 'gp_hutch':
      x = x.detach().requires_grad_(True)
      mean, _ = self.forward(x, use_propagation=False)
      eps = torch.randint(0, 2, mean[..., :self.ds].shape, device=x.device) * 2.0 - 1.0
      g, = torch.autograd.grad((mean[..., :self.ds] * eps).sum(), x, create_graph=True)
      pen = (g[..., :self.ds] ** 2).sum(-1).mean(1).sum()
      return pen
    if kind in ('fisher_full', 'fisher_full_w'):
      J, lv, Jl = self.exact_jacobian(x, with_logvar=True)
      per = (J ** 2).sum(2) * torch.exp(-lv) + 0.5 * (Jl ** 2).sum(2)   # [E, b, ds_out]
      if kind == 'fisher_full_w':
        per = per * w
      return per.sum(-1).mean(1).sum()
    J, lv = self.exact_jacobian(x)
    sq = (J ** 2).sum(2)                             # [E, b, ds_out]
    if kind == 'fisher_joint':
      return (sq * torch.exp(-lv)).sum(-1).mean(1).sum()
    if kind == 'gp_exact':
      return sq.sum(-1).mean(1).sum()
    if kind == 'fisher_exact':
      return (sq * torch.exp(-lv.detach())).sum(-1).mean(1).sum()
    if kind == 'fisher_exact_w':
      return (sq * torch.exp(-lv.detach()) * w).sum(-1).mean(1).sum()
    raise ValueError(kind)

  @torch.no_grad()
  def _monitors(self, x):
    J, lv = self.exact_jacobian(x)
    sq = (J ** 2).sum(2)
    gp = sq.sum(-1).mean().item()                    # per member, per point
    fi = (sq * torch.exp(-lv)).sum(-1).mean().item()
    return dict(gp=gp, fisher=fi, logvar_mean=lv.mean().item(),
                logvar_min=lv.min().item())

  # -------------------------------------------------------------------- loss
  def lam(self):
    """'updates': GPLD's lam0 / sqrt(1 + updates / c). 'data': the tabular shrinkage weight
    lam0 * c / (c + N), N = transitions in the training data and c the prior's strength in
    samples (NLL summed over data + an unweighted smoothness prior, divided by N)."""
    if self.pen_decay == 'data':
      return self.pen_lam0 * self.pen_c / (self.pen_c + self.pen_ndata)
    return self.pen_lam0 / math.sqrt(1.0 + self.n_updates / self.pen_c)

  def _nll_loss(self, model_in, target):
    if self.nll_beta == 0.0:
      return super()._nll_loss(model_in, target)
    if model_in.ndim == 2:
      model_in, target = model_in.unsqueeze(0), target.unsqueeze(0)
    mean, logvar = self.forward(model_in, use_propagation=False)
    if target.shape[0] != self.num_members:
      target = target.repeat(self.num_members, 1, 1)
    el = (mean - target) ** 2 * torch.exp(-logvar) + logvar
    el = el * torch.exp(logvar.detach() * self.nll_beta)
    nll = el.mean((1, 2)).sum()
    return nll + 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())

  def eval_score(self, model_in, target=None):
    if self.pen_kind in ('fisher_split', 'fisher_exact_w', 'fisher_full_w') and target is not None:
      target = target[..., :-self.ds]
    return super().eval_score(model_in, target)

  def loss(self, model_in, target=None):
    w = None
    if self.pen_kind in ('fisher_split', 'fisher_exact_w', 'fisher_full_w'):   # target = [y, w]
      target, w = target[..., :-self.ds], target[..., -self.ds:]
    nll, meta = super().loss(model_in, target)
    if not (self.training and torch.is_grad_enabled()):
      return nll, meta
    x = model_in if model_in.ndim == 3 else model_in.unsqueeze(0)
    nb = max(1, int(round(self.pen_frac * x.shape[1])))
    xp = x[:, :nb]
    if w is not None:
      w = (w if w.ndim == 3 else w.unsqueeze(0))[:, :nb].detach()
    total, pen_val = nll, float('nan')
    if self.pen_kind != 'none' and self.pen_lam0 > 0:
      pen = self._penalty(xp, w)
      total = nll + self.lam() * pen
      pen_val = pen.item() if self.n_updates % self.pen_log_every == 0 else pen_val
    if self.pen_log and self.n_updates % self.pen_log_every == 0:
      row = dict(update=self.n_updates, lam=self.lam(), nll=nll.item() / len(self),
                 pen=pen_val, **self._monitors(xp))
      new = not os.path.exists(self.pen_log)
      with open(self.pen_log, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
          w.writeheader()
        w.writerow(row)
    self.n_updates += 1
    return total, meta
