"""Unit tests for review items I01 and I03.
 (1) The monthly data loss equals the correct class-weighted cross-entropy -w*y*log(s) - (1-y)*log(1-s) in value and gradient.
 (2) The running (cumulative) log-sum-exp used by the corrected runner equals the log-sum-exp over all months, and
     its gradient reaches the current window only (earlier windows are detached constants).
Run: python test_loss_pooling.py"""
import math
import torch
import torch.nn.functional as F
from losses import data_loss_monthly

torch.manual_seed(0)
# ---- (1) monthly loss: value and gradient against the closed-form expression -------------------------------
u = torch.randn(6, 6, requires_grad=True)
y = (torch.rand(6, 6) > 0.7).float()
mask = torch.ones(6, 6, dtype=torch.bool)
w = 42.9
loss = data_loss_monthly(u, y, mask, pos_weight=w)
s = torch.sigmoid(u)
manual = (-(w * y * torch.log(s)) - (1 - y) * torch.log(1 - s)).mean()
assert torch.allclose(loss, manual, atol=1e-6), (float(loss), float(manual))
g_auto, = torch.autograd.grad(loss, u)
g_manual = ((w * y * (s - 1)) + (1 - y) * s) / y.numel()          # d/du of the closed form
assert torch.allclose(g_auto, g_manual, atol=1e-6)
# negative class: loss must INCREASE as s -> 1 (the wrongly signed printed formula would decrease without bound)
u_neg = torch.tensor([[8.0]], requires_grad=True)
l_hi = data_loss_monthly(u_neg, torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), pos_weight=w)
l_lo = data_loss_monthly(torch.tensor([[-8.0]]), torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), pos_weight=w)
assert l_hi > 5 * l_lo + 1.0
print(f"[1] monthly loss matches the closed form (value, gradient); y=0 loss at s~1 = {float(l_hi):.2f} >> at s~0 = {float(l_lo):.5f}")

# ---- (2) running log-sum-exp ----------------------------------------------------------------------------
TAU, T, win = 5.0, 53, 24
states = torch.rand(T, 4, 4, requires_grad=True)                     # stand-in for sigmoid outputs per month
full = (torch.logsumexp(TAU * states, 0) - math.log(T)) / TAU
acc = torch.zeros(4, 4); n_acc = 0
grad_reach = []
for a in range(0, T, win):
    seg = states[a:a + win]
    cur = torch.exp(TAU * seg).sum(0)
    pooled = (torch.log(acc + cur) - math.log(n_acc + len(seg))) / TAU
    g, = torch.autograd.grad(pooled.sum(), states, retain_graph=True)
    reach = (g.abs().sum((1, 2)) > 0).nonzero().flatten()
    assert reach.min() >= a and reach.max() < a + len(seg), "gradient must reach the current window only"
    grad_reach.append((a, int(reach.min()), int(reach.max())))
    acc = acc + cur.detach(); n_acc += len(seg)
assert torch.allclose(pooled, full, atol=1e-6)
print("[2] running pooled score at the end of the record equals the log-sum-exp over all", T, "months;",
      "gradient windows:", grad_reach)
# the illustrative value quoted by the reviewer: one score of 1 and 264 zeros
x = torch.zeros(265); x[0] = 1.0
print("    log-mean-exp(tau=5) of one 1 and 264 zeros = %.5f (a surrogate for the maximum, not a probability of occurrence)" % float((torch.logsumexp(TAU * x, 0) - math.log(265)) / TAU))
print("PASS")
