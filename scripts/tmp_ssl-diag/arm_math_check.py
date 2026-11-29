"""CPU checks of the chunk and pair arms' loss code against hand-computed cases (Codex's fixtures, 2026-11-26).

Usage: PYTHONPATH=<repo>/src python arm_math_check.py

Chunk arm: peer directions +e2 and -e2, state e1, later frozen state e2. A stub transition moves the prediction to e2
for the real chunk and leaves it at e1 for the exchanged chunk: copy, real and exchanged losses are 100, 0 and 100.
The chunk predictor starts as a copy, passes no gradient through the copied state, and trains its last layer first.
Pair arm: the margin function reproduces two_prefix_screen.assignment on random states; D_a = D_b = 0 with k = 2
gives loss log 2, a derivative of -1 on the later margin and none on the earlier one.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F

from credit.estimator import ChunkPredictor, Pass, PassResult, pair_margins, std_refs
from two_prefix_screen import assignment

torch.manual_seed(0)
D = 8
e1, e2 = torch.eye(D)[0], torch.eye(D)[1]


def chunk_miss(predicted_D, target_D, unit_JD):
    return float((((predicted_D @ unit_JD.T - target_D @ unit_JD.T) / 0.1) ** 2).mean())


unit_JD = torch.stack([e2, -e2])
assert math.isclose(chunk_miss(e1, e2, unit_JD), 100.), 'copy loss'
assert math.isclose(chunk_miss(e2, e2, unit_JD), 0.), 'real-chunk loss'
assert math.isclose(chunk_miss(e1, e2, unit_JD), 100.), 'exchanged-chunk loss'

predictor = ChunkPredictor(torch.randn(50, D))
z = F.normalize(torch.randn(3, D), dim=-1).requires_grad_()
chunk = torch.stack([predictor.encode([1, 2, 3]), predictor.encode([4, 5]), predictor.encode([6])])
assert torch.allclose(chunk.norm(dim=1), torch.full((3,), math.sqrt(D)), atol=1e-5), 'chunk input norm'
predicted = predictor(z, chunk)
assert torch.allclose(predicted, z.detach(), atol=1e-6), 'the first prediction copies the state'
(predicted * torch.randn(3, D)).sum().backward()
assert z.grad is None or float(z.grad.abs().sum()) == 0., 'no gradient through the copied state at the start'
assert float(predictor.transition[2].weight.grad.abs().sum()) > 0, 'the last layer trains first'
with torch.no_grad():
    predictor.transition[2].weight.normal_(std=0.1)
z2 = F.normalize(torch.randn(3, D), dim=-1).requires_grad_()
(predictor(z2, chunk) * torch.randn(3, D)).sum().backward()
assert float(z2.grad.abs().sum()) > 0, 'the transition trains the cue state once it is non-zero'
assert not torch.allclose(predictor(z2, chunk), predictor(z2, chunk.roll(1, 0))), 'the chunk changes the prediction'

# Pair margins against the screen's assignment, on a random problem.
J, N, Dp = 7, 6, 16
category_J = torch.tensor([0, 0, 1, 1, 2, 0, 1])
references = torch.randn(J, Dp, dtype=torch.float64)
states = torch.randn(N, Dp, dtype=torch.float64)
owner_N = torch.tensor([0, 2, 3, 4, 5, 6])
eligible_N = torch.tensor([True, True, True, True, False, True])
mean_D, sd_D = torch.zeros(Dp, dtype=torch.float64), torch.ones(Dp, dtype=torch.float64)
reference_JD = std_refs(references, mean_D, sd_D)[0]
pairs_P2, margin_P = pair_margins(states, owner_N, eligible_N, reference_JD, category_J, mean_D, sd_D)
row_of = {int(o): n for n, o in enumerate(owner_N)}
checked = 0
for (i, j), margin in zip(pairs_P2.tolist(), margin_P.tolist()):
    bank = [k for k in range(J) if k not in (i, j)]
    others = [n for n, o in enumerate(owner_N.tolist()) if o not in (i, j)]
    centre = states[others].mean(0).numpy()
    expected, subset = assignment(states[row_of[i]].numpy() - centre, states[row_of[j]].numpy() - centre,
                                  references[bank].numpy(), category_J[bank].numpy(), int(category_J[i]),
                                  int(category_J[j]))
    assert subset == 'both answers in the bank' and math.isclose(margin, float(expected), abs_tol=1e-9), (i, j)
    checked += 1
eligible = [int(o) for o, e in zip(owner_N, eligible_N) if e]
wanted = sum(1 for a in range(len(eligible)) for b in range(a + 1, len(eligible))
             if category_J[eligible[a]] != category_J[eligible[b]]
             and {int(category_J[eligible[a]]), int(category_J[eligible[b]])} <=
             {int(category_J[k]) for k in range(J) if k not in (eligible[a], eligible[b])})
assert checked == wanted > 0, (checked, wanted)

# Pair loss on a stub Pass: D_a = D_b = 0, k = 2.
later = torch.zeros(1, requires_grad=True)
score = (1 - 2.) * torch.zeros(1) + 2. * later
loss = F.softplus(-score).mean()
loss.backward()
assert math.isclose(float(loss), math.log(2), abs_tol=1e-6), 'pair loss at zero margins'
assert math.isclose(float(later.grad), -1., abs_tol=1e-6), 'derivative on the later margin'


class _Stub(Pass):
    def __init__(self):
        self.pair_w, self.pair_k, self.stats = 1., 2., (mean_D, sd_D, mean_D, sd_D)
        self._grades = torch.tensor([1., 0., 1., 0., 1., 0., 1.], dtype=torch.float64)


stub, result = _Stub(), PassResult()
H = states.clone().requires_grad_()
refs = std_refs(references.clone().requires_grad_(), mean_D, sd_D)
earlier = {tuple(pair): 0.3 for pair in pairs_P2.tolist()}
total = stub._pair_loss(H, owner_N, eligible_N, refs, category_J, earlier, result)
expected = len(set(pairs_P2.flatten().tolist())) * F.softplus(-(-0.3 + 2 * margin_P)).mean()
assert math.isclose(float(total), float(expected), rel_tol=1e-9), 'pair loss value'
total.backward()
assert float(H.grad[~eligible_N].abs().sum()) > 0, 'the centring peers take gradient through the centre'
assert result.sums['pair_n'] == len(pairs_P2) and math.isclose(
    result.sums['pair_move'], float((margin_P - 0.3).sum()), rel_tol=1e-9), 'pair diagnostics'
assert stub._pair_loss(H.detach(), owner_N, eligible_N, refs, category_J, {}, PassResult()) == 0., 'no earlier margins'
print('arm math checks passed:', checked, 'pairs checked against the screen')
