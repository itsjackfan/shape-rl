"""Check the logit for answers absent from the peers, the other tries of the same problem.
At zero gains the logits match the five-coefficient readout. The loss then gives a gradient to the gains alone
among the added parameters. Once a gain moves, the learned direction also receives a gradient. Reversing the
centred cue state reverses the extra unseen logit. The NumPy value using the saved parameters must equal the
softmax-weighted sum of mean grades by named answer and the shared grade for unseen answers.

Usage: python -m credit_studies.reader_checks.coverage_math_check

Dimensions: J tries, D hidden features.
"""
import numpy as np
import torch

from credit import evaluate
from credit.estimator import Readout, group_terms, std_refs

torch.manual_seed(0)
D, J = 32, 5
q = [1.7, -0.3, 2.4, -0.2, 2.2]
refs = std_refs(torch.randn(J, D), torch.zeros(D), torch.ones(D))
cats = torch.tensor([0, 0, 1, 2, 2])
states = torch.randn(J, D)
own = torch.arange(J)
mask = torch.ones(J, dtype=torch.bool)

plain, handled = Readout(q), Readout(q, width=D)
sc, cnt, tgt, u, cos = group_terms(states, own, mask, 512, refs, cats, torch.zeros(D), torch.ones(D),
                                   direction=handled.direction)
assert torch.allclose(plain.logits(sc, cnt, u), handled.logits(sc, cnt, u, unseen_cos=cos)), 'zero gains differ'

loss = torch.nn.functional.cross_entropy(handled.logits(sc, cnt, u, unseen_cos=cos), tgt)
loss.backward()
assert handled.unseen.grad.abs().sum() > 0 and handled.direction.grad.abs().sum() == 0, 'gradient order'

with torch.no_grad():
    handled.unseen.copy_(torch.tensor([0.8, -0.1]))
flipped = group_terms(-states, own, mask, 512, refs, cats, torch.zeros(D), torch.ones(D), direction=handled.direction)
base = Readout(q)
add = handled.logits(sc, cnt, u, unseen_cos=cos)[:, -1] - base.logits(sc, cnt, u)[:, -1]
add_flip = (
    handled.logits(flipped[0], flipped[1], flipped[3], unseen_cos=flipped[4])[:, -1]
    - base.logits(flipped[0], flipped[1], flipped[3])[:, -1]
)
assert torch.allclose(add, -add_flip, atol=1e-6), 'reversal'

handled.zero_grad()
terms = group_terms(states, own, mask, 512, refs, cats, torch.zeros(D), torch.ones(D), direction=handled.direction)
torch.nn.functional.cross_entropy(
    handled.logits(terms[0], terms[1], terms[3], unseen_cos=terms[4]), terms[2]
).backward()
assert handled.direction.grad.abs().sum() > 0, 'direction gradient once a gain moves'

saved = handled.handle()
restored = Readout(q, width=D)
restored.load_handle(saved)

# Exclude the query response from both the centring mean and the answer references.
x = (states[0] - states[1:].mean(0)).numpy()
anchors = refs[0][1:].numpy() + refs[1][1:].numpy() * 0
centered = anchors - anchors.mean(0)
grades = np.array([1., 0., 0., 1.])
v_np = evaluate._value(centered, x, cats[1:].numpy(), grades, 512, np.array(q), 0.037, saved)
cosine = float(x @ saved['direction'].numpy() / (np.linalg.norm(x) * np.linalg.norm(saved['direction'].numpy()) + 1e-9))
scores = [
    ((centered @ x) / (np.linalg.norm(centered, axis=1) * np.linalg.norm(x) + 1e-9))[cats[1:].numpy() == c].mean()
    for c in (0, 1, 2)
]
logits = Readout.numpy_logits(
    np.array(q), np.array(scores), np.array([1., 1., 2.]), np.log1p(2),
    (saved['unseen'].numpy(), cosine)
)
p = np.exp(logits - logits.max())
p /= p.sum()
assert abs(v_np - float(p[:-1] @ np.array([1., 0., 0.5]) + p[-1] * 0.037)) < 1e-9, 'numpy scorer'
assert abs(
    evaluate._value(centered, x, cats[1:].numpy(), grades, 512, np.array(q), 0.037, None)
    - evaluate._value(centered, x, cats[1:].numpy(), grades, 512, np.array(q), 0.037,
                      {'direction': saved['direction'], 'unseen': torch.zeros(2)})
) < 1e-12, 'zero gains in scorer'
print('coverage math check passed')
