"""Check targets that mix a try's answer label with its later forecasts. With no later forecast, the target is the
one-hot answer. Otherwise the target is (one-hot answer + 2 * mean later forecast) / 3. By default the mean uses
up to five nearest later positions. The long-reach rule uses offsets of 1, 5, 10, 15 and 20 grid steps when all
requested points and each of the next five grid positions are stored before the answer. Otherwise it uses the
default mean.

Usage: python -m credit_studies.reader_checks.reach_check
"""
import torch
import torch.nn.functional as F

from credit.estimator import STEP, Pass


class Stub:
    has_stream = False


def run(reach, positions, early_until):
    """Return the first response's target and both responses' forecast probabilities at each token position."""
    ps = Pass(None, Stub(), None, 'adapted', None, None, None, None, beta=2., k=5, boundary='one', reach=reach)
    future, out = {}, {}
    torch.manual_seed(0)
    for t in sorted(positions, reverse=True):
        logits = F.log_softmax(torch.randn(2, 4), -1)
        mask = torch.tensor([t < early_until, True])
        target, _ = ps._targets(torch.tensor([0, 1]), torch.tensor([1, 2]), logits, future, t, mask)
        out[t] = (target[0], logits.exp())
    return out


positions = [k * STEP for k in range(1, 30)]
plain = run((), positions, 10 ** 9)
# The target weights the answer label once and the mean of up to five later forecasts twice.
for t in positions:
    later = [plain[u][1][0] for u in positions if u > t][:5]
    want = F.one_hot(torch.tensor(1), 4).float()
    if later:
        want = (want + 2 * torch.stack(later).mean(0)) / 3
    assert torch.allclose(plain[t][0], want), t
reach = run((1, 5, 10, 15, 20), positions, 10 ** 9)
for t in positions:
    offsets = [t + o * STEP for o in (1, 5, 10, 15, 20)]
    if all(u in positions for u in offsets):
        want = (
            F.one_hot(torch.tensor(1), 4).float()
            + 2 * torch.stack([reach[u][1][0] for u in offsets]).mean(0)
        ) / 3
    else:
        later = [reach[u][1][0] for u in positions if u > t][:5]
        want = (
            F.one_hot(torch.tensor(1), 4).float()
            if not later
            else (F.one_hot(torch.tensor(1), 4).float() + 2 * torch.stack(later).mean(0)) / 3
        )
    assert torch.allclose(reach[t][0], want), t
cut = run((1, 5, 10, 15, 20), positions, 20 * STEP)
t = 1 * STEP  # The longest offset crosses the first answer.
later = [cut[u][1][0] for u in positions if u > t][:5]
assert torch.allclose(cut[t][0], (F.one_hot(torch.tensor(1), 4).float() + 2 * torch.stack(later).mean(0)) / 3)
print('reach check passed')
