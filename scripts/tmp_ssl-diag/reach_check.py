"""CPU check of the longer-reach self-prediction targets: without reach they equal the comparator's (nearest five
later forecasts); with reach they average the forecasts at the wanted offsets only when those and the nearest five
lie before the first answer, else fall back."""
import torch
import torch.nn.functional as F

from credit.estimator import STEP, Pass


class Stub:
    has_stream = False


def run(reach, positions, early_until):
    """Traverse positions last to first for one try (row 0) and a peer (row 1); return the target at each position."""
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
# Comparator rule by hand: one-hot plus 2 x mean of the nearest five later forecasts, over 3.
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
        want = (F.one_hot(torch.tensor(1), 4).float() + 2 * torch.stack([reach[u][1][0] for u in offsets]).mean(0)) / 3
    else:
        later = [reach[u][1][0] for u in positions if u > t][:5]
        want = F.one_hot(torch.tensor(1), 4).float() if not later else (F.one_hot(torch.tensor(1), 4).float() + 2 * torch.stack(later).mean(0)) / 3
    assert torch.allclose(reach[t][0], want), t
# A first answer at position 20 x 256: offsets reaching it or beyond fall back to the nearest five.
cut = run((1, 5, 10, 15, 20), positions, 20 * STEP)
t = 1 * STEP  # its 20-step offset lands at 21 x 256, after the first answer
later = [cut[u][1][0] for u in positions if u > t][:5]
assert torch.allclose(cut[t][0], (F.one_hot(torch.tensor(1), 4).float() + 2 * torch.stack(later).mean(0)) / 3)
print('reach check passed')
