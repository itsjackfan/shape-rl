"""CPU check of future cue-state prediction inside Pass._loss: targets come only from the same try's later stored
points within k positions; the first (latest) position adds no latent loss; gradient reaches the current cue states
and A, never the stored targets."""
import torch

from credit.estimator import LatentPredictor, Pass, PassResult, Readout, std_refs

torch.manual_seed(0)
D, J = 16, 3


class Stub:
    has_stream = False


ps = Pass(None, Stub(), None, 'adapted', torch.zeros(D), torch.ones(D), torch.zeros(D), torch.ones(D),
          beta=2., k=5, boundary='one', latent=LatentPredictor(D, 8), latent_w=0.5)
ro = Readout([1.7, -0.3, 2.4, -0.2, 2.2])
refs = std_refs(torch.randn(J, D), torch.zeros(D), torch.ones(D))
cats = torch.tensor([0, 1, 1])
own = torch.arange(J)
future, result = {}, PassResult()
ps._latent_future = {}
for step, t in enumerate([2048, 1792, 256]):  # reverse order, as training traverses positions
    H = torch.randn(J, D, requires_grad=True)
    mask = torch.tensor([True, True, step < 2])  # try 2 has no loss point at t = 256
    n_before = result.aux_n
    _, total = ps._loss(H, own, mask, t, refs, cats, ro, True, future, result)
    if step == 0:
        assert result.aux_n == 0, 'no later point exists at the latest position'
    if step == 1:
        assert result.aux_n - n_before == 3, 'each loss point at 1,792 has the stored point at 2,048'
    if step == 2:
        assert result.aux_n - n_before == 0, 'targets lie more than 5 positions (1,280 tokens) ahead'
    total.backward()
    assert H.grad is not None and H.grad.abs().sum() > 0
stored = [z for zs in ps._latent_future.values() for _, z in zs]
assert all(not z.requires_grad for z in stored), 'stored targets must be stop-gradient'
assert len(ps._latent_future[2]) == 2, 'a try contributes stored points only where it has a loss point'
print('latent math check passed; copy baseline', result.copy_sum / max(result.aux_n, 1), 'loss', result.aux_sum / max(result.aux_n, 1))
