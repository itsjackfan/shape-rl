"""Dense first-cut credit preserves the ordinary response mean and shares root draws."""
from types import SimpleNamespace

import torch

from shape_rl.advantage import SampledFirstCut, group_relative
from shape_rl.sampled_credit import first_cut_coefficients


def test_first_cut_centers_over_actual_loss_tokens_and_leaves_no_cut_ordinary():
    mask = torch.ones(3, 512)
    mask[0, :128] = 0
    mask[0, 384:] = 0
    mask[1, 100:] = 0
    plain = torch.tensor([.75, -.75, 0.])
    actual = first_cut_coefficients(
        plain, torch.tensor([.9999, .9999, 0.]), mask,
        torch.tensor([.25, .25, 0.]), torch.tensor([.75, 0., 0.]),
        torch.tensor([1., 0., 0.]), torch.tensor([True, False, False]))
    expected = plain[:, None] * mask
    expected[0, 128:256] = .875
    expected[0, 256:384] = .625
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(1) / mask.sum(1), plain)


def test_first_cut_shares_root_and_skips_flat_and_absorbed_groups(monkeypatch):
    rewards = torch.tensor([0., 1., 0., 0., 0., 1.])
    plain = group_relative(rewards, 2)
    obs = dict(plain=plain, completion_mask=torch.ones(6, 512),
               boxes=[(512, 512, None)] * 4 + [(100, 110, 'a'), (200, 210, 'b')],
               completion_lengths=torch.tensor([512] * 6),
               sample_positions=[], completion_ids=torch.zeros(6, 512, dtype=torch.long),
               first_box_grader=SimpleNamespace(stops={9}, boundaries=lambda prefixes:
                   [(256, 256, None)] * 4 + [(100, 110, 'a'), (256, 256, None)]))
    obs['completion_ids'][5, 10] = 9

    def sample(obs, first, counts, seed):
        assert first == 0
        assert counts == [{0: 8, 256: 8}, {256: 8}, {}, {}, {}, {}]
        return [{0: [0.] * 6 + [1.] * 2, 256: [0., 1.] * 4},
                {256: [1.] * 8}, {}, {}, {}, {}], (3, 24, 100, 50, .1), 123.

    monkeypatch.setattr('shape_rl.branches.sample_point_values', sample)
    estimator = SampledFirstCut(71).eval()
    actual = estimator(rewards, 2, slice(0, 6), obs)
    torch.testing.assert_close(actual.sum(1) / 512, plain)
    torch.testing.assert_close(actual[2:], plain[2:, None].expand(4, 512))
    assert obs['sample_positions'] == [[256], [256], [], [], [], []]
    assert estimator.metrics['first_cut_roots'] == 1
    assert estimator.metrics['first_cut_children'] == 2
    assert estimator.metrics['branch_draws'] == 24
    assert estimator.flops == 123.


def test_first_cut_shares_root_across_rank_boundary(monkeypatch):
    rewards = torch.tensor([0., 1., 0., 1.])
    plain = group_relative(rewards, 4)[2:]
    obs = dict(plain=plain, completion_mask=torch.ones(2, 512),
               boxes=[(250, 270, 'partial'), (512, 512, None)],
               completion_ids=torch.zeros(2, 512, dtype=torch.long),
               first_box_grader=SimpleNamespace(stops={9}, boundaries=lambda prefixes:
                   [(256, 256, None)] * 2), completion_lengths=torch.tensor([512, 512]))

    def sample(obs, first, counts, seed):
        assert first == 2 and counts == [{256: 8}, {256: 8}]
        return [{256: [1.] * 8}, {256: [0.] * 8}], (2, 16, 100, 50, .1), 123.

    monkeypatch.setattr('shape_rl.branches.sample_point_values', sample)
    estimator = SampledFirstCut(71).eval()
    gathered = iter([torch.ones(4, dtype=torch.bool), torch.tensor([.25, 0., 0., 0.]),
                     torch.tensor([[2., 16., 100., 50., .1]]), torch.tensor([0.])])
    estimator.gather = lambda value: next(gathered)
    actual = estimator(rewards, 4, slice(2, 4), obs)
    # The first row's raw early-minus-late gap is (1 - .25) - (0 - 1).
    torch.testing.assert_close(actual[0, 0] - actual[0, 256],
                               1.75 / (rewards.std() + 1e-4))


def test_first_cut_config_uses_sampled_policy_identity(cfg_factory):
    from hydra.utils import instantiate
    from shape_rl.data import is_sampled_credit

    cfg = cfg_factory(overrides=['objective=sampled_first_cut'])
    assert is_sampled_credit(cfg)
    assert isinstance(instantiate(cfg.objective.estimator), SampledFirstCut)
