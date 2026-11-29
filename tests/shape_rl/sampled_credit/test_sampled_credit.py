"""Test sampled credit, the change in estimated success probability between two positions in a response.
n counts tries (sampled responses), T tokens, P groups, and G tries per group."""
import torch
from shape_rl.sampled_credit import td_coefficients


def test_td_assigns_full_increment_to_each_token_and_own_reward_at_end():
    mask_nT = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]] * 4)
    values = [{2: .75, 4: .5, 5: .9}] * 3 + [{}]
    boxes = [(5, 6, "1")] * 4
    adv_nT, _, support_nT = td_coefficients(
        torch.tensor([1., -1., 0., -1.]), torch.tensor([.4999, .4999, 0., .4999]), mask_nT,
        boxes, values, torch.tensor([1., 0., 1., 0.]), torch.tensor([.5, .5, 1., .5]), 1.,
    )
    # The first value goes from .5 to .75 to .5, ending at reward 1. Dividing by .5 doubles each change.
    expected_nT = torch.tensor([
        [.5, .5, -.5, -.5, 1., 1., 0., 0.],
        [.5, .5, -.5, -.5, -1., -1., 0., 0.],
        [0.] * 8,
        [-1., -1., -1., -1., -1., -1., 0., 0.],
    ])
    torch.testing.assert_close(adv_nT, expected_nT)
    assert support_nT[0].tolist() == [False, False, True, True, False, False, False, False]
