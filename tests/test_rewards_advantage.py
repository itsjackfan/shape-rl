import pytest
import torch

from shape_rl.advantage import AdvantageEstimator, HiddenValue, ZeroAdvantage, group_relative
from shape_rl.rewards import Correctness, first_boxed, last_boxed

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def test_correctness_finished_only():
    reward = Correctness(TINY)
    eos = next(iter(reward.stops))
    completions = [[{"role": "assistant", "content": c}] for c in ["so \\boxed{\\frac{1}{2}}", "\\boxed{3}", "so \\boxed{\\frac{1}{2}}"]]
    ids = [[1, 2, eos], [1, eos], [1, 2, 3]]  # the third does not end with a stop id: truncated -> 0
    assert reward(completions, answer=["0.5", "4", "0.5"], completion_ids=ids) == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("text,expected", [("a \\boxed{x{y}} b", "x{y}"), ("\\boxed {5}", "5"), ("\\boxed 5. Note {x}", "5"),
                                           ("\\boxed 9$", "9"), ("\\boxed{1} then \\boxed{2}", "2"), ("\\boxedx {3}", None),
                                           ("\\boxed{open", None), ("none", None), ("\\boxed{}", "")])
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


@pytest.mark.parametrize("text,kept,arg", [("a \\boxed{x{y}} b", "a \\boxed{x{y}}", "x{y}"), ("\\boxed{1} then \\boxed{2}", "\\boxed{1}", "1"),
                                           ("\\boxedx {3} so \\boxed{4}", "\\boxedx {3} so \\boxed{4}", "4"), ("\\boxed{open", None, None),
                                           ("none", None, None), ("\\boxed{2}\n\n\\boxed{2}\n\nWait", "\\boxed{2}", "2"),
                                           ("x = \\boxed 5 done", "x = \\boxed 5", "5")])
def test_first_boxed(text, kept, arg):
    """first_boxed returns where the first complete box ends: text[:end] is the kept response, and one character less holds no box."""
    got = first_boxed(text)
    assert got == (None if kept is None else (len(kept), arg))
    if kept is not None:
        assert text[:got[0]] == kept and last_boxed(kept) == arg and first_boxed(kept[:-1]) is None


def test_group_relative_matches_trl_rule():
    """(r - group mean) / (group std + 1e-4): [1, 0, 0] -> std sqrt(1/3); a constant group -> 0."""
    a = group_relative(torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0]), 3)
    torch.testing.assert_close(a, torch.tensor([1.154501, -0.57725, -0.57725, 0.0, 0.0, 0.0]), rtol=0, atol=1e-5)


def test_zero_estimator_shapes():
    rewards_N = torch.rand(12)
    adv = ZeroAdvantage()(rewards_N, 4, slice(4, 8), {})
    assert isinstance(ZeroAdvantage(), AdvantageEstimator) and adv.shape == (4,) and (adv == 0).all()


def _obs(est, n=4, T=6, D=8):
    h, mask = torch.randn(n, T, D), torch.ones(n, T, dtype=torch.long)
    mask[0, 3:] = 0
    return est.observe(h, mask, torch.zeros(n, T, dtype=torch.long)), mask


def test_hidden_value_gae_matches_loop():
    est = HiddenValue(kind="mlp", hidden=4, train="all", lam=0.9, steps=2, tokens=3)
    obs, mask = _obs(est)
    V = obs["V"]
    r_all = torch.tensor([9.0, 9.0, 1.0, 0.0, 1.0, float("nan")])  # rows 2..5 are this process's
    A = est(r_all, 2, slice(2, 6), obs)
    r = r_all[2:]
    for i in range(3):
        L = int(mask[i].sum())
        ref, run = torch.zeros(L), 0.0
        for t in reversed(range(L)):
            run = ((r[i] if t == L - 1 else V[i, t + 1]) - V[i, t]) + 0.9 * run
            ref[t] = run
        assert torch.allclose(A[i, :L], ref, atol=1e-5) and (A[i, L:] == 0).all()
    assert (A[3] == 0).all()  # unscorable row: no advantage
    assert "fit_loss" in est.metrics and est.flops > 0
    state = est.extra_state()
    est2 = HiddenValue(kind="mlp", hidden=4, train="all", lam=0.9)
    est2.load_extra_state(state)
    est2.head.eval()
    x = torch.ones(2, 8)
    assert torch.allclose(est2.head(x), est.head(x))
