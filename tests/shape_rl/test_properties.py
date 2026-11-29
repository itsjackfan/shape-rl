"""Check advantage estimates, reward centering, group selection and boxed-answer parsing on bounded inputs.

G responses, S steps per response, D hidden features, T token positions."""
import itertools

import pytest
import torch

from shape_rl.advantage import gae, group_relative, leader_labels, step_advantage
from shape_rl.rewards import last_boxed
from shape_rl.trainer import select_groups


def random_rows(n, T, seed):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(0, T + 1, (n,), generator=g)
    mask = (torch.arange(T)[None] < lengths[:, None]).long()  # Length zero represents an entirely padded response.
    return torch.rand(n, generator=g, dtype=torch.float64), torch.rand(n, T, generator=g, dtype=torch.float64), mask


@pytest.mark.parametrize("seed", range(5))
def test_gae_lam1_is_reward_minus_value(seed):
    """With lambda one, successive value differences telescope to terminal reward minus current value."""
    r, V, mask = random_rows(16, 12, seed)
    A = gae(r, V, mask, 1.0)
    torch.testing.assert_close(A, (r[:, None] - V) * mask, rtol=0, atol=1e-12)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95])
def test_gae_closed_form(lam):
    """At token t, sum lambda^k times delta[t+k] through the final token, whose delta is reward minus final value.
    At lambda zero only the current delta contributes."""
    r, V, mask = random_rows(16, 12, 7)
    A = gae(r, V, mask, lam)
    for i in range(len(r)):
        L = int(mask[i].sum())
        delta = [float(V[i, t + 1] - V[i, t]) for t in range(L - 1)] + ([float(r[i] - V[i, L - 1])] if L else [])
        ref = [sum(lam ** k * delta[t + k] for k in range(L - t)) for t in range(L)]
        torch.testing.assert_close(A[i, :L], torch.tensor(ref, dtype=torch.float64), rtol=0, atol=1e-12)
        assert (A[i, L:] == 0).all()


def all_similarity_patterns(n):
    """Yield all symmetric binary similarity matrices with a unit diagonal."""
    pairs = list(itertools.combinations(range(n), 2))
    for bits in itertools.product([0.0, 1.0], repeat=len(pairs)):
        sim = torch.eye(n)
        for (i, j), b in zip(pairs, bits):
            sim[i, j] = sim[j, i] = b
        yield sim


@pytest.mark.parametrize("n", range(1, 6))
def test_leader_labels_exhaustive(n):
    """Each item meets its leader's similarity threshold. Distinct leaders have similarity below the threshold."""
    for sim in all_similarity_patterns(n):
        lab = leader_labels(sim, 0.5).tolist()
        leaders = sorted(set(lab))
        assert all(lab[c] == c for c in leaders) and all(x >= 0 for x in lab)
        assert all(sim[lab[i], i] >= 0.5 for i in range(n))
        assert all(sim[a, b] < 0.5 for a, b in itertools.combinations(leaders, 2))
        assert all(lab[i] <= i for i in range(n))


def test_leader_labels_low_self_similarity():
    """A zero vector has zero self-similarity and can still start a cluster."""
    assert leader_labels(torch.zeros(3, 3), 0.5).tolist() == [0, 1, 2]


@pytest.mark.parametrize("seed", range(20))
def test_step_advantage_properties(seed):
    """Centering within clusters makes advantages sum to zero. Invalid steps and single-response clusters give zero."""
    g = torch.Generator().manual_seed(seed)
    G, S, D = 4, 3, 2
    z = torch.nn.functional.normalize(torch.randn(G, S, D, generator=g), dim=-1)
    ok = torch.rand(G, S, generator=g) > 0.3
    r = torch.randint(0, 2, (G,), generator=g).float()
    A, n_c, n_s = step_advantage(z, ok, r, 0.5)
    assert (A[~ok] == 0).all() and n_s <= n_c
    items = ok.nonzero()
    if len(items):
        zz = z[items[:, 0], items[:, 1]]
        lab = leader_labels(zz @ zz.T, 0.5)
        assert n_c == len(lab.unique())
        for c in lab.unique():
            m = lab == c
            a = A[items[m, 0], items[m, 1]]
            torch.testing.assert_close(a.sum(), torch.tensor(0.0), rtol=0, atol=1e-6)
            if items[m, 0].unique().numel() == 1:
                assert (a == 0).all()


def test_select_groups_exhaustive():
    """Fill one round with distinct groups, marked groups first. Preserve generation order within each subset."""
    cases = 0
    for n_groups in range(1, 5):
        for R in range(1, 4):
            for bits in itertools.product([False, True], repeat=n_groups * R):
                keep = [list(bits[r * n_groups:(r + 1) * n_groups]) for r in range(R)]
                pick = select_groups(keep)
                flags = [keep[r][g] for r, g in pick]
                n_kept = sum(bits)
                assert len(pick) == n_groups == len(set(pick))
                assert flags == sorted(flags, reverse=True) and sum(flags) == min(n_groups, n_kept)
                k = sum(flags)
                assert pick[:k] == sorted(pick[:k]) and pick[k:] == sorted(pick[k:])
                cases += 1
    assert cases == sum(2 ** (n * R) for n in range(1, 5) for R in range(1, 4))


@pytest.mark.parametrize("seed", range(5))
def test_group_relative_zero_mean(seed):
    r = torch.rand(24, generator=torch.Generator().manual_seed(seed))
    for scale in ("none", "group"):
        torch.testing.assert_close(group_relative(r, 4, scale).view(-1, 4).sum(1), torch.zeros(6), rtol=0, atol=1e-5)


TOK = ["\\boxed", "{", "}", "x", " ", "$", "."]


def boxed_spec(toks):
    """Read the final boxed command as a balanced brace group or a whitespace-delimited argument.
    For an unbraced argument, stop at whitespace or a dollar sign and strip trailing punctuation."""
    idx = [i for i, t in enumerate(toks) if t == "\\boxed"]
    if not idx:
        return None
    rest = toks[idx[-1] + 1:]
    if rest[:1] == ["x"]:
        return None
    k = next((i for i, t in enumerate(rest) if t != " "), len(rest))
    if rest[k:k + 1] == ["{"]:
        depth = 0
        for e in range(k, len(rest)):
            depth += {"{": 1, "}": -1}.get(rest[e], 0)
            if depth == 0:
                return "".join(rest[k + 1:e])
        return None
    if k == 0:
        return None
    arg = "".join(itertools.takewhile(lambda t: t not in (" ", "$"), rest[k:])).rstrip(".,;")
    return arg or None


def test_last_boxed_exhaustive():
    bad = [s for L in range(6) for toks in itertools.product(TOK, repeat=L)
           if last_boxed(s := "".join(toks)) != boxed_spec(list(toks))]
    assert not bad, bad[:5]
