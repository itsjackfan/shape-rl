"""Check causal values and exact peer coverage with two-dimensional synthetic states."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from early_credit_measure import _digest
from early_credit_reader import problem_values


class CharacterTokenizer:
    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


class FakeEncoder:
    def extend(self, ids, cache):
        return tuple(cache or ()) + tuple(ids)

    def branch(self, cache, adapter="cue"):
        if adapter == "cue":
            return torch.ones(2)
        last = cache[-1]
        return torch.tensor([float(last == ord("a")), float(last == ord("b"))])


@pytest.fixture
def stats():
    return dict(xmu=np.zeros(2, np.float32), xsd=np.ones(2, np.float32),
                amu=np.zeros(2, np.float32), asd=np.ones(2, np.float32),
                params=np.array([np.log(3), 0., 0., 0., 0.]), unm_grade=0.25)


def record(peers=("aaaaaaaa", "bbbbbbbb")):
    prompt = [ord("p")]
    own = list(map(ord, "aaabbbb" + r"\boxed{1}"))
    siblings = {str(i): list(map(ord, prefix + rf"\boxed{{{i}}}"))
                for i, prefix in enumerate(peers, start=1)}
    siblings.update({str(i): [ord("p")] for i in range(3, 8)})
    return dict(prompt_id="synthetic", try_index=0, token_hash=_digest([prompt, own]),
                prompt_ids=prompt, token_ids=own, sibling_token_ids=siblings,
                saved_try_outcomes=[1, 1, 0, 0, 0, 0, 0, 0], own_outcome=1, gold="1", stops=[],
                prefixes=[dict(t=t, draws=[dict(outcome=1)]) for t in (0, 1, 3, 7)])


def values(row, stats, saved=None):
    return list(problem_values(row, CharacterTokenizer(), FakeEncoder(), stats, saved))


class PromptEncoder(FakeEncoder):
    def branch(self, cache, adapter="cue"):
        x = {"p": 0.1, "a": 1., "b": -1.}[chr(cache[-1])]
        return torch.tensor([x, 0.], dtype=torch.float32)


@pytest.mark.parametrize("extra, expected", [([], 17 / 32), ([np.log(2), 0.], 1 / 2)])
def test_empty_prefix_with_seven_answered_peers(stats, extra, expected):
    row = record()
    row["prefixes"] = [dict(t=0)]
    peers = [r"a\boxed{1}"] * 4 + [r"b\boxed{2}"] * 3
    row["sibling_token_ids"] = {str(i): list(map(ord, peer)) for i, peer in enumerate(peers, 1)}
    row["saved_try_outcomes"] = [1] + [1] * 4 + [0] * 3
    saved = dict(readout=torch.tensor([2., 0., 1., 0., 0., *extra], dtype=torch.float32))
    if not extra:
        saved["handle"] = dict(point_centre=stats["xmu"], reference_centre=stats["amu"], unseen=[np.log(2), 0.])

    # Zero centred cosine gives named weights 4 and 3. Absolute match gives unseen weight 1,
    # while the seven-coefficient readout uses centred mismatch 1 and gives unseen weight 2.
    [point] = problem_values(row, CharacterTokenizer(), PromptEncoder(), stats, saved)
    assert point[-1] == pytest.approx(expected)


def test_irregular_offsets_align_with_values_and_saved_readout(stats):
    row = record()
    observed = values(row, stats)
    assert [item[:4] for item in observed] == [
        ("synthetic", 0, row["token_hash"], t) for t in (0, 1, 3, 7)]
    # Centered similarities are +/-1; the three softmax weights are 3, 1/3, and 1.
    assert [item[4] for item in observed] == pytest.approx([5 / 12, 3 / 4, 3 / 4, 7 / 52])
    saved = dict(readout=torch.tensor([np.log(3), 0., 0., 0., np.log(2)]))
    # Cue states coincide: weights 1, 1, and 2 give (1 + 2 * 0.25) / 4.
    assert [item[4] for item in values(row, stats, saved)] == pytest.approx([3 / 8] * 4)


def test_query_future_answer_and_continuation_labels_do_not_leak(stats):
    row = record()
    changed = deepcopy(row)
    changed["token_ids"] = row["token_ids"][:7] + list(map(ord, "bbbb" + r"\boxed{2}"))
    changed["token_hash"] = _digest([changed["prompt_ids"], changed["token_ids"]])
    changed["own_outcome"] = changed["saved_try_outcomes"][0] = 0
    for point in changed["prefixes"]:
        point["draws"] = [dict(outcome=0)]
    baseline = [item[4] for item in values(row, stats)]
    assert [item[4] for item in values(changed, stats)] == pytest.approx(baseline)


@pytest.mark.parametrize("peers, missing_answer, expected", [
    (("aaa", "bbbbbbb"), False, [0, 1, 3]),
    (("aaa", "bbb"), False, [0, 1]),
    (("", ""), False, []),
    (("aaaaaaaa", "bbbbbbbb"), True, []),
])
def test_coverage_needs_two_answered_peers_and_one_strict_interior(stats, peers, missing_answer, expected):
    row = record(peers)
    if missing_answer:
        row["sibling_token_ids"]["2"] = list(map(ord, peers[1]))
    observed = values(row, stats)
    assert [item[3] for item in observed if np.isfinite(item[4])] == expected
    assert all(np.isnan(item[4]) for item in observed if item[3] not in expected)
