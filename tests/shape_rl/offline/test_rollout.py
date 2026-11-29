"""Test continuation sampling, grading, and checkpoint recovery with a deterministic generation engine.
T counts token positions."""

import datasets
import numpy as np
import pandas as pd
import pytest

from shape_rl import rollout
from shape_rl.rewards import grade

RAW = {
    "openai/gsm8k": {"question": ["1+1?", "2+2?", "3-1?"], "answer": ["so #### 2", "so #### 4", "so #### 2"]},
    "DigitalLearningGmbH/MATH-lighteval": {"problem": ["x?", "y?"], "solution": ["thus $\\boxed{\\frac{1}{2}}$.", "no box here"]},
}


def test_grade():
    assert grade("so \\boxed{7}", True, "7") == 1
    assert grade("so \\boxed{8}", True, "7") == 0
    assert grade("the answer is 7", True, "7") == 0
    assert grade("so far 3 + 4 = 7", False, "7") == -1  # Truncation leaves correctness unknown.


def test_topk_entropy_zero_prob():
    assert np.isfinite(rollout.topk_entropy(np.array([0.0, -np.inf])))


def test_topk_entropy():
    assert rollout.topk_entropy(np.log(np.full(4, 0.25))) == pytest.approx(np.log(4))
    p = np.array([0.5, 0.25])  # The remaining mass forms a third outcome, giving probabilities (0.5, 0.25, 0.25).
    assert rollout.topk_entropy(np.log(p)) == pytest.approx(1.0397207708399179)


def test_branch_points():
    H_T = np.arange(100, dtype=float)
    ent, rnd = rollout.branch_points(H_T, np.random.default_rng(0), 8, 8, 0.8)
    assert len(ent) == 8 and len(rnd) == 8 and not set(ent) & set(rnd)
    assert ent.min() >= 79
    assert min(ent.min(), rnd.min()) >= 1 and max(ent.max(), rnd.max()) <= 98


def test_alternatives_and_select():
    top = {5: (-0.1, 1), 7: (-2.0, 2), 2: (-3.0, 3), 9: (-4.0, 4)}
    assert rollout.alternatives(top, a_t=5, excluded={7}, k=2) == [2, 9]
    assert rollout.select_traces([1, 0, -1, 1, 1, 0, 0], 2, 2) == [0, 3, 1, 5]


class FakeEngine:
    """Alternate boxed answers 2 and 3. Rank the sampled token first and offer fixed token IDs as alternatives."""

    def __init__(self, tok):
        self.resp = [tok(f"so \\boxed{{{a}}}", add_special_tokens=False).input_ids + [tok.eos_token_id] for a in (2, 3)]

    def run(self, prompts, n, max_tokens, temperature, keys, on_done, save):
        for k, m in zip(keys, max_tokens):
            if k is not None:
                on_done(k, [(self.resp[i % 2][:m], len(self.resp[i % 2]) <= m) for i in range(n)])
        save()

    def topk(self, seqs, k):
        def top(a):
            return {a: (-0.5, 1), **{100 + j: (-1.0 - 0.1 * j, j + 2) for j in range(k) if 100 + j != a}}
        return [[None] + [top(a) for a in s[1:]] for s in seqs]


@pytest.mark.slow
def test_rollout_smoke(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    cfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.M=2", "rollout.chunk_prompts=1"])
    rollout.run(cfg, engine=FakeEngine(AutoTokenizer.from_pretrained(cfg.model.path)))
    out = rollout.paths.run_dir(cfg) / "rollout"
    prompts = pd.read_parquet(out / "s000.prompts.parquet")
    # Four of the five input questions have a usable reference answer.
    assert len(prompts) == 4 and set(prompts.split) <= {"train", "val", "test"}
    rows = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("s000_c*[0-9].parquet"))])
    assert len(rows) and (out / "s000.done").exists()
    assert set(rows.kind) <= {"entropy", "random"} and (rows.pos == rows.prompt_len + rows.t).all()
    assert all(len(a) == 3 for a in rows.actions) and all(len(v) == 2 for v in rows.v_out) and all(len(q) == 6 for q in rows.q_out)
    assert set(np.concatenate(list(rows.v_out) + list(rows.q_out))) <= {-1, 0, 1}
    assert not list(out.glob("*.ckpt"))
    rollout.run(cfg, engine=None)  # Completed chunks need no generation engine.


def test_checkpoint_resume(tmp_path):
    ck = rollout.Checkpoint(tmp_path / "x.ckpt")
    ck.setdefault("C", {})[3] = [(1, 10)]
    ck.save()
    assert rollout.Checkpoint(tmp_path / "x.ckpt") == {"C": {3: [(1, 10)]}}
