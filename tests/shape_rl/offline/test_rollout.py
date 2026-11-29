import datasets
import numpy as np
import pandas as pd
import pytest

from shape_rl import rollout

RAW = {
    "openai/gsm8k": {"question": ["1+1?", "2+2?", "3-1?"], "answer": ["so #### 2", "so #### 4", "so #### 2"]},
    "DigitalLearningGmbH/MATH-lighteval": {"problem": ["x?", "y?"], "solution": ["thus $\\boxed{\\frac{1}{2}}$.", "no box here"]},
}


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
