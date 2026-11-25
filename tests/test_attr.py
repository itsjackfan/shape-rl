import datasets
import numpy as np
import pandas as pd
import pytest

from shape_rl import attr, rollout
from test_rollout import RAW, FakeEngine

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def test_loo_sets_cover():
    sets = attr.loo_sets(10, None, sizes=[3], step=1)
    assert len(sets) == 8
    assert sum(~attr.kept(10, s, w) for s, w in sets).tolist() == [1, 2, 3, 3, 3, 3, 3, 3, 2, 1]


def test_shapley_sets():
    sets = attr.shapley_sets(50, np.random.default_rng(0), sizes=[4, 16], max_windows=3, n_sets=100)
    assert len(sets) == 100
    for s, w in sets:
        assert 1 <= len(s) == len(w) <= 3 and all(0 <= a and a + b <= 50 for a, b in zip(s, w))


def test_cut_before_box():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    ids = tok("x = 2, so \\boxed{2} and \\boxed{3}", add_special_tokens=False).input_ids + [tok.eos_token_id]
    cut = tok.decode(attr.cut_before_box(tok, ids))
    assert "\\boxed{2}" in cut and "\\boxed{3}" not in cut and cut.rstrip().endswith("and")


@pytest.mark.slow
def test_attr_smoke(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    for scheme in ("loo", "shapley"):
        cfg = cfg_factory("attr", overrides=["model=tiny", f"attr={scheme}", f"ablation=abl-{scheme}", "attr.data=test-exp/abl",
                                             "attr.sets.sizes=[1]", "attr.batch_tokens=256", "attr.chunk_traces=1",
                                             *(["attr.sets.n_sets=5"] if scheme == "shapley" else [])])
        attr.run(cfg)
        out = attr.paths.run_dir(cfg) / "attr"
        df = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("s000_c*.parquet"))], ignore_index=True)
        ref = df[df.starts.map(len) == 0]
        assert len(ref) == df.trace_id.nunique() >= 1 and (out / "s000.done").exists()
        assert np.isfinite(df.b).all() and (df.b <= 0).all() and (df.ent_gold >= 0).all()
        want = ref.set_index("trace_id")["T"] + 1 if scheme == "loo" else 6
        assert (df.groupby("trace_id").size().sort_index() == (want.sort_index() if scheme == "loo" else want)).all()


def test_box_prefix():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    ids = tok("x = 2, so \\boxed{2} and \\boxed{3}", add_special_tokens=False).input_ids + [tok.eos_token_id]
    n = len(attr.cut_before_box(tok, ids))
    assert (tok.decode(ids[:n]) + attr.box_prefix(tok, ids, n)).endswith("and \\boxed{")


def assert_ints(prompts):
    assert all(type(t) is int for p in prompts for t in p)  # vLLM serializes requests and rejects numpy ints


@pytest.mark.slow
def test_attr_generative_smoke(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    eng = FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path))
    rollout.run(rcfg, engine=eng)
    cfg = cfg_factory("attr", overrides=["model=tiny", "ablation=abl-gen", "attr.data=test-exp/abl", "attr.sets.sizes=[1]",
                                         "attr.cue=null", "attr.generate.n=2", "attr.chunk_traces=1"])
    run = eng.run
    eng.run = lambda prompts, *a: (assert_ints(prompts), run(prompts, *a))
    attr.run(cfg, engine=eng)
    df = pd.concat([pd.read_parquet(f) for f in sorted((attr.paths.run_dir(cfg) / "attr").glob("s000_c*.parquet"))], ignore_index=True)
    assert np.isfinite(df.b).all() and df.p_correct.between(0, 1).all() and (df.starts.map(len) == 0).sum() == df.trace_id.nunique() >= 1
    assert (df[df.answer == "2"].p_correct == 0.5).all()  # FakeEngine alternates "so \boxed{2}" / "{3}": graded by its own last box
