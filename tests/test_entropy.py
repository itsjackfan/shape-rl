import datasets
import numpy as np
import pandas as pd
import pytest

from shape_rl import entropy, rollout
from test_rollout import RAW, FakeEngine


@pytest.mark.slow
def test_entropy_smoke(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    cfg = cfg_factory("entropy", overrides=["model=tiny", "ablation=abl-ent", "entropy.data=test-exp/abl", "entropy.batch_tokens=256",
                                            "entropy.chunk_traces=2"])
    entropy.run(cfg)
    out = entropy.paths.run_dir(cfg) / "entropy"
    df = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("s000_c*.parquet"))], ignore_index=True)
    assert (out / "s000.done").exists() and df.reward.isin([0, 1]).all() and df.trace_id.is_unique
    for r in df.itertuples():
        assert len(r.entropy) == len(r.logprob) == len(r.ids) == r.T
        assert (r.entropy >= 0).all() and np.isfinite(r.logprob).all() and (r.logprob <= 0).all()
        assert (r.T_cut == -1) if r.reward == 0 else (0 <= r.T_cut < r.T)


@pytest.mark.slow
def test_entropy_attention_smoke(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    cfg = cfg_factory("entropy", overrides=["model=tiny", "ablation=abl-att", "entropy.data=test-exp/abl", "entropy.batch_tokens=256",
                                            "entropy.attention=true"])
    entropy.run(cfg)
    df = pd.concat([pd.read_parquet(f) for f in sorted((entropy.paths.run_dir(cfg) / "entropy").glob("s000_c*.parquet"))])
    for r in df.itertuples():
        a_TF, n_TF = np.stack(r.attn_received), np.stack(r.attn_received_norm)
        assert a_TF.shape == n_TF.shape == (r.T, 1) and np.isfinite(n_TF[:-1]).all() and (n_TF >= 0).all()
        assert (n_TF[:-1] >= a_TF[:-1] - 1e-6).all()  # each query sees >= 1 key
