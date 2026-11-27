import datasets
import numpy as np
import pandas as pd
import pytest

from shape_rl import entropy, hidden, rollout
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


def test_by_distance_and_head_scores():
    import torch

    x_BQK = torch.tril(torch.rand(2, 6, 6))
    y_BQD = hidden.by_distance(x_BQK)
    for q in range(6):
        for d in range(q + 1):
            assert torch.equal(y_BQD[:, q, d], x_BQK[:, q, q - d])
    valid_BL = torch.ones(2, 6, dtype=torch.bool); valid_BL[1, 4:] = False
    pos = torch.arange(6)
    later_BQK = (pos[None, :, None] > pos[None, None, :]) & valid_BL[:, :, None]
    w_BHQK = torch.stack([x_BQK, 2 * x_BQK], 1)
    acc, mean, dist = hidden.head_scores(w_BHQK, later_BQK, valid_BL)
    assert acc.shape == mean.shape == dist.shape == (2, 6, 2)
    torch.testing.assert_close(acc[..., 1], 2 * acc[..., 0])
    torch.testing.assert_close(dist[..., 1], dist[..., 0])  # the distance baseline removes a head's scale
    b, k = 1, 1  # brute force: queries 2, 3 are later and valid
    base = {d: torch.stack([x_BQK[b, q, q - d] for q in range(d, 4)]).mean() for d in (1, 2)}
    torch.testing.assert_close(dist[b, k, 0], (x_BQK[b, 2, 1] / base[1] + x_BQK[b, 3, 1] / base[2]) / 2)


@pytest.mark.slow
def test_entropy_heads_smoke(cfg_factory, monkeypatch):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    cfg = cfg_factory("entropy", overrides=["model=tiny", "ablation=abl-heads", "entropy.data=test-exp/abl", "entropy.batch_tokens=256",
                                            "entropy.heads=true"])
    entropy.run(cfg)
    out = entropy.paths.run_dir(cfg)
    for f in sorted((out / "entropy").glob("s000_c*.parquet")):
        df, st = pd.read_parquet(f), load_file(out / "heads" / f"{f.stem}.safetensors")
        N = int((df.P + df["T"]).sum())
        assert {"acc", "mean", "dist"} <= set(st) and st["acc"].shape[0] == N and st["acc"].shape == st["dist"].shape
        assert (df.offset.values == np.r_[0, np.cumsum((df.P + df["T"]).values)[:-1]]).all()
        assert np.isfinite(st["dist"].float().numpy()).all() and (st["acc"].float().numpy() >= 0).all()


@pytest.mark.slow
def test_entropy_states_smoke(cfg_factory, monkeypatch):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    cfg = cfg_factory("entropy", overrides=["model=tiny", "ablation=abl-states", "entropy.data=test-exp/abl", "entropy.batch_tokens=256",
                                            "entropy.states=true"])
    entropy.run(cfg)
    out = entropy.paths.run_dir(cfg)
    for f in sorted((out / "entropy").glob("s000_c*.parquet")):
        df, st = pd.read_parquet(f), load_file(out / "states" / f"{f.stem}.safetensors")
        N = int(df["T"].sum())
        assert st["h"].shape == (N, 16) and st["q_attn"].shape == (N, 1, 3) and torch_finite(st)
        assert (df.s_offset.values == np.r_[0, np.cumsum(df["T"].values)[:-1]]).all()


def torch_finite(st):
    return all(v.float().isfinite().all() for v in st.values())


@pytest.mark.slow
def test_entropy_sparse_states_smoke(cfg_factory, monkeypatch):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    cfg = cfg_factory("entropy", overrides=["model=tiny", "ablation=abl-sparse", "entropy.data=test-exp/abl", "entropy.batch_tokens=256",
                                            "entropy.states=true", "entropy.state_sep=' '"])
    entropy.run(cfg)
    out = entropy.paths.run_dir(cfg)
    for f in sorted((out / "entropy").glob("s000_c*.parquet")):
        df, st = pd.read_parquet(f), load_file(out / "states" / f"{f.stem}.safetensors")
        n = df.s_pos.map(len)
        assert st["h"].shape[0] == n.sum() and (df.s_offset.values == np.r_[0, np.cumsum(n.values)[:-1]]).all()
        assert all(0 <= min(p) and max(p) < T for p, T in zip(df.s_pos, df["T"]))
