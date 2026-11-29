import datasets
import numpy as np
import pandas as pd
import pytest

from shape_rl import attr, rollout
from test_rollout import RAW, FakeEngine

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def test_loo_sets_cover():
    sets = attr.loo_sets(attr.token_units(None, range(10), 1), None, sizes=[3], step=1)
    assert len(sets) == 8
    assert sum(~attr.kept(10, s, w) for s, w in sets).tolist() == [1, 2, 3, 3, 3, 3, 3, 3, 2, 1]


def test_shapley_sets():
    sets = attr.shapley_sets(attr.token_units(None, range(50), 1), np.random.default_rng(0), sizes=[4, 16], max_windows=3, n_sets=100)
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


def test_closing_masks():
    from transformers import AutoTokenizer

    from shape_rl import belief

    tok = AutoTokenizer.from_pretrained(TINY)
    close = tok("}", add_special_tokens=False).input_ids[-1]
    m_BV = belief.closing_masks(tok, [close], len(tok) + 8)
    texts = belief.vocab_texts(tok)
    assert m_BV.shape == (1, len(tok) + 8) and m_BV[0, close] and not m_BV[0, len(tok):].any()
    assert all(texts[i].startswith("}") for i in m_BV[0].nonzero()[:, 0].tolist())
    for t in ("}$", "}."):
        ids = tok(t, add_special_tokens=False).input_ids
        assert len(ids) > 1 or m_BV[0, ids[0]]


@pytest.mark.slow
def test_gold_scores_closing():
    import torch

    from shape_rl import belief, hidden

    model = hidden.load_model(TINY, dtype=torch.float32)
    ids_BL = torch.randint(0, 100, (2, 10))
    mask_BL = torch.ones_like(ids_BL)
    n_B = torch.tensor([3, 2])
    lp_BP, _, _ = belief.gold_scores(model, ids_BL, mask_BL, n_B)
    V = model.lm_head.out_features
    only_BV = torch.zeros(2, V, dtype=torch.bool)
    only_BV[0, ids_BL[0, -1]] = only_BV[1, ids_BL[1, -1]] = True  # accepting only the target = the plain score
    torch.testing.assert_close(belief.gold_scores(model, ids_BL, mask_BL, n_B, only_BV)[0], lp_BP)
    lp_all_BP = belief.gold_scores(model, ids_BL, mask_BL, n_B, torch.ones(2, V, dtype=torch.bool))[0]
    torch.testing.assert_close(lp_all_BP[0, 2], torch.tensor(0.0), atol=1e-5, rtol=0)  # every token accepted: log 1
    torch.testing.assert_close(lp_all_BP[0, :2], lp_BP[0, :2])


@pytest.mark.slow
def test_rescore_smoke(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    from shape_rl import belief, rescore

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    attr.run(cfg_factory("attr", overrides=["model=tiny", "ablation=abl-attr", "attr.data=test-exp/abl", "attr.sets.sizes=[1]",
                                            "attr.batch_tokens=256", "attr.chunk_traces=1"]))
    belief.run(cfg_factory("belief", overrides=["model=tiny", "ablation=abl-belief", "belief.data=test-exp/abl", "belief.stride=2",
                                                "belief.layers=[1]", "belief.windows=[1]", "belief.batch_tokens=256"]))
    for kind in ("attr", "belief"):
        cfg = cfg_factory("rescore", overrides=[f"ablation=abl-rescore-{kind}", f"rescore.data=test-exp/abl-{kind}", "rescore.batch_tokens=256",
                                                "num_shards=2"])
        for shard in (0, 1):
            rescore.run(cfg.copy() if shard == 0 else cfg_factory("rescore", overrides=[f"ablation=abl-rescore-{kind}",
                        f"rescore.data=test-exp/abl-{kind}", "rescore.batch_tokens=256", "num_shards=2", "shard=1"]))
        src = sorted((rescore.paths.run_dir(cfg).parent / f"abl-{kind}" / kind).glob("s*_c*.parquet"))
        for f in src:
            old, new = pd.read_parquet(f), pd.read_parquet(rescore.paths.run_dir(cfg) / "rescore" / f.name)
            assert len(new) == len(old) and np.isfinite(new.b).all()
            # the source ran with the same gold_scores: the rebuilt prefixes reproduce it (bf16 noise from other batching)
            np.testing.assert_allclose(new.b, old.b, atol=1e-2)
            np.testing.assert_allclose(new.ent_gold, old.ent_gold, atol=1e-2)


def test_units():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    r = tok("Step 1: add.\n\nStep 2: so 3\nthen 4.\n\nDone", add_special_tokens=False).input_ids
    for sep, n in (("\n\n", 3), ("\n", 4)):
        U = attr.text_units(tok, r, sep)
        assert len(U) == n and U[0][0] == 0 and sum(w for _, w in U) == len(r)
        assert all(a + w == b for (a, w), (b, _) in zip(U, U[1:]))
        assert all(tok.decode(r[a:a + w]).endswith(sep) for a, w in U[:-1])
    assert attr.token_units(None, range(10), 4) == [(0, 4), (4, 4), (8, 2)]
    U = attr.text_units(tok, r, "\n\n")
    assert attr.loo_sets(U, None, sizes=[1], step=1) == [([a], [w]) for a, w in U]
    assert attr.span(U, 1, 2) == (U[1][0], U[1][1] + U[2][1])


def test_score_units(tmp_path):
    from safetensors.numpy import save_file

    d = tmp_path / "exp" / "src"
    (d / "entropy").mkdir(parents=True); (d / "heads").mkdir()
    ent = [np.array([0, 5, 0, 0, 9, 0, 0, 0], np.float32), np.zeros(8, np.float32)]
    pd.DataFrame({"trace_id": ["a", "b"], "entropy": ent, "P": [2, 2], "T": [8, 8], "offset": [0, 10]}).to_parquet(d / "entropy" / "s000_c000.parquet")
    att = np.linspace(0, 1, 20, dtype=np.float32)[:, None, None].repeat(2, 1).repeat(3, 2); att[2 + 3] = 7  # trace a, response token 3
    save_file({"dist": att.astype(np.float16)}, d / "heads" / "s000_c000.safetensors")
    U = attr.ScoreUnits(str(tmp_path), "exp/src", "entropy", "chunks", q=0.9)
    r = np.arange(6)  # response cut to 6 tokens
    assert U(None, r, "a") == [(0, 1), (1, 3), (4, 2)] and U(None, r, "b") == [(0, 6)]
    assert attr.ScoreUnits(str(tmp_path), "exp/src", "entropy", "tokens", q=0.9)(None, r, "a") == [(1, 1), (4, 1)]
    rnd = attr.ScoreUnits(str(tmp_path), "exp/src", "entropy", "random", q=0.9)(None, r, "a")
    assert len(rnd) == 2 and all(w == 1 and 0 <= s < 6 for s, w in rnd)
    assert attr.ScoreUnits(str(tmp_path), "exp/src", "attention", "tokens", q=0.9)(None, r, "a") == [(3, 1)]


def test_check_config_ignores_batch_tokens(cfg_factory, tmp_path):
    from shape_rl.rollout import check_config

    base = ["model=tiny", "attr.data=d"]
    check_config(tmp_path, cfg_factory("attr", overrides=base))
    check_config(tmp_path, cfg_factory("attr", overrides=[*base, "attr.batch_tokens=1024", "shard=2"]))
    with pytest.raises(FileExistsError):
        check_config(tmp_path, cfg_factory("attr", overrides=[*base, "attr.chunk_traces=2"]))


def test_prefix_sets():
    U = [(0, 3), (3, 2), (5, 4)]  # T = 9
    out = attr.prefix_sets(U, np.random.default_rng(0), n_chunks=3)
    assert out == [([0], [9]), ([3], [6]), ([5], [4])]  # through chunk -1, 0, 1; chunk 2 = the full response (reference)
    for st, sz in attr.prefix_sets(U, np.random.default_rng(1), n_chunks=1):
        assert st[0] + sz[0] == 9 and st[0] in (0, 3, 5)
