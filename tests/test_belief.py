import datasets
import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import load_file

from shape_rl import belief, hidden, rollout
from test_rollout import RAW, FakeEngine

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"
CUE = "\n\nSo the final answer is \\boxed{"


def test_split_cue():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    for gold in ["\\frac{1}{2}", "7", "x^2 + 1"]:
        cue_ids, gold_ids = belief.split_cue(tok, CUE, gold)
        assert tok.decode(cue_ids + gold_ids) == CUE + gold + "}"
        assert tok.decode(gold_ids).endswith(gold + "}") and len(tok.decode(gold_ids)) <= len(gold) + 3  # one straddling token at most
        assert tok.decode(cue_ids).startswith(CUE[:-1])


def test_anchors_and_window():
    assert belief.anchors(10, 4).tolist() == [0, 4, 8, 9]
    assert belief.anchors(9, 4).tolist() == [0, 4, 8]
    assert belief.anchors(1, 4).tolist() == [0]
    assert belief.window(P=20, t=0, w=32) == (19, 19)  # t = 0: the prompt-only state
    assert belief.window(P=20, t=5, w=32) == (19, 24)  # never reaches into the prompt
    assert belief.window(P=20, t=50, w=32) == (38, 69)


@pytest.mark.slow
def test_answer_logprob_matches_manual():
    model = hidden.load_model(TINY, dtype=torch.float32)
    ids_BL = torch.randint(0, 100, (2, 10))
    mask_BL = torch.ones_like(ids_BL)
    mask_BL[1, 8:] = 0
    n_B = torch.tensor([3, 2])
    b_B, h_cue_BD = belief.answer_logprob(model, ids_BL, mask_BL, n_B)
    out = model(input_ids=ids_BL, attention_mask=mask_BL, output_hidden_states=True)
    lp = torch.log_softmax(out.logits.float(), -1)
    for b, (L, n) in enumerate([(10, 3), (8, 2)]):
        ref = sum(lp[b, p - 1, ids_BL[b, p]] for p in range(L - n, L))
        torch.testing.assert_close(b_B[b], ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(h_cue_BD[b], out.hidden_states[-1][b, L - n - 1], atol=1e-4, rtol=1e-4)


@pytest.mark.slow
def test_trace_pass_shapes():
    model = hidden.load_model(TINY, dtype=torch.float32, attn_implementation="eager")
    ids_BL = torch.randint(0, 100, (2, 12))
    mask_BL = torch.ones_like(ids_BL)
    mask_BL[1, 9:] = 0
    P_B = torch.tensor([3, 4])
    r = hidden.trace_pass(model, ids_BL, mask_BL, layers=[1, 2], prompt_len_B=P_B, recent=4)
    assert r["h"].shape == (2, 2, 12, 16) and r["h"].dtype == torch.bfloat16
    lp = torch.log_softmax(model(input_ids=ids_BL, attention_mask=mask_BL).logits.float(), -1)
    for b, L in enumerate([12, 9]):
        assert torch.isfinite(r["entropy"][b, :L]).all() and (r["entropy"][b, :L] >= 0).all()
        torch.testing.assert_close(r["logprob"][b, :L - 1], lp[b, torch.arange(L - 1), ids_BL[b, 1:L]], atol=1e-4, rtol=1e-4)
        assert torch.isnan(r["logprob"][b, L - 1])
    F = 1  # the tiny model has one full-attention layer
    for k in ("attn_entropy", "attn_prompt", "attn_recent", "attn_received"):
        assert r[k].shape == (2, 12, F) and torch.isfinite(r[k][0]).all()
    assert (r["attn_entropy"] >= -1e-6).all() and (r["attn_prompt"] <= 1 + 1e-6).all() and (r["attn_received"] >= 0).all()
    assert torch.allclose(r["attn_prompt"][0, :3, 0], torch.ones(3))  # queries inside the prompt attend only to the prompt


@pytest.mark.slow
def test_rollout_stage_a_only(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    cfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(cfg, engine=FakeEngine(AutoTokenizer.from_pretrained(cfg.model.path)))
    out = rollout.paths.run_dir(cfg) / "rollout"
    assert (out / "s000.prompts.parquet").exists() and (out / "s000.done").exists()
    assert not list(out.glob("s000_c*.parquet"))


@pytest.mark.slow
def test_belief_smoke(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    cfg = cfg_factory("belief", overrides=["model=tiny", "ablation=abl-belief", "belief.data=test-exp/abl", "belief.stride=2",
                                           "belief.layers=[1,2]", "belief.windows=[1,4]", "belief.batch_tokens=256",
                                           "belief.chunk_traces=3", "belief.greedy_tokens=4"])
    belief.run(cfg)
    out = belief.paths.run_dir(cfg) / "belief"
    files = sorted(out.glob("s000_c*.parquet"))
    assert len(files) >= 2
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    assert {"prompt_id", "trace_id", "split", "reward", "pass_rate", "t", "T", "finished", "b", "n_gold", "greedy_correct",
            "entropy", "logprob", "ent_w1", "ent_w4", "gold_in_prefix", "attn_entropy", "attn_prompt", "attn_recent", "attn_received",
            "states", "row"} <= set(df.columns)
    assert (df.pass_rate.between(0, 1, inclusive="neither")).all()  # mixed prompts only
    assert (df.groupby("trace_id").t.min() == 0).all() and (df.t < df["T"]).all()
    assert np.isfinite(df.b).all() and (df.b <= 0).all() and df.greedy_correct.isin([0, 1]).all()
    assert (df.groupby("trace_id")["T"].max() == df.groupby("trace_id")["t"].max() + 1).all()  # the last anchor is T - 1
    for f, rows in df.groupby("states"):
        st = load_file(out.parent / f)
        N, D = st["h_cue"].shape
        assert N == len(rows) == rows.row.max() + 1 and {"h1_w1", "h1_w4", "h2_w1", "h2_w4", "h_cue"} <= set(st)
        assert st["h2_w1"].shape == (N, D) and st["h2_w1"].dtype == torch.bfloat16


@pytest.mark.slow
def test_belief_shards_share_dir(cfg_factory, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))
    rcfg = cfg_factory("rollout", overrides=["model=tiny", "rollout.samples=4", "rollout.max_correct=0", "rollout.max_incorrect=0"])
    rollout.run(rcfg, engine=FakeEngine(AutoTokenizer.from_pretrained(rcfg.model.path)))
    common = ["model=tiny", "ablation=abl-belief", "belief.data=test-exp/abl", "belief.stride=2", "belief.layers=[1,2]", "belief.windows=[1]",
              "belief.batch_tokens=256", "belief.chunk_traces=8", "num_shards=2"]
    for shard in (0, 1):  # the second shard finds the dir the first one made
        belief.run(cfg_factory("belief", overrides=[*common, f"shard={shard}"]))
    out = belief.paths.run_dir(cfg_factory("belief", overrides=common)) / "belief"
    assert (out / "s000_c000.parquet").exists() and (out / "s001_c000.parquet").exists() and (out / "s001.done").exists()
    with pytest.raises(FileExistsError):  # a different config in the same ablation dir
        belief.run(cfg_factory("belief", overrides=[*common, "shard=0", "belief.stride=3"]))
