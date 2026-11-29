import numpy as np
import pytest
import torch

from shape_rl import advantage, rewards

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def test_first_box():
    assert rewards.first_boxed("a \\boxed{} b \\boxed{7} c \\boxed{8}")[1] == "7"
    assert rewards.first_boxed("no box") is None and rewards.first_boxed("\\boxed{12") is None
    assert rewards.first_box_end_token(["x ", "\\boxed", "{3", "}", " tail"]) == 4
    assert rewards.FirstBoxCorrectness()([[{"content": "\\boxed{3} then \\boxed{4}"}], [{"content": "\\boxed{4}"}]], ["3", "3"]) == [1.0, 0.0]


def fake_encoder(path, D, cls):
    """An encoder whose readout always predicts `cls`."""
    net = advantage.mlp(3 * D, 8, 4)
    coef, b = torch.zeros(3, 4), torch.full((3,), -10.0)
    b[cls] = 10.0
    torch.save({"mu": torch.zeros(2 * D), "sd": torch.ones(2 * D), "net": net.state_dict(), "sc_mean": torch.zeros(4),
                "sc_scale": torch.ones(4), "coef": coef, "intercept": b}, path)


@pytest.mark.parametrize("sign_aware", [True, False])
def test_chunk_weight(tmp_path, sign_aware):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TINY)
    ids = tok("First step.\n\nSecond step here.\n\nThird.", add_special_tokens=False).input_ids
    T, D = len(ids) + 2, 16
    fake_encoder(tmp_path / "e.pt", D, cls=2)  # every paragraph positive
    est = advantage.ChunkWeight(str(tmp_path / "e.pt"), TINY, k=2.0, sign_aware=sign_aware)
    ids_bT = torch.tensor([ids + [0, 0], ids + [0, 0]])
    mask = torch.zeros(2, T, dtype=torch.long); mask[:, :len(ids)] = 1
    obs = est.observe(torch.randn(2, T, D), mask, ids_bT)
    U = est.paragraphs(ids)
    assert len(U) == 3 and (obs["cls"][:, :U[1][0]] == -1).all() and (obs["cls"][:, U[1][0]:len(ids)] == 2).all()
    rewards_N = torch.tensor([1.0, 0.0])  # one group of G = 2: row 0 above the mean, row 1 below
    adv = est(rewards_N, 2, slice(0, 2), obs)
    A = advantage.group_relative(rewards_N, 2)
    first, rest = slice(0, U[1][0]), slice(U[1][0], len(ids))
    torch.testing.assert_close(adv[:, first], A[:, None].expand(-1, U[1][0]))
    assert torch.allclose(adv[0, rest], A[0] * 2.0)  # positive paragraph, positive advantage: x k either way
    assert torch.allclose(adv[1, rest], A[1] * (0.5 if sign_aware else 2.0))  # negative advantage: 1/k when sign-aware


@pytest.mark.slow
@pytest.mark.parametrize("objective", ["grpo_fb", "chunk_weight"])
def test_train_smoke_first_box(cfg_factory, monkeypatch, tmp_path, objective):
    import datasets

    from shape_rl import train

    rows = {"prompt": [[{"role": "user", "content": f"{i}+1?\n\nThink."}] for i in range(4)], "answer": ["1"] * 4, "suite": ["math"] * 4}
    monkeypatch.setattr("shape_rl.data.load_train", lambda _: datasets.Dataset.from_dict(rows))
    fake_encoder(tmp_path / "e.pt", 16, cls=0)
    extra = [f"objective.estimator.encoder={tmp_path / 'e.pt'}"] if objective == "chunk_weight" else []
    cfg = cfg_factory(overrides=["model=tiny", f"objective={objective}", "train.max_steps=1", "train.per_device_train_batch_size=4",
                                 "train.gradient_accumulation_steps=1", "train.num_generations=2", "train.bf16=false",
                                 "train.gradient_checkpointing=false", "+train.use_cpu=true", *extra])
    trainer = train.run(cfg)
    assert trainer.state.global_step == 1 and trainer.mask_after_first_box
