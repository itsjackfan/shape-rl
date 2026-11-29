"""Training diagnostics (shape_rl.diagnostics): known cases of the layer statistics and the optimizer statistics, and a
slow smoke that one real step logs them."""
import json

import datasets
import pytest
import torch
from torch import nn

from shape_rl.diagnostics import LayerStats, OptimStats, layer_group

ident = lambda t: t  # reduce_sum of a single process


class Block(nn.Module):
    """A decoder-layer stand-in: returns its input plus a write."""

    def __init__(self, D):
        super().__init__()
        self.lin = nn.Linear(D, D)

    def forward(self, hidden_states):
        return hidden_states + self.lin(hidden_states)


def test_layer_stats_known_cases():
    """Identical tokens: pair cosines 1, varying share 0; a write of -x: cosine with the residual -1; isotropic random
    tokens: pair cosines near 0, varying share near 1; norms are plain means."""
    D, n = 16, 400
    st = LayerStats(nn.ModuleList([Block(D) for _ in range(5)]), D, stride=4)
    assert st.track == [0, 4]
    x0 = torch.randn(D)
    st.update(0, x0.expand(n, D), -x0.expand(n, D))
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(n, D, generator=g), torch.randn(n, D, generator=g)
    st.update(4, x, w)
    out = st.finalize(ident, "cpu")
    assert out["res_cos/0"] == pytest.approx(1, abs=1e-5) and out["w_cos/0"] == pytest.approx(1, abs=1e-5)
    assert out["w_varshare/0"] == pytest.approx(0, abs=1e-5) and out["w_cos_res/0"] == pytest.approx(-1, abs=1e-5)
    assert out["res_norm/0"] == pytest.approx(float(x0.norm()), rel=1e-5)
    assert abs(out["res_cos/4"]) < 0.05 and abs(out["w_cos/4"]) < 0.05 and out["w_varshare/4"] > 0.95
    assert out["res_norm/4"] == pytest.approx(float(x.norm(dim=-1).mean()), rel=1e-5)
    assert 1 < out["res_erank/4"] <= D and out["res_erank/0"] == pytest.approx(1, abs=0.5)  # one direction + rounding
    assert st.finalize(ident, "cpu") == {}  # finalize resets


def test_layer_stats_hooks_use_completion_tokens_over_sub_batches():
    """attach(): only real completion tokens (mask, positions >= P) of each sub-batch count, rows in order."""
    D, P = 8, 3
    layers = nn.ModuleList([Block(D) for _ in range(2)])
    st = LayerStats(layers, D, stride=1)
    x = torch.randn(4, 7, D)
    mask = torch.ones(4, 7, dtype=torch.long)
    mask[1, 5:] = 0  # row 1: two padded completion positions
    handles = st.attach(mask, P)
    with torch.no_grad():
        for rows in (slice(0, 2), slice(2, 4)):  # two sub-batches, as TRL runs them
            layers[1](layers[0](x[rows]))
    for h in handles:
        h.remove()
    keep = mask[:, P:].bool()
    want = x[:, P:][keep].norm(dim=-1).mean()
    assert st.finalize(ident, "cpu")["res_norm/0"] == pytest.approx(float(want), rel=1e-5)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(5, 3)
        self.layers = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])
        self.norm = nn.LayerNorm(3)


def test_optim_stats_plain():
    """Group gradient norms, update sizes relative to the weights, and the cosine with the previous update."""
    net = Net()
    assert {layer_group(n) for n, _ in net.named_parameters()} == {"embed", "layer00", "layer01", "final_norm", "other"}
    st, lr = OptimStats(net), 0.1
    grads = {n: torch.randn_like(p) for n, p in net.named_parameters()}
    for sign, k in ((1, 0), (1, 1), (-1, 2)):
        for n, p in net.named_parameters():
            p.grad = sign * grads[n]
        st.before()
        with torch.no_grad():
            for p in net.parameters():
                p -= lr * p.grad
        out = st.after(ident, "cpu")
        g0 = torch.cat([net.layers[0].weight.grad.flatten(), net.layers[0].bias.grad.flatten()])
        w0 = torch.cat([net.layers[0].weight.flatten(), net.layers[0].bias.flatten()])
        assert out["grad_norm/layer00"] == pytest.approx(float(g0.norm()), rel=1e-5)
        assert out["update_rel/layer00"] == pytest.approx(float(lr * g0.norm() / w0.norm()), rel=1e-4)
        total = sum(out[f"grad_norm/{g}"] ** 2 for g in ("embed", "layer00", "layer01", "final_norm", "other"))
        assert out["grad_norm/total"] == pytest.approx(total ** 0.5, rel=1e-6)
        if k == 0:
            assert "grad_cos/layer00" not in out
        else:  # step 1: the same gradient as step 0, cosine 1; step 2: negated, -1 (bf16 copy of the last gradient)
            assert out["grad_cos/layer00"] == pytest.approx(1 if sign > 0 else -1, abs=1e-2)


def test_adv_profile_known_cases():
    """Per-token A rising along each response: pos0 < pos4; longer failed rows with more negative sums: negative length
    correlation; A that grows with log pi: positive covariance; a per-row advantage gives a flat profile."""
    from shape_rl.diagnostics import adv_profile

    T = 10
    mask = torch.zeros(6, T, dtype=torch.long)
    for i, L in enumerate((4, 6, 8, 5, 7, 10)):
        mask[i, :L] = 1
    A = torch.linspace(-1, 1, T).expand(6, T).clone()
    correct = torch.tensor([1, 1, 1, 0, 0, 0])
    A[3:] = -0.1
    logp = A.clone()
    out = adv_profile(A, mask, correct, logp)
    assert out["pos0"] < out["pos4"] and out["len_corr/failed"] < -0.99 and out["logp_cov"] > 0
    flat = adv_profile(torch.tensor([1.0, 1, 1, -1, -1, -1]), mask, correct)
    assert flat["pos0"] == pytest.approx(flat["pos4"], abs=0.35) and "logp_cov" not in flat


def test_sequence_weight_metrics():
    from shape_rl.trainer import sequence_weight_metrics, sequence_weight_rows

    out = {
        "importance_sampling_ratio": torch.tensor([[2.0], [0.0], [1.0], [0.0]]),
        "completion_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1]]),
        "tool_mask": torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]]),
    }
    assert sequence_weight_metrics(sequence_weight_rows(out)) == pytest.approx({
        "zero_share": 0.5, "ess_share": 0.45, "zero_len": 2, "kept_len": 2.5,
        "p10": 1.1, "p50": 1.5, "p90": 1.9,
    })


@pytest.mark.slow
def test_train_smoke_diag(cfg_factory, monkeypatch):
    """One real step of a hidden-state estimator with every diagnostic on logs them, and writes the samples."""
    from shape_rl import train

    rows = {"prompt": [[{"role": "user", "content": f"{i}+1?"}] for i in range(4)], "answer": ["1"] * 4, "suite": ["math"] * 4}
    monkeypatch.setattr("shape_rl.data.load_train", lambda _: datasets.Dataset.from_dict(rows))
    cfg = cfg_factory(overrides=["model=tiny", "objective=hvalue", "train.max_steps=1", "train.per_device_train_batch_size=4",
                                 "train.gradient_accumulation_steps=1", "train.num_generations=2", "train.bf16=false",
                                 "train.gradient_checkpointing=false", "objective.estimator.init=null",
                                 "+objective.estimator.kind=mlp", "+objective.estimator.hidden=8", "objective.estimator.train=all",
                                 "diag.repr_every=1", "diag.optim_every=1", "diag.samples_every=1", "diag.adv_every=1"])
    trainer = train.run(cfg)
    hist = {k: v for h in trainer.state.log_history for k, v in h.items()}
    assert hist["optim/grad_norm/total"] > 0 and hist["optim/update_rel/layer00"] > 0
    assert hist["repr/res_norm/0"] > 0 and 0 <= hist["repr/w_varshare/0"] <= 1 and "adv/pos0" in hist
    with open(f"{trainer.args.output_dir}/samples/step_00001.jsonl") as f:
        rows = [json.loads(x) for x in f]
    assert len(rows) == 4 and {"prompt", "completion", "advantage", "correctness"} <= set(rows[0])


def test_hidden_value_last_token_metrics():
    """At GAE lambda = 1 the advantage of a row's last real token is r - V there; adv_mean is the signed token mean."""
    from shape_rl.advantage import HiddenValue

    est = HiddenValue(kind="linear", train="none", lam=1.0).train(False)
    V = torch.tensor([[0.2, 0.4, 0.6, 0.0], [0.5, 0.5, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    est(torch.tensor([1.0, 0.0]), 2, slice(0, 2), {"V": V, "mask": mask})
    m = est.metrics
    assert m["Vlast_mean"] == pytest.approx((0.6 + 0.5) / 2) and m["adv_last_mean"] == pytest.approx(((1 - 0.6) + (0 - 0.5)) / 2)
    assert m["adv_mean"] == pytest.approx(((1 - 0.2) + (1 - 0.4) + (1 - 0.6) - 0.5 - 0.5) / 5)
