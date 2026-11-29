"""Test value estimates from hidden-state clusters, including how training updates success counts and restores them.

N examples, S positions per example, D hidden features, C clusters, Z projected features, T tokens."""
import datasets
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig

from shape_rl import contrastive, ssl, train
from shape_rl.advantage import ClusterReadout, HiddenCluster, HiddenKMeans, HiddenValue, ValueHead
from test_ssl import fake_dataset

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def cluster_head_file(path, D, C=3, Z=4, seed=0):
    """Save a head with unit-length cluster centers, known total counts and seeded fractional success counts."""
    g = torch.Generator().manual_seed(seed)
    head = ValueHead(D, {"hidden": 8, "dim": Z}, 0, C)
    ro = head.readout
    ro.centers.copy_(F.normalize(torch.randn(C, Z, generator=g), dim=-1))
    ro.den.copy_(torch.tensor([10.0, 20.0, 30.0][:C]))
    ro.num.copy_(ro.den * torch.rand(C, generator=g))
    ro.prior.fill_(0.5)
    torch.save({"D": D, "proj": {"hidden": 8, "dim": Z}, "hidden": 0, "clusters": C, "state_dict": head.state_dict()}, path)
    return path


def test_cluster_readout_value():
    """The nearest center predicts (success count + prior) / (total count + 1)."""
    ro = ClusterReadout(2, 2)
    ro.centers.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    ro.num.copy_(torch.tensor([3.0, 0.0]))
    ro.den.copy_(torch.tensor([4.0, 9.0]))
    ro.prior.fill_(0.5)
    z = torch.tensor([[[0.9, 0.1], [0.2, 0.8]]])
    torch.testing.assert_close(ro.value(z), torch.tensor([[3.5 / 5, 0.5 / 10]]))
    torch.testing.assert_close(torch.sigmoid(ro(z)[..., 0]), ro.value(z))


def test_c3_head_reproduces_offline_predictions(cfg_factory):
    cfg = cfg_factory("ssl", overrides=["estimator=c3", "ssl.data=data/fake", "ssl.seeds=[0]", "estimator.proj.steps=20",
                                        "estimator.proj.batch=32", "estimator.clusters=8"])
    fake_dataset(ssl.Path(cfg.output_root) / "data/fake")
    ssl.run(cfg)
    out = ssl.paths.run_dir(cfg)
    head = ValueHead.load(out / "head_seed0.pt").eval()
    _, h_NSD, *_ = ssl.load(ssl.Path(cfg.output_root) / "data/fake")
    with torch.no_grad():
        p = torch.sigmoid(head(h_NSD))
    np.testing.assert_allclose(p.numpy(), np.load(out / "pred_seed0.npy"), atol=2e-6)
    assert len(head.readout.centers) == 8 and head.readout.den.sum() > 0


def test_hidden_kmeans_online_update(tmp_path):
    """Rescale the initial counts to total n/(1 - decay) for n scored responses, then decay the counts each batch.
    Each scored response adds a weight of one, divided equally among its sampled states."""
    est = HiddenKMeans(cluster_head_file(tmp_path / "h.pt", D=8), decay=0.5, lam=1.0, tokens=4)
    n, T = 4, 6
    h, mask = torch.randn(n, T, 8), torch.ones(n, T, dtype=torch.long)
    mask[0, 3:] = 0
    obs = est.observe(h, mask, torch.zeros(n, T, dtype=torch.long))
    ro = est.head.readout
    num0, den0 = ro.num.sum(), ro.den.sum()
    r = torch.tensor([1.0, 0.0, 1.0, float("nan")])
    A = est(r, 2, slice(0, 4), obs)
    assert A.shape == (n, T) and (A[3] == 0).all()
    torch.testing.assert_close(A[:3], (r[:3, None] - obs["V"][:3]) * mask[:3])
    k = 3 / (1 - 0.5) / den0  # The batch has three scored responses.
    torch.testing.assert_close(ro.den.sum(), den0 * k * 0.5 + 3)
    torch.testing.assert_close(ro.num.sum(), num0 * k * 0.5 + 2)  # Two of the three succeed.
    assert bool(ro.rescaled) and est.flops > 0 and est.metrics["batch_rollouts"] == 3.0
    m = est.metrics
    assert 1 <= m["eff_clusters"] <= m["clusters_hit"] <= 3 and 0 <= m["cal_err"] <= 1 and m["value_drift"] >= 0
    assert {"v_outcome_corr", "v_outcome_corr_within", "adv_std"} <= set(m) and m["adv_std"] > 0
    num1, den1 = ro.num.sum(), ro.den.sum()
    est(r, 2, slice(0, 4), obs)
    torch.testing.assert_close(ro.den.sum(), den1 * 0.5 + 3)
    torch.testing.assert_close(ro.num.sum(), num1 * 0.5 + 2)
    est.train(True)  # Cluster assignments must remain deterministic in training mode.
    den1 = ro.den.clone()
    est(r, 2, slice(0, 4), obs)
    ok = obs["fit_ok"] & ~torch.isnan(r)[:, None]
    with torch.no_grad():
        a = ro.assign(est.head.eval().features(obs["h_fit"][ok]))
    w = ok.sum(1, keepdim=True).float().reciprocal().expand_as(ok)[ok]
    torch.testing.assert_close(ro.den, den1 * 0.5 + torch.zeros(3).index_add_(0, a, w))
    est2 = HiddenKMeans(cluster_head_file(tmp_path / "h2.pt", D=8, seed=1), decay=0.5)
    est2.load_extra_state(est.extra_state())
    for name in ("num", "den", "centers", "rescaled"):
        torch.testing.assert_close(getattr(est2.head.readout, name), getattr(ro, name))


def test_hidden_value_fixed_projection_without_dropout(tmp_path):
    """Fitting the readout keeps the projection in evaluation mode so dropout cannot change its features."""
    head = ValueHead(8, {"hidden": 8, "dim": 4}, 0)
    torch.save({"D": 8, "proj": {"hidden": 8, "dim": 4}, "hidden": 0, "state_dict": head.state_dict()}, tmp_path / "h.pt")
    est = HiddenValue(init=tmp_path / "h.pt", train="readout", steps=2, tokens=3)
    modes = []
    est.head.proj.register_forward_hook(lambda m, i, o: modes.append(m.training))
    h, mask = torch.randn(4, 6, 8), torch.ones(4, 6, dtype=torch.long)
    obs = est.observe(h, mask, torch.zeros(4, 6, dtype=torch.long))
    x = torch.randn(3, 8)
    est.head.eval()
    with torch.no_grad():
        proj0, pred0 = est.head.proj(x).clone(), est.head(x).clone()
    est.train(True)
    est(torch.tensor([1.0, 0.0, 1.0, 0.0]), 2, slice(0, 4), obs)
    est.head.eval()
    with torch.no_grad():
        proj1, pred1 = est.head.proj(x), est.head(x)
    assert not any(modes)
    assert torch.equal(proj0, proj1) and not torch.allclose(pred0, pred1)


def test_corr_and_calibration_error(tmp_path):
    """Three successes in three responses give a success rate of one. A forecast of 0.5 has absolute error 0.5.
    Correlation is undefined when either input is constant."""
    from shape_rl.advantage import corr
    assert corr(torch.ones(5), torch.arange(5.0)) != corr(torch.ones(5), torch.arange(5.0))
    torch.testing.assert_close(torch.tensor(corr(torch.arange(5.0), 2 * torch.arange(5.0))), torch.tensor(1.0))
    path = cluster_head_file(tmp_path / "h.pt", D=8, C=1)
    spec = torch.load(path)
    spec["state_dict"]["readout.num"], spec["state_dict"]["readout.den"] = torch.tensor([4.5]), torch.tensor([9.0])
    torch.save(spec, path)  # Smoothing gives (4.5 + 0.5) / (9 + 1) = 0.5.
    est = HiddenKMeans(path, decay=0.5, tokens=2)
    obs = est.observe(torch.randn(3, 4, 8), torch.ones(3, 4, dtype=torch.long), torch.zeros(3, 4, dtype=torch.long))
    est(torch.ones(3), 3, slice(0, 3), obs)
    assert est.metrics["cal_err"] == pytest.approx(0.5) and est.metrics["eff_clusters"] == pytest.approx(1.0)


def test_kmeans_more_clusters_than_items():
    assert ssl.kmeans(torch.randn(5, 3), 64, 3, 0).shape == (5, 3)


def test_fit_head_without_val_gain():
    """Without validation examples the selected head predicts the mean training target."""
    E = ssl.OmegaConf.create({"lr": 1e-3, "weight_decay": 0.0, "batch": 8, "max_epochs": 3, "patience": 1})
    x, y, w = torch.randn(16, 4), torch.rand(16), torch.ones(16)
    for hidden in (0, 4):
        net = ssl.fit_head(x, y, w, x[:0], y[:0], w[:0], E, hidden)
        with torch.no_grad():
            torch.testing.assert_close(torch.sigmoid(net(x)[:, 0]), y.mean().expand(16))


def test_loss_pairs_fewer_rows_than_batch():
    E = ssl.OmegaConf.create({"proj": {"batch": 8, "tau": 0.1}, "delta": 0.25})
    data = {"pair_rows": np.arange(3), "Q": torch.rand(5, 3), "Qok": torch.ones(5, 3, dtype=torch.bool),
            "code": torch.tensor([0, 0, 1, 1, 2])}
    loss = contrastive.loss_pairs(lambda x: F.normalize(x, dim=-1), torch.randn(5, 4, 6), data, np.random.default_rng(0), E)
    assert torch.isfinite(loss)


def test_hidden_cluster_unscorable_row_joins_no_cluster():
    """All scored responses have identical states, so their cluster mean reward is 2/3. For reward r the advantage is
    (r - 2/3) / (sqrt(1/3) + 1e-4) + (r - 2/3), the sum of group and cluster advantages."""
    est = HiddenCluster(TINY, tau=0.5)

    def adv(r):
        n = len(r)
        obs = est.observe(torch.ones(n, 5, 8), torch.ones(n, 5, dtype=torch.long), torch.zeros(n, 5, dtype=torch.long))
        return est(r, n, slice(0, n), obs)
    A = adv(torch.tensor([1.0, 1.0, 0.0, float("nan")]))
    torch.testing.assert_close(A[:3, 0], torch.tensor([0.910584, 0.910584, -1.821167]), atol=1e-5, rtol=0)
    torch.testing.assert_close(A[:3], adv(torch.tensor([1.0, 1.0, 0.0])), atol=1e-6, rtol=0)
    assert (A[3] == 0).all()


@pytest.mark.slow
def test_train_smoke_hkmeans(cfg_factory, monkeypatch, tmp_path):
    rows = {"prompt": [[{"role": "user", "content": f"{i}+1?"}] for i in range(4)], "answer": ["1"] * 4, "suite": ["math"] * 4}
    monkeypatch.setattr("shape_rl.data.load_train", lambda _: datasets.Dataset.from_dict(rows))
    D = AutoConfig.from_pretrained(TINY).get_text_config().hidden_size
    init = cluster_head_file(tmp_path / "head.pt", D)
    cfg = cfg_factory(overrides=["model=tiny", "objective=hkmeans", f"objective.estimator.init={init}", "train.max_steps=1",
                                 "train.per_device_train_batch_size=4", "train.gradient_accumulation_steps=1",
                                 "train.num_generations=2", "train.bf16=false", "train.gradient_checkpointing=false"])
    trainer = train.run(cfg)
    assert trainer.state.global_step == 1 and trainer.flops_total > 0
    assert bool(trainer.estimator.head.readout.rescaled)
