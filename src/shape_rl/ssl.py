"""Fit and score predictors of the chance of a correct answer from a prefix, a sampled response cut at a token position.
Save predictions and fitted heads using success rates weighted by the number of finished continuations.

N branch rows, S slots, D hidden features, Z projected features, I labelled row-slot pairs, M draws per slot.
Slot 0 precedes the sampled token, and slot 1 + j follows candidate token j. The same predictor f supplies
V = f(slot 0) and Q_j = f(slot 1 + j). The predicted advantage for token j is Q_j - V.
Each slot's target is successes / finished draws. Slots without a finished draw supply no supervised target.

pred_seed*.npy holds float32 probabilities in branch-index and slot order. Hidden-state estimators also export
head_seed*.pt with the architecture, standardization and fitted weights for use during policy training.
metrics.json holds test scores by seed, their mean and population standard deviation, validation scores by seed
and their mean, and test-label noise ceilings with prompt-resampled intervals.
Usage: python -m shape_rl.ssl ablation=NAME ssl.data=DATASET [Hydra overrides]"""
import json
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch import nn

from shape_rl import contrastive, paths
from shape_rl.advantage import ClusterReadout, mlp
from shape_rl.ssl_metrics import ceiling, ceiling_ci, metrics, rate
from shape_rl.tracking import WandbLogger

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(d):
    """Return the branch index, states in index order, success and finish counts per slot, and individual outcome
    codes. States have shape (N, S, D) and dtype bfloat16. The counts have shape (N, S) and the codes (N, S, M)."""
    idx = pd.read_parquet(d / "index.parquet")
    h = None
    for f, g in idx.groupby("states", sort=False):
        st = load_file(d / f)
        x_NSD = torch.cat([st["h_v"][:, None], st["h_q"]], 1)[torch.as_tensor(g.row.values)]
        h = h if h is not None else torch.empty(len(idx), *x_NSD.shape[1:], dtype=torch.bfloat16)
        h[torch.as_tensor(g.index.values)] = x_NSD
    S = h.shape[1]
    o_NSM = np.concatenate([
        np.stack(idx.v_out.values)[:, None],
        np.stack(idx.q_out.values).reshape(len(idx), S - 1, -1)
    ], 1)
    return idx, h, (o_NSM == 1).sum(-1), (o_NSM >= 0).sum(-1), o_NSM


def scalar_feats(idx, S):
    """Pair the entropy of the distribution predicting the last token in each slot with that token's log probability."""
    lp = np.stack(idx.action_logprobs.values)
    ent = np.repeat(idx.entropy.values[:, None], S - 1, 1)
    return np.stack([np.concatenate([idx.entropy_prev.values[:, None], ent], 1),
                     np.concatenate([idx.logprob_prev.values[:, None], lp], 1)], -1)


def fit_head(x_tr, y_tr, w_tr, x_va, y_va, w_va, E, hidden):
    """Minimize binary cross-entropy weighted by finished continuation counts.
    Use validation loss for early stopping. If no head qualifies, predict the training base rate."""
    net = (nn.Linear(x_tr.shape[1], 1) if hidden == 0 else mlp(x_tr.shape[1], hidden, 1)).to(x_tr.device)
    with torch.no_grad():
        (net if hidden == 0 else net[-1]).bias.fill_(
            torch.logit(((y_tr * w_tr).sum() / w_tr.sum()).clamp(1e-3, 1 - 1e-3)).item()
        )
    opt = torch.optim.AdamW(net.parameters(), lr=E.lr, weight_decay=E.weight_decay)
    loss = lambda x, y, w: (F.binary_cross_entropy_with_logits(net(x)[:, 0], y, reduction="none") * w).sum() / w.sum()
    best, state, bad = float("inf"), None, 0
    start = {k: t.clone() for k, t in net.state_dict().items()}
    for _ in range(E.max_epochs):
        net.train()
        for b in torch.randperm(len(x_tr), device=x_tr.device).split(E.batch):
            opt.zero_grad()
            loss(x_tr[b], y_tr[b], w_tr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss(x_va, y_va, w_va).item()
        if v < best - 1e-5:
            best, state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        elif (bad := bad + 1) >= E.patience:
            break
    net.load_state_dict(state or start)
    if state is None:  # Without a usable validation score, a zero output weight predicts the training base rate.
        with torch.no_grad():
            (net if hidden == 0 else net[-1]).weight.zero_()
    return net.eval()


def kmeans(x, K, iters, seed):
    """Initialize centers from distinct training indices. Empty clusters keep their centers."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    c = x[torch.randperm(len(x), generator=gen)[:K].to(x.device)].clone()
    K = len(c)
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        c = torch.stack([x[a == k].mean(0) if (a == k).any() else c[k] for k in range(K)])
    return c




def batched(fn, X_NSD):
    """Apply fn to flattened states without gradients and restore the row and slot dimensions."""
    with torch.no_grad():
        return torch.cat([fn(x) for x in X_NSD.flatten(0, 1).split(65536)]).view(*X_NSD.shape[:2], -1)


def kmeans_readout(z_NSZ, y_NS, w_NS, tr, E, seed):
    """Fit centers to training states and estimate success in each cluster with one pseudo-observation at the
    training mean."""
    c = kmeans(z_NSZ[tr], E.clusters, E.kmeans_iters, seed)
    ro = ClusterReadout(c.shape[1], len(c)).to(DEV)
    ro.centers.copy_(c)
    a_tr = ro.assign(z_NSZ[tr])
    ro.num.index_add_(0, a_tr, y_NS[tr] * w_NS[tr])
    ro.den.index_add_(0, a_tr, w_NS[tr])
    ro.prior.copy_((y_NS[tr] * w_NS[tr]).sum() / w_NS[tr].sum())
    return ro


def head_spec(data, readout, g_net, E):
    """Package the normalization statistics, projection and output layer needed to reconstruct the estimator."""
    sd = {
        "mu": data["mu"].cpu(), "sd": data["sd"].cpu(),
        **{f"readout.{k}": v.cpu() for k, v in readout.state_dict().items()}
    }
    if g_net is not None:
        sd.update({f"proj.{k}": v.cpu() for k, v in g_net.state_dict().items()})
    return {"D": data["X"].shape[-1], "proj": OmegaConf.to_container(E.proj) if g_net is not None else None,
            "hidden": E.hidden if E.kind == "mlp" else 0, "clusters": len(readout.centers) if E.kind == "kmeans" else 0,
            "state_dict": sd}


def estimate(data, E, seed):
    """Return one success probability per row and slot, plus a reusable head for estimators that take hidden states."""
    torch.manual_seed(seed)
    if E.kind == "pass_rate":
        return np.repeat(data["idx"].pass_rate.values[:, None], data["X"].shape[1], 1), None
    X, g_net = data["scalar"] if E.kind == "scalar" else data["X"], None
    if E.kind in ("contrastive", "kmeans"):
        g_net = contrastive.fit_projection(data["X"], data, E, seed)
        X = batched(lambda x: F.normalize(g_net(x), dim=-1), data["X"])
    y, w, tr, va = data["y"], data["w"], data["tr"], data["va"]
    if E.kind == "kmeans":
        ro = kmeans_readout(X, y, w, tr, E, seed)
        return batched(ro.value, X)[..., 0].cpu().numpy(), head_spec(data, ro, g_net, E)
    net = fit_head(X[tr], y[tr], w[tr], X[va], y[va], w[va], E.head, E.hidden if E.kind == "mlp" else 0)
    p_NS = batched(lambda x: torch.sigmoid(net(x)[:, 0]), X)[..., 0].cpu().numpy()
    return p_NS, None if E.kind == "scalar" else head_spec(data, net, g_net, E)


def prepare(cfg):
    """Standardize features using training rows and select labelled slots by split. A slot needs a finished
    continuation."""
    idx, h_NSD, succ, fin, o = load(Path(cfg.output_root) / cfg.ssl.data)
    tr_rows, va_rows = (idx.split.values == s for s in ("train", "val"))
    h_tr = h_NSD[torch.as_tensor(tr_rows)].float().flatten(0, 1)
    mu, sd = h_tr.mean(0), h_tr.std(0) + 1e-4
    sc = scalar_feats(idx, h_NSD.shape[1])
    sc = (
        (sc - sc[tr_rows].reshape(-1, 2).mean(0))
        / sc[tr_rows].reshape(-1, 2).std(0)
    )
    item = lambda rows: torch.as_tensor(rows[:, None] & (fin > 0), device=DEV)
    R, trunc = rate(succ, fin), (o == -1).mean(-1)
    code = pd.factorize(idx.prompt_id)[0]
    data = {"idx": idx, "X": (h_NSD.to(DEV).float() - mu.to(DEV)) / sd.to(DEV), "mu": mu, "sd": sd,
            "y": torch.as_tensor(np.nan_to_num(R), dtype=torch.float32, device=DEV),
            "w": torch.as_tensor(fin, dtype=torch.float32, device=DEV), "tr": item(tr_rows), "va": item(va_rows),
            "o": o, "fin": fin, "rate": R, "scalar": torch.as_tensor(sc, dtype=torch.float32, device=DEV),
            "conf": np.c_[idx.t.values, idx.trace_len.values, idx.t.values / idx.trace_len.values, trunc[:, 0]],
            "trunc_q": trunc[:, 1:], "code": torch.as_tensor(code, device=DEV)}
    data.update(contrastive.train_data(idx, tr_rows, R, fin, code, cfg.estimator.get("buckets", 4), DEV))
    return data


def across_seeds(per_seed, fn):
    return {k: float(fn([m[k] for m in per_seed.values()])) for k in next(iter(per_seed.values()))}


def run(cfg):
    paths.guard(cfg)
    out = paths.job_dir(paths.run_dir(cfg))
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    data = prepare(cfg)
    test, val = ((data["idx"].split == s).values for s in ("test", "val"))
    res = {"ceiling": ceiling(data, test), "ceiling_ci95": ceiling_ci(data, test, cfg.ssl.ceiling_boot),
           "seeds": {}, "val_seeds": {}}
    for seed in cfg.ssl.seeds:
        t0 = time.time()
        p_NS, head = estimate(data, cfg.estimator, seed)
        res["seeds"][seed], res["val_seeds"][seed] = metrics(p_NS, data, test), metrics(p_NS, data, val)
        np.save(out / f"pred_seed{seed}.npy", p_NS.astype(np.float32))
        if head is not None:
            torch.save(head, out / f"head_seed{seed}.pt")
        print(f"[ssl] {cfg.ablation} seed {seed}: {res['seeds'][seed]} ({time.time() - t0:.0f}s)", flush=True)
    res.update(mean=across_seeds(res["seeds"], np.mean), std=across_seeds(res["seeds"], np.std),
               val_mean=across_seeds(res["val_seeds"], np.mean))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    logger = WandbLogger(cfg, out)
    ceil = {f"test/{'mc_ref' if k.startswith('mc_ref') else 'ceiling'}/{k.removeprefix('mc_ref_')}": v
            for k, v in res["ceiling"].items()}
    logger.log({**{f"test/{k}": v for k, v in res["mean"].items()}, **ceil, "test/step": 0, "test/flops": 0.0})
    logger.finish()
    return res


@hydra.main(config_path="../../configs", config_name="ssl", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
