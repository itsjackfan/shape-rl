"""Self-predictive representations on ordinary states. Train an encoder so that, from the state of a try at one
position and the text the try writes next, it predicts a slowly updated projection of the try's later states.

A try is one sampled response. At prefix length t, the state at --layer has read response tokens [0, t).
In the equations below, h_t is this state after standardizing each coordinate. Both encoders use that scale.

  z = f(h_t)                                f: two-layer network, 2,560 -> 1,024 -> 256
  chunk k                                   response tokens [t + (k - 1) DELTA, t + k DELTA)
  e(chunk)                                  a linear map of the mean of the model's input embeddings of the chunk's
                                            tokens (no extra forward pass; word order is lost)
  z_k = z_{k-1} + T([z_{k-1}, e(chunk k)])  with z_0 = z
  y_k = pbar(fbar(h_{t + k DELTA}))         the target. fbar and pbar are copies of f and of the projection p that move
                                            1% of the way toward the trained weights after each step; no gradient
  loss per start = -(1/K) sum_{k=1..K} cos(q(p(z_k)), y_k)

DELTA = 64 and K = 4. Keep an unflagged start at a multiple of 64 when all five states exist and t + 256 <= T1.
T1 is the start of the first detected nonempty box, or the retained response length if the scan finds none.
Training averages the loss over sampled training starts. No grade enters the loss.

Run the probes separately with the same cache, checkpoint, layer and step limit. Both use the final slow copies as
fixed targets. The state probe starts from the frozen encoder output. The chunk-only probe starts from one learned
vector. Each stops independently. Similar checking losses mean the frozen starting state provided little additional
predictive benefit in this comparison.

At sampled checking starts, measure the spread of f(h) and pbar(fbar(h)) by effective rank, mean coordinate standard
deviation and mean cosine of random pairs. The chunk-only predictor bypasses f(h). The check omits its learned vector.

Usage: python -m credit_studies.spr.cat_spr CACHE OUT --seed S [--layer 16]                                 (main run)
       python -m credit_studies.spr.cat_spr CACHE OUT --seed S --targets OUT/model_spr{S}.pt [--chunk-only]  (probes)
The main run writes OUT/model_spr{S}.pt (the final f in the format of cat_train.Forecast, the standardization,
kind = 'spr' and the final slow copies) and OUT/train_spr{S}.json. The probes write
OUT/train_spr_probe_state{S}.json and OUT/train_spr_probe_chunk{S}.json.
"""
import argparse
import copy
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from credit_studies.spr.anscat_common import LAYERS, MODEL, load_tries
from credit_studies.spr.cat_train import Forecast

DELTA, K = 64, 4


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"), ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0), ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--chunk-only", action="store_true"), ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--n-shards", type=int, default=16)
    args = ap.parse_args()

    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    probe = args.targets is not None
    assert probe or not args.chunk_only, "--chunk-only is a probe: it needs --targets"
    tag = (f"spr_probe_{'chunk' if args.chunk_only else 'state'}{args.seed}") if probe else f"spr{args.seed}"
    log = lambda *a: print(f"[{tag}]", *a, flush=True)
    torch.manual_seed(args.seed), np.random.seed(args.seed)
    t0, li, dev = time.time(), LAYERS.index(args.layer), "cuda"

    cache = Path(args.cache)
    _n_meta = len(glob.glob(str(Path(args.cache) / "meta_*.parquet")))
    _n_done = len(glob.glob(str(Path(args.cache) / "done_*")))
    assert _n_meta == _n_done == args.n_shards, (
        f"cache incomplete: {_n_done} of {_n_meta} shards done ({args.n_shards} expected)"
    )
    flags = cache.parent / "flags.parquet"
    bad = set(zip(*pd.read_parquet(flags)[["prompt_id", "g"]].values.T)) if flags.exists() else set()

    H, starts, toks = [], [], []  # Start rows hold the split, state indices and absolute token offset.
    nrow, ntok = 0, 0
    for mf in sorted(glob.glob(str(cache / "meta_*.parquet"))):
        s = Path(mf).stem.split("_")[1]
        if not (cache / f"done_{s}").exists():
            continue
        m, ix = pd.read_parquet(mf), pd.read_parquet(cache / f"index_{s}.parquet")
        st = np.load(cache / f"states_{s}.npy", mmap_mode="r")
        keep = (ix.t.values % DELTA == 0) & np.isin(m.split.values[ix["try"].values], ["train", "val"])
        rows = np.flatnonzero(keep)
        H.append(np.asarray(st[rows, li]))
        new_row = np.full(len(ix), -1)
        new_row[rows] = np.arange(len(rows)) + nrow

        tries = load_tries(m.prompt_id.unique(), set(m.source))
        by_try = ix.groupby("try").indices
        tv, ttry = ix.t.values, None
        for i, r in enumerate(m.itertuples()):
            if (r.prompt_id, r.g) in bad or r.split not in ("train", "val") or i not in by_try:
                continue
            gi = by_try[i]
            tr = dict(zip(tv[gi], new_row[gi]))
            resp = tries[r.prompt_id][2][int(r.g)][: int(r.T1)]
            toks.append(resp)

            for t in range(0, int(r.T1) - K * DELTA + 1, DELTA):
                fut = [tr.get(t + k * DELTA, -1) for k in range(1, K + 1)]
                if tr.get(t, -1) >= 0 and min(fut) >= 0:
                    starts.append((r.split == "train", tr[t], *fut, ntok + t))
            ntok += len(resp)
        nrow += len(rows)
        log(f"shard {s}: {nrow} states, {len(starts)} starting points, {(time.time() - t0) / 60:.1f} min")

    H = np.concatenate(H)
    S = np.array(starts, dtype=np.int64)
    tok_all = torch.from_numpy(np.concatenate(toks).astype(np.int64))
    tr_rows, va_rows = np.flatnonzero(S[:, 0] == 1), np.flatnonzero(S[:, 0] == 0)
    log(f"{len(H)} states, {len(tr_rows)} training and {len(va_rows)} checking starting points, {len(tok_all) / 1e6:.0f}M tokens")
    from shape_rl.hidden import load_model

    emb = load_model(MODEL).get_input_embeddings().weight.detach().to(dev)
    rng = np.random.default_rng(args.seed)
    # Estimate normalization from distinct states in eligible training windows.
    train_states = np.unique(S[tr_rows, 1:2 + K])
    samp = rng.choice(train_states, size=min(200_000, len(train_states)), replace=False)
    mu, sd = H[samp].astype(np.float32).mean(0), H[samp].astype(np.float32).std(0) + 1e-3
    Hg, mu_g, sd_g = torch.from_numpy(H).to(dev), torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    Sg, TOK = torch.from_numpy(S).to(dev), tok_all.to(dev)

    D, Z = H.shape[1], 256
    f, p, q = mlp(D, 1024, Z).to(dev), mlp(Z, 512, Z).to(dev), nn.Linear(Z, Z).to(dev)
    e, T = nn.Linear(D, Z).to(dev), mlp(2 * Z, 512, Z).to(dev)
    z0 = nn.Parameter(torch.zeros(Z, device=dev))
    fbar, pbar = copy.deepcopy(f).requires_grad_(False), copy.deepcopy(p).requires_grad_(False)
    if probe:
        ck = torch.load(args.targets, weights_only=False)
        fbar.load_state_dict(ck["fbar"]), pbar.load_state_dict(ck["pbar"])
        f.load_state_dict(ck["f_final"])
        f.requires_grad_(False)
        mu, sd = ck["mu"], ck["sd"]
        mu_g, sd_g = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)

    params = ([] if probe else [*f.parameters()]) + [
        *p.parameters(), *q.parameters(), *e.parameters(), *T.parameters(), z0
    ]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    ar = torch.arange(DELTA, device=dev)

    def loss_of(rows):
        """Average negative cosine similarity to the target projection over successive chunks for each start.
        Each residual step conditions on the previous prediction and the mean token embedding of the next chunk.
        """
        b = Sg[torch.as_tensor(rows, device=dev)]
        h = lambda r: (Hg[r].float() - mu_g) / sd_g
        z = z0.expand(len(b), Z) if args.chunk_only else f(h(b[:, 1]))
        L = 0.0
        for k in range(1, K + 1):
            ids = TOK[(b[:, -1] + (k - 1) * DELTA)[:, None] + ar[None]]
            ek = e(emb[ids].float().mean(1))
            z = z + T(torch.cat([z, ek], 1))
            with torch.no_grad():
                y = pbar(fbar(h(b[:, 1 + k])))
            L = L - nn.functional.cosine_similarity(q(p(z)), y, dim=1)
        return L / K

    @torch.no_grad()
    def evaluate(rows, n=50_000):
        rows = rows if len(rows) <= n else np.random.default_rng(0).choice(rows, n, replace=False)
        return float(torch.cat([loss_of(rows[i: i + 4096]) for i in range(0, len(rows), 4096)]).mean())

    @torch.no_grad()
    def spread(x):
        """Measure effective rank, mean coordinate standard deviation and mean cosine between random pairs.
        Normalize the centered states' singular values to sum to one and exponentiate their entropy.
        Exact collapse gives a zero singular-value sum and an undefined effective rank.
        """
        sv = torch.linalg.svdvals(x - x.mean(0))
        pz = sv / sv.sum()
        xn = nn.functional.normalize(x, dim=1)
        perm = torch.randperm(len(x), device=x.device)
        return {
            "effective_rank": float(torch.exp(-(pz * torch.log(pz + 1e-12)).sum())),
            "mean_std": float(x.std(0).mean()),
            "mean_pair_cosine": float((xn * xn[perm]).sum(1).mean())
        }

    @torch.no_grad()
    def collapse(rows):
        b = Sg[torch.as_tensor(np.random.default_rng(1).choice(rows, min(4096, len(rows)), replace=False), device=dev)]
        h = (Hg[b[:, 1]].float() - mu_g) / sd_g
        return {"z": spread(f(h)), "target": spread(pbar(fbar(h)))}

    curve, best, best_state, bad_evals = [], float("inf"), None, 0
    for step in range(1, args.max_steps + 1):
        l = loss_of(rng.choice(tr_rows, args.batch, replace=False)).mean()
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        if not probe:
            with torch.no_grad():
                for a, b in ((fbar, f), (pbar, p)):
                    for x, y in zip(a.parameters(), b.parameters()):
                        x.mul_(0.99).add_(y, alpha=0.01)

        if step % 500 == 0:
            v = evaluate(va_rows)
            c = collapse(va_rows)
            curve.append({"step": step, "train_loss": float(l), "val_loss": v, "collapse": c})
            log(f"step {step}: train {float(l):.4f}, val {v:.4f}; z effective rank {c['z']['effective_rank']:.1f}, "
                f"pair cosine {c['z']['mean_pair_cosine']:.3f}; target effective rank {c['target']['effective_rank']:.1f}")
            if v < best - 1e-4:
                best, bad_evals = v, 0
            else:
                bad_evals += 1
                # Stop after six checks without an improvement over the recorded best greater than 0.0001.
                # Every mode reports the final checking loss. Only the main run saves its final weights.
                if bad_evals >= 6:
                    break

    res = {
        "seed": args.seed, "layer": args.layer,
        "mode": "probe" if probe else "main", "chunk_only": args.chunk_only,
        "best_val_loss": best, "final_val_loss": evaluate(va_rows), "final_collapse": collapse(va_rows),
        "curve": curve, "minutes": (time.time() - t0) / 60
    }
    (OUT / f"train_{tag}.json").write_text(json.dumps(res, indent=1))
    if not probe:
        fc = Forecast(D=D)
        state = fc.state_dict()
        state.update({f"f.{k}": v.cpu() for k, v in f.state_dict().items()})
        torch.save(
            {
                "state": state, "mu": mu, "sd": sd, "dmu": None, "dsd": None,
                "layer": args.layer, "unmatched_grade": None, "random": False, "kind": "spr",
                "f_final": {k: v.cpu() for k, v in f.state_dict().items()},
                "fbar": {k: v.cpu() for k, v in fbar.state_dict().items()},
                "pbar": {k: v.cpu() for k, v in pbar.state_dict().items()}
            },
            OUT / f"model_{tag}.pt"
        )
    log(f"done: checking loss best {best:.4f}, final {res['final_val_loss']:.4f}")


if __name__ == "__main__":
    main()
