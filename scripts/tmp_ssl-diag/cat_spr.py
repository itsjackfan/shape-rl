"""The SPR-style run (objective 2; the second run of the plan agreed with Kaden on 2026-11-15; branch ssl-diag).
After Self-Predictive Representations (Schwarzer et al. 2021): from the state of a try at t and the chunks the try wrote
next, predict a slowly updated projection of the later states.
  z = f(h_t) (two-layer network, 2,560 -> 1,024 -> 256, the same shape as the forecast encoder); chunk k = response
  tokens [t + (k - 1) DELTA, t + k DELTA), encoded by e(chunk) = a linear map of the mean of the model's input
  embeddings of its tokens (no extra pass; word order lost); z_k = z_{k-1} + T([z_{k-1}, e(chunk k)]);
  target y_k = pbar(fbar(h_{t + k DELTA})), where fbar and pbar are copies of f and the projection p that move 1% of the
  way toward the trained weights after each step and pass no gradient; loss = - sum_{k=1..K} cos(q(p(z_k)), y_k).
  DELTA = 64, K = 4 (up to 256 tokens ahead); starting points t = 0, 64, 128, ... with t + K DELTA <= T1 (before the
  first answer). Training split, early stopping on the checking split (val). No grade enters the loss.
Probes against fixed targets (the fix Kaden approved on 2026-11-16): after the main run, its final slow copies give
fixed targets; two predictors with the same budget are trained against them, one with z from the main run's final
encoder (frozen) plus the chunks (--targets ...), one with z replaced by one trained vector, so it sees only the chunks
(--targets ... --chunk-only). If the chunk-only loss is about as low, the objective put little pressure on z (Kaden's note,
2026-11-15: this run may fit its task without learning where a try is heading; only the value test judges it).
Collapse (the encoder giving every input nearly the same output) is watched at each check: effective rank, mean spread
per dimension and mean cosine of random pairs, for z and for the targets. The main run keeps its final state (its
targets move, so a "best" checking loss is not comparable over time).
Usage: python cat_spr.py CACHE OUT --seed S [--layer 16]                       (main run)
       python cat_spr.py CACHE OUT --seed S --targets OUT/model_spr{S}.pt [--chunk-only]   (probes)
  writes OUT/model_spr{S}.pt (final f in the format of cat_train.Forecast, standardization, kind = 'spr', and the final
  slow copies) and OUT/train_spr{S}.json; probes write OUT/train_spr_probe_state{S}.json / train_spr_probe_chunk{S}.json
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

from anscat_common import LAYERS, MODEL, load_tries
from cat_train import Forecast

DELTA, K = 64, 4


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"), ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0), ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--chunk-only", action="store_true"), ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--targets", default=None)  # probe mode: a finished main run (model_spr{S}.pt) whose final slow copies give fixed targets
    ap.add_argument("--lr", type=float, default=1e-3), ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--n-shards", type=int, default=16)  # every shard of the cache must be done
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    probe = args.targets is not None
    tag = (f"spr_probe_{'chunk' if args.chunk_only else 'state'}{args.seed}") if probe else f"spr{args.seed}"
    log = lambda *a: print(f"[{tag}]", *a, flush=True)
    torch.manual_seed(args.seed), np.random.seed(args.seed)
    t0, li, dev = time.time(), LAYERS.index(args.layer), "cuda"
    cache = Path(args.cache)
    # ---- states of the starting points and their K later states; chunk token ids
    _n_meta = len(glob.glob(str(Path(args.cache) / "meta_*.parquet")))
    _n_done = len(glob.glob(str(Path(args.cache) / "done_*")))
    assert _n_meta == _n_done == args.n_shards, f"cache incomplete: {_n_done} of {_n_meta} shards done ({args.n_shards} expected)"
    flags = cache.parent / "flags.parquet"
    bad = set(zip(*pd.read_parquet(flags)[["prompt_id", "g"]].values.T)) if flags.exists() else set()
    H, starts, toks = [], [], []  # starts: (split, row of t, rows of t + k DELTA, token offset of t)
    nrow, ntok = 0, 0
    for mf in sorted(glob.glob(str(cache / "meta_*.parquet"))):
        s = Path(mf).stem.split("_")[1]
        if not (cache / f"done_{s}").exists():
            continue
        m, ix = pd.read_parquet(mf), pd.read_parquet(cache / f"index_{s}.parquet")
        st = np.load(cache / f"states_{s}.npy", mmap_mode="r")
        # only what training uses: states every 64 tokens (starts and targets are DELTA = 64 apart) of training and checking tries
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
    # ---- model's input embeddings (for the chunk encoder)
    from shape_rl.hidden import load_model

    emb = load_model(MODEL).get_input_embeddings().weight.detach().to(dev)  # [V, D] bf16
    rng = np.random.default_rng(args.seed)
    samp = rng.choice(len(H), size=min(200_000, len(H)), replace=False)
    mu, sd = H[samp].astype(np.float32).mean(0), H[samp].astype(np.float32).std(0) + 1e-3
    Hg, mu_g, sd_g = torch.from_numpy(H).to(dev), torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    Sg, TOK = torch.from_numpy(S).to(dev), tok_all.to(dev)
    D, Z = H.shape[1], 256
    f, p, q = mlp(D, 1024, Z).to(dev), mlp(Z, 512, Z).to(dev), nn.Linear(Z, Z).to(dev)
    e, T = nn.Linear(D, Z).to(dev), mlp(2 * Z, 512, Z).to(dev)
    z0 = nn.Parameter(torch.zeros(Z, device=dev))
    fbar, pbar = copy.deepcopy(f).requires_grad_(False), copy.deepcopy(p).requires_grad_(False)
    if probe:  # the main run's final slow copies give fixed targets; with the state, z comes from its final encoder, frozen
        ck = torch.load(args.targets, weights_only=False)
        fbar.load_state_dict(ck["fbar"]), pbar.load_state_dict(ck["pbar"])
        f.load_state_dict(ck["f_final"])
        f.requires_grad_(False)
        mu, sd = ck["mu"], ck["sd"]
        mu_g, sd_g = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    params = ([] if probe else [*f.parameters()]) + [*p.parameters(), *q.parameters(), *e.parameters(), *T.parameters(), z0]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    ar = torch.arange(DELTA, device=dev)

    def loss_of(rows):
        b = Sg[torch.as_tensor(rows, device=dev)]
        h = lambda r: (Hg[r].float() - mu_g) / sd_g
        z = z0.expand(len(b), Z) if args.chunk_only else f(h(b[:, 1]))
        L = 0.0
        for k in range(1, K + 1):
            ids = TOK[(b[:, -1] + (k - 1) * DELTA)[:, None] + ar[None]]  # [B, DELTA] chunk k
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
        """collapse measures of vectors x [N, Z]: effective rank, mean spread per dimension, mean cosine of random pairs."""
        sv = torch.linalg.svdvals(x - x.mean(0))
        pz = sv / sv.sum()
        xn = nn.functional.normalize(x, dim=1)
        perm = torch.randperm(len(x), device=x.device)
        return {"effective_rank": float(torch.exp(-(pz * torch.log(pz + 1e-12)).sum())), "mean_std": float(x.std(0).mean()),
                "mean_pair_cosine": float((xn * xn[perm]).sum(1).mean())}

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
            with torch.no_grad():  # the slow copies move 1% toward the trained weights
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
                if bad_evals >= 6:  # the main run's targets move, so this only stops a plateau; the final state is kept
                    break
    res = {"seed": args.seed, "layer": args.layer, "mode": "probe" if probe else "main", "chunk_only": args.chunk_only,
           "best_val_loss": best, "final_val_loss": evaluate(va_rows), "final_collapse": collapse(va_rows), "curve": curve,
           "minutes": (time.time() - t0) / 60}
    (OUT / f"train_{tag}.json").write_text(json.dumps(res, indent=1))
    if not probe:  # the final encoder (format of cat_train.Forecast) and the final slow copies (fixed targets for the probes)
        fc = Forecast(D=D)
        state = fc.state_dict()
        state.update({f"f.{k}": v.cpu() for k, v in f.state_dict().items()})
        torch.save({"state": state, "mu": mu, "sd": sd, "dmu": None, "dsd": None, "layer": args.layer, "unmatched_grade": None,
                    "random": False, "kind": "spr", "f_final": {k: v.cpu() for k, v in f.state_dict().items()},
                    "fbar": {k: v.cpu() for k, v in fbar.state_dict().items()}, "pbar": {k: v.cpu() for k, v in pbar.state_dict().items()}},
                   OUT / f"model_{tag}.pt")
    log(f"done: checking loss best {best:.4f}, final {res['final_val_loss']:.4f}")


if __name__ == "__main__":
    main()
