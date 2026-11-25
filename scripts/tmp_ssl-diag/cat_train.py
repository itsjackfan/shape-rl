"""Train the answer-category forecast (objective 3 of the plan agreed with Kaden on 2026-11-15; branch ssl-diag).

Data: the shared pass of cat_cache.py (CACHE/meta_*, cats_*, desc_*, index_*, states_*), one layer (default 16).
For try i of problem p at a saved position t (state h = h_i(t), which has read response tokens [0, t)):
  candidates C_i = the answer categories that at least one OTHER try of p reached (their descriptions d_c: the state of
  the released model reading the problem followed by "The final answer is \\boxed{c}"), plus two trained vectors,
  UNMATCHED (an answer no other try reached) and NO_ANSWER (no answer within the cap);
  target = the category of try i's own first answer if another try reached it; NO_ANSWER if it has none; else UNMATCHED.
Model: z = f(h) (two-layer network, 2,560 -> 1,024 -> 256), e_c = g(d_c) (same shape) or a trained vector for the two
special categories, score s_c = z^T W e_c, p(c | t) = softmax over C_i, loss = minus the log of p(target). No grade
enters the loss. Inputs are standardized per dimension (try states and description states separately; statistics
from the training split). Training: the training split, states at t = 0, stride, 2 stride, ... (--stride, default 64,
every second saved position of the shared cache) and at T1; early stopping on the checking split (val); the held-out
split is not touched here. --fixes (Kaden, 2026-11-17): see the Forecast class, refit() and the comments in main().
After training (for the value test, not for training): the category value V(t) = sum_c p(c | t) grade(c), with
grade(c) = the mean first-answer grade of the OTHER tries in c, grade(NO_ANSWER) = 0, and grade(UNMATCHED) = the share of
right answers among training tries whose answer no other try reached (one number).
Usage: python cat_train.py CACHE OUT [--seeds 0,1,2] [--count-seeds 0,1,2] [--random-seeds 0] [--count-only] [--layer 16]   (the data load once; each
--random-seeds entry saves an untrained encoder of the same shape, the random-encoder control)
  writes OUT/model_s{S}.pt / model_r{S}.pt (weights, standardization, layer, grade of UNMATCHED), OUT/train_*.json
  (curves and checking-split metrics)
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

from anscat_common import LAYERS

K = 8  # real categories per problem at most (8 tries); slots K and K + 1 are UNMATCHED and NO_ANSWER


class Forecast(nn.Module):
    """counts=True adds beta * log(number of other tries that reached the category) to each real category's score.
    scaled=True (the review fixes, Kaden 2026-11-17): the state score is multiplied by a learned scale alpha, and the two
    special slots get one learned offset each (b), as the count-only guess has; with counts, beta and b start from the
    count-only guess fitted on the same rows."""

    def __init__(self, D=2560, H=1024, Z=256, counts=False, arch="mlp", scaled=False):
        super().__init__()
        if arch == "linear":  # the smaller model (Kaden, 2026-11-16: option 1, a model that cannot memorize as easily)
            self.f, self.g = nn.Linear(D, Z), nn.Linear(D, Z)
        else:
            self.f = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, Z))
            self.g = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, Z))
        self.W = nn.Parameter(torch.eye(Z) / Z ** 0.5)
        self.special = nn.Parameter(torch.randn(2, Z) * Z ** -0.5)
        self.counts, self.scaled = counts, scaled
        self.beta = nn.Parameter(torch.ones(()))
        if scaled:
            self.alpha = nn.Parameter(torch.ones(()))
            self.b = nn.Parameter(torch.zeros(2))

    def scores(self, h_BD, d_BKD):
        """the state score z^T W e before alpha: [B, K + 2]."""
        z_BZ = self.f(h_BD)
        e_BKZ = torch.cat([self.g(d_BKD), self.special.expand(len(h_BD), 2, -1)], 1)
        return torch.einsum("bz,zy,bky->bk", z_BZ, self.W, e_BKZ)

    def combine(self, s_BK, mask_BK, lc_BK=None):
        if self.scaled:
            s_BK = self.alpha * s_BK + nn.functional.pad(self.b, (K, 0))
        if self.counts:
            s_BK = s_BK + self.beta * lc_BK
        return s_BK.masked_fill(~mask_BK, float("-inf"))

    def logits(self, h_BD, d_BKD, mask_BK, lc_BK=None):
        """h: try states [B, D]; d: description states [B, K, D]; mask: [B, K + 2] (True = candidate); lc: log counts
        [B, K + 2] (0 for the two special slots) -> [B, K + 2]."""
        return self.combine(self.scores(h_BD, d_BKD), mask_BK, lc_BK)

    def scalars(self):
        return [p for n, p in self.named_parameters() if n in ("alpha", "b", "beta")]


class CountOnly(nn.Module):
    """The guess from counts alone (no hidden state): score = beta * log(count) for a real category, one trained number
    each for UNMATCHED and NO_ANSWER."""

    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(()))
        self.b = nn.Parameter(torch.zeros(2))

    def logits(self, h_BD, d_BKD, mask_BK, lc_BK):
        s = torch.cat([self.beta * lc_BK[:, :K], self.b.expand(len(lc_BK), 2)], 1)
        return s.masked_fill(~mask_BK, float("-inf"))

    def scalars(self):
        return [self.beta, self.b]


def build(ck, D=2560):
    """the model of a saved checkpoint (any version of this file)."""
    if ck.get("kind") == "count_only":
        return CountOnly()
    return Forecast(D=D, counts=bool(ck.get("counts")), arch=ck.get("arch", "mlp"), scaled=bool(ck.get("scaled", False)))


def load(cache: Path, layer: int, keep_t=lambda t, T1: (t % 64 == 0) | (t == T1)):
    """-> per-try table, per-try candidate tensors, state rows to use (with their try), states [N, D] (float16), description
    states [C, D] (float16). Candidates use the leave-one-out rule above."""
    li = LAYERS.index(layer)
    metas, idxs, states, descs, cats, off_t, off_c = [], [], [], [], [], 0, 0
    for mf in sorted(glob.glob(str(cache / "meta_*.parquet")), key=lambda f: int(Path(f).stem.split("_")[1])):
        s = Path(mf).stem.split("_")[1]
        if not (cache / f"done_{s}").exists():
            continue
        m, c, ix = pd.read_parquet(mf), pd.read_parquet(cache / f"cats_{s}.parquet"), pd.read_parquet(cache / f"index_{s}.parquet")
        keep = keep_t(ix.t.values, m.T1.values[ix["try"].values])
        st = np.load(cache / f"states_{s}.npy", mmap_mode="r")
        states.append(np.asarray(st[np.flatnonzero(keep), li]))
        descs.append(np.load(cache / f"desc_{s}.npy", mmap_mode="r")[:, li].copy())
        ix = ix[keep].assign(**{"try": ix["try"][keep] + off_t})
        idxs.append(ix), metas.append(m), cats.append(c.assign(row=np.arange(len(c)) + off_c))
        off_t, off_c = off_t + len(m), off_c + len(c)
    meta, index, cats = pd.concat(metas, ignore_index=True), pd.concat(idxs, ignore_index=True), pd.concat(cats, ignore_index=True)
    # per try: candidate description rows [K] (-1 = none), mask [K + 2], target slot, leave-one-out grade per slot
    crow = {(p, c): r for p, c, r in zip(cats.prompt_id, cats.cat, cats.row)}
    D_rows = np.full((len(meta), K), -1, np.int64)
    mask = np.zeros((len(meta), K + 2), bool)
    mask[:, K:] = True
    target = np.zeros(len(meta), np.int64)
    grade = np.zeros((len(meta), K + 2), np.float32)
    lcount = np.zeros((len(meta), K + 2), np.float32)  # log of the number of OTHER tries in each real candidate
    unmatched_right = []
    for p, g in meta.groupby("prompt_id", sort=False):
        rows, cat, y = g.index.values, g.cat.values, g.y1.values.astype(float)
        real = sorted(set(cat) - {-1})
        for a, i in enumerate(rows):
            for k, c in enumerate(real):
                others = (cat == c) & (rows != i)
                D_rows[i, k] = crow[(p, c)]
                if others.any():
                    mask[i, k], grade[i, k], lcount[i, k] = True, y[others].mean(), np.log(others.sum())
            ci = cat[a]
            if ci == -1:
                target[i] = K + 1
            elif ((cat == ci) & (rows != i)).any():
                target[i] = real.index(ci)
            else:
                target[i] = K
                unmatched_right.append((meta.split.values[i], y[a]))
    meta = meta.assign(target=target)
    return meta, D_rows, mask, target, grade, lcount, unmatched_right, index, np.concatenate(states), np.concatenate(descs)


def refit(model, rows, TRY, Hg, mu_g, sd_g, Dg, DR, MK, LC, TG, chunk=8192):
    """Refit only the scalars (alpha, b, beta) on the given state rows by full-batch L-BFGS, everything else frozen (the
    reviewer's calibration on problems the encoder did not train on). -> the loss on those rows before and after."""
    r = torch.as_tensor(rows, device=Hg.device)
    i = TRY[r]
    mk, lc, tg = MK[i], LC[i], TG[i]
    if isinstance(model, Forecast):
        with torch.no_grad():
            S0 = torch.cat([model.scores((Hg[r[b: b + chunk]].float() - mu_g) / sd_g, Dg[DR[i[b: b + chunk]]]) for b in range(0, len(r), chunk)])
        loss = lambda: nn.functional.cross_entropy(model.combine(S0, mk, lc), tg)
    else:
        loss = lambda: nn.functional.cross_entropy(model.logits(None, None, mk, lc), tg)
    with torch.no_grad():
        l0 = float(loss())
    opt = torch.optim.LBFGS(model.scalars(), lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = loss()
        l.backward()
        return l

    opt.step(closure)
    with torch.no_grad():
        return {"loss_before": l0, "loss_after": float(loss()), "rows": int(len(rows))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"), ap.add_argument("out")
    ap.add_argument("--seeds", default="0,1,2"), ap.add_argument("--random-seeds", default="0")
    ap.add_argument("--count-seeds", default="0,1,2")  # the forecast with the count input
    ap.add_argument("--count-only", action="store_true")  # also fit the guess from counts alone
    ap.add_argument("--layer", type=int, default=16), ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4), ap.add_argument("--max-steps", type=int, default=20000)  # Kaden, 2026-11-16
    ap.add_argument("--clip", type=float, default=1.0)  # gradient-norm clipping (Kaden, 2026-11-16)
    ap.add_argument("--arch", default="mlp", choices=["mlp", "linear"]), ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--only-several", action="store_true")  # train and check only on problems whose 8 tries reached 2+ answers
    ap.add_argument("--n-shards", type=int, default=16)  # every shard of the cache must be done
    ap.add_argument("--stride", type=int, default=64)  # states at t = 0, stride, 2 stride, ... and at T1
    # the review fixes (Kaden, 2026-11-17): learned scale alpha and special offsets b; with counts, beta and b start from the
    # count-only guess of the same rows (trained first); the scalars train at --scalar-lr; after training, the scalars of
    # every trained model (count-only guess included) are refit on the checking split with everything else frozen
    ap.add_argument("--fixes", action="store_true"), ap.add_argument("--scalar-lr", type=float, default=1e-2)
    ap.add_argument("--patience-steps", type=int, default=2000)  # stop after this many steps without a better check
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = lambda a: [int(x) for x in a.split(",") if x]
    k_first = [(0, "count_only")] if (args.count_only or args.fixes) else []  # the count-only guess first: counts runs start from it
    runs = (k_first + [(x, "forecast") for x in seeds(args.seeds)] + [(x, "counts") for x in seeds(args.count_seeds)]
            + [(x, "random") for x in seeds(args.random_seeds)])
    log0 = lambda *a: print("[train]", *a, flush=True)
    t0 = time.time()
    _n_meta = len(glob.glob(str(Path(args.cache) / "meta_*.parquet")))
    _n_done = len(glob.glob(str(Path(args.cache) / "done_*")))
    assert _n_meta == _n_done == args.n_shards, f"cache incomplete: {_n_done} of {_n_meta} shards done ({args.n_shards} expected)"
    meta, D_rows, mask, target, grade, lcount, unmatched, index, H, Dsc = load(
        Path(args.cache), args.layer, keep_t=lambda t, T1: (t % args.stride == 0) | (t == T1))
    split = meta.split.values[index["try"].values].copy()
    ff = Path(args.cache).parent / "flags.parquet"  # tries whose saved first-answer position was early (cat_flags.py)
    if ff.exists():
        fl = pd.read_parquet(ff)
        bad = set(zip(fl.prompt_id, fl.g))
        drop = np.array([(p, g) in bad for p, g in zip(meta.prompt_id.values, meta.g.values)])
        split[drop[index["try"].values]] = "flagged"
        log0(f"flagged tries dropped from training and checking: {int(drop.sum())}")
    if args.only_several:
        several = (meta.groupby("prompt_id").cat.transform(lambda c: len(set(c))) > 1).values
        split[~several[index["try"].values]] = "one answer"
        log0(f"only problems whose tries reached 2 or more answers: {int(several.sum())} of {len(meta)} tries")
    if args.fixes:  # rows in (problem, try, position) order, so the same seed draws the same rows in any cache that holds
        # them: both arms get the same batches and the same standardization sample (review, approved 2026-11-17)
        pc = np.unique(meta.prompt_id.values, return_inverse=True)[1][index["try"].values]
        o = np.lexsort((index.t.values, meta.g.values[index["try"].values], pc))
        tr, va = o[split[o] == "train"], o[split[o] == "val"]
    else:
        tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    pid_rows = meta.prompt_id.values[index["try"].values]  # the problem of each state row
    log0(f"loaded in {(time.time() - t0) / 60:.1f} min: {len(meta)} tries, {len(index)} states (train {len(tr)}, val {len(va)}), "
         f"{len(Dsc)} descriptions; targets of training tries: {pd.Series(target[meta.split.values == 'train']).map(lambda x: 'unmatched' if x == K else 'no answer' if x == K + 1 else 'reached by another try').value_counts().to_dict()}")
    u_right = float(np.mean([y for s, y in unmatched if s == "train"])) if unmatched else 0.0
    dev = "cuda"
    samp = np.random.default_rng(0).choice(tr, size=min(200_000, len(tr)), replace=False)  # one standardization for all runs
    mu, sd = H[samp].astype(np.float32).mean(0), H[samp].astype(np.float32).std(0) + 1e-3
    used = np.unique(index["try"].values[tr]) if args.fixes else meta.split.values == "train"  # fixes: the tries trained on
    dtr = np.unique(D_rows[used].ravel())
    dtr = dtr[dtr >= 0]
    dmu, dsd = Dsc[dtr].astype(np.float32).mean(0), Dsc[dtr].astype(np.float32).std(0) + 1e-3
    Hg = torch.from_numpy(H).to(dev)
    Dg = ((torch.from_numpy(Dsc).to(dev).float() - torch.from_numpy(dmu).to(dev)) / torch.from_numpy(dsd).to(dev))
    Dg = torch.cat([Dg, torch.zeros(1, Dg.shape[1], device=dev)])  # row -1 -> zeros (masked anyway)
    mu_g, sd_g = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    TRY = torch.from_numpy(index["try"].values).to(dev)
    DR, MK, TG = torch.from_numpy(D_rows).to(dev), torch.from_numpy(mask).to(dev), torch.from_numpy(target).to(dev)
    LC = torch.from_numpy(lcount).to(dev)

    k_trained = None  # the count-only guess of this run (fixes: counts runs start from its beta and b)
    for seed, kind in runs:  # the data are loaded once; each run is one seed of one kind
        rand = kind == "random"
        tag = {"forecast": "s", "counts": "c", "random": "r", "count_only": "k"}[kind] + str(seed)
        log = lambda *a: print(f"[train {tag}]", *a, flush=True)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        t1 = time.time()
        model = (CountOnly() if kind == "count_only"
                 else Forecast(D=H.shape[1], counts=kind == "counts", arch=args.arch, scaled=args.fixes)).to(dev)
        if args.fixes and kind == "counts":
            model.beta.data.copy_(k_trained["beta"]), model.b.data.copy_(k_trained["b"])
            log(f"beta and b start from the count-only guess: {float(model.beta):.3f}, {model.b.tolist()}")
        if args.fixes:
            sc = {id(p) for p in model.scalars()}
            groups = [{"params": [p for p in model.parameters() if id(p) not in sc], "lr": args.lr, "weight_decay": args.wd},
                      {"params": model.scalars(), "lr": args.scalar_lr, "weight_decay": 0.0}]
            opt = torch.optim.AdamW([g for g in groups if g["params"]])  # the count-only guess has scalars only
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

        def batch_loss(rows):
            r = torch.as_tensor(rows, device=dev)
            i = TRY[r]
            h = (Hg[r].float() - mu_g) / sd_g
            lg = model.logits(h, Dg[DR[i]], MK[i], LC[i])
            return nn.functional.cross_entropy(lg, TG[i], reduction="none"), lg, i

        @torch.no_grad()
        def evaluate(rows, n=100_000):
            rows = rows if len(rows) <= n else np.random.default_rng(0).choice(rows, n, replace=False)
            L, acc, pt = [], [], []
            for b in range(0, len(rows), 8192):
                l, lg, i = batch_loss(rows[b: b + 8192])
                L.append(l), acc.append(lg.argmax(1) == TG[i]), pt.append(torch.softmax(lg, 1).gather(1, TG[i][:, None])[:, 0])
            L, acc, pt = torch.cat(L), torch.cat(acc).float(), torch.cat(pt)
            out = {"loss": float(L.mean()), "top_category_accuracy": float(acc.mean()), "mean_p_target": float(pt.mean())}
            if hasattr(model, "f"):  # spread of z: effective rank (exp of the entropy of the normalized singular values)
                zz = model.f((Hg[torch.as_tensor(rows[:4096], device=dev)].float() - mu_g) / sd_g)
                sv = torch.linalg.svdvals(zz - zz.mean(0))
                pz = sv / sv.sum()
                out["z_effective_rank"] = float(torch.exp(-(pz * torch.log(pz + 1e-12)).sum()))
                out["z_mean_std"] = float(zz.std(0).mean())
            return out

        curve, best, best_state, bad_evals, best_step = [], float("inf"), None, 0, None
        # checks: the old grid (every eval_every steps); with fixes (approved 2026-11-17) also before any training (step 0)
        # and every 5 steps up to step 100, and patience counts steps since the best check
        is_check = (lambda s: s == 0 or (s <= 100 and s % 5 == 0) or s % args.eval_every == 0) if args.fixes \
            else (lambda s: s > 0 and s % args.eval_every == 0)
        if rand:
            log("untrained encoder: no training")
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            curve.append({"step": 0, "val": evaluate(va)})
        else:
            model.train()
            for step in range(0, args.max_steps + 1):
                if step > 0:
                    l, _, _ = batch_loss(rng.choice(tr, args.batch, replace=False))
                    opt.zero_grad(set_to_none=True)
                    l.mean().backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                    opt.step()
                if is_check(step):
                    model.eval()
                    v = evaluate(va)
                    model.train()
                    curve.append({"step": step, "train_loss": float(l.mean()) if step > 0 else None, "val": v})
                    log(f"step {step}: train {float(l.mean()) if step > 0 else float('nan'):.4f}, val {v}")
                    if v["loss"] < best - 1e-4:
                        best, best_step, bad_evals = v["loss"], step, 0
                        best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
                    else:
                        bad_evals += 1
                        if (step - best_step if args.fixes else bad_evals * args.eval_every) >= args.patience_steps:
                            break  # no better check on the checking split
        model.load_state_dict(best_state)
        model.eval()
        res = {"seed": seed, "layer": args.layer, "random": rand, "unmatched_grade": u_right, "best_step": best_step,
               "train_eval": evaluate(tr), "val_eval": evaluate(va), "curve": curve, "minutes": (time.time() - t1) / 60}
        if args.fixes and not rand:  # refit the scalars on the checking split, everything else frozen (as the reviewer did)
            before = {n: p.detach().cpu().tolist() for n, p in model.named_parameters() if n in ("alpha", "b", "beta")}
            # the honest number (approved 2026-11-17): refit on one half of the checking problems, score the other, swap
            up = np.unique(pid_rows[va])
            half = set(np.random.default_rng(0).permutation(up)[: len(up) // 2])
            in_a = np.array([p in half for p in pid_rows[va]])
            tot = 0.0
            for fit_rows, score_rows in ((va[in_a], va[~in_a]), (va[~in_a], va[in_a])):
                m2 = copy.deepcopy(model)
                refit(m2, fit_rows, TRY, Hg, mu_g, sd_g, Dg, DR, MK, LC, TG)
                with torch.no_grad():
                    for b in range(0, len(score_rows), 8192):
                        r = torch.as_tensor(score_rows[b: b + 8192], device=dev)
                        i = TRY[r]
                        tot += float(nn.functional.cross_entropy(m2.logits((Hg[r].float() - mu_g) / sd_g, Dg[DR[i]], MK[i], LC[i]), TG[i], reduction="sum"))
            res["val_loss_twofold_refit"] = tot / len(va)
            res["refit"] = refit(model, va, TRY, Hg, mu_g, sd_g, Dg, DR, MK, LC, TG)
            best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
            res["refit"].update(before=before, after={n: p.detach().cpu().tolist() for n, p in model.named_parameters() if n in ("alpha", "b", "beta")})
            res["val_eval_refit"] = evaluate(va)
            log(f"best check at step {best_step}; scalars refit on the checking split: {res['refit']}; "
                f"two-fold refit loss {res['val_loss_twofold_refit']:.4f}")
        if kind == "count_only":
            k_trained = {"beta": model.beta.detach().clone(), "b": model.b.detach().clone()}
            if args.fixes:  # counts runs start from the guess fitted on the training split, not from its refit
                k_trained = {"beta": torch.tensor(res["refit"]["before"]["beta"]), "b": torch.tensor(res["refit"]["before"]["b"])}
        torch.save({"state": best_state, "mu": mu, "sd": sd, "dmu": dmu, "dsd": dsd, "layer": args.layer, "unmatched_grade": u_right,
                    "random": rand, "kind": kind, "counts": kind == "counts", "arch": args.arch, "scaled": args.fixes and kind != "count_only",
                    "only_several": args.only_several, "stride": args.stride}, OUT / f"model_{tag}.pt")
        (OUT / f"train_{tag}.json").write_text(json.dumps(res, indent=1))
        log(f"done in {res['minutes']:.1f} min: train {res['train_eval']}, val {res['val_eval']}, grade of an unmatched answer {u_right:.3f}")


if __name__ == "__main__":
    main()
