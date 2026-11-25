"""Step 2 of the sweep Kaden approved on 2026-11-17 ("Yes"): the answer-category forecast with three comparison targets,
on layer sets, for the cue arm (cache_cue) and the ordinary arm (cache_plain, the same rows).
Candidates, targets and the leave-one-out rule are cat_train.py's (objective 3). For try i at point t, the score of a
real candidate answer c (slot k):
  desc  z^T W_d g_d(mix_d(d_c))            d_c = the description state of c (the model reading the problem and
                                            "The final answer is \\boxed{c}"), as before;
  peer  z^T W_a g_a(mix_a(a_ic))           a_ic = the mean of the OTHER tries' states just before their answers (T1) among
                                            tries whose answer is c; try i's own T1 state is always left out (it is its
                                            own future); no such try with a saved state -> zeros (rare: only flagged tries);
  both  the sum of the two scores, each with its own towers and matrix;
z = f(mix_h(h_i(t))). The two special slots (no other try reached the answer; no answer) get one learned vector per tower.
Layers: every layer of the set is standardized separately (try states with training rows; descriptions with the
training tries' candidates; T1 anchors with training T1 rows); mix = a learned weighted sum over the layers (softmax of
one weight per layer), one mix per input kind (approved: "a learned weighted sum of the standardized layers").
Trainer: the approved fixes of cat_train.py --fixes (Kaden, 2026-11-17): scale alpha and special offsets b, counts runs
start beta and b from the count-only guess of the same rows; the few-number parameters (alpha, b, beta and the layer
mixes) train at --scalar-lr with no weight decay, the rest at 3e-4 with clipping 1.0; checks at step 0, every 5 steps to
100, then every 25; patience 2,000 steps since the best check; rows sorted by (problem, try, position) so both arms draw
the same batches; after training alpha, b and beta are refit on the checking problems (not the mixes).
Report (approved primary measure): per-row losses on the checking problems with the two-fold refit (fit on one half of the
problems, score the other, swap), by stage (T1, 0-25%, 25-50%, 50-75%, 75-100%), and each model's gain over the count-only
guess per stage with a 95% interval from resampling problem groups.
Runs per call: k0 (count-only guess), s0 (no counts), c0 (with counts), r0 (untrained, with counts); seeds by flags.
Usage: python cat_train2.py CACHE OUT --layers 24,32 --target desc|peer|both [--n-shards 24]
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from cat_train import K, CountOnly, load

STAGES = [("0-25%", 0.0, 0.25), ("25-50%", 0.25, 0.5), ("50-75%", 0.5, 0.75), ("75-100%", 0.75, 1.0)]


def mlp(D, H, Z):
    return nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, Z))


class Forecast2(nn.Module):
    def __init__(self, nL, target, D=2560, H=1024, Z=256, counts=False):
        super().__init__()
        self.towers = {"desc": ["d"], "peer": ["a"], "both": ["d", "a"]}[target]
        self.mix_h = nn.Parameter(torch.zeros(nL))
        self.f = mlp(D, H, Z)
        for t in self.towers:
            setattr(self, f"mix_{t}", nn.Parameter(torch.zeros(nL)))
            setattr(self, f"g_{t}", mlp(D, H, Z))
            setattr(self, f"W_{t}", nn.Parameter(torch.eye(Z) / Z ** 0.5))
            setattr(self, f"special_{t}", nn.Parameter(torch.randn(2, Z) * Z ** -0.5))
        self.counts = counts
        self.alpha, self.beta, self.b = nn.Parameter(torch.ones(())), nn.Parameter(torch.ones(())), nn.Parameter(torch.zeros(2))

    @staticmethod
    def _mix(x_LD, w):
        return torch.einsum("...ld,l->...d", x_LD, torch.softmax(w, 0))

    def scores(self, h_BLD, cands):
        """h: [B, nL, D]; cands: {"d" or "a": [B, K, nL, D]} -> state score before alpha [B, K + 2]."""
        z = self.f(self._mix(h_BLD, self.mix_h))
        s = 0.0
        for t in self.towers:
            e = getattr(self, f"g_{t}")(self._mix(cands[t], getattr(self, f"mix_{t}")))
            e = torch.cat([e, getattr(self, f"special_{t}").expand(len(z), 2, -1)], 1)
            s = s + torch.einsum("bz,zy,bky->bk", z, getattr(self, f"W_{t}"), e)
        return s

    def combine(self, s, mask, lc):
        s = self.alpha * s + nn.functional.pad(self.b, (K, 0))
        if self.counts:
            s = s + self.beta * lc
        return s.masked_fill(~mask, float("-inf"))

    def logits(self, h, cands, mask, lc):
        return self.combine(self.scores(h, cands), mask, lc)

    def scalars(self):
        return [self.alpha, self.b, self.beta]

    def mixes(self):
        return [self.mix_h] + [getattr(self, f"mix_{t}") for t in self.towers]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"), ap.add_argument("out")
    ap.add_argument("--layers", default="24"), ap.add_argument("--target", choices=["desc", "peer", "both"], default="desc")
    ap.add_argument("--seeds", default="0"), ap.add_argument("--count-seeds", default="0"), ap.add_argument("--random-seeds", default="0")
    ap.add_argument("--batch", type=int, default=4096), ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--scalar-lr", type=float, default=1e-2), ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=1e-4), ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=25), ap.add_argument("--patience-steps", type=int, default=2000)
    ap.add_argument("--n-shards", type=int, default=24)
    # evaluation only (Kaden, 2026-11-17: "Yes" to splitting the trained forecasts by whether the answer is already written):
    # load the saved models of OUT, per-row two-fold losses on the checking rows over all options and among the real
    # candidates only, split by stage and by WRITTEN (cat_written.py); writes OUT/rows_eval.npz and OUT/split_report.json
    ap.add_argument("--eval-only", default=None, metavar="WRITTEN_PARQUET")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    LS = [int(x) for x in args.layers.split(",")]
    seeds = lambda a: [int(x) for x in a.split(",") if x]
    runs = [(0, "count_only")] + [(x, "forecast") for x in seeds(args.seeds)] + [(x, "counts") for x in seeds(args.count_seeds)] \
        + [(x, "random") for x in seeds(args.random_seeds)]
    log0 = lambda *a: print(f"[train2 {OUT.name}]", *a, flush=True)
    t0, dev = time.time(), "cuda"
    assert len(list(Path(args.cache).glob("done_*"))) == args.n_shards, "cache incomplete"
    got = [load(Path(args.cache), L_, keep_t=lambda t, T1: np.ones(len(t), bool)) for L_ in LS]
    meta, D_rows, mask, target, grade, lcount, unmatched, index = got[0][:8]
    H = np.stack([g[8] for g in got], 1)  # [rows, nL, D] float16
    Dsc = np.stack([g[9] for g in got], 1)  # [C, nL, D]
    del got
    tri, tt = index["try"].values, index.t.values
    split = meta.split.values[tri]
    pc = np.unique(meta.prompt_id.values, return_inverse=True)[1][tri]
    o = np.lexsort((tt, meta.g.values[tri], pc))  # (problem, try, position) order: same batches in both arms
    tr, va = o[split[o] == "train"], o[split[o] == "val"]
    T1v = meta.T1.values[tri]
    is_T1 = tt == T1v
    rel = np.where(T1v > 0, tt / np.maximum(T1v, 1), 0.0)
    stage_of = np.full(len(tt), "", object)
    stage_of[is_T1] = "T1"
    for nm, lo, hi in STAGES:
        stage_of[~is_T1 & (rel >= lo) & (rel < hi)] = nm
    pid_rows = meta.prompt_id.values[tri]
    grp_rows = meta.group.values[tri]
    log0(f"loaded layers {LS} in {(time.time() - t0) / 60:.1f} min: {len(meta)} tries, {len(tt)} states (train {len(tr)}, checking {len(va)})")
    # standardization (training rows), descriptions (training tries' candidates), T1 anchors (training T1 rows)
    samp = np.random.default_rng(0).choice(tr, size=min(200_000, len(tr)), replace=False)
    mu, sd = H[samp].astype(np.float32).mean(0), H[samp].astype(np.float32).std(0) + 1e-3  # [nL, D]
    dtr = np.unique(D_rows[np.unique(tri[tr])].ravel())
    dtr = dtr[dtr >= 0]
    dmu, dsd = Dsc[dtr].astype(np.float32).mean(0), Dsc[dtr].astype(np.float32).std(0) + 1e-3
    t1_rows = np.flatnonzero(is_T1)
    t1_tr = t1_rows[split[t1_rows] == "train"]
    amu, asd = H[t1_tr].astype(np.float32).mean(0), H[t1_tr].astype(np.float32).std(0) + 1e-3
    # anchors: per try, per candidate slot, the mean standardized T1 state of the OTHER tries with that answer
    nT, nL, D = len(meta), len(LS), H.shape[2]
    A = np.zeros((nT, K, nL, D), np.float16)
    t1_of = {int(i): r for r, i in zip(t1_rows, tri[t1_rows])}
    no_anchor = 0
    for p, g in meta.groupby("prompt_id", sort=False):
        rows_p, cat = g.index.values, g.cat.values
        real = sorted(set(cat) - {-1})
        Z1 = {int(i): (H[t1_of[int(i)]].astype(np.float32) - amu) / asd for i in rows_p if int(i) in t1_of}
        for k, c in enumerate(real):
            members = [int(j) for j in rows_p[cat == c] if int(j) in Z1]
            tot = np.sum([Z1[j] for j in members], 0) if members else None
            for i in rows_p:
                i = int(i)
                if not mask[i, k]:
                    continue
                m = [j for j in members if j != i]
                if not m:
                    no_anchor += 1
                    continue
                A[i, k] = ((tot - Z1[i]) / (len(members) - 1) if i in members else tot / len(members)).astype(np.float16)
    log0(f"anchors built: {nT} tries x {K} slots; available candidates without an anchor (only flagged peers): {no_anchor}")
    Hg = torch.from_numpy(H).to(dev)
    mu_g, sd_g = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    Dg = (torch.from_numpy(Dsc).to(dev).float() - torch.from_numpy(dmu).to(dev)) / torch.from_numpy(dsd).to(dev)
    Dg = torch.cat([Dg, torch.zeros(1, nL, D, device=dev)]).half()
    Ag = torch.from_numpy(A).to(dev)
    del A
    TRY = torch.from_numpy(tri).to(dev)
    DR, MK, TG, LC = (torch.from_numpy(x).to(dev) for x in (D_rows, mask, target, lcount))
    u_right = float(np.mean([y for s, y in unmatched if s == "train"])) if unmatched else 0.0

    need = {"desc": ["d"], "peer": ["a"], "both": ["d", "a"]}[args.target]

    def inputs(r):
        i = TRY[r]
        h = (Hg[r].float() - mu_g) / sd_g
        c = {}
        if "d" in need:
            c["d"] = Dg[DR[i]].float()
        if "a" in need:
            c["a"] = Ag[i].float()
        return h, c, MK[i], LC[i], TG[i]

    def row_losses(model, rows):
        out = []
        with torch.no_grad():
            for b in range(0, len(rows), 8192):
                h, c, mk, lc, tg = inputs(torch.as_tensor(rows[b: b + 8192], device=dev))
                lg = model.logits(h, c, mk, lc) if isinstance(model, Forecast2) else model.logits(None, None, mk, lc)
                out.append(nn.functional.cross_entropy(lg, tg, reduction="none"))
        return torch.cat(out).cpu().numpy()

    def refit2(model, rows):
        """L-BFGS on alpha, b, beta (or the count-only guess's beta, b) over rows, all else frozen."""
        r = torch.as_tensor(rows, device=dev)
        i = TRY[r]
        mk, lc, tg = MK[i], LC[i], TG[i]
        if isinstance(model, Forecast2):
            with torch.no_grad():
                S0 = torch.cat([model.scores(*inputs(r[b: b + 8192])[:2]) for b in range(0, len(r), 8192)])
            loss = lambda: nn.functional.cross_entropy(model.combine(S0, mk, lc), tg)
        else:
            loss = lambda: nn.functional.cross_entropy(model.logits(None, None, mk, lc), tg)
        opt = torch.optim.LBFGS(model.scalars(), lr=1, max_iter=200, line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad()
            l = loss()
            l.backward()
            return l

        opt.step(cl)

    # two-fold split of the checking problems (fixed for every model of this call)
    up = np.unique(pid_rows[va])
    half = set(np.random.default_rng(0).permutation(up)[: len(up) // 2])
    in_a = np.array([p in half for p in pid_rows[va]])

    def twofold(model):
        L = np.zeros(len(va), np.float32)
        for fit_m, score_m in ((in_a, ~in_a), (~in_a, in_a)):
            m2 = copy.deepcopy(model)
            refit2(m2, va[fit_m])
            L[score_m] = row_losses(m2, va[score_m])
        return L

    iv = TRY[torch.as_tensor(va, device=dev)]
    scored = ((TG[iv] < K) & (MK[iv, :K].sum(1) >= 2)).cpu().numpy()  # as the readouts: answer reached by another try, 2+ real candidates
    st_va = stage_of[va]
    ug = np.unique(grp_rows[va])
    gi = np.searchsorted(ug, grp_rows[va])
    boots = np.random.default_rng(0).integers(len(ug), size=(1000, len(ug)))

    def boot(x, sel):
        sums = np.bincount(gi[sel], weights=x[sel], minlength=len(ug))
        cnt = np.bincount(gi[sel], minlength=len(ug)).astype(float)
        m = sums[boots].sum(1) / np.maximum(cnt[boots].sum(1), 1)
        return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]

    def row_losses2(model, rows):
        """per-row loss over all options, and among the real candidates only (NaN when the target is a special option)."""
        la, lr = [], []
        with torch.no_grad():
            for b in range(0, len(rows), 8192):
                h, c, mk, lc, tg = inputs(torch.as_tensor(rows[b: b + 8192], device=dev))
                lg = model.logits(h, c, mk, lc) if isinstance(model, Forecast2) else model.logits(None, None, mk, lc)
                la.append(nn.functional.cross_entropy(lg, tg, reduction="none"))
                lgr = lg.clone()
                lgr[:, K:] = float("-inf")
                l = nn.functional.cross_entropy(lgr, torch.where(tg < K, tg, torch.zeros_like(tg)), reduction="none")
                lr.append(torch.where(tg < K, l, torch.full_like(l, float("nan"))))
        return torch.cat(la).cpu().numpy(), torch.cat(lr).cpu().numpy()

    if args.eval_only:
        wr = pd.read_parquet(args.eval_only).set_index(["prompt_id", "g"])
        w = wr.reindex(pd.MultiIndex.from_arrays([meta.prompt_id.values[tri[va]], meta.g.values[tri[va]]]))
        written = (w.t_written.values >= 0) & (tt[va] >= w.t_written.values)
        short = w.ans_len.values <= 2
        rows_out = {}
        for tag in ("k0", "s0", "c0", "r0"):
            ck = torch.load(OUT / f"model_{tag}.pt", weights_only=False)
            model = CountOnly() if ck["kind"] == "count_only" else Forecast2(nL, args.target, D=D, counts=ck["counts"])
            model.load_state_dict(ck["state"])
            model = model.to(dev).eval()
            La, Lr = np.zeros(len(va), np.float32), np.zeros(len(va), np.float32)
            for fit_m, score_m in ((in_a, ~in_a), (~in_a, in_a)):
                m2 = copy.deepcopy(model)
                refit2(m2, va[fit_m])
                La[score_m], Lr[score_m] = row_losses2(m2, va[score_m])
            rows_out[tag] = (La, Lr)
        np.savez(OUT / "rows_eval.npz", va=va, written=written, short=short, scored=scored, stage=st_va.astype(str),
                 **{f"{t}_{k}": v for t, (a, r) in rows_out.items() for k, v in (("all", a), ("real", r))})
        groups = {"all scored rows": np.ones(len(va), bool), "written, longer": written & ~short, "not written, longer": ~written & ~short,
                  "written, 1-2 characters": written & short, "not written, 1-2 characters": ~written & short}
        rep = {}
        for tag in ("s0", "c0", "r0"):
            for nm in ["T1"] + [x[0] for x in STAGES] + ["all"]:
                stg = (st_va == nm) if nm != "all" else np.ones(len(va), bool)
                for gname, gm in groups.items():
                    sel = scored & stg & gm
                    if not sel.any():
                        continue
                    da, dr = rows_out[tag][0] - rows_out["k0"][0], rows_out[tag][1] - rows_out["k0"][1]
                    rep.setdefault(tag, {}).setdefault(nm, {})[gname] = {
                        "rows": int(sel.sum()), "gain_all_options": round(float(da[sel].mean()), 4), "gain_all_options_ci95": boot(da, sel),
                        "gain_real_candidates": round(float(dr[sel].mean()), 4), "gain_real_candidates_ci95": boot(dr, sel)}
        (OUT / "split_report.json").write_text(json.dumps(rep, indent=1))
        for nm in ("25-50%", "50-75%", "75-100%"):
            log0(f"c0 {nm}: " + "; ".join(f"{g} ({v['rows']}) all {v['gain_all_options']:+.3f}{v['gain_all_options_ci95']} real {v['gain_real_candidates']:+.3f}{v['gain_real_candidates_ci95']}"
                                         for g, v in rep["c0"][nm].items() if g != "all scored rows" and "1-2" not in g))
        return

    k_trained, L_k = None, None
    for seed, kind in runs:
        tag = {"forecast": "s", "counts": "c", "random": "r", "count_only": "k"}[kind] + str(seed)
        log = lambda *a: print(f"[train2 {OUT.name} {tag}]", *a, flush=True)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        t1 = time.time()
        model = (CountOnly() if kind == "count_only" else Forecast2(nL, args.target, D=D, counts=kind in ("counts", "random"))).to(dev)
        if kind in ("counts", "random"):
            model.beta.data.copy_(k_trained["beta"]), model.b.data.copy_(k_trained["b"])
        few = {id(p) for p in model.scalars()} | ({id(p) for p in model.mixes()} if isinstance(model, Forecast2) else set())
        groups = [{"params": [p for p in model.parameters() if id(p) not in few], "lr": args.lr, "weight_decay": args.wd},
                  {"params": [p for p in model.parameters() if id(p) in few], "lr": args.scalar_lr, "weight_decay": 0.0}]
        opt = torch.optim.AdamW([g for g in groups if g["params"]])

        def batch_loss(rows):
            h, c, mk, lc, tg = inputs(torch.as_tensor(rows, device=dev))
            lg = model.logits(h, c, mk, lc) if isinstance(model, Forecast2) else model.logits(None, None, mk, lc)
            return nn.functional.cross_entropy(lg, tg)

        def val_loss():
            return float(row_losses(model, va).mean())

        curve, best, best_step, best_state = [], float("inf"), None, None
        is_check = lambda s: s == 0 or (s <= 100 and s % 5 == 0) or s % args.eval_every == 0
        if kind == "random":
            best_state, best_step = copy.deepcopy(model.state_dict()), 0
        else:
            model.train()
            for step in range(0, args.max_steps + 1):
                if step > 0:
                    l = batch_loss(rng.choice(tr, args.batch, replace=False))
                    opt.zero_grad(set_to_none=True)
                    l.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                    opt.step()
                if is_check(step):
                    model.eval()
                    v = val_loss()
                    model.train()
                    curve.append({"step": step, "train_loss": float(l) if step > 0 else None, "val_loss": v})
                    if v < best - 1e-4:
                        best, best_step, best_state = v, step, copy.deepcopy(model.state_dict())
                    elif step - best_step >= args.patience_steps:
                        break
        model.load_state_dict(best_state)
        model.eval()
        L2 = twofold(model)  # honest per-row checking losses
        mixes = {n: torch.softmax(p.detach(), 0).cpu().tolist() for n, p in model.named_parameters() if n.startswith("mix_")}
        refit2(model, va)  # the saved model: scalars refit on all checking problems
        rep = {"best_step": best_step, "minutes": (time.time() - t1) / 60, "layer_mix": mixes, "curve": curve,
               "scalars_after_refit": {n: p.detach().cpu().tolist() for n, p in model.named_parameters() if n in ("alpha", "b", "beta")},
               "stages": {}}
        if kind == "count_only":
            L_k = L2
            k_trained = {"beta": best_state["beta"].clone(), "b": best_state["b"].clone()}  # training-split fit
        for nm in ["T1"] + [s[0] for s in STAGES] + ["all"]:
            sel = (st_va == nm) if nm != "all" else np.ones(len(va), bool)
            for which, s_ in (("all rows", sel), ("scored rows", sel & scored)):
                d = L2 - L_k
                rep["stages"].setdefault(nm, {})[which] = {
                    "rows": int(s_.sum()), "loss_twofold": round(float(L2[s_].mean()), 4),
                    "gain_vs_count_only": round(float(d[s_].mean()), 4), "gain_ci95": boot(d, s_)}
        (OUT / f"train_{tag}.json").write_text(json.dumps(rep, indent=1))
        torch.save({"state": model.state_dict(), "kind": kind, "target": args.target, "layers": LS, "counts": kind in ("counts", "random"),
                    "mu": mu, "sd": sd, "dmu": dmu, "dsd": dsd, "amu": amu, "asd": asd, "unmatched_grade": u_right}, OUT / f"model_{tag}.pt")
        s50 = rep["stages"]["50-75%"]["scored rows"]
        log(f"best step {best_step}, {rep['minutes']:.1f} min; mixes {mixes}; 50-75% scored rows: loss {s50['loss_twofold']}, "
            f"gain vs count-only {s50['gain_vs_count_only']:+.4f} {s50['gain_ci95']}")
    log0(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
