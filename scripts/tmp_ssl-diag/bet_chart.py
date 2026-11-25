"""The fate chart, read again on a trained representation (the last test of the bet; branch ssl-diag; registered in
STATE.md on 2026-11-12 before it ran). Reads a scoring cache of bet_cache.py: for each try, at the positions of the
forward clock where it has not started its first answer, three slots: `space` (the arm's own space: the bet's
projection, or the twin's score in coordinate 0), `adapted24` (the adapted layer-24 state) and `frozen24` (the frozen
layer-24 state, the input of the comparators on the same tries).

Every line is the within-problem AUROC of fate_chart.py (its functions are copied here unchanged): the chance that a try
whose first answer is correct outscores a same-problem try whose first answer is wrong, both present at the position;
pairs pooled over problems; 500 bootstraps over near-duplicate components. States are centred within the problem over
its tries present. Each line is read on all pairs and on the "voted" pairs, the pair set of the earlier bar: the pairs
whose other tries of the problem hold both outcomes.
Lines per slot:
  supervised     ridge from the centred state to the centred outcome, 5 folds by near-duplicate component
  length         ridge forecast of log(tokens left to the first answer) from the centred state; score = minus the forecast
  length_oracle  minus the true number of tokens left to the first answer: the ceiling of any length forecast
  siblings       the same-problem vote with the compared pair left out (cosine, standardized over the voters present)
  others         the weighted nearest-neighbour vote of other folds' problems (k = 20, temperature 0.07)
  score          twin only, slot `space`: the head's score as it is
Validity: in a pooled folder two adapters wrote the trained slots, so only their within-problem lines can be read
(siblings, score); their cross-problem lines (supervised, length, others) mix two spaces. Every frozen24 line is valid.
Verdict (registered): at 1,024 tokens, voted pairs, per stratum. The arm's line (bet: siblings on `space`; twin: score)
is ABOVE THE BAR if its 95% interval lies wholly above the upper ends of the intervals of the frozen supervised line
and the frozen length forecast; it is a LENGTH forecast if it also fails to lie wholly above the true-tokens-left
line's interval. The registered stratum is MATH Level 5; competition math is the replication.
Usage: python bet_chart.py DIR ARM [OUT/smoke_ARM.json]   (ARM bet | twin; writes DIR/bet_chart.json; with the smoke file it also
asserts that the chart reproduces the fit check of bet_train.py on the smoke problems)
Shapes: P = problems, G = 8 tries, n = anchors of the column, D = hidden size.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT, ARM, SMOKE_JSON = Path(sys.argv[1]), sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
assert ARM in ("bet", "twin")
TS, SLOTS, G, NF, NB, K, TEMP = (16, 32, 64, 128, 256, 512, 1024), ("space", "adapted24", "frozen24"), 8, 5, 500, 20, 0.07
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
log = lambda *a: print("[bet chart]", *a, flush=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)

shards = sorted(int(f.stem.split("_")[1]) for f in OUT.glob("done_*"))
metas, idxs, mms = [], [], {}
for s in shards:
    m = pd.read_parquet(OUT / f"meta_{s}.parquet")
    ix = pd.read_parquet(OUT / f"index_{s}.parquet")
    ix = ix.assign(shard=s, srow=np.arange(len(ix)), tid=sum(len(x) for x in metas) + ix["try"].values)  # tid: row of the try in `meta`
    metas.append(m)
    idxs.append(ix)
    mms[s] = np.load(OUT / f"states_{s}.npy", mmap_mode="r")
meta, idx = pd.concat(metas, ignore_index=True), pd.concat(idxs, ignore_index=True)
pcode, puniq = pd.factorize(meta.prompt_id)
P = len(puniq)
gperm = {g: i for i, g in enumerate(rng.permutation(meta.group.unique()))}
fold_p = np.zeros(P, int)
fold_p[pcode] = [gperm[g] % NF for g in meta.group]
level_p = np.empty(P, object)
level_p[pcode] = meta.level.values
strata = {"Level 5": level_p == "Level 5", "Levels 1-4": np.isin(level_p, ["Level 1", "Level 2", "Level 3", "Level 4"]),
          "Competition": level_p == "Competition", "all": np.ones(P, bool)}
a = meta[meta.has_box.astype(bool)]  # suspect answer keys: 5 or more of the 8 tries give one first answer and the key marks it wrong
top = a.groupby(["prompt_id", "ans"]).agg(n=("y1", "size"), ok=("y1", "max")).reset_index().sort_values("n").groupby("prompt_id").tail(1)
suspect = np.isin(puniq, top[(top.n >= 5) & ~top.ok.astype(bool)].prompt_id)
strata["Competition, keys not contradicted"] = strata["Competition"] & ~suspect
strata = {n: m for n, m in strata.items() if m.any()}
gcode = np.zeros(P, int)  # near-duplicate component of each problem: the unit of the bootstrap
gcode[pcode] = pd.factorize(meta.group)[0]
Y = np.zeros((P, G), np.float32)
Y[pcode, meta.g.values] = meta.y1.values
T1 = np.zeros((P, G), np.float32)
T1[pcode, meta.g.values] = meta.T1.values
k1 = Y.sum(1)
Yt, Tt = torch.as_tensor(Y, device=dev), torch.as_tensor(T1, device=dev)
log(f"arm {ARM}; {len(shards)} shards, {P} problems, {len(meta)} tries; mixed problems "
    + ", ".join(f"{n} {int(((k1 > 0) & (k1 < G))[m].sum())}" for n, m in strata.items()))


def pair_counts(d, M, pm=None):
    """d [P, G, G] (score of the row try minus the column try), M [P, G] present, pm [P, G, G] pairs to keep
    -> [P, 2]: (wins of correct over wrong tries, with ties as 1/2; pairs)."""
    pair = (M & (Yt > 0.5)).float()[:, :, None] * (M & (Yt < 0.5)).float()[:, None, :]
    if pm is not None:
        pair = pair * pm
    return torch.stack([(((d > 0).float() + 0.5 * (d == 0).float()) * pair).sum((1, 2)), pair.sum((1, 2))], 1).cpu().numpy()


per_try = lambda S: S[:, :, None] - S[:, None, :]  # a score per try [P, G] -> the pair differences


def summarize(c):
    out = {}
    for name, m in strata.items():
        cc = c[m]
        if cc[:, 1].sum() == 0:
            out[name] = {"auroc": None, "problems": 0, "pairs": 0}
            continue
        gc = np.zeros((gcode.max() + 1, 2))  # near-duplicate components are resampled together
        np.add.at(gc, gcode[m], cc)
        gc = gc[gc[:, 1] > 0]
        w = rng.multinomial(len(gc), np.ones(len(gc)) / len(gc), size=NB)
        with np.errstate(invalid="ignore"):
            b = (w @ gc[:, 0]) / (w @ gc[:, 1])
        out[name] = {"auroc": float(cc[:, 0].sum() / cc[:, 1].sum()), "ci95": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
                     "problems": int((cc[:, 1] > 0).sum()), "pairs": int(cc[:, 1].sum())}
    return out


def ridge_path(X, y):
    """-> function lam_rel -> weights, from one eigendecomposition of X'X (lam = lam_rel x mean eigenvalue); y [n] or [n, K]."""
    ev, V = torch.linalg.eigh(X.T @ X)
    b = V.T @ (X.T @ y)
    return lambda lam: V @ (b / (ev + lam * ev.mean()).reshape(-1, *[1] * (b.dim() - 1)))


def crossfit_ridge(X, y, fold, select):
    """Ridge scores for every row from the folds that do not hold it; strength chosen on one validation fold by `select`
    (a function of the validation predictions and rows, larger = better)."""
    out = torch.zeros_like(y)
    for f in range(NF):
        te, va = fold == f, fold == (f + 1) % NF
        tr = ~te & ~va
        path = ridge_path(X[tr], y[tr])
        best = max(LAMS, key=lambda lam: select(X[va] @ path(lam), va))
        out[te] = X[te] @ ridge_path(X[~te], y[~te])(best)
    return out


centred = lambda X, M: (X - X.sum(1, keepdim=True) / M.sum(1, keepdim=True).clamp(min=1)[..., None]) * M[..., None]  # over the tries in M


def column_states(rows, li, centre=True):
    """rows (tid, shard, srow) of one column -> p, g [n] (problem and try of each row), M [P, G] present,
    Xp [P, G, D] states of slot li, centred over the problem's tries present (or as cached)."""
    X = torch.empty((len(rows), mms[shards[0]].shape[2]), dtype=torch.float32)
    for s in shards:  # read each shard's rows in file order
        sel = np.flatnonzero(rows.shard.values == s)
        o = np.argsort(rows.srow.values[sel])
        X[sel[o]] = torch.from_numpy(np.asarray(mms[s][rows.srow.values[sel][o], li], dtype=np.float32))
    p = torch.as_tensor(pcode[rows.tid.values], device=dev)
    g = torch.as_tensor(meta.g.values[rows.tid.values], device=dev)
    M = torch.zeros((P, G), dtype=torch.bool, device=dev)
    M[p, g] = True
    Xp = torch.zeros((P, G, X.shape[1]), device=dev)
    Xp[p, g] = X.to(dev)
    return p, g, M, centred(Xp, M) if centre else Xp


def vote(S, Mref, standardize):
    """The same-problem vote with the compared pair left out. S [P, a, j]: similarity of try a to reference try j;
    Mref [P, G]: the tries that may vote. For a pair (a, b) the voters are the reference tries other than a and b, and
    the score of a is the sum over them of S[a, j] (standardized over the voters first if `standardize`) x (outcome_j -
    the voters' mean outcome). -> d [P, a, b]: score of a minus score of b; info [P, a, b]: the voters hold both outcomes."""
    S = S[:, :, None, :]
    eye = torch.eye(G, dtype=torch.bool, device=dev)
    W = (Mref[:, None, None, :] & ~eye[None, :, None, :] & ~eye[None, None, :, :]).float()  # [P, a, b, j]: j may vote, not a, not b
    n = W.sum(-1, keepdim=True).clamp(min=1)
    dy = (Yt[:, None, None, :] - (W * Yt[:, None, None, :]).sum(-1, keepdim=True) / n) * W
    sc = (S * dy).sum(-1)  # [P, a, b]: a's score when compared with b
    if standardize:
        sd = ((((S - (S * W).sum(-1, keepdim=True) / n) ** 2) * W).sum(-1) / n[..., 0]).sqrt()
        sc = torch.where(sd > 1e-6, sc / sd.clamp(min=1e-6), torch.zeros_like(sc))
    return sc - sc.transpose(1, 2), dy.abs().sum(-1) > 0


Mall = torch.as_tensor(T1 > 0, device=dev)  # every try of the problem that wrote anything
voted = vote(torch.zeros((P, G, G), device=dev), Mall, False)[1].float()  # pairs whose other tries hold both outcomes
res = {"arm": ARM, "problems": int(P), "tries": int(len(meta)), "positions": list(TS), "shards": shards, "slots": {}}
for li, slot in enumerate(SLOTS):
    res["slots"][slot] = {}
    for t in TS:
        rows = idx[idx.t == t]
        if len(rows) < 100:
            continue
        p, g, M, Xp = column_states(rows, li)
        cnt = M.sum(1, keepdim=True).clamp(min=1)
        yc = (Yt - (Yt * M).sum(1, keepdim=True) / cnt) * M
        Xc, fold = Xp[p, g], torch.as_tensor(fold_p, device=dev)[p]
        scat = lambda v: torch.zeros((P, G), device=dev).index_put((p, g), v)
        lines = {}

        def auc_val(pred, va):  # pooled within-problem AUROC of the validation rows' predictions
            Sv, Mv = torch.zeros((P, G), device=dev), torch.zeros((P, G), dtype=torch.bool, device=dev)
            Sv[p[va], g[va]], Mv[p[va], g[va]] = pred, True
            c = pair_counts(per_try(Sv), Mv)
            return c[:, 0].sum() / max(c[:, 1].sum(), 1)

        lines["supervised"] = per_try(scat(crossfit_ridge(Xc, yc[p, g], fold, auc_val)))
        left = torch.log((Tt - t).clamp(min=0) + 1.0) * M
        lc = (left - left.sum(1, keepdim=True) / cnt) * M
        lines["length"] = per_try(-scat(crossfit_ridge(Xc, lc[p, g], fold, lambda pred, va: -float(((pred - lc[p, g][va]) ** 2).mean()))))
        lines["length_oracle"] = per_try(-Tt)
        Xn = torch.nn.functional.normalize(Xp, dim=-1)
        lines["siblings"], _ = vote(Xn @ Xn.transpose(1, 2), M, True)
        Xu, yu = torch.nn.functional.normalize(Xc, dim=-1), yc[p, g]
        knn = torch.zeros(len(p), device=dev)
        for f in range(NF):
            te, bank = (fold == f).nonzero()[:, 0], (fold != f).nonzero()[:, 0]
            Xb, yb = Xu[bank], yu[bank]
            for a0 in range(0, len(te), 2048):
                sim, nb = (Xu[te[a0: a0 + 2048]] @ Xb.T).topk(min(K, len(bank)), dim=1)
                w = torch.exp(sim / TEMP)
                knn[te[a0: a0 + 2048]] = (w * yb[nb]).sum(1) / w.sum(1)
        lines["others"] = per_try(scat(knn))
        if slot == "space" and ARM == "twin":
            lines["score"] = per_try(column_states(rows, li, centre=False)[3][..., 0])
        e = {"anchors": int(len(rows)), "share_correct": float(Yt[M].mean())}
        for name, d in lines.items():
            e[name] = summarize(pair_counts(d, M))
        e["voted"] = {name: summarize(pair_counts(d, M, voted)) for name, d in lines.items()}
        res["slots"][slot][str(t)] = e
        ci = lambda x: "none" if x["auroc"] is None else f"{x['auroc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
        for st in strata:
            log(f"{slot:>9} {t:>5} voted pairs, {st} ({e['voted']['supervised'][st]['problems']} problems): "
                + ", ".join(f"{n} {ci(e['voted'][n][st])}" for n in lines))
        (OUT / "bet_chart.json").write_text(json.dumps(res, indent=1))

# ---- the registered verdict: 1,024 tokens, voted pairs
key = "siblings" if ARM == "bet" else "score"
res["verdict"] = {}
if "1024" in res["slots"]["space"]:
    arm_e, fro_e = res["slots"]["space"]["1024"]["voted"], res["slots"]["frozen24"]["1024"]["voted"]
    for st in strata:
        x, comps = arm_e[key][st], {"frozen supervised": fro_e["supervised"][st], "frozen length forecast": fro_e["length"][st]}
        orc = fro_e["length_oracle"][st]
        if x["auroc"] is None or any(c["auroc"] is None for c in comps.values()):
            continue
        above = x["ci95"][0] > max(c["ci95"][1] for c in comps.values())
        beyond_length = x["ci95"][0] > orc["ci95"][1]
        v = "ABOVE THE BAR" if above and beyond_length else "LENGTH" if above else "NOT ABOVE"
        res["verdict"][st] = {"line": key, "reading": v, "arm": x, "true_tokens_left": orc, **comps}
        log(f"VERDICT {st} ({x['problems']} problems, {x['pairs']} pairs): {ARM} {key} {x['auroc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]; "
            + "; ".join(f"{n} {c['auroc']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]" for n, c in comps.items())
            + f"; true tokens left {orc['auroc']:.3f} [{orc['ci95'][0]:.3f}, {orc['ci95'][1]:.3f}] -> {v}")
(OUT / "bet_chart.json").write_text(json.dumps(res, indent=1))
if SMOKE_JSON:  # the smoke's own fit check and this chart must agree on the same 30 problems (float16 states here)
    mine = json.loads(Path(SMOKE_JSON).read_text())["insample"]["1024"]
    here = res["slots"]["space"]["1024"]["voted"][key]["all"]
    log(f"smoke: fit check of bet_train.py at 1,024 tokens {mine['auroc']:.3f} on {mine['pairs']} pairs; this chart {here['auroc']:.3f} on {here['pairs']} pairs")
    assert mine["pairs"] == here["pairs"] and abs(mine["auroc"] - here["auroc"]) < 0.02, "the training script's readout and the chart disagree"
