"""When does a try's fate become visible in the representation? (branch ssl-diag; the one chart of the direction locked on
2026-11-11, proposal_amendments.md). Reads the cache of fate_cache.py (MATH train by level; first-answer rule).

Two clocks. Forward: at each response position t in TS, the anchors are the tries that have not started their first
answer (T1 >= t; a rule that uses the prefix only). Backward: at r in BACK tokens before the first answer, the anchors
are the tries that give an answer and are at least 16 tokens in (state = the last cached position at or before T1 - r;
"end" = the state that has read everything before the answer). The backward clock picks positions by the future, so it
shows where the information sits, not what an estimator may use, and its tries sit at different positions: read it
against length_oracle. Every line is read by the within-problem AUROC: the chance that a try whose first answer is
correct outscores a same-problem try whose first answer is wrong, both present in the column (pairs pooled over
problems; 500 bootstraps over near-duplicate problem groups). States are centred within the problem over its tries
present. When the cache holds the tries' first answers, one more stratum leaves out the problems whose tries agree (5
or more of 8) on an answer the key marks wrong: a wrong key or a shared misconception.
Lines (no line sees the anchor's own outcome or anything of the anchor after its state):
  supervised  ridge from the centred state to the centred outcome, 5 folds by near-duplicate problem group (strength
              picked on one held-out fold); the supervised comparator
  siblings    same-problem vote, with the compared pair left out: for tries a and b, each scores as the sum over the
              other tries present of cosine similarity (standardized over them) x (their outcome - their mean
              outcome). Chance is exactly 0.5. (The first version let a and b vote for each other, which makes the
              correct try of two similar tries lose: it read 0.43 at t = 16.) Pairs whose other tries all share one
              outcome are ties; siblings_informative leaves those pairs out.
  others      other-problem vote: the customary weighted nearest-neighbour probe (k = 20, temperature 0.07, cosine)
              against the same column's states of the other folds' problems; score = weighted mean of the neighbours'
              centred outcomes
  length      forward clock only: ridge forecast of log(tokens left to the first answer) from the centred state (a
              label-free target), score = minus the forecast
  length_oracle  minus the true number of tokens to the first answer: the ceiling of any length forecast
  heading     forward clock only; the first form of the bet (registered in STATE.md, 2026-11-11 19:29). A linear map from
              the centred state at t to the try's own pre-answer state (unit norm, centred over the problem's tries) is
              fit without rewards on the other folds' problems (ridge; strength picked by held-out squared error). A
              pair a, b is scored by <predicted ending of a - predicted ending of b, sum over the other tries j of
              (outcome_j - their mean outcome) x ending_j>: does the predicted difference point from the wrong other
              tries' endings to the correct ones? The other tries are all tries of the problem but a and b.
  heading_ceiling  the same score with the true endings of a and b: what a perfect forecast of the ending would give
  own_ending_top1  diagnostic only: how often the predicted ending picks the try's own ending among its problem's tries
Under "voted", every line is also read on the pairs where the heading vote can speak: the other tries hold both outcomes.
Reported for Level 5, Levels 1-4 and all levels (MATH), or per level label (another set, such as competition math), for
each cached layer; each point with its number of problems with pairs (thin points are not to be read).
That the cached rows belong to the tries the index names is checked by fate_rowcheck.py (identical prefixes give
identical states), not here.
Usage: python fate_chart.py OUT   (writes OUT/fate_chart.json)
Shapes: P = problems, G = 8 tries, n = anchors of the column, D = hidden size.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(sys.argv[1])
TS, LAYERS, G, NF, NB, K, TEMP = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192), (16, 24, 32), 8, 5, 500, 20, 0.07
BACK = (0, 64, 128, 256, 512, 1024, 2048)
LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
log = lambda *a: print("[chart]", *a, flush=True)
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
if "Level 5" in set(level_p):  # MATH: the hard level, the rest, and all
    strata = {"Level 5": level_p == "Level 5", "Levels 1-4": np.isin(level_p, ["Level 1", "Level 2", "Level 3", "Level 4"]), "all": np.ones(P, bool)}
else:  # another set (competition math): one stratum per level label
    strata = {str(v): level_p == v for v in sorted(set(level_p))} | {"all": np.ones(P, bool)}
FIRST = next(iter(strata))
if "ans1" in meta:  # suspect answer keys: 5 or more of the 8 tries give one first answer and the key marks it wrong
    a = meta[meta.ans1.str.strip() != ""].assign(a=lambda d: d.ans1.str.strip())
    top = a.groupby(["prompt_id", "a"]).agg(n=("y1", "size"), ok=("y1", "max")).reset_index().sort_values("n").groupby("prompt_id").tail(1)
    suspect = np.isin(puniq, top[(top.n >= 5) & ~top.ok].prompt_id)
    strata[f"{FIRST}, keys not contradicted"] = strata[FIRST] & ~suspect
    log(f"problems whose tries agree (5 or more of 8) on an answer the key marks wrong: {int(suspect.sum())} ({suspect.mean():.1%})")
gcode = np.zeros(P, int)  # near-duplicate group of each problem: the unit of the bootstrap
gcode[pcode] = pd.factorize(meta.group)[0]
Y = np.zeros((P, G), np.float32)
Y[pcode, meta.g.values] = meta.y1.values
T1 = np.zeros((P, G), np.float32)
T1[pcode, meta.g.values] = meta.T1.values
k1 = Y.sum(1)
Yt, Tt = torch.as_tensor(Y, device=dev), torch.as_tensor(T1, device=dev)
log(f"{len(shards)} shards, {P} problems, {len(meta)} tries; first answer correct {meta.y1.mean():.3f}; mixed problems "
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
        gc = np.zeros((gcode.max() + 1, 2))  # near-duplicate groups are resampled together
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
    Xp [P, G, D] states of layer LAYERS[li], centred over the problem's tries present (or as cached)."""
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


# columns: (label, rows, t of the forward clock or None)
hb = meta.has_box.values.astype(bool) if "has_box" in meta else np.ones(len(meta), bool)
T1a = meta.T1.values.astype(int)
cols = [(str(t), idx[idx.t == t], t) for t in TS]
for r in BACK:
    tid = np.flatnonzero(hb & ((T1a - r >= 16) if r else (T1a > 0)))
    tgt = T1a[tid] - r
    tsel = np.where(tgt >= 64, 64 * (tgt // 64), np.where(tgt >= 32, 32, 16)) if r else tgt
    rows = pd.DataFrame({"tid": tid, "t": tsel}).merge(idx, on=["tid", "t"])
    assert len(rows) == len(tid), (r, len(rows), len(tid))
    cols.append((f"end-{r}" if r else "end", rows, None))
end_rows = pd.DataFrame({"tid": np.flatnonzero(T1a > 0), "t": T1a[T1a > 0]}).merge(idx, on=["tid", "t"])  # every try's last state before its answer (or its last state)
assert len(end_rows) == int((T1a > 0).sum())

res = {"problems": int(P), "tries": int(len(meta)), "positions": list(TS), "before_answer": list(BACK), "layers": {}}
for li, layer in enumerate(LAYERS):
    res["layers"][layer] = {}
    _, _, Me, E = column_states(end_rows, li, centre=False)
    E = torch.nn.functional.normalize(E, dim=-1)  # [P, G, D]: each try's pre-answer state, unit norm (zero where the try has none)
    Ec = centred(E, Me)  # the forecast's target: the ending's deviation from the problem's mean ending
    Ecn = torch.nn.functional.normalize(Ec, dim=-1)
    ceil_d, voted = vote(E @ E.transpose(1, 2), Me, False)
    for label, rows, t in cols:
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

        # supervised comparator and the length forecast (strength picked on a validation fold: AUROC, or squared error)
        lines["supervised"] = per_try(scat(crossfit_ridge(Xc, yc[p, g], fold, auc_val)))
        if t is not None:
            left = torch.log((Tt - t).clamp(min=0) + 1.0) * M
            lc = (left - left.sum(1, keepdim=True) / cnt) * M
            lines["length"] = per_try(-scat(crossfit_ridge(Xc, lc[p, g], fold, lambda pred, va: -float(((pred - lc[p, g][va]) ** 2).mean()))))
        lines["length_oracle"] = per_try(-Tt)
        Xn = torch.nn.functional.normalize(Xp, dim=-1)
        lines["siblings"], info = vote(Xn @ Xn.transpose(1, 2), M, True)
        # others: weighted nearest neighbours among the other folds' problems
        Xu, yu = torch.nn.functional.normalize(Xc, dim=-1), yc[p, g]
        knn = torch.zeros(len(p), device=dev)
        for f in range(NF):
            te, bank = (fold == f).nonzero()[:, 0], (fold != f).nonzero()[:, 0]
            Xb, yb = Xu[bank], yu[bank]
            for a in range(0, len(te), 2048):
                sim, nb = (Xu[te[a: a + 2048]] @ Xb.T).topk(min(K, len(bank)), dim=1)
                w = torch.exp(sim / TEMP)
                knn[te[a: a + 2048]] = (w * yb[nb]).sum(1) / w.sum(1)
        lines["others"] = per_try(scat(knn))
        e = {"anchors": int(len(rows)), "share_correct": float(Yt[M].mean())}
        if t is not None:  # the bet's first form: forecast the try's own ending without rewards; the other tries' endings and outcomes vote
            Eh = crossfit_ridge(Xc, Ec[p, g], fold, lambda pred, va: -float(((pred - Ec[p, g][va]) ** 2).mean()))
            Ehp = torch.zeros_like(Xp).index_put((p, g), Eh)
            lines["heading"], _ = vote(Ehp @ E.transpose(1, 2), Me, False)
            lines["heading_ceiling"] = ceil_d
            own = (Ehp @ Ecn.transpose(1, 2)).masked_fill(~Me[:, None, :], -1e9).argmax(2) == torch.arange(G, device=dev)
            e["own_ending_top1"] = float(own[M].float().mean())
            e["own_ending_chance"] = float((1 / Me.sum(1, keepdim=True).clamp(min=1).float()).expand(-1, G)[M].mean())
            del Eh, Ehp
        for name, d in lines.items():
            e[name] = summarize(pair_counts(d, M))
        e["siblings_informative"] = summarize(pair_counts(lines["siblings"], M, info.float()))
        e["voted"] = {name: summarize(pair_counts(d, M, voted.float())) for name, d in lines.items()}
        res["layers"][layer][label] = e
        show = list(lines) + ["siblings_informative"]
        log(f"layer {layer} {label:>8}: {len(rows)} anchors; {FIRST} ({e['supervised'][FIRST]['problems']} problems with pairs; siblings_informative "
            f"{e['siblings_informative'][FIRST]['problems']}): " + ", ".join(f"{n} {e[n][FIRST]['auroc']:.3f}" for n in show if e[n][FIRST]["auroc"] is not None)
            + f" | all ({e['supervised']['all']['problems']}): " + ", ".join(f"{n} {e[n]['all']['auroc']:.3f}" for n in show if e[n]["all"]["auroc"] is not None))
        if t is not None:
            v, ci = e["voted"], lambda x: f"{x['auroc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
            log(f"layer {layer} {label:>8}: voted pairs, {FIRST} ({v['heading'][FIRST]['problems']} problems): heading {ci(v['heading'][FIRST])}, ceiling "
                f"{ci(v['heading_ceiling'][FIRST])}, supervised {ci(v['supervised'][FIRST])}, length {ci(v['length'][FIRST])}, siblings {ci(v['siblings'][FIRST])}; "
                f"own ending picked {e['own_ending_top1']:.3f} (chance {e['own_ending_chance']:.3f})")
        (OUT / "fate_chart.json").write_text(json.dumps(res, indent=1))
