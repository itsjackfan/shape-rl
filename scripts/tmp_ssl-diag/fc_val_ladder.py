"""Group readouts on the cached training and validation states, scored with the test ladder's metric (branch ssl-diag,
exploratory; the 272 test problems stay out; registered in STATE.md before it ran).

Readouts of try i at anchor k (peers j != i of the same problem; outcomes y_j graded as the cache was encoded, capped
at 8,192 tokens for an 8k cache):
  c2_sn, c2_is  f = alpha * cos(a_i - mean of the peers' anchors at all indices, e_j - mean of the peers' endings) + b,
                alpha and b from fc_cos.json (<layer>/loo_all, fitted by the label-free NCE on training problems); no
                own future enters (fc_cos.py, C2)
  raw_sn        cos(std a_i, std e_j) / tau, tau = the job's validation choice (future_contrast.json)
  new_sn        the saved critic nce_new_layer_<l>.pt, tau 1
  len_sn        the saved length critic nce_len.pt (log1p t, log1p peer length), tau 1
  traj_sn       the saved label-free trajectory projection traj_layer<l>.pt, cosine / tau (the job's validation tau)
  survivors     untrained: the mean outcome of the peers still running at the anchor's position t (group_value_probe.py;
                the plain peer mean when none runs): the length-so-far baseline
  loo           the plain mean of the peers (every ratio is to it)
Metric (future_contrast.ladder): per relative-position bin (t / response length), the class-weighted advantage
variance (solved tries weight p, failed 1 - p) over problems with a solved and a failed try in the bin, as a ratio to
loo, bootstrap over problems; paired differences c2_sn - len_sn and c2_sn - raw_sn. For an 8k cache also on the
problems where no try exceeds the cap. Design mc_like (registered 2026-11-10 16:01 EST): per problem at most 2 solved and 2
failed tries, chosen at random, as the test's Monte Carlo traces (3.4 per problem, solved share 0.56). Designs finished /
mc_like_finished (registered 2026-11-10 16:09 EST): only anchor tries that finished (reward 0 or 1, and within the cap),
as the Monte Carlo traces were picked among rewards 1 and 0 only; the peers are unchanged.
Usage: python fc_val_ladder.py D OUT  (D = cf-data dir, OUT = a future_contrast output dir; writes OUT/fc_val_ladder.json)
Shapes: P = problems, G = tries (8), K = anchors per try, D = hidden size.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from shape_rl.advantage import mlp

DD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LAYERS, K, G, Z, H = [16, 24, 32], 8, 8, 256, 2560
BINS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
CAP = 8192 if "8k" in OUT.name else 10 ** 9
rng = np.random.default_rng(0)
pick = json.loads((OUT / "problems.json").read_text())
fcj, cosj = json.loads((OUT / "future_contrast.json").read_text()), json.loads((OUT / "fc_cos.json").read_text())
df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"])
                for f in sorted(glob.glob(f"{DD}/rollout/s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
L_all = {p: np.array([len(x) for x in df.loc[p].sample_ids]) for s in ("train", "val") for p in pick[s]}
Y_all = {p: ((np.asarray(df.loc[p].sample_rewards) == 1) & (L_all[p] <= CAP)).astype(np.float32) for p in L_all}
FIN_all = {p: (np.asarray(df.loc[p].sample_rewards) != -1) & (L_all[p] <= CAP) for p in L_all}  # finished within the cap
del df
sh = {s: [torch.load(p) for p in sorted(OUT.glob(f"states_{s}_*.pt"))] for s in ("train", "val")}
A = {s: torch.cat([x["A"] for x in v]) for s, v in sh.items()}  # [P, G, K, L, D] float16
T = {s: torch.cat([x["T"] for x in v]) for s, v in sh.items()}  # [P, G, L, D]
t = {s: torch.cat([x["t"] for x in v]) for s, v in sh.items()}  # [P, G, K]
del sh
peer = ~torch.eye(G, dtype=torch.bool)


def loo_cos(a, e):
    """fc_cos.loo_cos: [P, K, G(i), G(j)] cosine of a_i with e_j - mean_{h != i} e_h."""
    M = torch.einsum("pkgd,phd->pkgh", a, e)
    Gz = torch.einsum("pgd,phd->pgh", e, e)
    rM, rG, sG = M.sum(-1), Gz.sum(-1), Gz.sum((-2, -1))
    num = M - ((rM - torch.diagonal(M, dim1=-2, dim2=-1)) / (G - 1))[..., None]
    zz = Gz.diagonal(dim1=-2, dim2=-1)
    den2 = zz[:, None, :] - 2 * (rG[:, None, :] - Gz.transpose(-2, -1)) / (G - 1) + ((sG[:, None] - 2 * rG + zz) / (G - 1) ** 2)[:, :, None]
    return num / (a.norm(dim=-1)[..., None] * den2.clamp_min(1e-12).sqrt()[:, None])


def readout(f, y, kind):
    """f [P, K, G, G] logits, y [P, G] -> V [P, K, G]."""
    w = torch.softmax(f.masked_fill(~peer, float("-inf")), -1) if kind == "sn" else f.exp() * peer
    return (w * y[:, None, None, :]).sum(-1).clamp(0, 1)


def rows_of(s):
    """per anchor: prompt_id, trace (p, g), y, rel, pass rate, within-cap flag; flattened in [P, K, G] order."""
    P = len(pick[s])
    pid = np.repeat(np.array(pick[s], dtype=object), K * G)
    g = np.tile(np.arange(G), P * K)
    Ls = np.stack([L_all[p] for p in pick[s]])  # [P, G]
    Ys = np.stack([Y_all[p] for p in pick[s]])
    tt = t[s].permute(0, 2, 1).numpy()  # [P, K, G]
    rel = (tt / np.minimum(Ls, CAP)[:, None, :]).reshape(-1)
    return pd.DataFrame({"prompt_id": pid, "trace_id": [f"{a}/{b}" for a, b in zip(pid, g)],
                         "y": np.broadcast_to(Ys[:, None, :], (P, K, G)).reshape(-1),
                         "rel": rel, "pass_rate": np.repeat(Ys.mean(1), K * G),
                         "within_cap": np.repeat(Ls.max(1) <= CAP, K * G),
                         "finished": np.broadcast_to(np.stack([FIN_all[p] for p in pick[s]])[:, None, :], (P, K, G)).reshape(-1)})


def per_problem(rows, e, e0, keep=None, mask=None):
    t_ = rows.assign(e=e, e0=e0)
    if mask is not None:
        t_ = t_[mask]
    out = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = t_[(t_.rel >= lo) & (t_.rel < hi)]
        tr = b.groupby("trace_id").agg(pid=("prompt_id", "first"), y=("y", "first"), p=("pass_rate", "first"),
                                       e=("e", "mean"), e0=("e0", "mean"))
        d = {}
        for pid, g in tr.groupby("pid"):
            s_, f_ = g[g.y == 1], g[g.y == 0]
            if len(s_) and len(f_) and (keep is None or pid in keep):
                q = g.p.iloc[0]
                d[pid] = (q * s_.e.mean() + (1 - q) * f_.e.mean(), q * s_.e0.mean() + (1 - q) * f_.e0.mean())
        out[f"{lo:.2f}-{hi:.2f}"] = d
    return out


def ratio(pp, ref=None):
    out = {}
    for b, d in pp.items():
        ids = sorted(set(d) & set(ref[b])) if ref else sorted(d)
        if not ids:
            out[b] = {"n": 0, "value": float("nan"), "ci95": [float("nan")] * 2}
            continue
        E, E0 = np.array([d[i][0] for i in ids]), np.array([d[i][1] for i in ids])
        Er = np.array([ref[b][i][0] for i in ids]) if ref else 0 * E
        f = lambda i: (E[i].sum() - Er[i].sum()) / E0[i].sum()
        boot = [f(i) for i in (rng.integers(len(ids), size=len(ids)) for _ in range(1000))]
        out[b] = {"n": len(ids), "value": float(f(np.arange(len(ids)))), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    return out


res = {"cap": CAP, "problems": {s: len(pick[s]) for s in ("train", "val")}}
for s in ("val", "train"):
    rows = rows_of(s)
    y = torch.tensor(np.stack([Y_all[p] for p in pick[s]]))  # [P, G]
    V = {}
    for li, l in enumerate(LAYERS):
        x = torch.cat([A["train"][..., li, :].flatten(0, 2), T["train"][..., li, :].flatten(0, 1)]).float()
        mu, sd = x.mean(0), x.std(0).add(1e-3)
        del x
        e = (T[s][:, :, li].float() - mu) / sd  # [P, G, D]
        a = torch.stack([(A[s][:, :, k, li].float() - mu) / sd for k in range(K)], 1)  # [P, K, G, D]
        c = cosj.get(f"layer{l}/loo_all")
        if c:
            ac = a - (a.sum((1, 2), keepdim=True) - a.sum(1, keepdim=True)) / ((G - 1) * K)
            f = c["task"]["alpha"] * loo_cos(ac, e) + c["task"]["b"]
            V[f"c2_sn/layer{l}"], V[f"c2_is/layer{l}"] = readout(f, y, "sn"), readout(f, y, "is")
            del ac, f
        tau = fcj["val"].get(f"raw_sn/layer{l}", {}).get("tau", 1.0)
        V[f"raw_sn/layer{l}"] = readout(torch.einsum("pkgd,phd->pkgh", F.normalize(a, dim=-1), F.normalize(e, dim=-1)) / tau, y, "sn")
        if (OUT / f"traj_layer{l}.pt").exists():
            gt = mlp(H, 1024, Z)
            gt.load_state_dict(torch.load(OUT / f"traj_layer{l}.pt", map_location="cpu"))
            gt.eval()
            with torch.no_grad():
                ttau = fcj["val"].get(f"traj_sn/layer{l}", {}).get("tau", 1.0)
                V[f"traj_sn/layer{l}"] = readout(torch.einsum("pkgz,phz->pkgh", F.normalize(gt(a), dim=-1), F.normalize(gt(e), dim=-1)) / ttau, y, "sn")
        st = torch.load(OUT / f"nce_new_layer_{l}.pt", map_location="cpu")
        phi, psi = mlp(H, 1024, Z), mlp(H, 1024, Z)
        phi.load_state_dict(st["mods"][0]), psi.load_state_dict(st["mods"][1])
        phi.eval(), psi.eval()
        with torch.no_grad():
            V[f"new_sn/layer{l}"] = readout(torch.einsum("pkgz,phz->pkgh", phi(a), psi(e)) / Z ** 0.5 + st["b"], y, "sn")
        del a, e
    st = torch.load(OUT / "nce_len.pt", map_location="cpu")
    ea, et = mlp(1, 64, Z), mlp(1, 64, Z)
    ea.load_state_dict(st["mods"][0]), et.load_state_dict(st["mods"][1])
    ea.eval(), et.eval()
    Ls = torch.tensor(np.stack([np.minimum(L_all[p], CAP) for p in pick[s]]), dtype=torch.float32)
    with torch.no_grad():
        V["len_sn"] = readout(torch.einsum("pkgz,phz->pkgh", ea(t[s].permute(0, 2, 1)[..., None].float().log1p()),
                                           et(Ls[..., None].log1p())) / Z ** 0.5 + st["b"], y, "sn")
    loo = ((y[:, None, None, :] * peer).sum(-1) / (G - 1)).expand(-1, K, -1)  # [P, K, G]
    run = (Ls[:, None, None, :] > t[s].permute(0, 2, 1)[..., None].float()) & peer  # [P, K, G(i), G(j)]: peer j still running at t_i
    nrun = run.sum(-1)
    V["survivors"] = torch.where(nrun > 0, (run * y[:, None, None, :]).sum(-1) / nrun.clamp_min(1), loo)
    yy = y[:, None, :].expand(-1, K, -1)
    e0 = ((yy - loo) ** 2).reshape(-1).numpy()
    subsets = {"all": (None, None)}
    if CAP < 10 ** 9:
        subsets["within_cap"] = (set(rows.prompt_id[rows.within_cap]), None)
    tr_y = rows.drop_duplicates("trace_id")
    chosen = set()
    for pid, g in tr_y.groupby("prompt_id"):
        for cls in (1, 0):
            ids = g.trace_id[g.y == cls].values
            chosen.update(rng.choice(ids, min(2, len(ids)), replace=False))
    subsets["mc_like"] = (None, rows.trace_id.isin(chosen).values)
    subsets["finished"] = (None, rows.finished.values)
    tr_f = tr_y[tr_y.finished]
    chosen_f = set()
    for pid, g in tr_f.groupby("prompt_id"):
        for cls in (1, 0):
            ids = g.trace_id[g.y == cls].values
            chosen_f.update(rng.choice(ids, min(2, len(ids)), replace=False))
    subsets["mc_like_finished"] = (None, rows.trace_id.isin(chosen_f).values)
    out = {}
    for sub, (keep, mask) in subsets.items():
        pp = {k: per_problem(rows, ((yy - v) ** 2).reshape(-1).numpy(), e0, keep, mask) for k, v in V.items()}
        out[sub] = {k: ratio(d) for k, d in pp.items()}
        for l in LAYERS:
            if f"c2_sn/layer{l}" in pp:
                out[sub][f"c2_sn/layer{l} - len_sn"] = ratio(pp[f"c2_sn/layer{l}"], pp["len_sn"])
                out[sub][f"c2_sn/layer{l} - raw_sn/layer{l}"] = ratio(pp[f"c2_sn/layer{l}"], pp[f"raw_sn/layer{l}"])
                out[sub][f"c2_sn/layer{l} - survivors"] = ratio(pp[f"c2_sn/layer{l}"], pp["survivors"])
            if f"traj_sn/layer{l}" in pp:
                out[sub][f"traj_sn/layer{l} - len_sn"] = ratio(pp[f"traj_sn/layer{l}"], pp["len_sn"])
                out[sub][f"traj_sn/layer{l} - survivors"] = ratio(pp[f"traj_sn/layer{l}"], pp["survivors"])
        for k, x in out[sub].items():
            print(f"[ladder] {s} {sub} {k}: " + " ".join(f"{b} {v['value']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] n{v['n']}"
                                                       for b, v in x.items() if b in ("0.25-0.50", "0.50-0.75", "0.75-0.90")), flush=True)
    res[s] = out
(OUT / "fc_val_ladder.json").write_text(json.dumps(res, indent=1))
