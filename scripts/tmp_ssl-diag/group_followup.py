"""Follow-up on the group value probe (branch ssl-diag, exploratory), from the saved distances:
(1) best blend V = U + beta (E - U) per estimator E (beta fit on the train split; test MSE against the uniform mean U);
(2) kernel-free size: within-problem AUROC that two running tries with the same outcome are closer than two with
    different outcomes (pairs of pairs inside one problem, both tries running at t);
(3) <f>/inv_all: Hista's rule (inverse distance over all 7 other tries) on every distance, the content controls for
    hista_exact;
for two outcome definitions: y16 = graded at the 16,384-token rollout cap (as stored), y8 = also failed when longer than
the 8,192-token RL cap (problems without a solved try under y8 are left out).
Shapes: P = problems, N = tries (8)."""
import json
import sys

import numpy as np

sys.path.insert(0, "/n/home03/kzheng/shape-rl-ssl-diag/scripts/tmp_ssl-diag")
import group_value_probe as g

R = sys.argv[1]
data = {s: dict(np.load(f"{R}/{s}/distances.npz", allow_pickle=True)) for s in ("train", "test")}
for z in data.values():
    z["y16"], z["y8"] = z["y"], z["y"] * (z["L"] <= 8192)
FE = [f for f in g.FEATS if f != "post_raw"]
EST = ([("survivors", "survivors", None, 0)] + [(f"{f}/{r}{k or ''}", r, f, k) for f in FE for r, k in (("knn", 3), ("inv", 0))]
       + [(f"{f}/inv_all", "hista", f, 0) for f in FE] + [("hista_exact", "hista", "post_raw", 0)])


def W_of(z, p_i, t, rule, f, k):
    surv = z["L"] > t
    return np.stack([g.weights(z["D"][p, p_i, g.FEATS.index(f)] if f else None, surv[p], rule, k) for p in range(len(z["L"]))])


def auroc(z, p_i, t, f, yk):
    vals = []
    for p in range(len(z["L"])):
        run = np.where(z["L"][p] > t)[0]
        Dp = z["D"][p, p_i, g.FEATS.index(f)]
        pairs = [(i, j) for a, i in enumerate(run) for j in run[a + 1:]]
        d = {True: [], False: []}
        for i, j in pairs:
            d[bool(z[yk][p, i] == z[yk][p, j])].append(0.5 * (Dp[i, j] + Dp[j, i]))
        if d[True] and d[False]:
            s_, d_ = np.array(d[True])[:, None], np.array(d[False])[None]
            vals.append(float(((s_ < d_) + 0.5 * (s_ == d_)).mean()))
    return float(np.mean(vals)), len(vals)


res = {}
for p_i, t in enumerate(g.POS[1:], 1):
    WU = {s: W_of(z, p_i, t, "uniform", None, 0) for s, z in data.items()}
    for name, rule, f, k in EST:
        WE = {s: W_of(z, p_i, t, rule, f, k) for s, z in data.items()}
        for yk in ("y16", "y8"):
            r = {}
            for s, z in data.items():
                keep = (z[yk].sum(1) > 0) & (z[yk].sum(1) < z[yk].shape[1])
                m = (z["L"] > t) & keep[:, None]
                Y = z[yk]
                U, E = np.einsum("pij,pj->pi", WU[s], Y)[m], np.einsum("pij,pj->pi", WE[s], Y)[m]
                r[s] = (Y[m] - U, E - U)
            beta = float((r["train"][0] * r["train"][1]).sum() / max((r["train"][1] ** 2).sum(), 1e-12))
            res_te, z_te = r["test"]
            row = {"uniform": float((res_te ** 2).mean()), "estimator": float(((res_te - z_te) ** 2).mean()), "beta": beta,
                   "blend": float(((res_te - beta * z_te) ** 2).mean()), "n_scored": int(len(res_te))}
            if f:
                row["pair_auroc"], row["pair_auroc_problems"] = auroc(data["test"], p_i, t, f, yk)
            res[f"{yk}/t{t}/{name}"] = row
            print(f"[follow] {yk} t {t:>4} {name:>16}: uniform {row['uniform']:.4f} est {row['estimator']:.4f} blend {row['blend']:.4f} "
                  f"(beta {beta:+.2f}) n {row['n_scored']}" + (f" | pair AUROC {row['pair_auroc']:.3f}" if f else ""), flush=True)
with open(f"{R}/followup.json", "w") as fh:
    json.dump(res, fh, indent=1)
