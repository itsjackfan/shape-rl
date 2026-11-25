"""Step 1 of the final-state self-prediction study: does the target carry the answer before any training? (branch
ssl-diag, exploratory; registered in STATE.md 2026-11-11 before it ran.)

Target of a try (ft_common): the layer-24 output of the unadapted base model at its last response token, responses
capped at 8,192 tokens; standardized with training-problem statistics and projected on the top 256 principal directions
of the training problems' within-problem centered targets (all label-free). Similarity of an anchor try i and a peer j:
cosine of z_i - m_i and z_j - m_i, m_i = mean of the anchor's peers (fc_cos.loo_cos), so no own ending enters m_i.
Gate (fixed before the run; validation problems; the parsed answers only grade): over finished tries whose wrong answer
another finished try shares, AUROC that same-answer peers rank above different-answer peers >= 0.90, and the
anchor-swap null (the anchor's target replaced by a different-answer peer's, that peer dropped) below 0.5.
Also checks that the 24-layer trunk reproduces the full model's hidden_states[24].

Usage: python ft_target.py D OUT N_TRAIN   (writes OUT/targets_<split>.pt and OUT/ft_target.json)
Shapes: P = problems, G = tries (8), D = hidden size, Z = 256 target dims.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from ft_common import CAP, G, LAYER, build_trunk, load_tries, pick_problems, trunk_states, try_meta
from shape_rl.hidden import load_model

D, OUT, N_TRAIN = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
Z, dev = 256, "cuda"
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
pick = pick_problems(df, mc, N_TRAIN)
meta = {s: try_meta(df, pick[s], tok) for s in pick}
print("[target] problems " + " ".join(f"{s} {len(v)}" for s, v in pick.items()), flush=True)
(OUT / "problems.json").write_text(json.dumps(pick))
seq = lambda p, g: [*df.loc[p].prompt_ids, *df.loc[p].sample_ids[g][:CAP]]

model = load_model("Qwen/Qwen3.5-4B").to(dev)
with torch.no_grad():  # the trunk must reproduce hidden_states[24] of the full model
    ids = seq(pick["val"][0], 0)
    ref = model(input_ids=torch.tensor([ids], device=dev), use_cache=False, output_hidden_states=True,
                logits_to_keep=1).hidden_states[LAYER][0].float()
    dec, _ = build_trunk(model)
    got = trunk_states(dec, ids, dev).float()
    check = {"cos_min": float(F.cosine_similarity(ref, got, dim=-1).min()), "max_abs": float((ref - got).abs().max())}
print(f"[target] trunk vs full model hidden_states[{LAYER}]: {check}", flush=True)
assert check["cos_min"] > 0.9999, check


@torch.no_grad()
def encode(split):
    """-> [P, G, D] float16 final states, cached per shard of 200 problems (a requeued job resumes)."""
    out, pids = [], pick[split]
    for s0 in range(0, len(pids), 200):
        f = OUT / f"final_{split}_{s0:05d}.pt"
        if not f.exists():
            x = torch.stack([torch.stack([trunk_states(dec, seq(p, g), dev)[-1].half().cpu() for g in range(G)])
                             for p in pids[s0:s0 + 200]])
            torch.save(x, f)
            print(f"[target] {split} {min(s0 + 200, len(pids))}/{len(pids)}", flush=True)
        out.append(torch.load(f))
    return torch.cat(out)


Fx = {s: encode(s) for s in ("test", "val", "train")}
del model, dec
torch.cuda.empty_cache()

# label-free target space: standardization and principal directions from the training problems
x = Fx["train"].float()
mu, sd = x.flatten(0, 1).mean(0), x.flatten(0, 1).std(0) + 1e-3
xc = ((x - mu) / sd) - ((x - mu) / sd).mean(1, keepdim=True)
_, S, Vt = torch.linalg.svd(xc.flatten(0, 1), full_matrices=False)
basis = Vt[:Z].T  # [D, Z]
explained = float((S[:Z] ** 2).sum() / (S ** 2).sum())
Zs = {s: ((v.float() - mu) / sd) @ basis for s, v in Fx.items()}
for s in Zs:
    torch.save({"z": Zs[s].half(), "y": torch.tensor(meta[s]["y"]), "fin": torch.tensor(meta[s]["fin"]),
                "L": torch.tensor(meta[s]["L"]), "ans": meta[s]["ans"].tolist()}, OUT / f"targets_{s}.pt")
torch.save({"mu": mu, "sd": sd, "basis": basis}, OUT / "target_space.pt")


def loo_cos(a, e):
    """[P, G(i), G(j)]: cosine of a_i with e_j - mean_{h != i} e_h (a_i already centered by the anchor's peers)."""
    m = (e.sum(1, keepdim=True) - e) / (G - 1)  # [P, G(i), Z]: mean of the anchor's peers
    return F.cosine_similarity(a[:, :, None, :], e[:, None, :, :] - m[:, :, None, :], dim=-1)


def auroc(score, S, Q, anchors):
    pos, neg = Q & S, Q & ~S
    gt = (score[..., :, None] > score[..., None, :]).float() + 0.5 * (score[..., :, None] == score[..., None, :]).float()
    num, den = (gt * (pos[..., :, None] & neg[..., None, :])).sum((-2, -1)), pos.sum(-1) * neg.sum(-1)
    au = torch.where((den > 0) & anchors, num / den.clamp_min(1), torch.tensor(float("nan")))
    per_p = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in au.numpy()])
    per_p = per_p[np.isfinite(per_p)]
    boot = [per_p[rng.integers(len(per_p), size=len(per_p))].mean() for _ in range(2000)]
    return {"mean": float(per_p.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n_problems": len(per_p)}


res = {"trunk_check": check, "explained_variance": explained, "problems": {s: len(v) for s, v in pick.items()}}
for s in ("val", "test"):
    for space, z in (("pca256", Zs[s]), ("full", (Fx[s].float() - mu) / sd)):
        fin = torch.tensor(meta[s]["fin"])
        ans = meta[s]["ans"]
        S = torch.tensor(ans[:, :, None] == ans[:, None, :])
        Q = fin[:, :, None] & fin[:, None, :] & ~torch.eye(G, dtype=torch.bool)
        wrong_shared = fin & (torch.tensor(meta[s]["y"]) == 0) & (S & Q).any(-1)
        own = z - (z.sum(1, keepdim=True) - z) / (G - 1)
        sc = loo_cos(own, z)
        swap = torch.full(fin.shape, -1, dtype=torch.long)  # a random different-answer finished peer per anchor
        for p in range(len(fin)):
            for i in range(G):
                c = [m for m in range(G) if Q[p, i, m] and not S[p, i, m]]
                if c:
                    swap[p, i] = int(rng.choice(c))
        zs = torch.where((swap >= 0)[..., None], torch.gather(z, 1, swap.clamp_min(0)[..., None].expand(-1, -1, z.shape[-1])), z)
        nul = loo_cos(zs - (z.sum(1, keepdim=True) - z) / (G - 1), z)
        Qn = Q & ~(F.one_hot(swap.clamp_min(0), G).bool() & (swap >= 0)[..., None])
        res[f"{s}/{space}"] = {"all": auroc(sc, S, Q, fin), "wrong_shared": auroc(sc, S, Q, wrong_shared),
                               "swap_null": auroc(nul, S, Qn, fin & (swap >= 0))}
        r = res[f"{s}/{space}"]
        print(f"[target] {s} {space}: all {r['all']['mean']:.3f} {r['all']['ci95']} | wrong-shared {r['wrong_shared']['mean']:.3f} "
              f"{r['wrong_shared']['ci95']} n{r['wrong_shared']['n_problems']} | swap null {r['swap_null']['mean']:.3f}", flush=True)
g = res["val/pca256"]
res["gate"] = {"wrong_shared": g["wrong_shared"]["mean"], "swap_null": g["swap_null"]["mean"],
               "pass": bool(g["wrong_shared"]["mean"] >= 0.90 and g["swap_null"]["mean"] < 0.5)}
print(f"[target] GATE (validation, target space): {res['gate']}", flush=True)
(OUT / "ft_target.json").write_text(json.dumps(res, indent=1))
