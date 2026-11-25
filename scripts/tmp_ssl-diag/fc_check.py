"""Post-hoc bounded check of the future-contrast critic on cached states (branch ssl-diag, exploratory; registered in
STATE.md 2026-11-10 15:29 EST before it ran). Train and validation problems only: the 272 test problems stay out.

Why: in future_contrast.py's 16,384-token run the critic memorized (train loss 2.83 -> 0.76, validation best 2.959 at
step 250 then up to 6.78; no information 3.014, length-only 2.988), so its null result tests nothing yet.
(a) Positive control: the same binary NCE with each try's own terminal summary as the anchor (are the endings separable
    on held-out problems?); pass if validation loss < 1.5.
(b) Position: the saved critics' (nce_new_layer<l>.pt) validation loss per anchor index (first eighth .. last eighth).
(c) Learning curve: linear (D -> Z) and MLP (D -> 1024 -> Z) critics at 230, 460 and 926 training problems, length-only
    (log1p t, log1p peer length) beside each; validation loss over all K anchors of every validation try; gap = length-only
    loss - hidden-state loss, bootstrap over validation problems. Reading, per capacity at the layer with the largest gap
    at the full size: if gap(full) - gap(230) > 0 with its paired 95% interval above 0, encode more problems; otherwise the
    stop holds for this target.
Same loss, optimizer and early stopping as future_contrast.fit_nce; validation here scores all anchors, not one per problem.

Usage: python fc_check.py D OUT  (D = cf-data dir for the try lengths, OUT = the future_contrast output dir; writes
OUT/fc_check.json). FC_SMOKE=1: CPU, 60 steps, sizes 10 / 20 / 30.
Shapes: P = problems, G = tries per problem (8), K = anchors per try, L = layers, D = hidden size, Z = projection dim.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from shape_rl.advantage import mlp

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SMOKE = os.environ.get("FC_SMOKE") == "1"
dev = "cpu" if SMOKE else "cuda"
LAYERS, K, Z, G, H = [16, 24, 32], 8, 256, 8, 2560
STEPS, BS = (60, 8) if SMOKE else (4000, 32)
SIZES = [10, 20, 30] if SMOKE else [230, 460, 926]
rng = np.random.default_rng(0)
torch.manual_seed(0)

pick = json.loads((OUT / "problems.json").read_text())
lens = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids"]) for f in sorted(glob.glob(f"{D}/rollout/s*.prompts.parquet"))])
lens = lens.drop_duplicates("prompt_id").set_index("prompt_id").sample_ids.map(lambda s: [len(x) for x in s])
cap = 8192 if "8k" in OUT.name else 10 ** 9  # the 8,192-token run caps lengths
data = {}
for split in ("train", "val"):
    sh = [torch.load(p) for p in sorted(OUT.glob(f"states_{split}_*.pt"))]
    data[split] = {"A": torch.cat([s["A"] for s in sh]).to(dev), "T": torch.cat([s["T"] for s in sh]).to(dev),
                   "t": torch.cat([s["t"] for s in sh]).to(dev),
                   "len": torch.tensor([[min(x, cap) for x in lens[p]] for p in pick[split]], dtype=torch.float32, device=dev)}
    assert len(data[split]["A"]) == len(pick[split])
Pv, Pt = len(pick["val"]), len(pick["train"])
SIZES = [min(n, Pt) for n in SIZES]
print(f"[check] train {Pt} val {Pv} problems; sizes {SIZES}", flush=True)
eye = torch.eye(G, device=dev)


def standardize(li):
    x = torch.cat([data["train"]["A"][..., li, :].flatten(0, 2), data["train"]["T"][..., li, :].flatten(0, 1)]).float()
    return x.mean(0), x.std(0).add(1e-3)


def val_loss(enc_a, enc_t, b, feats):
    """-> [Pv, K]: per validation problem and anchor index, the NCE loss summed over the G tries / G."""
    with torch.no_grad():
        out = []
        for k in range(K):
            a, z = feats("val", slice(None), k)
            f = torch.einsum("pgz,phz->pgh", enc_a(a), enc_t(z)) / Z ** 0.5 + b
            out.append(F.binary_cross_entropy_with_logits(f, eye.expand_as(f), reduction="none").sum((1, 2)) / G)
        return torch.stack(out, 1).cpu().numpy()


def fit(enc_a, enc_t, mods, feats, n):
    """future_contrast.fit_nce on the first n training problems; early stop on the all-anchor validation loss."""
    b = nn.Parameter(torch.zeros((), device=dev))
    opt = torch.optim.AdamW([*(q for m in mods for q in m.parameters()), b], lr=3e-4, weight_decay=1e-4)
    best = (float("inf"), None, -1)
    for step in range(STEPS):
        [m.train() for m in mods]
        a, z = feats("train", rng.choice(n, min(BS, n), replace=False), int(rng.integers(K)))
        f = torch.einsum("pgz,phz->pgh", enc_a(a), enc_t(z)) / Z ** 0.5 + b
        loss = F.binary_cross_entropy_with_logits(f, eye.expand_as(f), reduction="sum") / (len(a) * G)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == STEPS - 1:
            [m.eval() for m in mods]
            v = val_loss(enc_a, enc_t, b, feats)
            if v.mean() < best[0]:
                best = (float(v.mean()), v, step)
    return best


def boot(x):
    """mean and 95% bootstrap interval over validation problems of x [Pv]."""
    m = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(1000)]
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


res = {"train_problems": Pt, "val_problems": Pv, "sizes": SIZES, "no_information": float(np.log(G) - (G - 1) * np.log((G - 1) / G)),
       "positive_control": {}, "position": {}, "curve": {}}
lin = lambda: nn.Linear(H, Z).to(dev)
net = lambda: mlp(H, 1024, Z).to(dev)
for li, l in enumerate(LAYERS):
    mu, sd = standardize(li)
    std = lambda x: (x.float() - mu) / sd
    anchor = lambda s, sel, k: (std(data[s]["A"][sel, :, k, li]), std(data[s]["T"][sel, :, li]))
    ending = lambda s, sel, k: (std(data[s]["T"][sel, :, li]), std(data[s]["T"][sel, :, li]))
    # (a) positive control
    for cname, make in (("linear", lin), ("mlp", net)):
        ea, et = make(), make()
        v, V, step = fit(ea, et, [ea, et], ending, Pt)
        res["positive_control"][f"layer{l}/{cname}"] = {"val_loss": v, "best_step": step, "pass": v < 1.5}
        print(f"[check] positive control layer {l} {cname}: val {v:.3f} (best step {step}) pass {v < 1.5}", flush=True)
    # (b) position: the saved critic of future_contrast.py
    sp = OUT / f"nce_new_layer_{l}.pt"
    if sp.exists():
        st = torch.load(sp, map_location=dev)
        phi, psi = net(), net()
        phi.load_state_dict(st["mods"][0])
        psi.load_state_dict(st["mods"][1])
        phi.eval(), psi.eval()
        V = val_loss(phi, psi, st["b"], anchor)
        res["position"][f"layer{l}"] = {f"anchor{k}": boot(V[:, k]) for k in range(K)}
        print(f"[check] saved critic layer {l} validation loss by anchor index: "
              + " ".join(f"{k}:{V[:, k].mean():.3f}" for k in range(K)), flush=True)
    # (c) learning curve
    for n in SIZES:
        for cname, make in (("linear", lin), ("mlp", net)):
            ea, et = make(), make()
            v, V, step = fit(ea, et, [ea, et], anchor, n)
            res["curve"][f"layer{l}/{cname}/{n}"] = {"val_loss": v, "best_step": step, "per_problem": V.mean(1).tolist()}
            print(f"[check] curve layer {l} {cname} n {n}: val {v:.3f} (best step {step})", flush=True)
for n in SIZES:
    ea, et = mlp(1, 64, Z).to(dev), mlp(1, 64, Z).to(dev)
    lenf = lambda s, sel, k: (data[s]["t"][sel, :, k, None].float().log1p(), data[s]["len"][sel, :, None].log1p())
    v, V, step = fit(ea, et, [ea, et], lenf, n)
    res["curve"][f"len/{n}"] = {"val_loss": v, "best_step": step, "per_problem": V.mean(1).tolist()}
    print(f"[check] curve length-only n {n}: val {v:.3f} (best step {step})", flush=True)

# reading: gap = length-only - hidden-state loss per validation problem
pp = lambda key: np.array(res["curve"][key]["per_problem"])
res["gap"], res["reading"] = {}, {}
for cname in ("linear", "mlp"):
    for l in LAYERS:
        res["gap"][f"layer{l}/{cname}"] = {n: boot(pp(f"len/{n}") - pp(f"layer{l}/{cname}/{n}")) for n in SIZES}
    lbest = max(LAYERS, key=lambda l: res["gap"][f"layer{l}/{cname}"][SIZES[-1]]["mean"])
    g = (pp(f"len/{SIZES[-1]}") - pp(f"layer{lbest}/{cname}/{SIZES[-1]}")) - (pp(f"len/{SIZES[0]}") - pp(f"layer{lbest}/{cname}/{SIZES[0]}"))
    d = boot(g)
    res["reading"][cname] = {"layer": lbest, "gap_growth": d, "encode_more": d["ci95"][0] > 0}
    print(f"[check] {cname}: best layer {lbest}, gap at sizes " + " ".join(
        f"{n}:{res['gap'][f'layer{lbest}/{cname}'][n]['mean']:+.3f}" for n in SIZES)
          + f"; growth {d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] -> encode more: {d['ci95'][0] > 0}", flush=True)
(OUT / "fc_check.json").write_text(json.dumps(res, indent=1))
