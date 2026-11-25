"""Can any linear reading of the base model's hidden states tell a solved try from a failed try of the same problem?
(branch ssl-diag, exploratory; the ceiling test before any representation redesign.)

Data: cf-data stage-A tries; problems with >= 1 solved and >= 1 failed try of <= max_len tokens; one solved and one failed
try each. Probes are fit on train-split problems and scored on test-split problems (disjoint problems).
Problem removed by construction: a pair is represented by the difference d = x_solved - x_failed (equivalently, both tries
centered on the problem's mean), so problem identity and difficulty cannot help.
States: residual stream after layers LAYERS, and the post-norm last-layer state that the value heads read, at the state
before the response token at
- relative positions 0, 0.1, ..., 0.9 and the last state (before the stop token). These sit at different token indices in
  the two tries, so they can read the response length; a cell counts as signal only if it beats the length baseline and
  an absolute-position cell agrees;
- absolute positions ABS (the state before token t), on the pairs where both tries are longer than t: no length leak.
Built-in control: relative position 0 is the prompt's last state in both tries, so d = 0 and the score must be 0.5.
Probe: L2 logistic regression on [d; -d] with labels [1; 0], C chosen on 20% of the train pairs.
Score: within-problem AUROC on test pairs = share of pairs with w . d > 0 (ties count one half). Chance 0.5.
Selection: the reported cell is the one with the best validation score; every cell is saved.

Shapes: D = hidden size.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from shape_rl.hidden import final_norm, load_model

FRACS = [i / 10 for i in range(10)] + [1.0]
ABS = [32, 128, 512, 1024]


def pairs(rollouts, split, n, max_len, seed):
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "split", "prompt_ids", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{rollouts}/rollout/s*.prompts.parquet"))])
    df = df[df.split == split]
    rng, out = np.random.default_rng(seed), []
    for k in rng.permutation(len(df)):
        r = df.iloc[k]
        yes = [i for i, (s, y) in enumerate(zip(r.sample_ids, r.sample_rewards)) if len(s) <= max_len and y == 1]
        no = [i for i, (s, y) in enumerate(zip(r.sample_ids, r.sample_rewards)) if len(s) <= max_len and y != 1]
        if yes and no:
            out.append((r, rng.choice(yes), rng.choice(no)))
        if len(out) == n:
            break
    return out


@torch.no_grad()
def states(model, r, i, layers):
    """-> (relative [len(layers) + 1, len(FRACS), D], {t: [len(layers) + 1, D] for t in ABS if t < T}, T), float16 cpu."""
    cap = {}
    hk = final_norm(model).register_forward_hook(lambda m, a, o: cap.__setitem__("post", o))
    ids = torch.tensor([[*r.prompt_ids, *r.sample_ids[i]]], device="cuda")
    P, L = len(r.prompt_ids), ids.shape[1]
    hs = model(input_ids=ids, use_cache=False, output_hidden_states=True, logits_to_keep=1).hidden_states
    hk.remove()
    T = L - P
    grab = lambda pos: torch.stack([hs[l][0, pos] for l in layers] + [cap["post"][0, pos]]).half().cpu()
    rel = grab(torch.tensor([P - 1 + min(int(round(f * (T - 1))), T - 1) for f in FRACS], device="cuda"))
    return rel, {t: grab(torch.tensor(P - 1 + t, device="cuda")) for t in ABS if t < T}, T


def encode(model, prs, layers):
    """-> relative diffs [pairs, layers + 1, FRACS, D], {t: (diffs [m, layers + 1, D])}, lengths [pairs, 2]."""
    rel, ab, lens = [], {t: [] for t in ABS}, []
    for r, a, b in prs:
        (ra, aa, Ta), (rb, ab_b, Tb) = states(model, r, a, layers), states(model, r, b, layers)
        rel.append(ra.float() - rb.float())
        lens.append((Ta, Tb))
        for t in ABS:
            if t in aa and t in ab_b:
                ab[t].append((aa[t].float() - ab_b[t].float()))
    return torch.stack(rel).numpy(), {t: torch.stack(v).numpy() for t, v in ab.items() if len(v) >= 40}, np.array(lens)


def auroc(score):
    return float(np.mean((score > 0) + 0.5 * (score == 0)))


def cell(X, Xt):
    """Fit on X (train pair diffs), choose C on its last 20%; -> (val AUROC, C, test AUROC, n_train, n_test)."""
    sd = X.std(0) + 1e-6
    X, Xt = X / sd, Xt / sd
    n_fit = int(0.8 * len(X))
    fit = lambda Xf, C: LogisticRegression(C=C, fit_intercept=False, max_iter=3000).fit(
        np.r_[Xf, -Xf], np.r_[np.ones(len(Xf)), np.zeros(len(Xf))])
    if not np.any(X):  # the built-in control (identical prompt states)
        return 0.5, None, auroc(np.zeros(len(Xt))), len(X), len(Xt)
    val, C = max((auroc(fit(X[:n_fit], C).decision_function(X[n_fit:])), C) for C in (1e-4, 1e-3, 1e-2, 1e-1))
    return val, C, auroc(fit(X, C).decision_function(Xt)), len(X), len(Xt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24, 32])
    ap.add_argument("--n_train", type=int, default=1200)
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    model = load_model(a.model).cuda()
    tr, te = pairs(a.rollouts, "train", a.n_train, a.max_len, a.seed), pairs(a.rollouts, "test", a.n_test, a.max_len, a.seed)
    rel_tr, abs_tr, len_tr = encode(model, tr, a.layers)
    rel_te, abs_te, len_te = encode(model, te, a.layers)
    names = [f"layer{l}" for l in a.layers] + ["postnorm"]
    res = {"n_train": len(tr), "n_test": len(te),
           "length_baseline": {"train": auroc(len_tr[:, 1] - len_tr[:, 0]), "test": auroc(len_te[:, 1] - len_te[:, 0])},
           "cells": {}}
    print(f"[probe] {len(tr)} train / {len(te)} test pairs; solved try shorter (length baseline): test "
          f"{res['length_baseline']['test']:.3f}", flush=True)
    for li, name in enumerate(names):
        for pi, f in enumerate(FRACS):
            v, C, t, n, m = cell(rel_tr[:, li, pi], rel_te[:, li, pi])
            res["cells"][f"{name}/rel{f:.1f}"] = {"val": v, "C": C, "test": t, "n_train": n, "n_test": m}
        for tok in ABS:
            if tok in abs_tr and tok in abs_te:
                v, C, t, n, m = cell(abs_tr[tok][:, li], abs_te[tok][:, li])
                res["cells"][f"{name}/abs{tok}"] = {"val": v, "C": C, "test": t, "n_train": n, "n_test": m}
        print(f"[probe] {name}: " + " ".join(f"{k.split('/')[1]}:{c['test']:.3f}" for k, c in res["cells"].items()
                                              if k.startswith(name + "/")), flush=True)
    sel = max((c["val"], k) for k, c in res["cells"].items() if not k.endswith("rel0.0"))[1]
    res["selected"] = {"cell": sel, **res["cells"][sel]}
    print(f"[probe] selected by validation: {sel} val {res['cells'][sel]['val']:.3f} test {res['cells'][sel]['test']:.3f}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "within_probe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
