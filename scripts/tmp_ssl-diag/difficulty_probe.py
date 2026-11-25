"""How much does the prompt-end hidden state add to the per-problem baseline of a two-try method?
(branch ssl-diag, exploratory; the one role of the hidden state that is already measured: problem difficulty.)

Data: cf-data prompts with their 8 stage-A tries (success = reward 1 as stored, graded at the 16,384-token rollout cap; the
RL runs cap at 8,192 tokens, and 11% of solved tries in mixed problems are longer: not rescored here). Train-split problems fit
a ridge regression from the state before the first response token (hidden_states[l]; the last entry is post-norm) to the
problem's pass rate; test-split problems score it. Learning curve over the number of train problems.
Baseline ladder for one try y_i, averaged over every ordered pair (i, j != i) of a problem's tries: the mean squared
error of each baseline b (= the variance of the advantage y_i - b, since b does not depend on y_i):
  other_try           b = y_j (two-try GRPO / RLOO)
  const_blend         b = w y_j + (1 - w) c, c = train mean pass rate, w fit on train problems
  probe               b = the probe's prediction
  probe_blend         b = w y_j + (1 - w) probe, w fit on train problems
  other_7_tries       b = mean of the other 7 tries (8-try leave-one-out)
  oracle              E[p (1 - p)] (unbiased from 8 tries): a perfect difficulty read
Populations: all test problems; and mixed ones, defined on tries 0-3 (at least one solved and one failed) and scored on
pairs within tries 4-7 only, so the selection does not bias the score.

Shapes: D = hidden size.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV

from shape_rl.hidden import load_model


def problems(rollouts, split):
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "split", "prompt_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{rollouts}/rollout/s*.prompts.parquet"))])
    return df[(df.split == split) & (df.sample_rewards.map(len) == 8)].reset_index(drop=True)


@torch.no_grad()
def prompt_states(model, df, layer):
    out = []
    for ids in df.prompt_ids:
        hs = model(input_ids=torch.tensor([list(ids)], device="cuda"), use_cache=False, output_hidden_states=True,
                   logits_to_keep=1).hidden_states
        out.append(hs[layer][0, -1].float().cpu())
    return torch.stack(out).numpy()


def pair_mse(Y, b_fn, tries):
    """mean over problems and ordered pairs (i, j != i) within `tries` of (y_i - b(y_j))^2; b_fn(y_j, k) -> baseline."""
    errs = [(Y[:, i] - b_fn(Y[:, j]))[:, None] ** 2 for i in tries for j in tries if i != j]
    return float(np.mean(np.concatenate(errs, 1)))


def fit_w(Y, b0, tries):
    """least-squares weight w of the other try in w y_j + (1 - w) b0, over ordered pairs."""
    num = den = 0.0
    for i in tries:
        for j in tries:
            if i != j:
                d = Y[:, j] - b0
                num += float(((Y[:, i] - b0) * d).sum())
                den += float((d * d).sum())
    return min(max(num / den, 0.0), 1.0)


def ladder(Y, b_probe, c, w_c, w_p, tries):
    k = len(tries)
    Ys = Y[:, tries]
    p = Ys.mean(1)
    return {"other_try": pair_mse(Y, lambda yj: yj, tries),
            "const_blend": pair_mse(Y, lambda yj: w_c * yj + (1 - w_c) * c, tries),
            "probe": pair_mse(Y, lambda yj: b_probe, tries),
            "probe_blend": pair_mse(Y, lambda yj: w_p * yj + (1 - w_p) * b_probe, tries),
            f"other_{k - 1}_tries": float(np.mean([(Y[:, i] - (Ys.sum(1) - Y[:, i]) / (k - 1)) ** 2 for i in tries])),
            "oracle": float(np.mean(p * (1 - p) * k / (k - 1)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--layer", type=int, default=24)
    a = ap.parse_args()
    model = load_model(a.model).cuda()
    tr, te = problems(a.rollouts, "train"), problems(a.rollouts, "test")
    Y_tr = np.stack([np.asarray(r) == 1 for r in tr.sample_rewards]).astype(float)
    Y_te = np.stack([np.asarray(r) == 1 for r in te.sample_rewards]).astype(float)
    S_tr, S_te = prompt_states(model, tr, a.layer), prompt_states(model, te, a.layer)
    mu, sd = S_tr.mean(0), S_tr.std(0) + 1e-6
    X_tr, X_te = (S_tr - mu) / sd, (S_te - mu) / sd
    p_tr, p_te = Y_tr.mean(1), Y_te.mean(1)
    rng = np.random.default_rng(0)
    res = {"layer": a.layer, "n_train": len(tr), "n_test": len(te), "learning_curve": {}}
    for n in [1000, 2000, 4000, 8000, len(tr)]:
        if n > len(tr):
            continue
        idx = rng.permutation(len(tr))[:n]
        reg = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(X_tr[idx], p_tr[idx])
        res["learning_curve"][n] = float(1 - np.mean((p_te - np.clip(reg.predict(X_te), 0, 1)) ** 2) / p_te.var())
    reg = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(X_tr, p_tr)
    b_tr = np.clip(reg.predict(X_tr), 0, 1)  # in-sample: only used to fit the blend weight
    b_te = np.clip(reg.predict(X_te), 0, 1)
    c = float(p_tr.mean())
    res["r2_ceiling"] = float(1 - np.mean(p_te * (1 - p_te)) / 7 / p_te.var())
    all8, first4, last4 = list(range(8)), [0, 1, 2, 3], [4, 5, 6, 7]
    mixed = (Y_te[:, first4].max(1) == 1) & (Y_te[:, first4].min(1) == 0)
    for name, rows, tries in (("all", np.ones(len(te), bool), all8), ("mixed", mixed, last4)):
        mtr = (Y_tr[:, first4].max(1) == 1) & (Y_tr[:, first4].min(1) == 0) if name == "mixed" else np.ones(len(tr), bool)
        w_c = fit_w(Y_tr[mtr], c, tries)
        w_p = fit_w(Y_tr[mtr], b_tr[mtr], tries)
        lad = ladder(Y_te[rows], b_te[rows], c, w_c, w_p, tries)
        res[name] = {"n_problems": int(rows.sum()), "pass_rate": float(Y_te[rows][:, tries].mean()), "w_const": w_c,
                     "w_probe": w_p, "ladder": lad,
                     "r2": float(1 - np.mean((Y_te[rows][:, tries].mean(1) - b_te[rows]) ** 2) / Y_te[rows][:, tries].mean(1).var())}
        print(f"[difficulty] {name}: n {rows.sum()} pass {res[name]['pass_rate']:.3f} w_const {w_c:.2f} w_probe {w_p:.2f} "
              + " ".join(f"{k} {v:.4f}" for k, v in lad.items()), flush=True)
    print(f"[difficulty] learning curve r2: {res['learning_curve']} (ceiling {res['r2_ceiling']:.3f})", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "difficulty_probe.json").write_text(json.dumps(res, indent=1))
    np.savez(Path(a.out) / "predictions.npz", prompt_id=te.prompt_id.values, pred=b_te, Y=Y_te)


if __name__ == "__main__":
    main()
