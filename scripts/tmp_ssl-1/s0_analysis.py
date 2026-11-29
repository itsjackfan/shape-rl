"""ssl-1 S0 analysis (CPU): hop 1 (lens -> success), hop 2 (state -> lens), both stratified by entropy.
  python scripts/tmp_ssl-1/s0_analysis.py <run_dir> [--layers 16,24,32] [--windows 1,32,128] [--steps 300]
Reads <run_dir>/belief/s*_c*.parquet (+ .safetensors), writes <run_dir>/analysis/s0_metrics.json and prints the tables.
Rows = anchors; db = b_t - b_0 within the trace (the gold log-prob gain since the prompt); hop 2 predicts db_resid = db minus
its position-bin mean (a probe must not score by predicting position). Finished traces only (reward 0/1).
Eval problems = val + test split (train prompts fit the probes); within-prompt metrics need a prompt with both outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

BINS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0001]
BIN_NAMES = ["0-10", "10-25", "25-50", "50-75", "75-90", "90-100"]


def load(run):
    files = sorted((run / "belief").glob("s*_c*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True), files


def feature(run, files, key, rows):
    """One feature over all chunks, float32, selected rows (loaded one at a time: ~0.7 GB each for the full dataset)."""
    parts = []
    for f in files:
        with safe_open(run / "belief" / f"{f.stem}.safetensors", "pt") as st:
            parts.append(st.get_tensor(key).float().numpy())
    return np.concatenate(parts)[rows]


def prepare(df):
    df = df.copy()
    df["b0"] = df.groupby("trace_id").b.transform(lambda s: s[df.loc[s.index, "t"] == 0].iloc[0])
    df["db"] = df.b - df.b0
    df["rel"] = df.t / df["T"]
    df["bin"] = pd.cut(df.rel, BINS, labels=BIN_NAMES, right=False, include_lowest=True)
    df["y"] = (df.reward == 1).astype(int)
    df["attn_ent"] = df.attn_entropy.map(lambda a: float(np.mean(a)))
    df["attn_recv"] = df.attn_received.map(lambda a: float(np.mean(a)))
    df["db_resid"] = df.db - df.groupby("bin", observed=True).db.transform("mean")  # position-free lens value
    df["ent_ter"] = pd.qcut(df.entropy.rank(method="first"), 3, labels=["lowH", "midH", "highH"])
    df["is_eval"] = df.split.isin(["val", "test"])
    return df[df.finished]  # original row index kept: main selects the feature rows with it


def auroc_within(score, y, prompt):
    """Mean within-prompt AUROC over prompts with both outcomes (NaN if none)."""
    a = []
    for p in np.unique(prompt):
        m = prompt == p
        if len(np.unique(y[m])) == 2:
            a.append(roc_auc_score(y[m], score[m]))
    return (float(np.mean(a)), len(a)) if a else (float("nan"), 0)


def by_bin(df, score_col, mask=None):
    m = np.ones(len(df), bool) if mask is None else mask
    return {b: auroc_within(df[score_col].values[m & (df.bin == b).values], df.y.values[m & (df.bin == b).values],
                            df.prompt_id.values[m & (df.bin == b).values])[0] for b in BIN_NAMES}


def readout_ratio(df, cols, folds=5, seed=0):
    """Cross-fitted (by prompt) MSE of a logistic readout from `cols` + logit of the leave-one-out peer pass rate, over the same
    readout from the peer term alone; < 1 = the lens adds information about the trace's outcome beyond its (calibrated) peers."""
    g = df.groupby("prompt_id")
    n_tr, s_tr = g.trace_id.transform("nunique"), g.y.transform(lambda s: s.groupby(df.loc[s.index, "trace_id"]).first().sum())
    own = df.groupby("trace_id").y.transform("first")
    loo = ((s_tr - own) / (n_tr - 1).clip(lower=1)).clip(0.02, 0.98)
    X = np.column_stack([df[cols].values, np.log(loo / (1 - loo))])
    y, prompts = df.y.values, df.prompt_id.values
    rng, uniq = np.random.default_rng(seed), np.unique(prompts)
    fold = dict(zip(uniq, rng.integers(0, folds, len(uniq))))
    f = np.array([fold[p] for p in prompts])
    p_lens, p_loo = np.zeros(len(df)), np.zeros(len(df))
    for k in range(folds):
        tr, te = f != k, f == k
        p_lens[te] = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        p_loo[te] = LogisticRegression(C=1.0, max_iter=500).fit(X[tr][:, -1:], y[tr]).predict_proba(X[te][:, -1:])[:, 1]  # calibrated peer mean
    out = {}
    for b in BIN_NAMES:
        m = (df.bin == b).values
        out[b] = float(np.mean((p_lens[m] - y[m]) ** 2) / np.mean((p_loo[m] - y[m]) ** 2)) if m.sum() > 20 else float("nan")
    return out


def hop1(df):
    swap = df.copy()
    rng = np.random.default_rng(0)
    for p, g in swap.groupby("prompt_id"):  # label swap: permute outcomes across the prompt's traces
        tr = g.trace_id.unique()
        perm = dict(zip(tr, rng.permutation([g[g.trace_id == t].y.iloc[0] for t in tr])))
        swap.loc[g.index, "y"] = g.trace_id.map(perm).values
    ev = df[df["is_eval"]]
    return {"auroc_db": by_bin(df, "db"), "auroc_db_eval": by_bin(ev, "db"), "auroc_b": by_bin(df, "b"),
            "auroc_db_no_copy": by_bin(df, "db", ~df.gold_in_prefix.values), "auroc_label_swap": by_bin(swap, "db"),
            "auroc_neg_length": by_bin(df.assign(negT=-df["T"]), "negT"), "auroc_neg_entropy": by_bin(df.assign(ne=-df.entropy), "ne"),
            "auroc_logprob": by_bin(df, "logprob"), "auroc_greedy": by_bin(df, "greedy_correct") if (df.greedy_correct >= 0).any() else None,
            "readout_ratio_db": readout_ratio(df, ["db"]), "readout_ratio_db_ent": readout_ratio(df, ["db", "entropy", "logprob"]),
            "copy_rate_by_bin": {b: float(df[df.bin == b].gold_in_prefix.mean()) for b in BIN_NAMES},
            "auroc_db_by_entropy": {t: by_bin(df, "db", (df.ent_ter == t).values) for t in ["lowH", "midH", "highH"]},
            "n_prompts_with_both": auroc_within(df.db.values, df.y.values, df.prompt_id.values)[1]}


def within_prompt_spearman(pred, target, prompt):
    r = [spearmanr(pred[m], target[m])[0] for p in np.unique(prompt) if (m := prompt == p).sum() >= 8 and target[m].std() > 0]
    return float(np.nanmean(r)) if r else float("nan")


def cosine_floor(h, df, seed=0):
    """Untrained: within (prompt, bin), anchors split at the median db; AUROC that same-side pairs are closer (cosine) than
    cross-side pairs. 0.5 = the raw geometry does not separate high from low belief."""
    z = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-6)
    rng, same, diff = np.random.default_rng(seed), [], []
    for (p, b), g in df.groupby(["prompt_id", "bin"], observed=True):
        if len(g) < 6:
            continue
        idx, hi = g.index.values, (g.db_resid > g.db_resid.median()).values
        for _ in range(20):
            i, j = rng.choice(len(idx), 2, replace=False)
            (same if hi[i] == hi[j] else diff).append(float(z[idx[i]] @ z[idx[j]]))
    if len(same) < 20 or len(diff) < 20:
        return float("nan")
    return float(roc_auc_score([1] * len(same) + [0] * len(diff), same + diff))


def infonce_encoder(h_tr, df_tr, dim=128, steps=300, batch=512, tau=0.1, seed=0):
    """z = g(h): positives = same prompt, |db_i - db_j| below the prompt's db std; negatives = the other same-prompt anchors.
    Label-free in the outcome: it only uses the lens value db."""
    torch.manual_seed(seed)
    g = torch.nn.Linear(h_tr.shape[1], dim)
    opt = torch.optim.Adam(g.parameters(), 1e-3)
    x = torch.tensor(h_tr)
    prompts, db = df_tr.prompt_id.to_numpy(dtype=object), df_tr.db_resid.values  # object array: Arrow strings do not broadcast
    sd = df_tr.groupby("prompt_id").db_resid.transform("std").fillna(1.0).values + 1e-6
    rng = np.random.default_rng(seed)
    groups = {p: np.where(prompts == p)[0] for p in np.unique(prompts)}
    for _ in range(steps):
        ps = rng.choice(list(groups), min(16, len(groups)), replace=False)
        idx = np.concatenate([rng.choice(groups[p], min(len(groups[p]), batch // 16), replace=False) for p in ps])
        z = torch.nn.functional.normalize(g(x[idx]), dim=-1)
        sim = z @ z.T / tau
        same_p = torch.tensor(prompts[idx][:, None] == prompts[idx][None, :])
        pos = same_p & torch.tensor(np.abs(db[idx][:, None] - db[idx][None, :]) < sd[idx][:, None]) & ~torch.eye(len(idx), dtype=bool)
        sim = sim.masked_fill(~same_p | torch.eye(len(idx), dtype=bool), -1e9)
        logp = sim - torch.logsumexp(sim, 1, keepdim=True)
        loss = -(logp * pos).sum(1) / pos.sum(1).clamp_min(1)
        opt.zero_grad()
        loss[pos.sum(1) > 0].mean().backward()
        opt.step()
    return lambda h: torch.nn.functional.normalize(g(torch.tensor(h)), dim=-1).detach().numpy()


def hop2(run, files, rows, keys, df, steps):
    tr, ev = (~df["is_eval"]).values, df["is_eval"].values
    out = {}
    for key in keys:
        h = feature(run, files, key, rows)
        mu, sd = h[tr].mean(0), h[tr].std(0) + 1e-6
        hs = (h - mu) / sd
        res = {"cosine_floor": cosine_floor(h[ev], df[ev].reset_index(drop=True))}
        probe = Ridge(alpha=10.0).fit(hs[tr], df.db_resid.values[tr])
        pred = probe.predict(hs)
        res["probe_spearman_db"] = within_prompt_spearman(pred[ev], df.db_resid.values[ev], df.prompt_id.values[ev])
        res["probe_auroc_y"] = by_bin(df[ev].assign(pred=pred[ev]), "pred")
        resid = np.abs(pred - df.db_resid.values)
        res["resid_vs_entropy"] = float(spearmanr(resid[ev], df.entropy.values[ev])[0])
        res["resid_vs_attn_entropy"] = float(spearmanr(resid[ev], df.attn_ent.values[ev])[0])
        res["resid_vs_attn_received"] = float(spearmanr(resid[ev], df.attn_recv.values[ev])[0])
        res["probe_spearman_db_by_entropy"] = {t: within_prompt_spearman(pred[ev & (df.ent_ter == t).values], df.db_resid.values[ev & (df.ent_ter == t).values],
                                                                          df.prompt_id.values[ev & (df.ent_ter == t).values]) for t in ["lowH", "midH", "highH"]}
        # within-trajectory: does the state change track the sign of the belief change between consecutive anchors?
        d = df.assign(pred=pred).sort_values(["trace_id", "t"])
        ddb, dpred = d.groupby("trace_id").db.diff().values, d.groupby("trace_id").pred.diff().values
        m = ev[d.index.values] & ~np.isnan(ddb) & (ddb != 0)
        res["probe_sign_acc_ddb"] = float(np.mean(np.sign(dpred[m]) == np.sign(ddb[m])))
        if steps and key != "h_cue":
            enc = infonce_encoder(hs[tr], df[tr].reset_index(drop=True), steps=steps)
            z = enc(hs)
            ro = Ridge(alpha=1.0).fit(z[tr], df.db_resid.values[tr])
            zp = ro.predict(z)
            res["encoder_spearman_db"] = within_prompt_spearman(zp[ev], df.db_resid.values[ev], df.prompt_id.values[ev])
            res["encoder_auroc_y"] = by_bin(df[ev].assign(pred=zp[ev]), "pred")
            res["encoder_cosine_sep"] = cosine_floor(z[ev], df[ev].reset_index(drop=True))
        out[key] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--layers", default="16,24,32")
    ap.add_argument("--windows", default="1,32,128")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default=None, help="output dir (default <run>/analysis)")
    a = ap.parse_args()
    run = Path(a.run)
    df, files = load(run)
    df = prepare(df)
    rows = df.index.values
    df = df.reset_index(drop=True)
    keys = [f"h{k}_w{w}" for k in a.layers.split(",") for w in a.windows.split(",")] + ["h_cue"]
    stats = {"anchors": len(df), "traces": int(df.trace_id.nunique()), "prompts": int(df.prompt_id.nunique()),
             "eval_prompts": int(df[df["is_eval"]].prompt_id.nunique()), "solved_rate": float(df.groupby("trace_id").y.first().mean()),
             "db_mean_solved_by_bin": {b: float(df[(df.bin == b) & (df.y == 1)].db.mean()) for b in BIN_NAMES},
             "db_mean_failed_by_bin": {b: float(df[(df.bin == b) & (df.y == 0)].db.mean()) for b in BIN_NAMES}}
    res = {"stats": stats, "hop1": hop1(df), "hop2": hop2(run, files, rows, keys, df, a.steps)}
    out = Path(a.out) if a.out else run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "s0_metrics.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(stats, indent=1, default=float))
    print("\nHOP 1 within-prompt AUROC by position bin (0.5 = chance)")
    print(pd.DataFrame({k: v for k, v in res["hop1"].items() if isinstance(v, dict) and set(v) == set(BIN_NAMES)}).T.round(3).to_string())
    print("\nHOP 1 by entropy tercile (auroc_db)")
    print(pd.DataFrame(res["hop1"]["auroc_db_by_entropy"]).T.round(3).to_string())
    print("\nHOP 2 per feature")
    rows = {k: {m: v[m] for m in ("cosine_floor", "probe_spearman_db", "probe_sign_acc_ddb", "encoder_spearman_db", "encoder_cosine_sep",
                                  "resid_vs_entropy", "resid_vs_attn_entropy", "resid_vs_attn_received") if m in v} for k, v in res["hop2"].items()}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("\nHOP 2 probe AUROC(y) by bin")
    print(pd.DataFrame({k: v["probe_auroc_y"] for k, v in res["hop2"].items()}).T.round(3).to_string())


if __name__ == "__main__":
    main()
