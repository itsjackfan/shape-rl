"""Offline collapse diagnostics for RL checkpoints (branch ssl-diag, exploratory).

Teacher-forces one fixed set of base-model responses through the base model and each arm's checkpoint and reports:
- output: next-token entropy, logit spread, NLL of the base response, P(stop token) before and at the true end;
- residual stream per layer (input of layer 0, then each decoder layer's output): norm, largest |activation|, mean
  token-pair cosine, effective rank of the centered states;
- layer writes (output - input of each decoder layer): norm, cosine with the incoming residual, the share of the write's
  energy that varies across tokens (1 = no shared direction, 0 = every token gets the same write), token-pair cosine;
- k-means (the head that hkmeans uses) on the post-norm last-layer states: effective clusters, NMI with the problem,
  distance to the nearest center, agreement with the base model's clusters, within-problem AUROC of the row-mean value;
- parameter drift per layer and module from the base weights (base cast to bf16 first, as the checkpoints are saved in
  bf16), and the cosine between two arms' weight changes per layer.

Shapes: L = sequence length, T = response tokens, D = hidden size, N = sampled tokens.
Run on a GPU node from the worktree: python scripts/tmp_ssl-diag/ckpt_diag.py --out DIR --head HEAD name=path ...
(name=base must come first; path = HF id or checkpoint dir.)
"""
import argparse
import contextlib
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from sklearn.metrics import normalized_mutual_info_score

from shape_rl.advantage import ValueHead
from shape_rl.hidden import final_norm, load_model

STOP = 248046  # the chat end token; every terminated stage-A response ends with it


def select(rollouts, n_prompts, max_len, seed):
    """n_prompts MATH problems with a solved and a failed stage-A try of <= max_len tokens; one of each."""
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "source", "prompt_ids", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{rollouts}/rollout/s*.prompts.parquet"))])
    rng = np.random.default_rng(seed)
    cand = []
    for r in df[df.source == "math"].itertuples():
        ok = [i for i, (s, y) in enumerate(zip(r.sample_ids, r.sample_rewards)) if len(s) <= max_len and y == 1]
        bad = [i for i, (s, y) in enumerate(zip(r.sample_ids, r.sample_rewards)) if len(s) <= max_len and y != 1]
        if ok and bad:
            cand.append((r, ok, bad))
    seqs = []
    for k in rng.choice(len(cand), n_prompts, replace=False):
        r, ok, bad = cand[k]
        for i, y in ((rng.choice(ok), 1), (rng.choice(bad), 0)):
            seqs.append({"prompt": r.prompt_id, "y": y, "P": len(r.prompt_ids),
                         "ids": [int(t) for t in r.prompt_ids] + [int(t) for t in r.sample_ids[i]]})
    return seqs


def pair_cos(x_ND):
    x = F.normalize(x_ND.float(), dim=-1)
    n = len(x)
    return float(((x @ x.T).sum() - n) / (n * (n - 1)))


def erank(x_ND):
    """exp(entropy) of the normalized singular values of the centered states (Roy and Vetterli, 2007)."""
    s = torch.linalg.svdvals(x_ND - x_ND.mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


@torch.no_grad()
def model_stats(path, seqs, head, n_tok, seed):
    model = load_model(path).cuda()
    layers = model.get_decoder().layers
    cap = {}
    hooks = [layers[0].register_forward_pre_hook(
        lambda m, a, kw: cap.__setitem__(0, a[0] if a else kw["hidden_states"]), with_kwargs=True)]
    hooks += [l.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(i + 1, o[0] if isinstance(o, tuple) else o))
              for i, l in enumerate(layers)]
    hooks.append(final_norm(model).register_forward_hook(lambda m, a, o: cap.__setitem__("final", o)))
    g = torch.Generator().manual_seed(seed)
    acc, keep, clusters, row_v = defaultdict(list), defaultdict(list), [], []
    for s in seqs:
        ids = torch.tensor([s["ids"]], device="cuda")
        P, L = s["P"], ids.shape[1]
        logits = model(input_ids=ids, use_cache=False).logits[0, P - 1:L - 1].float()  # predicts each response token
        logp = logits.log_softmax(-1)
        acc["entropy"].append(float(-(logp.exp() * logp).sum(-1).mean()))
        acc["logit_std"].append(float(logits.std(-1).mean()))
        acc["nll"].append(float(-logp.gather(1, ids[0, P:L, None]).mean()))
        acc["p_stop_before_end"].append(float(logp[:-1, STOP].exp().mean()))
        acc["p_stop_at_end"].append(float(logp[-1, STOP].exp()))
        del logits, logp
        pos = torch.arange(P - 1, L - 1, device="cuda")  # the state before each response token (as in trainer.py)
        rel = torch.randperm(len(pos), generator=g)[:n_tok].cuda()
        for i in range(len(layers) + 1):
            h = cap[i][0, pos].float()
            acc[f"res_norm/{i}"].append(float(h.norm(dim=-1).mean()))
            acc[f"res_maxabs/{i}"].append(float(h.abs().amax(-1).mean()))
            acc[f"res_tokcos/{i}"].append(pair_cos(h[rel]))
            keep[i].append(h[rel].cpu())
            if i:
                prev = cap[i - 1][0, pos].float()
                w = h - prev  # what decoder layer i writes to the residual stream
                acc[f"w_norm/{i}"].append(float(w.norm(dim=-1).mean()))
                acc[f"w_cos_res/{i}"].append(float(F.cosine_similarity(w, prev, dim=-1).mean()))
                acc[f"w_varshare/{i}"].append(float(w.var(0, unbiased=False).sum() / w.pow(2).sum(-1).mean()))
                acc[f"w_tokcos/{i}"].append(pair_cos(w[rel]))
        z = head.features(cap["final"][0, pos])
        clusters.append(head.readout.assign(z).cpu().numpy())
        acc["center_dist"].append(float(torch.cdist(z, head.readout.centers).amin(1).mean()))
        row_v.append(float(head.readout.value(z).mean()))
        cap.clear()
    for hk in hooks:
        hk.remove()
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out.update({f"res_erank/{i}": erank(torch.cat(xs).cuda()) for i, xs in keep.items()})
    del model
    torch.cuda.empty_cache()
    return out, clusters, row_v


def kmeans_stats(seqs, clusters, row_v, base_clusters, C):
    c = np.concatenate(clusters)
    p = np.bincount(c, minlength=C) / len(c)
    code = {q: i for i, q in enumerate(dict.fromkeys(s["prompt"] for s in seqs))}
    prompt = np.concatenate([np.full(len(x), code[s["prompt"]]) for s, x in zip(seqs, clusters)])
    v = {(s["prompt"], s["y"]): r for s, r in zip(seqs, row_v)}
    pairs = [(v[(q, 1)], v[(q, 0)]) for q in {s["prompt"] for s in seqs}]
    return {"eff_clusters": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())), "clusters_hit": int((p > 0).sum()),
            "nmi_problem": float(normalized_mutual_info_score(prompt, c)),
            "agree_base": float(np.mean(c == np.concatenate(base_clusters))),
            "auroc_within": float(np.mean([(a > b) + 0.5 * (a == b) for a, b in pairs])),
            "row_value_mean": float(np.mean(row_v))}


@torch.no_grad()
def drift(base_dir, ckpts):
    """||W_arm - W_base|| / ||W_base|| per layer and per module (text decoder only), and per-layer cosines between two
    arms' weight changes. The base is cast to bf16 first: the checkpoints store every tensor in bf16."""
    where = {}
    for f in glob.glob(f"{base_dir}/*.safetensors"):
        with safe_open(f, "pt") as fh:
            where.update({k: f for k in fh.keys()})
    names = list(ckpts)
    num, den, dot = defaultdict(float), defaultdict(float), defaultdict(float)
    with contextlib.ExitStack() as stack:
        arm = {a: stack.enter_context(safe_open(str(Path(p) / "model.safetensors"), "pt", device="cuda:0")) for a, p in ckpts.items()}
        base = {f: stack.enter_context(safe_open(f, "pt", device="cuda:0")) for f in set(where.values())}
        for k in arm[names[0]].keys():
            if "language_model" not in k:
                continue
            m = re.search(r"layers\.(\d+)\.(.+?)(\.weight)?$", k)
            groups = [f"layer/{m.group(1)}", f"module/{m.group(2)}"] if m else [f"other/{k.split('language_model.')[1]}"]
            w0 = base[where[k]].get_tensor(k).to(torch.bfloat16).float()
            d = {a: arm[a].get_tensor(k).float() - w0 for a in names}
            for gname in groups:
                den[gname] += float(w0.pow(2).sum())
                for a in names:
                    num[(a, gname)] += float(d[a].pow(2).sum())
                for i, a in enumerate(names):
                    for b in names[i + 1:]:
                        dot[(a, b, gname)] += float((d[a] * d[b]).sum())
    rel = {a: {gn: (num[(a, gn)] / den[gn]) ** 0.5 for gn in den} for a in names}
    cos = {f"{a}~{b}": {gn: dot[(a, b, gn)] / ((num[(a, gn)] * num[(b, gn)]) ** 0.5 + 1e-30) for gn in den}
           for i, a in enumerate(names) for b in names[i + 1:]}
    return {"rel": rel, "cos": cos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path; the first must be base=<HF id>")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_prompts", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=3072)
    ap.add_argument("--n_tok", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.models)
    assert list(models)[0] == "base"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs = select(a.rollouts, a.n_prompts, a.max_len, a.seed)
    print(f"[diag] {len(seqs)} sequences, response tokens {sum(len(s['ids']) - s['P'] for s in seqs)}", flush=True)
    head = ValueHead.load(a.head).cuda().eval()
    C = head.readout.centers.shape[0]
    res, base_clusters = {}, None
    for name, path in models.items():
        stats, clusters, row_v = model_stats(path, seqs, head, a.n_tok, a.seed)
        base_clusters = base_clusters or clusters
        stats.update({f"kmeans/{k}": v for k, v in kmeans_stats(seqs, clusters, row_v, base_clusters, C).items()})
        res[name] = stats
        print(f"[diag] {name}: entropy {stats['entropy']:.3f} nll {stats['nll']:.3f} p_stop_before_end "
              f"{stats['p_stop_before_end']:.2e} eff_clusters {stats['kmeans/eff_clusters']:.1f}", flush=True)
        (out / "stats.json").write_text(json.dumps(res, indent=1))
    base_dir = snapshot_download(models["base"], local_files_only=True)
    dr = drift(base_dir, {n: p for n, p in models.items() if n != "base"})
    (out / "drift.json").write_text(json.dumps(dr, indent=1))
    print("[diag] done", flush=True)


if __name__ == "__main__":
    main()
