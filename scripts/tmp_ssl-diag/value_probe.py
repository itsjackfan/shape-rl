"""Where the offline value heads are calibrated and informative along a response (branch ssl-diag, exploratory).

Base model, teacher-forced stage-A responses to cf-data test-split prompts (not used to fit the heads). For each head
(b3: MLP critic on h; c2: linear readout on the contrastive projection; c3: k-means), V_t = sigmoid(head(h_t)) at the
state before each response token, as in training (trainer.py, HiddenValue.observe). Two samples:
- random: n_prompts random prompts x 2 random tries (any outcome): calibration, i.e. mean reward against mean V at the
  first state, at fractions of the response and at the last state (the state that predicts the stop token, where the
  GAE advantage is r - V); and the signed token-mean GAE advantage at lambda 0.95 and 1 (the net push on own tokens);
- mixed: n_prompts prompts with a solved and a failed try: within-problem AUROC of V at the same points.

Shapes: T = response tokens, D = hidden size.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shape_rl.advantage import ValueHead, gae
from shape_rl.hidden import final_norm, load_model

POINTS = {"first": 0.0, "q25": 0.25, "q50": 0.5, "q75": 0.75, "last": 1.0}
END_BINS = {"end0": (0, 1), "end1_19": (1, 20), "end20_99": (20, 100), "end100+": (100, 10 ** 9)}  # tokens before the last


def sample(rollouts, n_prompts, max_len, seed):
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "split", "prompt_ids", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{rollouts}/rollout/s*.prompts.parquet"))])
    df = df[df.split == "test"]
    rng = np.random.default_rng(seed)
    fits = lambda r: [i for i, s in enumerate(r.sample_ids) if len(s) <= max_len]
    rand, mixed = [], []
    for k in rng.permutation(len(df)):
        r = df.iloc[k]
        ok = fits(r)
        if len(rand) < 2 * n_prompts and len(ok) >= 2:
            rand += [(r, i) for i in rng.choice(ok, 2, replace=False)]
        yes = [i for i in ok if r.sample_rewards[i] == 1]
        no = [i for i in ok if r.sample_rewards[i] != 1]
        if len(mixed) < 2 * n_prompts and yes and no:
            mixed += [(r, rng.choice(yes)), (r, rng.choice(no))]
    return rand, mixed


@torch.no_grad()
def values(model, heads, rows):
    """-> per row: {head: V_T (cpu)}, reward, prompt id."""
    cap, out = {}, []
    hk = final_norm(model).register_forward_hook(lambda m, a, o: cap.__setitem__("h", o))
    for r, i in rows:
        ids = torch.tensor([[*r.prompt_ids, *r.sample_ids[i]]], device="cuda")
        P, L = len(r.prompt_ids), ids.shape[1]
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
        h = cap["h"][0, P - 1:L - 1]
        out.append(({k: torch.sigmoid(hd(h)).float().cpu() for k, hd in heads.items()}, float(r.sample_rewards[i] == 1),
                    r.prompt_id))
    hk.remove()
    return out


def at(v_T, f):
    return float(v_T[min(int(round(f * (len(v_T) - 1))), len(v_T) - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--heads", nargs="+", required=True, help="name=path to head_seed0.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--state", default=None, help="a checkpoint's shape_state.pt: load its online head into the one head")
    ap.add_argument("--n_prompts", type=int, default=120)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    heads = {k: ValueHead.load(p) for k, p in (h.split("=", 1) for h in a.heads)}
    if a.state:
        assert len(heads) == 1
        st = torch.load(a.state, map_location="cpu", weights_only=False)["estimator"]["head"]
        next(iter(heads.values())).load_state_dict(st)
    heads = {k: h.cuda().eval() for k, h in heads.items()}
    model = load_model(a.model).cuda()
    rand, mixed = sample(a.rollouts, a.n_prompts, a.max_len, a.seed)
    res = {"n_random": len(rand), "n_mixed_pairs": len(mixed) // 2}
    vr, vm = values(model, heads, rand), values(model, heads, mixed)
    r = np.array([y for _, y, _ in vr])
    res["reward_mean"] = float(r.mean())
    for k in heads:
        h = {"reward_mean": float(r.mean())}
        for name, f in POINTS.items():
            h[f"V_{name}"] = float(np.mean([at(v[k], f) for v, _, _ in vr]))
        h["stop_adv_mean"] = float(np.mean([y - at(v[k], 1.0) for v, y, _ in vr]))  # = A at the stop token (any lambda)
        for lam in (0.95, 1.0):
            A = [gae(torch.tensor([y]), v[k][None], torch.ones(1, len(v[k])), lam)[0] for v, y, _ in vr]
            h[f"adv_mean_lam{lam}"] = float(np.mean([float(x.mean()) for x in A]))
            if lam == 0.95:  # by distance from the last token: the stop token, the last 19 tokens, the 80 before, earlier
                for name, (lo, hi) in END_BINS.items():
                    sl = lambda x: x.flip(0)[lo:hi]
                    h[f"A_{name}"] = float(np.mean([float(sl(x).mean()) for x in A if len(sl(x))]))
                    h[f"V_{name}"] = float(np.mean([float(sl(v[k]).mean()) for v, _, _ in vr if len(sl(v[k]))]))
        pairs = [(vm[j][0][k], vm[j + 1][0][k]) for j in range(0, len(vm), 2)]  # (solved, failed) of one prompt
        for name, f in POINTS.items():
            h[f"auroc_{name}"] = float(np.mean([(at(s, f) > at(t, f)) + 0.5 * (at(s, f) == at(t, f)) for s, t in pairs]))
        h["auroc_rowmean"] = float(np.mean([(s.mean() > t.mean()) + 0.5 * (s.mean() == t.mean()) for s, t in pairs]))
        res[k] = h
        print(f"[probe] {k}: " + " ".join(f"{m} {x:.3f}" for m, x in h.items()), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "value_probe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
