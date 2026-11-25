"""Dataset for the fate-visibility chart (branch ssl-diag; the direction locked on 2026-11-11, proposal_amendments.md).
SET math (default): the MATH training problems of cf-data/full (8 tries each, 16,384-token cap, thinking off), with their
difficulty level and subject (DigitalLearningGmbH/MATH-lighteval, joined by prompt id).
SET dapo: competition math (DAPO-Math-17k) as the level above MATH Level 5, from the stage-A folders of shape_rl.rollout
(level "Competition"); kept problems as problem_clean.keep_competition decides (English, no answer-format wording of
their own, one answer key in their near-duplicate group, one problem per group).

Per try, the first-answer rule: T1 = the number of response tokens before its first complete \\boxed answer starts;
y1 = that answer is correct (the pipeline's matcher); a try with no complete box inside the cap has T1 = its capped
length and y1 = 0. E = the number of response tokens through the end of that box.
Dropped: multiple-choice problems (an option list "(A) ... (B)": the model often boxes the letter, the gold is the value).
group = the problem's near-duplicate cluster (one problem holds at least half of the other's rare word 8-grams): folds
keep a cluster together.
States: one forward of prompt + response[:T1] per try, one try at a time (no padding: on the first run a try padded by
2 tokens in a batch of two differed from its own single forward, cosine as low as 0.67 at some position, so batches are
not used; a diagnostic below measures that difference). The state at response position t has read response tokens
[0, t) (sequence index prompt_len - 1 + t). Saved as float16 for LAYERS (the raw output of each layer; for the last
layer, output_hidden_states holds something else, probably after the final norm) at t = 16, 32, 64, 128, 192, ...
(stride 64) and at t = T1 (the state about to write the first answer).
Checks: on the first 40 tries, the kept prefix holds no complete box and the tokens [T1, E) hold exactly the first one;
the layer hooks equal output_hidden_states for the layers below the last.
Diagnostic (no assertion): once, a try in a padded batch of two against its single forward: per layer, the share of
positions with cosine below 0.999 and below 0.99, the minimum and where it sits.
Usage: python fate_cache.py D OUT SHARD NSHARDS [SET]   (D: rollout folder, or several joined by commas; FATE_META_ONLY=1
  stops after the per-try table)
  writes OUT/meta_{SHARD}.parquet (one row per try, before any forward pass), OUT/index_{SHARD}.parquet (one row per
  state: try row, t), OUT/states_{SHARD}.npy ([states, len(LAYERS), D] float16), OUT/done_{SHARD}; resumes after a
  preemption, also on a GPU of another size (progress_{SHARD}.json counts finished tries).
Shapes: B = batch, L = padded length, D = hidden size.
"""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from problem_clean import keep_competition, near_duplicate_groups
from shape_rl.data import MATH_PROMPT
from shape_rl.hidden import load_model
from shape_rl.rewards import _match, first_boxed
from shape_rl.rollout import prompt_id

DIRS, OUT, SHARD, NSH = sys.argv[1].split(","), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SET = sys.argv[5] if len(sys.argv) > 5 else "math"
OUT.mkdir(parents=True, exist_ok=True)
CAP, LAYERS, STRIDE, MODEL = 16384, (16, 24, 32), 64, "Qwen/Qwen3.5-4B"
log = lambda *a: print(f"[fate{SHARD}]", *a, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)


def first_answer(ids):
    """ids: response tokens (list of int) -> (T1, E, argument): tokens before the first complete box starts, tokens through
    its end, its argument; (len(ids), len(ids), None) when there is none."""
    toks = tok.convert_ids_to_tokens(ids)
    for i in (i for i, w in enumerate(toks) if "boxed" in w):
        s = i  # the box starts at the token that holds its backslash (usually i - 1)
        while s > 0 and i - s < 3 and "\\boxed" not in tok.decode(ids[s: i + 1]):
            s -= 1
        for j in range(i, min(len(ids), i + 256)):
            b = first_boxed(tok.decode(ids[s: j + 1]))
            if b and (j + 1 == len(ids) or (first_boxed(tok.decode(ids[s: j + 2])) or b)[1] == b[1]):  # argument complete
                return s, j + 1, b[1]
    return len(ids), len(ids), None


def correct(gold, arg):
    try:
        return bool(_match(str(gold), arg))
    except Exception:
        return False


# ---- problems of this shard (level-balanced), tries, first answers
if SET == "math":
    ds = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    qs, levels, types = ds["problem"], ds["level"], ds["type"]
    group, dropped = near_duplicate_groups(qs), [bool(re.search(r"\(A\).*\(B\)", q, flags=re.S)) for q in qs]  # multiple choice
else:
    from shape_rl.data import dapo17k

    ds = dapo17k()
    qs = [x[0]["content"].rsplit(MATH_PROMPT.format(q=""), 1)[0] for x in ds["prompt"]]
    levels, types = ["Competition"] * len(qs), ["DAPO"] * len(qs)
    reason, group = keep_competition(qs, list(ds["answer"]))
    dropped = [bool(r) for r in reason]
    log("competition math, removed: " + str(pd.Series([r for r in reason if r]).value_counts().to_dict()))
pid_of = [prompt_id([{"role": "user", "content": MATH_PROMPT.format(q=q)}]) for q in qs]
info = pd.DataFrame({"prompt_id": pid_of, "level": levels, "type": types, "group": group, "mc": dropped}).drop_duplicates("prompt_id")
log(f"{SET}: {len(info)} problems, {info.mc.sum()} dropped, {info.group.nunique()} near-duplicate groups")
info = info[~info.mc].sort_values(["level", "prompt_id"]).iloc[SHARD::NSH].set_index("prompt_id")
meta_f = OUT / f"meta_{SHARD}.parquet"
files = sorted(f for d in DIRS for f in glob.glob(f"{d}/rollout/s*.prompts.parquet"))
tries = {}  # (prompt_id, g) -> (prompt ids, response ids within the cap), int32 arrays
rows = []
for f in files:
    t = pq.read_table(f, columns=["prompt_id", "answer", "prompt_ids", "sample_ids", "sample_rewards"],
                      filters=[("prompt_id", "in", list(info.index))]).to_pandas()
    for r in t.itertuples():
        if (r.prompt_id, 0) in tries:
            continue
        for g in range(8):
            full = len(r.sample_ids[g])
            resp = np.asarray(r.sample_ids[g][:CAP], dtype=np.int32)
            tries[(r.prompt_id, g)] = (np.asarray(r.prompt_ids, dtype=np.int32), resp)
            rows.append({"prompt_id": r.prompt_id, "g": g, "answer": r.answer, "plen": len(r.prompt_ids), "n_resp": len(resp),
                         "y_reward": bool(r.sample_rewards[g] == 1 and full <= CAP), "cut": bool(r.sample_rewards[g] == -1 or full > CAP)})
meta = pd.DataFrame(rows)
if meta_f.exists():
    old = pd.read_parquet(meta_f)
    assert (old.prompt_id.values == meta.prompt_id.values).all() and (old.g.values == meta.g.values).all()
    meta = old
    log(f"meta read from {meta_f.name}")
else:
    t0 = time.time()
    T1, E, y1, has, ans1 = [], [], [], [], []
    for n, r in enumerate(meta.itertuples()):
        ids = tries[(r.prompt_id, r.g)][1].tolist()
        a, b, arg = first_answer(ids)
        if n < 40 and arg is not None:
            again = first_boxed(tok.decode(ids[a: b]))
            assert first_boxed(tok.decode(ids[:a])) is None and again is not None and again[1] == arg, (r.prompt_id, r.g, a, b, arg)
        T1.append(a), E.append(b), has.append(arg is not None), y1.append(arg is not None and correct(r.answer, arg)), ans1.append(arg or "")
    meta = meta.assign(T1=T1, E=E, has_box=has, y1=y1, ans1=ans1)
    for c in ("level", "type", "group"):
        meta[c] = info.loc[meta.prompt_id, c].values
    meta.to_parquet(meta_f)
    log(f"first answers of {len(meta)} tries in {(time.time() - t0) / 60:.1f} min; first-answer checks passed on the first 40")
k = meta.groupby("prompt_id").y1.sum()
lev = info.loc[k.index, "level"]
for name, kk in k.groupby(lev.values):
    log(f"{name}: {len(kk)} problems; mixed {((kk > 0) & (kk < 8)).sum()} ({((kk > 0) & (kk < 8)).mean():.0%}); 2-6 of 8 "
        f"{((kk >= 2) & (kk <= 6)).sum()}; first answer correct {meta[meta.level == name].y1.mean():.3f} (today's reward "
        f"{meta[meta.level == name].y_reward.mean():.3f}); no box {1 - meta[meta.level == name].has_box.mean():.1%}; "
        f"mean tokens to the first answer {meta[meta.level == name].T1.mean():.0f}")

# ---- states
if os.environ.get("FATE_META_ONLY") == "1":
    sys.exit()
if (OUT / f"done_{SHARD}").exists():
    log("states already done")
    sys.exit()


def grid(T1):
    g = [t for t in (16, 32) if t <= T1] + list(range(STRIDE, T1 + 1, STRIDE))
    return g + [T1] if T1 > 0 and (not g or g[-1] != T1) else g


order = np.argsort(-(meta.plen + meta.T1).values, kind="stable")  # longest first
PL, TT = meta.plen.values.astype(int), meta.T1.values.astype(int)
grids = {int(i): grid(TT[i]) for i in order}
index = pd.DataFrame([(int(i), t) for i in order for t in grids[int(i)]], columns=["try", "t"])
offset = np.concatenate([[0], np.cumsum([len(grids[int(i)]) for i in order])])
log(f"{len(index)} states of {len(order)} tries; {int((PL + TT).sum()) / 1e6:.1f}M tokens to forward")
dev = "cuda"
model = load_model(MODEL).to(dev)
dec = model.get_decoder()
Dh = dec.layers[0].mlp.down_proj.weight.shape[0]
gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
cap = {}
for k in LAYERS:  # hidden_states[k] = the output of decoder layer k (1-based); hooks keep 3 layers instead of 33
    dec.layers[k - 1].register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, o[0] if isinstance(o, tuple) else o))
sf, pf = OUT / f"states_{SHARD}.npy", OUT / f"progress_{SHARD}.json"
n = json.loads(pf.read_text())["tries"] if pf.exists() and sf.exists() else 0  # tries of `order` already written
mm = np.lib.format.open_memmap(sf, mode="r+" if n else "w+", dtype=np.float16, shape=(len(index), len(LAYERS), Dh))
log(f"GPU {gb:.0f} GB; " + (f"resuming after {n} tries" if n else "fresh start"))
seq_of = lambda i: np.concatenate([tries[(meta.prompt_id.iloc[i], int(meta.g.iloc[i]))][0], tries[(meta.prompt_id.iloc[i], int(meta.g.iloc[i]))][1][: TT[i]]])


@torch.no_grad()
def forward(seqs, all_layers=False):
    """seqs: list of int32 arrays -> list of [len, len(LAYERS), D] hidden states (right padding; the model is causal)."""
    Lm = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), Lm), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), Lm), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, : len(s)], mask[b, : len(s)] = torch.from_numpy(s.astype(np.int64)), 1
    out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False, output_hidden_states=all_layers, logits_to_keep=1)
    hs = out.hidden_states if all_layers else cap
    return [torch.stack([hs[k][b, : len(s)] for k in LAYERS], 1) for b, s in enumerate(seqs)]


t0 = last = time.time()
checked = False
while n < len(order):
    i = int(order[n])
    n += 1
    if not grids[i]:
        continue
    seq = seq_of(i)
    x = forward([seq])[0]
    if not checked and len(seq) <= 6000 and n < len(order) and grids[int(order[n])]:  # once, on a mid-length try
        full = forward([seq], all_layers=True)[0].float()
        hook = [float((x[:, j].float() - full[:, j]).abs().max()) for j in range(len(LAYERS))]
        assert all(h < 0.01 * float(full.abs().max()) for h in hook[:-1]), hook  # hooks = hidden_states below the last layer
        short = seq_of(int(order[n]))  # the next try is no longer: it gets padded in a batch of two
        got, ref = forward([seq, short])[1].float(), forward([short])[0].float()
        cos = torch.nn.functional.cosine_similarity(ref, got, dim=-1)  # [positions, layers]
        worst = cos.argmin(0)
        log(f"hooks against hidden_states, largest difference per layer {dict(zip(LAYERS, np.round(hook, 3).tolist()))}; padded batch of two "
            f"(lengths {len(seq)}, {len(short)}; prompt {PL[int(order[n])]}) against a single forward, per layer: share of positions with cosine "
            f"< 0.999 {np.round((cos < 0.999).float().mean(0).tolist(), 4).tolist()}, < 0.99 {np.round((cos < 0.99).float().mean(0).tolist(), 4).tolist()}, "
            f"minimum {np.round(cos.min(0).values.tolist(), 4).tolist()} at positions {worst.tolist()} (tokens "
            f"{[tok.decode([int(short[w])]) for w in worst.tolist()]}); median {np.round(cos.median(0).values.tolist(), 5).tolist()}")
        checked = True
    pos = torch.tensor(grids[i], device=dev) + PL[i] - 1
    mm[offset[n - 1]: offset[n]] = x[pos].float().cpu().numpy().astype(np.float16)
    if time.time() - last > 120 or n >= len(order):
        mm.flush()
        pf.write_text(json.dumps({"tries": n}))
        last = time.time()
        log(f"{n}/{len(order)} tries, {(time.time() - t0) / 60:.1f} min")
mm.flush()
index.to_parquet(OUT / f"index_{SHARD}.parquet")
(OUT / f"done_{SHARD}").touch()
log(f"done: {len(index)} states in {(time.time() - t0) / 60:.1f} min")
