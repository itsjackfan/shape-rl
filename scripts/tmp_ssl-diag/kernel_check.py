"""Fast linear-attention kernels for the HF model (branch ssl-diag; engineering check before any job uses them; the user's
request to cut iteration time). transformers 5.19 runs Qwen3.5's gated delta rule through flash-linear-attention (fla)
when the package imports, else through a PyTorch reference. fla 0.6.0 sits in a separate folder (FLA_DIR), added to
sys.path only with --fla, so the shared environment and running jobs are untouched.
Per mode, on 3 real tries of cf-data/full (about 2k, 8k and 16k tokens): the final hidden state and the log-probabilities
of the response tokens (no grad), and the gradient of the summed response log-probability with respect to the FIRST
decoder layer's MLP down-projection, so the backward pass runs through every linear-attention layer (with gradient
checkpointing and a chunked output head, as the training jobs run); seconds for each, after one untimed warm-up pass
(Triton compiles fla's kernels on first use). `compare` reads both modes and prints: hidden-state
cosine (minimum over positions), the largest log-probability difference, the gradient's relative difference, speedups.
Accept the fast path if the differences are at bf16 level (log-probability within about 0.05 nats, gradient within
about 2%, the size of the cached-against-full and segment-sum differences seen before).
Usage: python kernel_check.py D OUT ref|fla   then   python kernel_check.py D OUT compare
"""
import json
import sys
import time
from pathlib import Path

FLA_DIR = "/n/netscratch/kempner_krajan_lab/Lab/kzheng/pyext/fla"
D, OUT, MODE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if MODE == "fla":
    sys.path.insert(0, FLA_DIR)  # before transformers imports the model code

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(f"[kc {MODE}]", *a, flush=True)
if MODE == "compare":
    r, f = (torch.load(OUT / f"kernel_{m}.pt", weights_only=False) for m in ("ref", "fla"))
    res = {}
    for k in r["seqs"]:
        a, b = r["seqs"][k], f["seqs"][k]
        cos = torch.nn.functional.cosine_similarity(a["h"].float(), b["h"].float(), dim=-1)
        e = {"tokens": a["n"], "hidden_cos_min": float(cos.min()), "logprob_max_abs_diff": float((a["lp"] - b["lp"]).abs().max()),
             "logprob_sum_diff": float(a["lp"].sum() - b["lp"].sum()),
             "grad_rel_diff": float((a["g"] - b["g"]).norm() / a["g"].norm()),
             "forward_speedup": a["t_fwd"] / b["t_fwd"], "backward_speedup": a["t_bwd"] / b["t_bwd"]}
        res[k] = e
        log(k, {x: round(y, 5) if isinstance(y, float) else y for x, y in e.items()})
    (OUT / "kernel_check.json").write_text(json.dumps(res, indent=1))
    sys.exit()

from shape_rl.hidden import load_model  # noqa: E402

import importlib.util  # noqa: E402
log("fla importable:", importlib.util.find_spec("fla") is not None)
ix = pd.read_parquet(D / "index.parquet", columns=["trace_id", "trace_len", "states"]).drop_duplicates("trace_id")
pick = {}
for target in (2000, 8000, 16000):
    j = (ix.trace_len - target).abs().idxmin()
    pick[f"T{target}"] = ix.loc[j]
model = load_model("Qwen/Qwen3.5-4B").to("cuda").eval()
dec, head = model.get_decoder(), model.get_output_embeddings()
W = dec.layers[0].mlp.down_proj.weight
for q in model.parameters():
    q.requires_grad_(False)
W.requires_grad_(True)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
CH = 2048


def chunk_lp(h, t):
    return torch.log_softmax(head(h).float(), -1).gather(-1, t[:, None])[:, 0]


def grad_of(ids, P):
    dec.train()  # checkpointing acts in train mode only; the model has no dropout
    h = dec(input_ids=ids, use_cache=False).last_hidden_state[0, P - 1:-1]
    t = ids[0, P:]
    lp = sum(torch.utils.checkpoint.checkpoint(chunk_lp, h[c: c + CH], t[c: c + CH], use_reentrant=False).sum()
             for c in range(0, len(t), CH))
    (g,) = torch.autograd.grad(lp, [W])
    dec.eval()
    return g


first = pick["T2000"]
tr0 = pd.read_parquet(D / "rollout" / f"{Path(first.states).stem}.traces.parquet")
w_ids = torch.tensor([list(tr0[tr0.trace_id == first.trace_id].iloc[0].token_ids)[:1024]], device="cuda")
with torch.no_grad():
    model(input_ids=w_ids, use_cache=False)
grad_of(w_ids, 200)  # untimed warm-up (fla's Triton kernels compile on first use)
res = {"seqs": {}}
for k, row in pick.items():
    tr = pd.read_parquet(D / "rollout" / f"{Path(row.states).stem}.traces.parquet")
    tr = tr[tr.trace_id == row.trace_id].iloc[0]
    ids = torch.tensor([list(tr.token_ids)], device="cuda")
    P = int(tr.prompt_len)
    tgt = ids[0, P:]
    torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        lp = torch.log_softmax(out.logits[0, P - 1:-1].float(), -1).gather(-1, tgt[:, None])[:, 0]
        h = out.hidden_states[-1][0, P:].float().cpu()
    torch.cuda.synchronize(); t_fwd = time.time() - t0
    del out
    torch.cuda.empty_cache()
    t0 = time.time()
    g = grad_of(ids, P)
    torch.cuda.synchronize(); t_bwd = time.time() - t0
    res["seqs"][k] = {"n": int(ids.shape[1]), "h": h.half(), "lp": lp.cpu(), "g": g.float().cpu(), "t_fwd": t_fwd, "t_bwd": t_bwd}
    log(f"{k}: {ids.shape[1]} tokens, forward {t_fwd:.1f} s, forward+backward {t_bwd:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB")
    del g
    torch.cuda.empty_cache()
torch.save(res, OUT / f"kernel_{MODE}.pt")
