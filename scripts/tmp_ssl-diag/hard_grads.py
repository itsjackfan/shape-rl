"""Per-segment policy-gradient sketches for the harder setting (branch ssl-diag, exploratory; registered in STATE.md before
it runs). The same method as step_bench_grads.py (see its header: rank-4 B adapters on every linear layer of decoder layers
24-31, seed 0 before any CUDA draw, CountSketch of M = 2^16 buckets with seed 1, prefix forwards through each segment's
end, the output head on the segment's tokens only, a full-response check on the first 3 tries of each shard), for tries
with a variable number of states: the grid states of hard_mc.py (OUT_MC/mc_*.parquet rows: trace_id, t, trace_len;
OUT_MC/mc_*.traces.parquet: token_ids, prompt_len). A try with states at t_1 < ... < t_n has n + 1 segments
[0, t_1), [t_1, t_2), ..., [t_n, T), T = its response length within the cap; a try too short for any state has one.
--fla puts the flash-linear-attention folder first on the path (the fast kernels; checked by kernel_check.py).
Usage: python hard_grads.py OUT_MC OUT SHARD NSHARDS [--fla]   (writes OUT/sketch_{SHARD}.pt; resumes from a partial file)
Shapes: K = segments of a try (variable), M = sketch size, Dg = adapter gradient size.
"""
import sys

FLA_DIR = "/n/netscratch/kempner_krajan_lab/Lab/kzheng/pyext/fla"
if "--fla" in sys.argv:
    sys.path.insert(0, FLA_DIR)  # before transformers imports the model code
    sys.argv.remove("--fla")

import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from ft_common import LoRA  # noqa: E402
from shape_rl.hidden import load_model  # noqa: E402

MC, OUT, SHARD, NSH = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
dev, FIRST, R, CHUNK, M = "cuda", 24, 4, 2048, 2 ** 16
log = lambda *a: print(f"[hg{SHARD}]", *a, flush=True)
torch.manual_seed(0)  # before any CUDA draw, as step_bench_grads.py: the same A matrices

rows = pd.concat([pd.read_parquet(f, columns=["trace_id", "t", "trace_len"]) for f in sorted(MC.glob("mc_[0-9]*.parquet")) if "traces" not in f.name])
tr = pd.concat([pd.read_parquet(f) for f in sorted(MC.glob("mc_*.traces.parquet"))]).drop_duplicates("trace_id").set_index("trace_id")
ts = rows.groupby("trace_id").t.apply(lambda x: np.sort(x.values)).to_dict()
tries = []  # (trace id, prompt_len, T, edges [K + 1])
for tid, p in tr.iterrows():
    P = int(p.prompt_len)
    T = len(p.token_ids) - P
    e = np.concatenate([[0], ts.get(tid, np.array([], int)), [T]]).astype(int)
    assert (np.diff(e) > 0).all(), tid
    tries.append((tid, P, T, e))
cost = np.array([(len(e) - 1) * P + e[1:].sum() for _, P, _, e in tries])
order = np.argsort(-cost, kind="stable")[SHARD::NSH]
mine = [tries[i] for i in order]
log(f"{len(mine)} of {len(tries)} tries; {cost[order].sum() / 1e6:.1f}M tokens forwarded; fla {'fla' in sys.modules or FLA_DIR in sys.path}")

model = load_model("Qwen/Qwen3.5-4B").to(dev)
for q in model.parameters():
    q.requires_grad_(False)
dec = model.get_decoder()
loras = []
for layer in dec.layers[FIRST:]:
    for _, mod in list(layer.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                lo = LoRA(child, R)
                lo.A.requires_grad_(False)
                setattr(mod, cname, lo)
                loras.append(lo)
Bs = [lo.B for lo in loras]
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
dec.train()  # checkpointing acts in train mode only; the model has no dropout
Dg = sum(b.numel() for b in Bs)
head = model.get_output_embeddings()
gen = torch.Generator().manual_seed(1)
bucket = torch.randint(0, M, (Dg,), generator=gen).to(dev)
sign = (torch.randint(0, 2, (Dg,), generator=gen) * 2 - 1).float().to(dev)


def sketch(grads):
    return torch.zeros(M, device=dev).index_add_(0, bucket, sign * torch.cat([g.reshape(-1) for g in grads]).float())


def chunk_logp(h, ids):
    return torch.log_softmax(head(h).float(), -1).gather(-1, ids[:, None])[:, 0]


def seg_grad(ids, plen, a, b):
    """grad_B sum_{t in [a, b)} log pi(r_t | s_t), from a forward on the prompt and the first b response tokens."""
    h = dec(input_ids=ids[:, : plen + b], use_cache=False).last_hidden_state[0, plen - 1 + a: plen - 1 + b]
    tgt = ids[0, plen + a: plen + b]
    lp = torch.cat([checkpoint(chunk_logp, h[c: c + CHUNK], tgt[c: c + CHUNK], use_reentrant=False) for c in range(0, b - a, CHUNK)])
    return torch.autograd.grad(lp.sum(), Bs)


part = OUT / f"sketch_{SHARD}.partial.pt"
done = torch.load(part, weights_only=False) if part.exists() else {}
log(f"resuming with {len(done)} tries done" if done else "fresh start")
t0 = last = time.time()
for n, (tid, plen, T, e) in enumerate(mine):
    if tid in done:
        continue
    ids = torch.tensor([[int(x) for x in tr.loc[tid].token_ids]], device=dev)
    H = torch.stack([sketch(seg_grad(ids, plen, int(e[k]), int(e[k + 1]))) for k in range(len(e) - 1)]).cpu()
    if n < 3:
        full = sketch(seg_grad(ids, plen, 0, T)).cpu()
        log(f"check {tid} (T {T}, {len(e) - 1} segments): |full - sum of segments| / |full| = {float((full - H.sum(0)).norm() / full.norm()):.2e}")
    done[tid] = {"H": H, "edges": e, "T": T}
    if time.time() - last > 180:  # requeue partition: save often
        torch.save(done, f"{part}.tmp")
        os.replace(f"{part}.tmp", part)
        last = time.time()
    if n % 25 == 0:
        log(f"{n + 1}/{len(mine)} tries, {(time.time() - t0) / 60:.1f} min")
torch.save(done, OUT / f"sketch_{SHARD}.pt")
part.unlink(missing_ok=True)
log(f"done: {len(done)} tries in {(time.time() - t0) / 60:.1f} min")
