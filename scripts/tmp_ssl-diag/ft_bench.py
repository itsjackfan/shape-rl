"""Speed and memory of one adapter training pass on the 24-layer trunk (branch ssl-diag, exploratory), to size steps 2
and 3 of the final-state study: low-rank adapters on every linear layer of layers 1-24, gradient checkpointing, the
8 tries of a few training problems one sequence at a time (a dummy regression target; only the cost is measured).
Usage: python ft_bench.py D OUT   (writes OUT/ft_bench.json)
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ft_common import CAP, G, H, build_trunk, load_tries
from shape_rl.hidden import load_model

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
dev = "cuda"
df, _ = load_tries(D)
pick = json.loads((OUT / "problems.json").read_text())
model = load_model("Qwen/Qwen3.5-4B").to(dev)
dec, loras = build_trunk(model, adapters=True)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
dec.train()
head = torch.nn.Linear(H, 256).to(dev)
params = [q for lo in loras for q in (lo.A, lo.B)] + list(head.parameters())
opt = torch.optim.AdamW(params, lr=1e-4)
print(f"[bench] adapters {len(loras)}, trainable {sum(q.numel() for q in params) / 1e6:.1f}M", flush=True)
n_tok, longest, t0 = 0, 0, None
for k, p in enumerate(pick["train"][:7]):
    r = df.loc[p]
    for g in range(G):
        ids = [*r.prompt_ids, *r.sample_ids[g][:CAP]]
        h = dec(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0, len(r.prompt_ids) - 1:]
        F.mse_loss(head(h.float()), torch.zeros(len(h), 256, device=dev)).backward()
        n_tok, longest = n_tok + len(ids), max(longest, len(ids))
    opt.step()
    opt.zero_grad()
    if k == 0:  # the first problem warms up
        torch.cuda.synchronize()
        t0, n_tok = time.time(), 0
torch.cuda.synchronize()
res = {"tokens_per_s": n_tok / (time.time() - t0), "problems_timed": 6, "longest_sequence": longest,
       "peak_memory_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "trainable_m": sum(q.numel() for q in params) / 1e6}
print(f"[bench] {res}", flush=True)
(OUT / "ft_bench.json").write_text(json.dumps(res, indent=1))
