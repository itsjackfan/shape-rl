"""Why the forced-answer probe's cache check failed (branch ssl-diag): per-token log-probabilities of an answer after a
prefix + cue, from the cached path (prefix forward with cache, then the answer tokens) and from one full forward, in
bf16 and in float32. A misalignment shows as one token off by a lot; rounding shows as small spread differences that
vanish in float32.
Usage: python fa_check.py D
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from ft_common import CAP, G, load_tries, try_meta
from shape_rl.hidden import load_model
from shape_rl.rewards import last_boxed

D = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
val = df[(df.split == "val") & ~df.index.isin(mc)].index.tolist()
meta = try_meta(df, val[:400], tok)
i = [k for k in range(400) if 0 < meta["y"][k].mean() < 1][0]
g = int(np.nonzero(meta["fin"][i])[0][0])
p = val[i]
cue = tok.encode("\n\nSo the final answer is \\boxed{", add_special_tokens=False)
pre = [*df.loc[p].prompt_ids, *df.loc[p].sample_ids[g][:200]]
ans = last_boxed(tok.decode(df.loc[p].sample_ids[g][:CAP]))
ids = tok.encode(ans + "}", add_special_tokens=False)
print(f"[check] answer {ans!r} -> {len(ids)} tokens {ids}", flush=True)
for dtype in (torch.bfloat16, torch.float32):
    model = load_model("Qwen/Qwen3.5-4B", dtype=dtype).to("cuda")
    with torch.no_grad():
        out = model(input_ids=torch.tensor([pre + cue], device="cuda"), use_cache=True, logits_to_keep=1)
        cached = [float(torch.log_softmax(out.logits[0, -1].float(), -1)[ids[0]])]
        o = model(input_ids=torch.tensor([ids[:-1]], device="cuda"), past_key_values=copy.deepcopy(out.past_key_values), use_cache=True)
        cached += torch.log_softmax(o.logits[0].float(), -1)[torch.arange(len(ids) - 1), torch.tensor(ids[1:])].tolist()
        x = pre + cue + ids
        lp = torch.log_softmax(model(input_ids=torch.tensor([x], device="cuda"), use_cache=False).logits[0].float(), -1)
        n = len(pre) + len(cue)
        full = lp[torch.arange(n - 1, len(x) - 1), torch.tensor(ids)].tolist()
        # a third path: the full sequence but with the cache built over prefix + cue, as generation does it
        print(f"[check] {dtype}: cached {np.round(cached, 3).tolist()} sum {sum(cached):.3f} | full {np.round(full, 3).tolist()} sum {sum(full):.3f} | max token diff {np.max(np.abs(np.array(cached) - np.array(full))):.3f}", flush=True)
    del model
    torch.cuda.empty_cache()
