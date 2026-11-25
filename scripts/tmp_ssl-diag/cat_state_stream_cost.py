"""Cost measurement for a state-stream adapter (approved by Kaden 2026-11-20: measure the cost of one training update in a
smoke test and write a design; NOTHING is trained). In the current arms the try's own tokens are read without gradient and
only the cue branches carry the adapter. A state-stream adapter puts the adapter on the try's own tokens, so every training
read is a forward AND backward through the whole prefix. This script times, on one GPU, for one real training try cut to
T tokens (prompt + response[:T]): (a) the current read (adapter off, no gradient), (b) forward + backward with the adapter
on every adapted matrix and a proxy loss read every 256 tokens (the layer-32 states at those positions; stands in for the
cue losses), without and with gradient checkpointing; reports seconds (median of 3 after a warm-up) and peak GPU memory.
Usage: python cat_state_stream_cost.py CACHE OUT_JSON [--lengths 2048,4096,8192,16384]"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anscat_common import load_tries
from cat_adapter import Reader

ap = argparse.ArgumentParser()
ap.add_argument("cache"), ap.add_argument("out")
ap.add_argument("--lengths", default="2048,4096,8192,16384")
a = ap.parse_args()
meta = pd.concat([pd.read_parquet(f, columns=["prompt_id", "g", "source", "split", "T1", "cat"])
                  for f in sorted(glob.glob(f"{a.cache}/meta_*.parquet"))], ignore_index=True)
ok = np.flatnonzero((meta.split.values == "train") & (meta.cat.values >= 0))
i = int(ok[np.argmax(meta.T1.values[ok])])  # the longest training try (no try reaches the 16,384-token cap before its answer)
LENS = sorted({min(int(x), int(meta.T1.values[i])) for x in a.lengths.split(",")})
tries = load_tries([meta.prompt_id.values[i]], {meta.source.values[i]})
_, pids, resp, _ = tries[meta.prompt_id.values[i]]
R = Reader()
dev = R.dev
out = {"try": f"{meta.prompt_id.values[i]}/{int(meta.g.values[i])}", "gpu": torch.cuda.get_device_name(0), "rows": []}


def timed(fn):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    return float(np.median(ts)), round(torch.cuda.max_memory_allocated() / 2**30, 1)


for T in LENS:
    ids = torch.tensor([list(map(int, pids)) + list(map(int, resp[int(meta.g.values[i])][:T]))], device=dev)
    pos = torch.arange(len(pids) + 255, ids.shape[1], 256, device=dev)

    def read_off():
        with torch.no_grad():
            R.set_on(False)
            R.model(input_ids=ids, use_cache=False, logits_to_keep=1)

    def fwd_bwd():
        R.set_on(True)
        R.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        loss = R.cap["h"][0, pos].float().pow(2).mean()  # proxy for the cue losses read every 256 tokens
        loss.backward()
        R.set_on(False)
        for p_ in R.params():
            p_.grad = None
    row = {"T": T}
    row["read, adapter off, no gradient (s, GB)"] = timed(read_off)
    for ck in (False, True):
        if ck:
            R.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            R.model.gradient_checkpointing_disable()
        R.model.train(ck)  # checkpointing is active only in train mode (no dropout in this model)
        try:
            row[f"forward+backward, adapter on, checkpointing {ck} (s, GB)"] = timed(fwd_bwd)
        except torch.cuda.OutOfMemoryError:
            row[f"forward+backward, adapter on, checkpointing {ck} (s, GB)"] = "out of memory"
            torch.cuda.empty_cache()
        R.model.eval()
    out["rows"].append(row)
    print(json.dumps(row), flush=True)
Path(a.out).write_text(json.dumps(out, indent=1))
