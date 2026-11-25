"""Rollout throughput settings (branch ssl-diag; engineering, the user's request to cut rollout time; registered in
STATE.md before it ran). The hard-set pilot generated 5,541 tokens per GPU-second, and each shard spent much of its time
in a tail where a few long tries decode alone. Qwen3.5-4B ships a multi-token-prediction layer, which vLLM 0.32 can use
for speculative decoding (method "mtp"): a draft of k tokens is checked by the full model in one step, and its
rejection sampler keeps the sampling distribution of the full model.
Per setting, one vLLM engine on the same N DeepScaleR pilot problems (8 tries each, temperature 1, the pilot's cap):
wall seconds, generated tokens per second, and the output distribution (solve rate, cut-off share, length quantiles),
so that a setting that changes the distribution (it should not) shows. Settings: base (the pipeline's: memory 0.85,
512 sequences, prefix caching), mtp1, mtp3 (k = 1 or 3 draft tokens).
Usage: python bench_vllm.py A_DIR OUT SETTING [N]   (writes OUT/bench_vllm_<SETTING>.json)
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, TokensPrompt

from shape_rl.rewards import grade, stop_ids

def main():  # vLLM may start its engine in a fresh process that re-imports this file
    A_DIR, OUT, SETTING = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL, CAP = "Qwen/Qwen3.5-4B", 32768
    spec = {"base": None, "mtp1": {"method": "mtp", "num_speculative_tokens": 1}, "mtp3": {"method": "mtp", "num_speculative_tokens": 3}}[SETTING]
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "prompt_ids", "answer"]) for f in sorted(glob.glob(f"{A_DIR}/rollout/s*.prompts.parquet"))])
    df = df.sort_values("prompt_id").head(N)
    tok = AutoTokenizer.from_pretrained(MODEL)
    kw = {"speculative_config": spec} if spec else {}
    llm = LLM(model=MODEL, dtype="bfloat16", seed=0, generation_config="vllm", gpu_memory_utilization=0.85, max_model_len=1024 + CAP + 1,
              enable_prefix_caching=True, max_num_seqs=512, limit_mm_per_prompt={"image": 0, "video": 0}, **kw)
    sp = SamplingParams(n=8, temperature=1.0, top_p=1.0, max_tokens=CAP, stop_token_ids=sorted(stop_ids(tok, MODEL)), detokenize=False)
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=[int(x) for x in p]) for p in df.prompt_ids], sp, use_tqdm=False)  # numpy ints do not serialize into vLLM requests
    wall = time.time() - t0
    L, R = [], []
    for o, a in zip(outs, df.answer):
        for c in o.outputs:
            L.append(len(c.token_ids))
            R.append(grade(tok.decode(c.token_ids, skip_special_tokens=True), c.finish_reason == "stop", a))
    L, R = np.array(L), np.array(R)
    res = {"setting": SETTING, "problems": int(len(df)), "tries": int(len(L)), "wall_s": wall, "tokens": int(L.sum()),
           "tokens_per_s": float(L.sum() / wall), "solve_rate": float((R == 1).mean()), "cut_off": float((R == -1).mean()),
           "length_quantiles": {q: float(np.percentile(L, q)) for q in (50, 90, 99)}, "mean_length": float(L.mean())}
    print(f"[bench] {json.dumps(res)}", flush=True)
    (OUT / f"bench_vllm_{SETTING}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
