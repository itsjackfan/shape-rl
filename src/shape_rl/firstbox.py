"""First-answer evaluation (as Kaden's task-4 metric): for each held-out problem, `draws` samples at the policy temperature,
each graded by its first complete \\boxed (rewards.first_boxed). Seeds: seed XOR the problem id, the same for every model, so
two models are compared on matched draws. Writes <run>/firstbox/<ckpt or base><name>/outcomes.jsonl (one line per problem:
suite, id, the draws' grades) and summary.json. Suites (firstbox.suites): math500, gsm8k (the first gsm8k_n test questions),
aime24, aime25 (30 problems each)."""
import json

import datasets
import hydra
import numpy as np

from shape_rl import paths
from shape_rl.data import MATH_PROMPT, chat_prompt_ids
from shape_rl.rewards import _match, first_boxed
from shape_rl.rollout import prompt_id


SUITES = {
    "math500": lambda F: [(x["problem"], x["answer"]) for x in datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")],
    "gsm8k": lambda F: [(x["question"], x["answer"].split("####")[-1].strip())
                        for x in datasets.load_dataset("openai/gsm8k", "main", split="test").select(range(F.gsm8k_n))],
    "aime24": lambda F: [(x["problem"], str(x["answer"])) for x in datasets.load_dataset("HuggingFaceH4/aime_2024", split="train")],
    "aime25": lambda F: [(x["problem"], str(x["answer"])) for x in datasets.load_dataset("math-ai/aime25", split="test")],
}


def problems(cfg) -> list[dict]:
    rows = [dict(suite=s, q=q, answer=a) for s in cfg.firstbox.suites for q, a in SUITES[s](cfg.firstbox)]
    for r in rows:
        r["messages"] = [{"role": "user", "content": MATH_PROMPT.format(q=r["q"])}]
        r["id"] = prompt_id(r["messages"])
    return rows


def run(cfg):
    paths.guard(cfg)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt

    out = paths.job_dir(paths.run_dir(cfg) / "firstbox" / f"{cfg.ckpt or 'base'}{cfg.firstbox.name}")
    model = str(paths.run_dir(cfg) / cfg.ckpt) if cfg.ckpt else cfg.model.path
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    P, F = problems(cfg), cfg.firstbox
    ids = [chat_prompt_ids(tok, p["messages"], cfg.model.chat_template_kwargs) for p in P]
    llm = LLM(model=model, tokenizer=cfg.model.path, dtype="bfloat16", seed=cfg.seed, gpu_memory_utilization=F.gpu_memory_utilization,
              max_model_len=max(map(len, ids)) + cfg.model.max_new_tokens, limit_mm_per_prompt={"image": 0, "video": 0})
    sp = [SamplingParams(n=F.draws, temperature=F.temperature, top_p=1.0, max_tokens=cfg.model.max_new_tokens,
                         seed=cfg.seed ^ int(p["id"][:8], 16)) for p in P]
    res = llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids], sp)
    lines, by = [], {}
    for p, r in zip(P, res):
        g = [int((fb := first_boxed(o.text)) is not None and _match(p["answer"], fb[1])) for o in r.outputs]
        lines.append(json.dumps(dict(suite=p["suite"], id=p["id"], grades=g)))
        by.setdefault(p["suite"], []).append(np.mean(g))
    (out / "outcomes.jsonl").write_text("\n".join(lines) + "\n")
    summary = {s: {"problems": len(v), "first_answer_success": float(np.mean(v))} for s, v in by.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary


@hydra.main(config_path="../../configs", config_name="firstbox", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
