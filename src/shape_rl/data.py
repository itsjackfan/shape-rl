"""Train loaders: one function per dataset -> Dataset with columns {prompt (chat messages), answer (str), suite (str)}."""
import datasets
from hydra.utils import instantiate

from shape_rl.rewards import last_boxed

MATH_PROMPT = "{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def _chat(q):
    return [{"role": "user", "content": MATH_PROMPT.format(q=q)}]


def gsm8k(split="train"):
    ds = datasets.load_dataset("openai/gsm8k", "main", split=split)
    return ds.map(lambda x: {"prompt": _chat(x["question"]), "answer": x["answer"].split("####")[-1].strip(), "suite": "math"},
                  remove_columns=ds.column_names)


def math(split="train"):
    """Gold = last \\boxed answer of the solution; rows without one (or with an empty one) are dropped."""
    ds = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", split=split)
    ds = ds.map(lambda x: {"prompt": _chat(x["problem"]), "answer": last_boxed(x["solution"]), "suite": "math"},
                remove_columns=ds.column_names)
    return ds.filter(lambda x: bool(x["answer"]))


def by_solve_rate(sources: dict, rollouts: str, cap: int, lo: float = 0.0, hi: float = 1.0, passes: int = 1, seed: int = 0):
    """The source prompts whose base-model solve rate r satisfies lo < r < hi (default: solved sometimes, not always).
    r = mean RL reward of the stage-A samples of a rollout dataset (shape_rl.rollout, `<rollouts>/rollout/s*.prompts.parquet`)
    under the response cap `cap`: a sample scores 1 if it is graded correct and has <= cap tokens (its stop token included),
    so a sample that a larger rollout cap let finish counts as truncated, as in training. Prompts without samples are dropped.
    passes > 1: the kept set `passes` times, each copy in its own seeded order (seed + p), concatenated. Use it with
    train.shuffle_dataset=false and one epoch: the trainer then reads the passes in order, and a requeue resumes at the exact
    position (TRL's sampler starts its shuffle again from the seed after a resume, so later epochs would not)."""
    import glob

    import numpy as np
    import pandas as pd

    from shape_rl.rollout import prompt_id

    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{rollouts}/rollout/s*.prompts.parquet"))])
    rate = {p: np.mean([r == 1 and len(i) <= cap for i, r in zip(ids, rs)])
            for p, ids, rs in zip(df.prompt_id, df.sample_ids, df.sample_rewards)}
    keep = {p for p, r in rate.items() if lo < r < hi}
    ds = datasets.concatenate_datasets(list(sources.values())).filter(lambda x: prompt_id(x["prompt"]) in keep)
    return ds if passes == 1 else datasets.concatenate_datasets([ds.shuffle(seed=seed + p) for p in range(passes)])


def load_train(train_cfg) -> datasets.Dataset:
    return datasets.concatenate_datasets([instantiate(c) for c in train_cfg.values()])


def chat_prompt_ids(tok, messages, chat_template_kwargs) -> list[int]:
    """Token ids of the chat-templated prompt with the generation prompt (the policy input in rollout, RL and eval)."""
    text = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, **chat_template_kwargs)
    return tok(text, add_special_tokens=False).input_ids
