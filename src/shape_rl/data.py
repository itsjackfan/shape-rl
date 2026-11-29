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


def rollout_prompts(data: str, output_root: str, lo: float = 0.0, hi: float = 1.0):
    """GSM8K + MATH train prompts whose pass rate in a stage-A rollout dataset (<output_root>/<data>/rollout) lies strictly
    between lo and hi (default: prompts the model sometimes solves), matched by rollout.prompt_id."""
    import glob

    import pandas as pd

    from shape_rl.rollout import prompt_id

    p = pd.concat([pd.read_parquet(f, columns=["prompt_id", "pass_rate"]) for f in glob.glob(f"{output_root}/{data}/rollout/s*.prompts.parquet")])
    keep = set(p[(p.pass_rate > lo) & (p.pass_rate < hi)].prompt_id)
    ds = datasets.concatenate_datasets([gsm8k("train"), math("train")])
    return ds.filter(lambda x: prompt_id(x["prompt"]) in keep)


def load_train(train_cfg) -> datasets.Dataset:
    return datasets.concatenate_datasets([instantiate(c) for c in train_cfg.values()])


def chat_prompt_ids(tok, messages, chat_template_kwargs) -> list[int]:
    """Token ids of the chat-templated prompt with the generation prompt (the policy input in rollout, RL and eval)."""
    text = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, **chat_template_kwargs)
    return tok(text, add_special_tokens=False).input_ids
