"""Train loaders: one function per dataset -> Dataset with columns {prompt (chat messages), answer (str), suite (str)}."""
import hashlib
import json
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from shape_rl import paths

MATH_PROMPT = "{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def prompt_id(messages) -> str:
    return hashlib.sha1(messages[-1]["content"].encode()).hexdigest()[:16]


def split_of(pid: str, split) -> str:
    h = int(pid, 16) % 100
    return "train" if h < split[0] else "val" if h < split[0] + split[1] else "test"


def _chat(q):
    return [{"role": "user", "content": MATH_PROMPT.format(q=q)}]


def gsm8k(split="train"):
    import datasets

    ds = datasets.load_dataset("openai/gsm8k", "main", split=split)
    return ds.map(lambda x: {"prompt": _chat(x["question"]), "answer": x["answer"].split("####")[-1].strip(), "suite": "math"},
                  remove_columns=ds.column_names)


def math(split="train"):
    """Gold = last \\boxed answer of the solution; rows without one (or with an empty one) are dropped."""
    import datasets
    from shape_rl.rewards import last_boxed

    ds = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", split=split)
    ds = ds.map(lambda x: {"prompt": _chat(x["problem"]), "answer": last_boxed(x["solution"]), "suite": "math"},
                remove_columns=ds.column_names)
    return ds.filter(lambda x: bool(x["answer"]))


def norm_problem(q: str) -> str:
    """Normalized problem text for de-duplication and overlap checks: lower case, $ \\ { } as spaces, runs of space as one."""
    import re

    return re.sub(r"\s+", " ", re.sub(r"[$\\{}]", " ", q.lower())).strip()


def _competition(rows, exclude):
    """[(problem, answer)] -> Dataset: one row per distinct normalized problem (first kept), minus the problems whose normalized
    text is listed in `exclude` (a JSON list; copies of evaluation problems, scripts/tmp_ssl-diag/dataset_check.py)."""
    import datasets

    drop = set(json.loads(open(exclude).read())) if exclude else set()
    seen, out = set(), []
    for q, a in rows:
        k = norm_problem(q)
        if k not in seen and k not in drop:
            seen.add(k)
            out.append({"prompt": _chat(q), "answer": str(a), "suite": "math"})
    return datasets.Dataset.from_list(out)


def deepscaler(exclude: str | None = None):
    """DeepScaleR-Preview (agentica-org; competition problems such as AIME and AMC, about 39,000 distinct) with its answers."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_json(hf_hub_download("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json", repo_type="dataset"))
    return _competition(zip(df.problem, df.answer), exclude)


DAPO_HEAD = ("Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer "
             "(without quotes) where $Answer is the answer to the problem.\n\n")
DAPO_TAIL = "\n\nRemember to put your answer on its own line after \"Answer:\"."


def dapo17k(exclude: str | None = None):
    """DAPO-Math-17k (BytedTsinghua-SIA; 17,006 distinct problems with integer answers; the published file repeats each about
    105 times) without its answer-format instruction, so every set uses MATH_PROMPT."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet", repo_type="dataset"))
    rows = ((m[0]["content"].removeprefix(DAPO_HEAD).removesuffix(DAPO_TAIL), r["ground_truth"]) for m, r in zip(df.prompt, df.reward_model))
    return _competition(rows, exclude)


def by_solve_rate(sources: dict, rollouts: str, cap: int, lo: float = 0.0, hi: float = 1.0, passes: int = 1, seed: int = 0):
    """The source prompts whose base-model solve rate r satisfies lo < r < hi (default: solved sometimes, not always).
    r = mean RL reward of the stage-A samples of a rollout dataset (shape_rl.rollout, `<rollouts>/rollout/s*.prompts.parquet`)
    under the response cap `cap`: a sample scores 1 if it is graded correct and has <= cap tokens (its stop token included),
    so a sample that a larger rollout cap let finish counts as truncated, as in training. Prompts without samples are dropped.
    passes > 1: the kept set `passes` times, each copy in its own seeded order (seed + p), concatenated. Use it with
    train.shuffle_dataset=false and one epoch: the trainer then reads the passes in order, and a requeue resumes at the exact
    position (TRL's sampler starts its shuffle again from the seed after a resume, so later epochs would not)."""
    import glob

    import datasets
    import numpy as np
    import pandas as pd

    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{rollouts}/rollout/s*.prompts.parquet"))])
    rate = {p: np.mean([r == 1 and len(i) <= cap for i, r in zip(ids, rs)])
            for p, ids, rs in zip(df.prompt_id, df.sample_ids, df.sample_rewards)}
    keep = {p for p, r in rate.items() if lo < r < hi}
    ds = datasets.concatenate_datasets(list(sources.values())).filter(lambda x: prompt_id(x["prompt"]) in keep)
    return ds if passes == 1 else datasets.concatenate_datasets([ds.shuffle(seed=seed + p) for p in range(passes)])


def load_train(train_cfg):
    import datasets

    return datasets.concatenate_datasets([instantiate(c) for c in train_cfg.values()])


def chat_prompt_ids(tok, messages, chat_template_kwargs) -> list[int]:
    """Token ids of the chat-templated prompt with the generation prompt (the policy input in rollout, RL and eval)."""
    text = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, **chat_template_kwargs)
    return tok(text, add_special_tokens=False).input_ids


def filter_prompt_length(rows, model, max_prompt_len):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model.path)

    def fits(row):
        return len(chat_prompt_ids(tok, row["prompt"], model.chat_template_kwargs)) <= max_prompt_len

    return rows.filter(fits)


def ordered_ids_sha256(ids):
    encoded = json.dumps(list(ids), separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def answer_diverse_candidates(cache, split, pool):
    """One candidate per eligible prompt, and one per recorded group on validation."""
    import pandas as pd

    pool = pool[(pool.out == "") & (pool.split == split) & pool.source.isin(["math", "gsm8k"])]
    rows = pd.concat([pd.read_parquet(f, columns=["prompt_id", "cat", "g"])
                      for f in sorted(cache.glob("meta_*.parquet"))])
    complete = rows.groupby("prompt_id").g.nunique().eq(8)
    categories = rows[rows.cat >= 0].groupby("prompt_id").cat.nunique()
    diverse = categories.ge(2)
    pool = pool[pool.prompt_id.isin(complete[complete].index) & pool.prompt_id.isin(diverse[diverse].index)]
    pool = pool.sort_values("prompt_id")
    if pool.group.isna().any():
        raise ValueError("candidate prompt lacks a near-duplicate group")
    return pool.drop_duplicates("group") if split == "val" else pool


def extra_exclusions(rows, selected):
    reasons, decisions = {}, []
    for row in rows:
        reason = row["reason"]
        if not isinstance(reason, str) or not reason.strip() or len(reason.splitlines()) != 1:
            raise ValueError("each extra excluded prompt needs one line of reason")
        twin = row.get("reader_prompt_id")
        selected_twin = twin in selected if twin is not None else None
        excluded = twin is None or selected_twin
        decisions.append({**row, "reader_selected": selected_twin, "excluded": excluded})
        if excluded:
            reasons[row["prompt_id"]] = reason
    return reasons, decisions


def check_reviewed_pairs(record):
    for field in ("reviewed_pairs", "extra_excluded_prompt_ids"):
        if not isinstance(record.get(field), list):
            raise ValueError(f"reader training list lacks {field}")
    reasons, pairs = extra_exclusions(record["reviewed_pairs"], set(record["prompt_ids"]))
    if (pairs != record["reviewed_pairs"] or sorted(reasons) != record["extra_excluded_prompt_ids"]
            or reasons != record["extra_excluded_reasons"]):
        raise ValueError("reviewed pair decisions disagree with reader exclusions")


class ReaderExclusions:
    def __init__(self, reader_training_list, reader_checkpoint):
        self.path = Path(reader_training_list).resolve()
        raw = self.path.read_bytes()
        self.record = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        self.checkpoint_path = Path(reader_checkpoint).resolve()
        if Path(self.record["checkpoint"]).resolve() != self.checkpoint_path:
            raise ValueError("reader checkpoint differs from training list")
        if self.record.get("checkpoint_sha256") != file_sha256(self.checkpoint_path):
            raise ValueError("reader checkpoint digest differs from training list")
        check_reviewed_pairs(self.record)

    def identity(self, cfg):
        from credit import kernels

        readout_identity = {}
        if not is_sampled_credit(cfg):
            readout = Path(cfg.objective.estimator.readout).resolve()
            digest = file_sha256(readout)
            if cfg.get("readout_sha256") != digest:
                raise ValueError("readout digest differs from the pilot digest")
            readout_identity = dict(readout=str(readout), readout_sha256=digest)
        manifest = paths.ROOT / "frozen.json"
        return dict(checkpoint=str(self.checkpoint_path), checkpoint_sha256=self.record["checkpoint_sha256"],
                    exclusion_list_sha256=self.digest, **readout_identity,
                    train_ids_sha256=cfg.get("train_ids_sha256"), val_ids_sha256=cfg.get("val_ids_sha256"),
                    manifest_sha256=file_sha256(manifest) if manifest.exists() else None,
                    code=cfg.get("code"), kernels=kernels.fingerprint())

    def split(self, pool, candidates, split):
        trained = self.record
        groups = pool.set_index("prompt_id").group.reindex(trained["prompt_ids"])
        if groups.isna().any() or set(groups) != set(trained["groups"]):
            raise ValueError("reader training groups disagree with the full pool table")

        by_id = candidates.prompt_id.isin(trained["prompt_ids"])
        by_group = candidates.group.isin(trained["groups"]) & ~by_id
        extra = candidates.prompt_id.isin(trained["extra_excluded_prompt_ids"]) & ~(by_id | by_group)
        excluded = by_id | by_group | extra
        left = candidates[~excluded] if split == "train" else candidates
        overlap = left.prompt_id[excluded.loc[left.index]]
        if not overlap.empty:
            raise ValueError(f"{split} prompts overlap reader training: {overlap.tolist()}")

        counts = dict(before=len(candidates), removed_by_id=int(by_id.sum()), removed_by_group=int(by_group.sum()),
                      removed_by_extra_id=int(extra.sum()), left=len(left))
        provenance = dict(reader_training_list=str(self.path), checkpoint=str(self.checkpoint_path), split=split, **counts)
        return left, provenance

    def dataset(self, cache, split):
        import datasets
        import pandas as pd

        cache = Path(cache)
        pool = pd.read_parquet(cache / "pool.parquet")
        candidates = answer_diverse_candidates(cache, split, pool)
        left, provenance = self.split(pool, candidates, split)
        rows = datasets.Dataset.from_list([
            {"prompt": _chat(r.text), "answer": str(r.answer), "suite": "math", "prompt_id": r.prompt_id,
             "group": int(r.group)} for r in left.itertuples()
        ])
        rows.info.description = json.dumps(provenance, sort_keys=True)
        print(f"[answer_diverse] {rows.info.description}", flush=True)
        return rows


def answer_diverse(cache, reader_training_list, reader_checkpoint, split="train"):
    """Clean MATH/GSM8K prompts with two distinct answered categories among eight stored tries."""
    return ReaderExclusions(reader_training_list, reader_checkpoint).dataset(cache, split)


def is_sampled_credit(cfg):
    return OmegaConf.select(cfg, "objective.estimator._target_") == "shape_rl.advantage.SampledStep"


def is_pilot(cfg):
    return ("first_box_draws" in cfg.get("eval", {}) or "answer_diverse" in (OmegaConf.select(cfg, "data.train") or {})
            or is_sampled_credit(cfg) or OmegaConf.select(cfg, "objective.estimator._target_") == "shape_rl.advantage.ConservedStep")


def pilot_output_root(cfg):
    root = Path(cfg.output_root).expanduser().resolve()
    if root.is_relative_to(Path.home().resolve()) or str(root).startswith("/n/home"):
        raise ValueError(f"pilot output_root must be outside home: {root}")
    for path in (paths.run_dir(cfg), root / cfg.exp / "slurm"):
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"pilot directory escapes output_root: {path}")
    return root


def pilot_reader(cfg):
    if not is_pilot(cfg):
        return None
    pilot_output_root(cfg)
    if list(cfg.data.get("train", {})) != ["answer_diverse"]:
        raise ValueError("step credit requires reader-disjoint prompts")
    source = cfg.data.train.answer_diverse
    if not is_sampled_credit(cfg) and Path(source.reader_checkpoint).resolve() != Path(cfg.objective.estimator.checkpoint).resolve():
        raise ValueError("data and estimator name different reader checkpoints")
    reader = ReaderExclusions(source.reader_training_list, source.reader_checkpoint)
    if cfg.get("exclusion_list_sha256") != reader.digest:
        raise ValueError("reader exclusion list digest differs from the reviewed record")
    return reader


def pilot_datasets(cfg, reader):
    cache = cfg.data.train.answer_diverse.cache
    train = reader.dataset(cache, "train")
    val = reader.dataset(cache, "val")
    limit = cfg.max_prompt_len if "max_prompt_len" in cfg else cfg.rollout.max_prompt_len
    train = filter_prompt_length(train, cfg.model, limit)
    for split, rows in (("train", train), ("val", val)):
        ids = rows["prompt_id"] if len(rows) else []
        if ordered_ids_sha256(ids) != cfg.get(f"{split}_ids_sha256"):
            raise ValueError(f"ordered {split} prompt ids differ from the pilot digest")
    return train, val


def policy_reader_identity(cfg, reader, config_path, checkpoint, *, training=False):
    """Compare the requested reader with the policy's first-launch record before writing run outputs."""
    identity = reader.identity(cfg) if reader else None
    if not config_path.exists():
        if reader and checkpoint:
            raise ValueError("policy checkpoint lacks its saved reader identity")
        return identity
    saved = OmegaConf.load(config_path)
    if not (reader or is_pilot(saved) or "reader_identity" in saved):
        return None
    if identity is None or saved.get("reader_identity") != identity:
        raise ValueError("policy reader identity differs or was never recorded")
    estimator = cfg.objective.estimator
    keys = estimator.keys() if is_sampled_credit(cfg) else ("weight", "window", "clip")
    for key in keys:
        if not training and OmegaConf.is_missing(estimator, key):
            continue
        if saved.objective.estimator[key] != estimator[key]:
            raise ValueError(f"policy estimator {key} differs from saved settings")
    return identity
