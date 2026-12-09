"""Build datasets of chat prompts, reference answers and suite names. Filters can reserve problems used to train
the reader, a predictor of answer categories from hidden states. Each row has a prompt (chat messages), an
answer (reference string) and a suite name. The answer-diverse split also carries prompt_id and near-duplicate group."""
import hashlib
import json
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from shape_rl import paths

MATH_PROMPT = "{q}\nPlease reason step by step, and put your final answer within \\boxed{{}}."

# The source solution boxes both tangent radii; last-box extraction dropped the first.
# DigitalLearningGmbH/MATH-lighteval, revision 0530c78699ea5e8eb5530600900e1f328b48acad,
# data/train-00000-of-00001.parquet, problem beginning "In the complex plane, the graph of $|z - 3|".
REFERENCE_ERRATA = {"40cfc2dc6301ac06": ("9", "1,9")}


def prompt_id(messages) -> str:
    return hashlib.sha1(messages[-1]["content"].encode()).hexdigest()[:16]


def correct_reference_answer(prompt_key: str, answer: str | None) -> str | None:
    """Apply source-verified extraction errata without changing unrelated or already corrected answers."""
    old, corrected = REFERENCE_ERRATA.get(prompt_key, (None, None))
    return corrected if answer == old else answer


def split_of(pid: str, split) -> str:
    h = int(pid, 16) % 100
    return "train" if h < split[0] else "val" if h < split[0] + split[1] else "test"


def _chat(q):
    return [{"role": "user", "content": MATH_PROMPT.format(q=q)}]


def gsm8k(split="train"):
    import datasets

    ds = datasets.load_dataset("openai/gsm8k", "main", split=split)
    return ds.map(
        lambda x: {
            "prompt": _chat(x["question"]),
            "answer": x["answer"].split("####")[-1].strip(),
            "suite": "math"
        },
        remove_columns=ds.column_names
    )


def math(split="train"):
    """Extract the last box, apply verified source errata, and drop missing or empty answers."""
    import datasets
    from shape_rl.rewards import last_boxed

    ds = datasets.load_dataset("DigitalLearningGmbH/MATH-lighteval", split=split)
    ds = ds.map(lambda x: {"prompt": _chat(x["problem"]),
                          "answer": correct_reference_answer(prompt_id(_chat(x["problem"])),
                                                             last_boxed(x["solution"])), "suite": "math"},
                remove_columns=ds.column_names)
    return ds.filter(lambda x: bool(x["answer"]))


def norm_problem(q: str) -> str:
    """Normalize case, math delimiters and whitespace to match duplicate problems."""
    import re

    return re.sub(r"\s+", " ", re.sub(r"[$\\{}]", " ", q.lower())).strip()


def _competition(rows, exclude):
    """Read (problem, answer) pairs. Keep the first occurrence of each normalized problem. The optional exclusion
    file is a JSON list of strings already normalized with norm_problem."""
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
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_json(
        hf_hub_download("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json", repo_type="dataset")
    )
    return _competition(zip(df.problem, df.answer), exclude)


DAPO_HEAD = (
    "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer "
    "(without quotes) where $Answer is the answer to the problem.\n\n"
)
DAPO_TAIL = "\n\nRemember to put your answer on its own line after \"Answer:\"."


def dapo17k(exclude: str | None = None):
    """Strip the dataset's answer-format instruction before applying the shared math prompt."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(
        hf_hub_download("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet", repo_type="dataset")
    )
    rows = (
        (m[0]["content"].removeprefix(DAPO_HEAD).removesuffix(DAPO_TAIL), r["ground_truth"])
        for m, r in zip(df.prompt, df.reward_model)
    )
    return _competition(rows, exclude)


def by_solve_rate(
    sources: dict, rollouts: str, cap: int,
    lo: float = 0.0, hi: float = 1.0, passes: int = 1, seed: int = 0
):
    """Select by capped solve rate. The denominator includes every sampled attempt."""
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
    """Include the generation prompt from the chat template and avoid adding special tokens twice."""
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
    """Require eight sampling indices and at least two answer categories per prompt.
    In validation keep one prompt from each near-duplicate group."""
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
        if is_hidden_credit(cfg):
            hidden = Path(cfg.objective.estimator.checkpoint).resolve()
            readout_identity = dict(hidden_checkpoint=str(hidden), hidden_checkpoint_sha256=file_sha256(hidden))
            if cfg.objective.estimator.get("sparse_calibration"):
                calibration = Path(cfg.objective.estimator.sparse_calibration).resolve()
                readout_identity.update(sparse_calibration=str(calibration),
                                        sparse_calibration_sha256=file_sha256(calibration))
        elif OmegaConf.select(cfg, "objective.estimator._target_") == "shape_rl.paired_credit.PairedControl":
            checkpoint = Path(cfg.objective.estimator.checkpoint).resolve()
            fit = Path(cfg.objective.estimator.fit).resolve()
            readout_identity = dict(paired_checkpoint=str(checkpoint), paired_checkpoint_sha256=file_sha256(checkpoint),
                                    paired_fit=str(fit), paired_fit_sha256=file_sha256(fit))
        elif OmegaConf.select(cfg, "objective.estimator._target_") == "shape_rl.early_control.EarlyControl":
            fit = Path(cfg.objective.estimator.fit).resolve()
            calibration = Path(cfg.objective.estimator.calibration).resolve()
            readout_identity = dict(early_fit=str(fit), early_fit_sha256=file_sha256(fit),
                                    early_calibration=str(calibration), early_calibration_sha256=file_sha256(calibration))
        elif OmegaConf.select(cfg, "objective.estimator._target_") in (
            "shape_rl.witness_divergence.WitnessDivergence", "shape_rl.bellman_divergence.BellmanDivergence"
        ):
            keys = ["fit", "scalar_model", "reader_plan"]
            if cfg.objective.estimator.get("bellman_fit"):
                keys.append("bellman_fit")
            if cfg.objective.estimator.get("native_model"):
                keys.append("native_model")
                readout_identity["divergent_native_head"] = cfg.objective.estimator.get("native_head", "future")
            for key in keys:
                artifact = Path(cfg.objective.estimator[key]).resolve()
                readout_identity[f"divergent_{key}"] = str(artifact)
                readout_identity[f"divergent_{key}_sha256"] = file_sha256(artifact)
        elif OmegaConf.select(cfg, "objective.estimator._target_") == "shape_rl.dense_divergence.DenseDivergence":
            fit = Path(cfg.objective.estimator.fit).resolve()
            readout_identity = dict(dense_divergence_fit=str(fit), dense_divergence_fit_sha256=file_sha256(fit))
        elif not is_sampled_credit(cfg):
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
        """Remove reader training IDs, their near-duplicate groups and extra excluded IDs from the training split.
        Validation must already be disjoint. Return the retained rows and counts by the first matching exclusion."""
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
        provenance = dict(
            reader_training_list=str(self.path), checkpoint=str(self.checkpoint_path), split=split, **counts
        )
        return left, provenance

    def dataset(self, cache, split):
        import datasets
        import pandas as pd

        cache = Path(cache)
        pool = pd.read_parquet(cache / "pool.parquet")
        candidates = answer_diverse_candidates(cache, split, pool)
        left, provenance = self.split(pool, candidates, split)
        rows = datasets.Dataset.from_list([
            {"prompt": _chat(r.text), "answer": correct_reference_answer(r.prompt_id, str(r.answer)),
             "suite": "math", "prompt_id": r.prompt_id,
             "group": int(r.group)} for r in left.itertuples()
        ])
        rows.info.description = json.dumps(provenance, sort_keys=True)
        print(f"[answer_diverse] {rows.info.description}", flush=True)
        return rows


def answer_diverse(cache, reader_training_list, reader_checkpoint, split="train"):
    """Return math prompts with diverse sampled answers and enforce exclusions from reader training."""
    return ReaderExclusions(reader_training_list, reader_checkpoint).dataset(cache, split)


def is_sampled_credit(cfg):
    return OmegaConf.select(cfg, "objective.estimator._target_") in (
        "shape_rl.advantage.SampledStep", "shape_rl.advantage.SampledFirstCut",
        "shape_rl.paired_credit.PairedControl", "shape_rl.early_control.EarlyControl",
        "shape_rl.witness_divergence.WitnessDivergence",
        "shape_rl.bellman_divergence.BellmanDivergence",
        "shape_rl.dense_divergence.DenseDivergence",
    )


def is_hidden_credit(cfg):
    return OmegaConf.select(cfg, "objective.estimator._target_") in (
        "shape_rl.hidden_credit.HiddenStep", "shape_rl.chunk_weight.ChunkWeight",
    )


def is_pilot(cfg):
    return (
        "first_box_draws" in cfg.get("eval", {})
        or "answer_diverse" in (OmegaConf.select(cfg, "data.train") or {})
        or is_sampled_credit(cfg)
        or is_hidden_credit(cfg)
        or OmegaConf.select(cfg, "objective.estimator._target_") == "shape_rl.advantage.ConservedStep"
    )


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
    if OmegaConf.select(cfg, "objective.estimator._target_") == "shape_rl.chunk_weight.ChunkWeight":
        if Path(source.reader_checkpoint).resolve() != Path(cfg.objective.estimator.checkpoint).resolve():
            raise ValueError("chunk reader and exclusion list name different checkpoints")
    if (
        not (is_sampled_credit(cfg) or is_hidden_credit(cfg))
        and Path(source.reader_checkpoint).resolve() != Path(cfg.objective.estimator.checkpoint).resolve()
    ):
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
    """Return the reader identity and check it against saved policy settings when resuming or evaluating a
    checkpoint."""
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
    keys = estimator.keys() if is_sampled_credit(cfg) or is_hidden_credit(cfg) else ("weight", "window", "clip")
    for key in keys:
        if not training and OmegaConf.is_missing(estimator, key):
            continue
        if saved.objective.estimator[key] != estimator[key]:
            raise ValueError(f"policy estimator {key} differs from saved settings")
    return identity


def parquet(path):
    """Prompts converted by scripts/tmp_weight/download_datasets.py: messages, answer and suite columns."""
    import datasets
    import pandas as pd

    df = pd.read_parquet(path)
    return datasets.Dataset.from_list([dict(prompt=[dict(m) for m in row.messages], answer=row.answer, suite=row.suite)
                                       for row in df.itertuples()])
