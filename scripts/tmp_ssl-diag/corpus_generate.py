import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from corpus_split import checked_shard, shard_ids


def publish_prompts(rows, path):
    """Publish a DataFrame once; a second writer raises FileExistsError."""
    with NamedTemporaryFile(dir=path.parent, suffix=".part") as file:
        rows.to_parquet(file.name, index=False)
        os.link(file.name, path)


def main():
    w, f = Path(os.environ["W"]), Path(os.environ["F"])
    shard = int(sys.argv[1])
    ids = shard_ids(pd.read_parquet(w / "ranks.parquet"), shard)
    out = w / "raw/all/rollout"
    out.mkdir(parents=True, exist_ok=True)
    pf = out / f"s{shard:03d}.prompts.parquet"
    omitted = out / f"s{shard:03d}.omitted.parquet"
    if pf.exists():
        checked_shard(out, shard, ids)
        return

    from omegaconf import OmegaConf
    from transformers import AutoTokenizer

    from shape_rl.data import MATH_PROMPT, chat_prompt_ids, prompt_id
    from shape_rl.rewards import stop_ids
    from shape_rl.rollout import Checkpoint, Engine, sample_prompts, write

    cfg = OmegaConf.load(f / "generation.yaml")
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    rows = pd.read_parquet(f / "pool.parquet").set_index("prompt_id").loc[ids].reset_index()
    rows["messages"] = [[{"role": "user", "content": MATH_PROMPT.format(q=q)}] for q in rows.text]
    assert [prompt_id(m) for m in rows.messages] == ids
    lengths = [len(chat_prompt_ids(tok, m, cfg.model.chat_template_kwargs)) for m in rows.messages]
    ok = rows.answer.fillna("").ne("") & (pd.Series(lengths, index=rows.index, dtype=int) <= cfg.rollout.max_prompt_len)
    write(rows.assign(prompt_tokens=lengths).loc[~ok, ["prompt_id", "prompt_tokens", "answer"]], omitted)
    inputs = rows.loc[ok, ["prompt_id", "source", "messages", "answer", "split"]].assign(suite="math")
    if len(inputs):
        ck = Checkpoint(pf.with_suffix(".ckpt"))
        eng = Engine(cfg, stop_ids(tok, cfg.model.path))
        raw = sample_prompts(eng, tok, inputs, cfg, ck)
        assert raw.prompt_id.tolist() == inputs.prompt_id.tolist()
        assert raw.sample_ids.map(len).eq(8).all()
        publish_prompts(raw, pf)
        ck.f.unlink(missing_ok=True)
    else:
        empty = inputs.drop(columns="messages").astype({"prompt_id": "string"})
        for col in ("prompt_ids", "sample_ids", "sample_rewards", "pass_rate"):
            empty[col] = []
        publish_prompts(empty, pf)


if __name__ == "__main__":
    main()
