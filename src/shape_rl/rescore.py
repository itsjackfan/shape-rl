"""Re-score the teacher-forced probe (b, ent_gold) of the finished chunks of a belief or attr run with the current
belief.gold_scores; the other columns stay valid. Output: rescore/<source chunk>.parquet, row-aligned with the source chunk.
Chunks go to shards by a hash of their name, so shards can be rerun while the source run still writes chunks."""
import time
import zlib
from pathlib import Path

import hydra
import pandas as pd
import torch
from omegaconf import OmegaConf

from shape_rl import paths
from shape_rl.attr import kept, logprob_scores, trace_cut
from shape_rl.belief import load_traces
from shape_rl.hidden import load_model
from shape_rl.rollout import check_config, write


def requests(tok, rows: pd.DataFrame, traces: pd.DataFrame, S, kind: str):
    """-> prefixes, cues, golds of the source rows (attr: cut trace minus the removed windows; belief: prompt + r_<t)."""
    tr, cut, prefixes, cues, golds = {t.trace_id: t for t in traces.itertuples()}, {}, [], [], []
    for r in rows.itertuples():
        t = tr[r.trace_id]
        if kind == "attr":
            r_T, cue = cut[r.trace_id] = cut.get(r.trace_id) or trace_cut(tok, t, S.cue)
            prefixes.append(t.prompt_ids + r_T[kept(len(r_T), r.starts, r.sizes)].tolist())
        else:
            cue = S.cue
            prefixes.append(t.prompt_ids + t.ids[:r.t])
        cues.append(cue)
        golds.append(t.answer)
    return prefixes, cues, golds


def run(cfg):
    paths.guard(cfg)
    from transformers import AutoTokenizer

    out, R = paths.run_dir(cfg), cfg.rescore
    (out / "rescore").mkdir(parents=True, exist_ok=True)
    check_config(out, cfg)
    src_dir = Path(cfg.output_root) / R.data
    src = OmegaConf.load(src_dir / "config.yaml")
    kind = "attr" if "attr" in src else "belief"
    traces = load_traces(OmegaConf.merge(src, {"shard": 0, "num_shards": 1, "output_root": cfg.output_root}), src[kind])
    tok, device, model = AutoTokenizer.from_pretrained(src.model.path), "cuda" if torch.cuda.is_available() else "cpu", None
    for f in sorted((src_dir / kind).glob("s*_c*.parquet")):
        dst = out / "rescore" / f.name
        if zlib.crc32(f.name.encode()) % cfg.num_shards != cfg.shard or dst.exists():
            continue
        model = model or load_model(src.model.path).to(device)
        t0 = time.time()
        prefixes, cues, golds = requests(tok, pd.read_parquet(f), traces, src[kind], kind)
        write(pd.DataFrame(logprob_scores(model, tok, prefixes, cues, golds, R.batch_tokens, device)), dst)
        print(f"[rescore] {f.name}: {len(golds)} rows, {time.time() - t0:.0f}s", flush=True)
    (out / "rescore" / f"s{cfg.shard:03d}.done").touch()


@hydra.main(config_path="../../configs", config_name="rescore", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
