# Enlarge the reader corpus

For Task 1, generate eight tries once per eligible ranked problem before Kaden sets the three thresholds. After generation ends, check completeness and seal the tries, then score and report text-copy candidates before Kaden chooses a cut. Assign uses from the frozen ranks and explicit screen decisions, then filter the saved tries by problem ID. Build the reader cache from the reader directory alone. The roughly 150 GiB ordinary-state cache is unnecessary for the extension. The recipe below retains the historical reader rows and adds new, disjoint training rows. Its disjointness guarantee applies to the addition. The original full reader and the later policy pilot share prompts, and text review found cross-group copies in the old development set. Preserve that distinction when interpreting the enlarged reader. See `corpus_split.py`, `src/credit/data.py:69`, main `STATE.md:891–893,901,906`.

## Where the data came from

Citations below use `O=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs`, `A=$O/ssl-diag/anscat`, `H=$A/code/61548502` (actual cue launch), and `P=$A/code/61659548` (archived scripts with source). Main `STATE.md` is `/n/home03/kzheng/shape-rl/STATE.md`. Relative source paths belong to the ssl-diag checkout. The historical `cat_*.py` files are in these snapshots. Main `STATE.md:575,585`.

| Stage | Inputs, selection and output |
|---|---|
| Problem list | `A/cache/pool.parquet` holds ID, source, text, key, level, exclusion reason, group, original split and group-adjusted split. MATH uses the last boxed answer in the solution. GSM8K uses the answer after `####`. Competition uses the cleaned DAPO prompt and integer key. Exact IDs keep the first source in MATH, GSM8K, DAPO order. The ID is the first 16 hexadecimal digits of SHA-1 of the formatted user message. `H/anscat_common.py:125–149`, `src/shape_rl/data.py:11–24,77–90`. |
| Cleaning and splits | Drop multiple-choice MATH. Drop DAPO language, answer-wording, conflicting-key and duplicate exclusions. Joint near-duplicate groups are connected components across pooled texts, MATH-500 and AIME 2024. Normalize case, whitespace and math punctuation. Join texts when one contains at least half of the other's distinct word eight-grams occurring in fewer than 20 texts. The surviving group's smallest ID sets its 70/15/15 train/validation/test split by ID modulo 100. With no kept member the builder fell back to the row ID. `H/problem_clean.py:20–59`, `src/shape_rl/data.py:18–20,46–50`, `H/anscat_common.py:145–160`. |
| Eight tries | Both archives use Qwen3.5-4B, thinking disabled, one user message with the shared boxed-answer instruction, model seed 0, bfloat16, temperature 1, full-distribution sampling, eight responses, prompt limit 1,024 tokens, response limit 16,384. Stop on the tokenizer/model end IDs (im_end or endoftext) or the cap. A box does **not** stop generation. Prefix caching is on, maximum concurrent sequences 512, GPU memory fraction 0.85. The generator saves token IDs and last-box grades for **all** eight in `rollout/sNNN.prompts.parquet`. Continuation/trace files represent a selected subset. `O/cf-data/full/config.yaml:5–44`, `O/ssl-diag/hard16c-dapo/config.yaml:6–45`, `src/shape_rl/rollout.py:61–96,141–153,231–242`, `src/shape_rl/rewards.py:55–72`. |
| Historical launch | The entry point is `python -m shape_rl.rollout`. The ordinary run requested up to 20,000 GSM8K/MATH train prompts over 32 shards, then branched on mixed pass rates. Collection spanned commits `02a284f` and `3d20c19`. Competition used 3,000 cleaned DAPO prompts, offset zero, 16 shards, stage A only, code hash `a4e0a91327bb`. It excluded the earlier DAPO pilot and recorded evaluation copies. The resolved commands below reconstruct the application invocation from each saved configuration. The original submit-shell quoting was unavailable. Main `STATE.md:59–66,377,530`, `cluster/run.sbatch:100`, `EXPERIMENT_LOG.md:65`. |
| Grading and categories | The sampler grades the last box of a stopped try, with −1 for truncation. The reader reparses the stored tokens through the cap and uses the **first nonempty completed box**, even on a capped try. T1 counts the tokens before that box, E counts through it. No box gives category −1 and first-answer grade zero. Normalize spacing and LaTeX variants. Join answers equivalent under the math grader in either direction, transitively, within each problem. The most frequent spelling represents each real category. Store each try's grade and category, and each category's count and grade share. `src/shape_rl/rewards.py:50–60`, `H/anscat_common.py:39–54,68–114,183–208`. |
| Historical ordinary cache | `cat_cache.py OUT pool` built the pool. `cat_cache.py OUT S 16` used raw prompt/sample IDs to make per-try metadata, categories, description states, and ordinary prefix states every 32 tokens plus T1. A description state reads the original prompt followed by “The final answer is \\boxed{c}”. The cue extractor needs the first three outputs. Its input loader never opens the ordinary prefix states or their index. `H/cat_cache.py:11–15,40–54,82–100`, `H/cat_cue_states.py:80–89`. |
| Historical cue cache | `cat_flags.py A` found old metadata boundaries that started at the plain word “boxed”. `cat_cue_states.py train A/cache A/cache_cue S 24 --d 256` selected train and validation problems with more than one category **including −1**. It retained their metadata, skipped flagged try state rows, and saved states at 0, every 256 tokens, and T1. At each point it appends the exact cue `\n\nSo the final answer is \\boxed{` and saves raw layers 8, 16, 24, 32 as float16. Each shard saves six files and checkpoints partial extraction every ten minutes. `H/cat_flags.py:1–6,21–34`, `H/cat_cue_states.py:34–64,92–101,111–151`, main `STATE.md:575`. |
| Trainable inputs | `cat_written.py CACHE OUT` locates the first standalone occurrence of the try's eventual answer before T1. The reader keeps answered tries with a saved T1 state. A problem needs a positive non-end grid position shared by at least two kept tries, with at least one loss row strictly before its first-written boundary (T1 if absent). Training takes the train split. It reopens the raw tries, reads cached layer 32 and uses its configured readout checkpoint. The original loader hardcodes the written table and raw roots. The frozen copy below routes both. `P/cat_written.py:22–43`, `src/credit/data.py:69–86,108–160,180–197`, `src/credit/train.py:440–446,463–469`. |

For the historical **application** commands, the working source, recorded guard and output paths belong to their original jobs. These are reconstructions for provenance. Running them against the historical directories would target existing results. The saved YAML contains the full resolved settings for this equivalent per-shard invocation. `src/shape_rl/rollout.py:210–239`, main `STATE.md:59–66,377`.

```bash
# Historical applications, reconstructed per shard using the original source and configuration.
# S denotes the original shard index. These commands are not part of the new launch below.
python -m shape_rl.rollout exp=cf-data ablation=full output_root="$O" \
  'data/train=[gsm8k,math]' rollout.num_prompts=20000 rollout.chunk_prompts=4 \
  model.max_new_tokens=16384 num_shards=32 shard="$S"
python -m shape_rl.rollout exp=ssl-diag ablation=hard16c-dapo code=a4e0a91327bb output_root="$O" \
  'data/train=[dapo17k]' data.train.dapo17k.exclude="$O/ssl-diag/dataset_check/exclude_dapo17k_clean.json" \
  rollout.num_prompts=3000 rollout.offset=0 rollout.branch=false model.max_new_tokens=16384 \
  num_shards=16 shard="$S"
```

## Counts and cost

The two raw archives record 14,964 ordinary and 2,997 competition problems. **17,130 is the cleaned pool**, after source deduplication and exclusions. It contains 7,348 GSM8K, 7,134 MATH and 2,648 competition rows. Projecting the pool and counting positive-sized category sets in the 16 metadata shards reproduces 12,108 training problems, 2,228 with at least two **nonnegative** categories, and 9,880 with fewer than two. The latter count alone does not establish eight answered, agreeing tries. The historical cue rule also admits one real answer plus missing answers. Its 24 shards contain 2,236 train and 452 validation problems. There are 1,239 truly answer-diverse competition problems out of 2,648 (46.79%). The pool labels 8,610 DAPO and nine MATH rows “no stored tries” relative to its two raw archives. I verified those counts using pool/try metadata. The reported 2,181 eligible training problems have corroborating training records. The standard run prints 2,181 at `A/logs/anscat-iter-baseline_cur_s1_a-64218179.out:19`. I did not independently regenerate that count or replay all 17,130 raw response lists on the login node. Main `STATE.md:530,535,891,894,953`, `H/anscat_common.py:147–160,198–205`, `H/cat_cue_states.py:117–123`, `src/credit/data.py:133–159`.

Costs below use decimal bytes and one hour on one physical GPU as one GPU-hour. The disk measurements sum logical file lengths. The dense and cue directories contain 161,088,867,114 and 8,893,386,144 bytes (150.03 and 8.28 GiB). Competition has longer responses. Its state estimates count its own index rows, at 4 × 2,560 × 2 bytes per row. The historic cache stores 3,361,357 dense rows for 2,648 competition problems and 243,211 cue rows for 1,062 selected competition problems. The time estimates exclude setup, queueing and lost work. Evidence for the array format and timers is in `H/cat_cache.py:59–65,94–122`, `H/cat_cue_states.py:57–65,92–101,128–152`.

| Stage and denominator | Bytes per 1,000 problems | Productive GPU-hours per 1,000 |
|---|---:|---:|
| Pool list, 30,581 listed | 160,890 (4,920,203 bytes total) | 0, CPU grouping. `H/anscat_common.py:125–163`. |
| Eight new competition tries | 52,579,446 (157,580,600 bytes / 2,997 × 1,000). Ordinary tries averaged 13,063,862. | 1.312. The 16 stage-A completion timers sum to 14,151 seconds. The logs report 139.79 GiB devices, consistent with H200. One timer starts after a preemption. `O/ssl-diag/slurm/hard16c-dapo-rollout-59821835.out:206,212`, `hard16c-dapo-rollout-59822509.out:211,415,421`, main `STATE.md:377`. |
| Grade, categorize and write metadata, all mixed | 180,734 (2,584,749 metadata + 511,231 category bytes / 17,130, scaled) | 0 GPU arithmetic. On a GPU allocation, 0.2 minutes / 1,071 problems = 0.0031 allocated GPU-h/1,000 for this part. `A/logs/anscat-cache-8-60979567.out:2–7`. |
| Description states, all mixed | 27,278,093 (467,273,728 bytes / 17,130, scaled) | 0.0171 on H100. `A/logs/anscat-cache-8-60979567.out:7–11`. |
| Historical ordinary state arrays and index, optional | 9.376 GB mixed. **25.997 GB** for competition state payload alone. | 0.336 on one mixed H100 shard. About 0.95 for competition if time scales with tokens. Skip this stage. `A/logs/anscat-cache-8-60979567.out:12–25`. |
| Historical flag scan, all 17,402 pool + bench problems | 506 (8,807 bytes total) | 0 GPU arithmetic. Log has counts but no elapsed time. `A/logs/anscat-flags-60998101.out:2–19`. |
| Cue cache, per 1,000 **selected** problems | 3.309 GB mixed including metadata and descriptions. **4.690 GB** competition state payload. Across all 2,688 selected problems the non-state files contribute another 0.0583 GB/1,000. | 1.891 mixed. About **2.80** for competition after token scaling. Six jobs packed four workers/GPU. Sum the longest worker per job, 305 minutes total. Five RTX PRO 6000 GPUs and one H200. `A/logs/anscat-cue-train0-61548502.out:1,90`, `train1-61548508.out:87`, `train2-61548513.out:82`, `train3-61548516.out:77`, `train4-61548536.out:82`, `train5-61548538.out:89` (same `anscat-cue-` prefix). |
| First-written table, 2,688 selected | 49,271 (132,440 bytes total) | 0 GPU arithmetic. The CPU log reaches 20,001 of 21,504 tries at 3.0 minutes. `A/logs/anscat-written-61613410.out:2–13`. |
| Merge | Symlinks for shard files, one combined written table and a small manifest. Exact incremental sizes depend on selection. | 0. Reader reindexes shard-local try rows at load. `src/credit/data.py:69–86,140–145`. |

**Planning envelope before exclusions and rank thresholds.** For 8,610 competition problems, eight tries cost **0.453 GB and 11.29 productive GPU-hours**. The additional nine MATH candidates contribute roughly 0.00012 GB at the ordinary rate. The 32 ordinary stage-A completion timers total 16,323 seconds for 14,964 problems. At that mixed-source rate the nine add 0.0027 GPU-hours. **All 8,619 together project to 0.453 GB and 11.30 GPU-hours**. The MATH-only rate is unknown. See `O/cf-data/slurm/full-rollout-58254132.out:209`, `full-rollout-58254434.out:210`, `full-rollout-58260061.out:630`. At 1,239/2,648, expect about 4,029 answer-diverse competition problems if every candidate were sampled. Cue states for those would occupy **18.9 GB** plus roughly 0.23 GB of category descriptions, indices and metadata at the mixed rate. Estimate **11.3 productive GPU-hours for cues**. The recipe computes descriptions only for selected problems. At 4,029 problems, the mixed per-problem description rate gives 0.07 hours, before adjusting for extra categories per diverse problem. The cue time scales 1.891 by 55,694 / 37,628 historical tokens per selected problem. For generation cost use the ranked inventory. For cue cost use reader-training membership, observed diversity and node throughput. Allow room for per-shard restart files and partially written state arrays. Different GPU types, prompt lengths, preemptions, and smaller jobs change elapsed time. The 224 GB of dense competition states would be additional if regenerated. Sources and denominators are in the table above and `H/cat_cue_states.py:128–152`.

## Freeze and run

The split freezes a rank for each protected-pool survivor. Each source's inventory starts with candidates labeled “no stored tries”. Each removal column counts candidates first excluded by that rule, including protection through a group member in another source. Across a source row, removals plus ranked equal candidates. The split, generation and completeness check need no thresholds.

The split hashes the ASCII string `seed:group` with SHA-256 and maps its first 53 bits to a fraction in [0,1). Generation takes 48 consecutive slices of the manifest sorted by rank, then prompt ID. Workers may finish in any order. ASSIGN first applies the owner-approved, use-blind exclusion and merge decisions. It then applies Kaden's cumulative upper bounds to each surviving unit's rank. The three half-open intervals give reader training, early-credit evaluation and measured reserve. Higher ranks retain null use. A merged unit uses the original rank of its smallest archived group ID. A protected link excludes every ranked member of its connected family, including members of the original archived groups. The smallest group ID chooses the family’s rank independently of the seeded rank draw. Taking the minimum of several rank draws would give large families a higher probability of entering reader training. Ranked-to-ranked links merge archived groups; surviving members of each connected component share one use. Omitted IDs remain represented. No try outcome enters the text decisions.

The split uses every pool row labeled “no stored tries”, regardless of its old hash split. Its exclusions cover the development metadata, all 12 competition point and try shards, anchors, all 24 reader training/checking shards, the pinned reader record and both policy-pilot lists. The historical missing-tries label took precedence over some external test exclusions. Therefore the split also checks the original grouped MATH-500/AIME texts, applies the historical DAPO cleaning/pilot exclusions, and blocks both endpoints of reviewed pilot pairs. It ranks the **archived** group, which can span sources. A missing protected ID or group stops the operation. This specifies disjointness under the recorded equivalence rule. The historical text reviews show that the rule can miss paraphrases. `H/anscat_common.py:117–127,147–160`, `H/problem_clean.py:10–12,20–42`, `corpus_split.py`, `A/adapter/diag/pilot_overlap/half_ext_s1/pilot_20261127/pilot.sh:9–13,32–37`, main `STATE.md:892–893`.

The frozen reader source matches the standard-routine baseline recorded in main `STATE.md:953`. The classical cache helpers come from the archived script copy; the cue path, description formula and first-written rule are specified in `P/cat_cache.py:40–92`, `P/cat_cue_states.py:45–75,183–224`, `P/cat_written.py:22–43`. The local model snapshot pins the extension. The historical log requested model and tokenizer revisions named `main`; it does not identify their resolved commit. `O/ssl-diag/slurm/hard16c-dapo-rollout-59821835.out:5–17`.

```python
# file: generate.py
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

    from anscat_common import MODEL
    from shape_rl.data import MATH_PROMPT, chat_prompt_ids, prompt_id
    from shape_rl.rewards import stop_ids
    from shape_rl.rollout import Checkpoint, Engine, sample_prompts, write

    cfg = OmegaConf.load(f / "generation.yaml")
    cfg.model.path = MODEL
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
```

This driver keeps the eight-try sampler and resumable request store. It records every missing-key or overlength ID in the shard's companion omitted table. This preserves the source loader's key rule and the 1,024-token prompt cap. Complete requests survive preemption. The archived sampler does not give each unfinished request its own seed. It cannot promise identical tokens across different completion schedules. `src/shape_rl/data.py:35–43`, `src/shape_rl/rollout.py:69–96,106–116,141–153`.

```python
# file: cue.py
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
from transformers import AutoTokenizer

from anscat_common import MODEL, load_tries, try_meta
from corpus_split import assert_try_source, assert_membership
from shape_rl.rollout import write

w, f = Path(os.environ["W"]), Path(os.environ["F"])
shard = int(sys.argv[1])
d = Path(os.environ["CUE_WORK"]) / str(shard)
cache = d / "cache"
cache.mkdir(parents=True, exist_ok=True)
if (d / "complete").exists():
    sys.exit()
raw = assert_try_source(w / "uses.parquet", w / "raw/reader_train/rollout", use="reader_train")[shard]
ids = pd.read_parquet(raw, columns=["prompt_id"]).prompt_id.tolist()
assert_membership(w / "uses.parquet", ids, "reader_train")
pool = pd.read_parquet(f / "pool.parquet").set_index("prompt_id").loc[ids].reset_index()
pool = pool.assign(split="train", out="")

def run(script, *args):
    subprocess.run([sys.executable, str(f / script), *map(str, args)], check=True)

if len(ids) and not (cache / "pool.parquet").exists():
    tries = load_tries(ids, set(pool.source))
    assert set(tries) == set(ids)
    meta, cats = try_meta(AutoTokenizer.from_pretrained(MODEL), pool, tries)
    counts = meta.loc[meta.cat >= 0].groupby("prompt_id").cat.nunique()
    selected = set(counts[counts >= 2].index)
    write(meta[meta.prompt_id.isin(selected)].reset_index(drop=True), cache / "meta_0.parquet")
    if selected:
        write(cats[cats.prompt_id.isin(selected)].reset_index(drop=True), cache / "cats_0.parquet")
    write(pool[pool.prompt_id.isin(selected)], cache / "pool.parquet")  # commit the selection last
if len(ids) and len(pd.read_parquet(cache / "pool.parquet")):
    run("descriptions.py", cache, 0, 1)
    run("cat_flags.py", d)
    run("cat_cue_states.py", "train", cache, d / "cue", 0, 1, "--d", 256)
(d / "complete").touch()
```

The new code selects two distinct real answers. The old cue extractor also admitted one answer plus category −1. Both paths retain every try of a selected problem and apply the original flags and training eligibility. The new split determines which reader rows train, so new `reader_train` rows receive `split=train`. New evaluation or reserve rows never enter this selector. Sources for the two rules are `H/cat_cue_states.py:117–139` and `src/shape_rl/data.py:154–159`.

```python
# file: merge.py
import os
from pathlib import Path
import tempfile
import pandas as pd
from corpus_split import assert_membership

w, a = Path(os.environ["W"]), Path(os.environ["A"])
target = w / "enlarged"
if target.exists():
    assert (target / "complete").exists()
    assert (target / "assignment.sha256").read_text() == Path(os.environ["CUE_WORK"]).name
    raise SystemExit()
stage = Path(tempfile.mkdtemp(prefix="merge-", dir=w))
cache = stage / "cache_cue"
cache.mkdir()
(stage / "readout").mkdir()
parts = []
written = [pd.read_parquet(a / "readout/written.parquet")]
flags = [pd.read_parquet(a / "flags.parquet")]
for n in range(24):
    parts.append((a / "cache_cue", n, False))
for n in range(48):
    d = Path(os.environ["CUE_WORK"]) / str(n)
    assert (d / "complete").is_file()
    if (d / "cue/done_0").is_file():
        parts.append((d / "cue", 0, True))
        written.append(pd.read_parquet(d / "written.parquet"))
        flags.append(pd.read_parquet(d / "flags.parquet"))

seen = set()
try_keys = set()
for dest, (src, shard, new) in enumerate(parts):
    keys = pd.read_parquet(src / f"meta_{shard}.parquet", columns=["prompt_id", "g"])
    ids = set(keys.prompt_id)
    assert len(keys) == 8 * len(ids) and keys.groupby("prompt_id").g.nunique().eq(8).all()
    try_keys.update(zip(keys.prompt_id, keys.g))
    assert seen.isdisjoint(ids)
    seen.update(ids)
    if new:
        assert_membership(w / "uses.parquet", ids, "reader_train")
    for prefix, suffix in [("meta",".parquet"), ("index",".parquet"), ("cats",".parquet"),
                           ("states",".npy"), ("desc",".npy"), ("done","")]:
        path = src / f"{prefix}_{shard}{suffix}"
        (cache / f"{prefix}_{dest}{suffix}").symlink_to(path.resolve(strict=True))
table = pd.concat(written, ignore_index=True)
assert not table.duplicated(["prompt_id", "g"]).any()
assert try_keys == set(zip(table.prompt_id, table.g))
table.to_parquet(stage / "readout/written.parquet", index=False)
pd.concat(flags, ignore_index=True).to_parquet(stage / "flags.parquet", index=False)
(stage / "uses.parquet").symlink_to((w / "uses.parquet").resolve(strict=True))
(stage / "assignment.sha256").write_text(Path(os.environ["CUE_WORK"]).name)
(stage / "complete").touch()
stage.rename(target)
```

The merge gives old and new shards distinct numbers. It preserves each shard's local indices and publishes the combined directory only after checking membership and file presence. Keep the linked shard directories for the lifetime of the merged cache. Train with `PYTHONPATH="$F/src:$F"`, the standard routines, and `"$W/enlarged/cache_cue"` as the cache argument. The frozen reader opens the combined written table and only the reader portion of the new raw store. The original checkout still points at the historical corpus. `src/credit/data.py:69–86,140–145,180–197`, `src/credit/train.py:440–469`.

```bash
# file: job.sh
#!/bin/bash
set -euo pipefail
cd "$F"
sha256sum --quiet -c SHA256SUMS
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$F/src:$F" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset FLA_DIR PYTHONOPTIMIZE
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
jobtmp=$(mktemp -d "/scratch/${USER}-corpus-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$jobtmp"' EXIT
export TMPDIR="$jobtmp" TRITON_CACHE_DIR="$jobtmp/triton" TORCHINDUCTOR_CACHE_DIR="$jobtmp/inductor"
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE="$jobtmp"
"$PY" -c 'import os; from shape_rl.paths import check_logged; check_logged("EXPERIMENT_LOG.md", "ssl-diag", os.environ["RUN_NAME"])'
if [[ "$1" == split ]]; then
    cmp pool.parquet "$A/cache/pool.parquet"
    "$PY" corpus_split.py split "$W" --root "$A" --historical-code "$F" --seed 0
    (cd "$W" && sha256sum ranks.parquet > ranks.sha256 && chmod a-w ranks.sha256)
    exit
fi
(cd "$W" && sha256sum --quiet -c ranks.sha256)
case "$1" in
    cue|written|merge)
        export CUE_WORK="$W/work/$(sha256sum "$W/uses.parquet" | cut -d' ' -f1)" ;;
esac
case "$1" in
    generate) "$PY" generate.py "$SLURM_ARRAY_TASK_ID" ;;
    check) "$PY" corpus_split.py check "$W" ;;
    cue)
        (cd "$W" && sha256sum --quiet -c selection.sha256)
        workers=()
        for offset in 0 1 2 3; do
            "$PY" cue.py "$((4 * SLURM_ARRAY_TASK_ID + offset))" &
            workers+=("$!")
        done
        status=0
        for pid in "${workers[@]}"; do wait "$pid" || status=1; done
        exit "$status" ;;
    written)
        (cd "$W" && sha256sum --quiet -c selection.sha256)
        for n in {0..47}; do
            d="$CUE_WORK/$n"
            test -f "$d/complete"
            if [[ -f "$d/cue/done_0" && ! -f "$d/written.parquet" ]]; then
                "$PY" cat_written.py "$d/cache" "$d/written.parquet"
            fi
        done ;;
    merge)
        (cd "$W" && sha256sum --quiet -c selection.sha256)
        "$PY" merge.py ;;
    *) exit 2 ;;
esac
```

The generator’s check sealed the original 48 prompt and omission tables. The clean regeneration published only the 48 prompt tables. Real assignment checks the chosen source against the frozen rank order and the original omission IDs. Each sampled ID must have eight responses and eight grades. It publishes each use directory only after all its shards are ready.

The manifest retains all ranked rows and records the cut name, decision and rank digests, thresholds, family-rank rule, named try source, and SHA-256 of each source prompt shard. For a real assignment it also records the hashes of the filtered prompt shards for each use. `assert_try_source` verifies the files the loader actually reads. A repeated assignment with different source bytes, decisions or thresholds fails.

## Ordered commands for the main session

Use one Bash shell for these blocks. Start with the approved storage and compute lane and an unused `RUN_NAME` whose guard line Kaden has added under `## ssl-diag` in the worktree's experiment log. Setup freezes that log, the code, input snapshots and checksums. Every job verifies the frozen files and guard. The continuation below requires Kaden's text-screen decision and three rank thresholds before assignment. The original setup and generation commands are a fresh-build recipe, not instructions to restart the active build.

### 1. Set up the frozen copy

```bash
set -euo pipefail
export REPO=/n/home03/kzheng/shape-rl-ssl-diag
export O=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs
export A="$O/ssl-diag/anscat"
export LAB=/n/netscratch/kempner_krajan_lab/Lab/kzheng
export PY="$LAB/venvs/shape-rl-ssl-est/bin/python"
export MODEL="$LAB/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
export RUN_NAME="${RUN_NAME:?set the newly logged ablation name}"
export W="$O/ssl-diag/$RUN_NAME"
export F="$W/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir "$W"
mkdir "$F" "$W/logs"
P="$A/code/61659548"
rsync -am --include='*/' --include='*.py' --exclude='*' "$A/code/64138971/src/" "$F/src/"
cp "$P"/{anscat_common,problem_clean,cat_cache,cat_cue_states,cat_flags,cat_written}.py "$F/"
cp "$REPO/scripts/tmp_ssl-diag"/{corpus_split.py,corpus_screen.py,old_set_duplicates.py,corpus_runbook.md} "$F/"
ds="$LAB/.cache/huggingface/datasets"
cp "$ds/HuggingFaceH4___math-500/default/0.0.0/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/math-500-test.arrow" "$F/"
cp "$ds/Maxwell-Jia___aime_2024/default/0.0.0/8d88b2876a82a080e2f172cc9b25d0d9d2cb4792/aime_2024-train.arrow" "$F/"
cp "$REPO/EXPERIMENT_LOG.md" "$F/"
cp "$A/cache/pool.parquet" "$F/"
cp "$O/ssl-diag/hard16c-dapo/config.yaml" "$F/generation.yaml"
cd "$F"
"$PY" -B - <<'PY'
import os, re
from pathlib import Path
from hashlib import sha256
src = Path("corpus_runbook.md").read_text()
for name, code in re.findall(r"^```(?:python|bash)\n# file: ([\w.]+)\n(.*?)^```$", src, re.M | re.S):
    with open(name, "x") as f:
        f.write(code)

def replace(file, old, new):
    p = Path(file)
    s = p.read_text()
    assert s.count(old) == 1, (file, old)
    p.write_text(s.replace(old, new))

w = Path(os.environ["W"])
model = os.environ["MODEL"]
assert Path(model, "config.json").is_file()
for loader, arrow in [('datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")', "math-500-test.arrow"),
                      ('datasets.load_dataset("Maxwell-Jia/AIME_2024", split="train")', "aime_2024-train.arrow")]:
    replace("anscat_common.py", loader, f"datasets.Dataset.from_file({str(Path.cwd() / arrow)!r})")
# The reader addition reads only its own raw role. Split grouping uses test_texts independently.
replace("anscat_common.py", 'CAP, MODEL, LAYERS = 16384, "Qwen/Qwen3.5-4B",',
        f'CF = DAPO = {str(w / "raw/reader_train")!r}\nCAP, MODEL, LAYERS = 16384, {model!r},')
# Check every requested extension ID before the archived helpers load any traces.
manifest = str(w / "uses.parquet")
replace("anscat_common.py", "    want, out, files = set(prompt_ids), {}, []",
        f'    from corpus_split import assert_use\n    assert_use({manifest!r}, prompt_ids, "reader_train")\n'
        '    want, out, files = set(prompt_ids), {}, []')
# Keep the released-model description forward and omit the expensive ordinary prefix-state pass.
s = Path("cat_cache.py").read_text()
assert s.count("# ---- try states") == 1
Path("descriptions.py").write_text(s.split("# ---- try states")[0])
# The per-shard metadata already includes only the selected reader problems.
replace("cat_flags.py", 'metas.append(("bench", pd.read_parquet(A / "bench" / "bench_meta.parquet")))', '')
# Route the training loader in this frozen copy to the combined written table and the new reader-only tries.
data = "src/credit/data.py"
replace(data, "A_ROOT / 'readout/written.parquet'", f"Path({str(w / 'enlarged/readout/written.parquet')!r})")
replace(data, "from pathlib import Path", "from pathlib import Path\nfrom corpus_split import assert_use")
replace(data, "        meta = pd.read_parquet(file)",
        '        meta = pd.read_parquet(file)\n'
        f'        if file.resolve().parent != Path({str(Path(os.environ["A"]) / "cache_cue")!r}).resolve():\n'
        f'            assert_use({manifest!r}, meta.prompt_id, "reader_train")')
replace(data, '    for file in files:\n        table = pq.read_table',
        f'    ranked = pd.read_parquet({str(w / "ranks.parquet")!r}, columns=["prompt_id"])\n'
        f'    assert_use({manifest!r}, want.intersection(ranked.prompt_id), "reader_train")\n'
        f'    reader_files = sorted(glob.glob({str(w / "raw/reader_train/rollout/s*.prompts.parquet")!r}))\n'
        '    for file in files + reader_files:\n        table = pq.read_table')
replace(data, '        for row in table.itertuples():',
        f'        if file in reader_files:\n            assert_use({manifest!r}, table.prompt_id, "reader_train")\n'
        '        for row in table.itertuples():')
files = sorted(p for p in Path(".").rglob("*") if p.is_file())
Path("SHA256SUMS").write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files))
PY
chmod -R a-w "$F"
```

### 2. Split on a CPU compute node

```bash
cpu=(-p shared -A wattenberg_lab -c 2 --mem=24G -t 02:00:00)
common=(--wait --parsable --export=ALL --open-mode=append -o "$W/logs/%x-%A_%a.out")
sbatch "${common[@]}" "${cpu[@]}" -J corpus-split "$F/job.sh" split
cat "$W"/logs/corpus-split-*.out
```

### 3. Generate the 48 neutral shards once

Set `LANE` to one of the three names below. Both public choices use `gpu_requeue` under `wattenberg_lab`. The Kempner H200 alternative uses `kempner_krajan_lab`. Submit the array once for the chosen lane. The blocking submission returns after every array task finishes.

```bash
case "${LANE:?set public-h200, public-h100 or kempner-h200}" in
    public-h200) gpu=(-p gpu_requeue -A wattenberg_lab --gres=gpu:nvidia_h200:1 --requeue) ;;
    public-h100) gpu=(-p gpu_requeue -A wattenberg_lab --gres=gpu:nvidia_h100_80gb_hbm3:1 --requeue) ;;
    kempner-h200) gpu=(-p kempner_h200 -A kempner_krajan_lab --gres=gpu:nvidia_h200:1 --requeue) ;;
    *) exit 2 ;;
esac
sbatch "${common[@]}" "${gpu[@]}" -c 8 --mem=80G -t 04:00:00 --array=0-47 \
    -J corpus-tries "$F/job.sh" generate
```

### 4. Freeze the new assignment and reader code

For the completed `corpus2-tries` build, start here after Kaden chooses. Use one shell for steps 4–7. The path under `code-assign-*` is new. The original generation tree and both archives stay in place. This CPU step copies the original code, small frozen input files, and reader helpers, then installs the source checks in that copy. The screen inputs already exist.

```bash
set -euo pipefail
export REPO=/n/home03/kzheng/shape-rl-ssl-diag
export O=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs
export A="$O/ssl-diag/anscat"
export LAB=/n/netscratch/kempner_krajan_lab/Lab/kzheng
export PY="$LAB/venvs/shape-rl-ssl-est/bin/python"
export RUN_NAME=corpus2-tries
export W="$O/ssl-diag/$RUN_NAME"
export GENERATION_CODE="$W/code"
export F="$W/code-assign-$(date -u +%Y%m%dT%H%M%SZ)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
(cd "$GENERATION_CODE" && sha256sum --quiet -c SHA256SUMS)
assign_scripts="$REPO/scripts/tmp_ssl-diag"
PYTHONPATH="$REPO/src:$assign_scripts" "$PY" -B -m pytest -p no:cacheprovider -q \
    "$assign_scripts/test_corpus_screen.py" "$assign_scripts/test_corpus_split.py"
mkdir "$F"
cp -R "$GENERATION_CODE/." "$F/"
chmod -R u+w "$F"
mv "$F/SHA256SUMS" "$F/GENERATION_SHA256SUMS"
cp "$REPO/scripts/tmp_ssl-diag"/{corpus_split.py,corpus_screen.py,old_set_duplicates.py,corpus_runbook.md} "$F/"
cd "$F"
"$PY" -B - <<'PY'
import os
import re
from hashlib import sha256
from pathlib import Path

source = Path("corpus_runbook.md").read_text()
for name, code in re.findall(r"^```(?:python|bash)\n# file: ([\w.]+)\n(.*?)^```$", source, re.M | re.S):
    Path(name).write_text(code)
original = Path(os.environ["GENERATION_CODE"])
# Keep the frozen Arrow bytes and the original loader's absolute paths auditable.
for name in ("math-500-test.arrow", "aime_2024-train.arrow", "pool.parquet", "anscat_common.py"):
    assert Path(name).read_bytes() == (original / name).read_bytes(), name
# Bind both readers to the exact filtered files published by assignment.
w = Path(os.environ["W"])
manifest = str(w / "uses.parquet")
role = w / "raw/reader_train/rollout"
verified = f"assert_try_source({manifest!r}, {str(role)!r}, use='reader_train')"

def replace_once(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))

common = Path("anscat_common.py")
replace_once(common, "    from corpus_split import assert_use",
             "    from corpus_split import assert_try_source, assert_membership")
replace_once(common, "    assert_use(", "    assert_membership(")
start = common.read_text().index("    want, out, files = set(prompt_ids), {}, []")
end = common.read_text().index("    for f in files:", start)
replace_once(common, common.read_text()[start:end],
             f"    want, out = set(prompt_ids), {{}}\n    files = {verified}\n")

reader = Path("src/credit/data.py")
replace_once(reader, "from corpus_split import assert_use",
             "from corpus_split import assert_try_source, assert_membership, file_sha256")
text = reader.read_text()
assert text.count("assert_use(") == 3
reader.write_text(text.replace("assert_use(", "assert_membership("))
replace_once(reader, f"    reader_files = sorted(glob.glob({str(role / 's*.prompts.parquet')!r}))",
             f"    reader_files = {verified}")
guard = f'            assert_membership({manifest!r}, meta.prompt_id, "reader_train")'
replace_once(reader, guard,
             f'            expected = Path({str(w / "work")!r}) / file_sha256(Path({manifest!r}))\n'
             '            if not file.resolve().is_relative_to(expected):\n'
             '                raise ValueError("cue cache belongs to another assignment")\n' + guard)
replace_once(reader, "        if file in reader_files:",
             '        if file not in reader_files and not set(table.prompt_id).isdisjoint(ranked.prompt_id):\n'
             '            raise ValueError("ranked tries appeared in a historical archive")\n'
             '        if file in reader_files:')
Path("GENERATION_SOURCE.txt").write_text(str(original) + "\n")
files = sorted(p for p in Path(".").rglob("*") if p.is_file())
Path("SHA256SUMS").write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files))
PY
chmod -R a-w "$F"
export PYTHONPATH="$F/src:$F"
sha256sum --quiet -c SHA256SUMS
(cd "$W" && sha256sum --quiet -c ranks.sha256)
```

### 5. Select the inputs

Use the scored pairs bound to the frozen ranks. The recommended proposal uses `CUT=content_nomination`, `TRY_SOURCE=clean_regen`, and cumulative bounds `0.50`, `0.85`, and `1.00`. The other named cuts are `widest`, `refined`, and `answer_content`. Set `DRY_MANIFEST` to the reviewed proposal for the chosen cut, source, and bounds. For this recommendation the proposal is `$A/adapter/diag/task1_corpus/assign_dry/content_nomination_clean_regen_0.50.parquet`.

```bash
: "${CUT:?set content_nomination, answer_content, widest or refined}" "${TRY_SOURCE:?set clean_regen or raw/all}"
: "${TRAIN_END:?set training end}" "${EVAL_END:?set evaluation end}" "${RESERVE_END:?set reserve end}"
export SCREEN="$A/adapter/diag/task1_corpus/screen"
export DECISIONS="$W/screen-decisions.json"
labels=()
case "$CUT" in
    widest|answer_content|content_nomination) ;;
    refined) labels=(--labelled "$SCREEN/nominated_labelled.parquet") ;;
    *) exit 2 ;;
esac
"$PY" corpus_screen.py decide "$W" --pairs "$SCREEN/pairs.parquet" --cut "$CUT" \
    "${labels[@]}" --decisions "$DECISIONS"
```

The historical `widest` cut uses written similarity ≥ 0.6 or masked similarity > 0.5. `refined` keeps its two positive labels, covering 733 automatic nominations and 33 individually accepted pairs.

For `answer_content`, nominate a pair if any of these conditions holds.

- Written similarity ≥ 0.60 or masked similarity ≥ 0.50.
- Either similarity ≥ 0.30 and the normalized answer keys match.
- Either similarity ≥ 0.40 and the partner belongs to a protected set, regardless of the keys.

Then compare both complete texts with numbers masked. Remove each three-word shingle that occurs in more than 1% of ranked problems. Every accepted pair must share a remaining shingle. If the keys differ or either is empty, the Jaccard similarity of the remaining shingle sets must also reach 0.20. A nonempty equal key corroborates weaker overlap. The decision uses the frozen pool and external Arrow files, with answer spelling normalized as in the corpus first-answer rule. The JSON records the frozen input hashes, thresholds, merged groups and exclusions for each protected set.

`content_nomination` keeps every `answer_content` pair. Within the frozen scored pairs it also accepts a nonempty equal key with content similarity ≥ 0.15 at any written or masked score. For a protected partner without a matching nonempty key, it also accepts content similarity ≥ 0.30 if either written or masked similarity reaches 0.30. All thresholds use the unrounded scores. Neither cut reads human labels.

At the recommended bounds this extension caught 27 of the 30 pairs in the second review, including MATH-500 problem 295. It caught 109 of the 112 pairs in the expanded fixed hand check. Three copies fell below 0.15, including one surviving reader-training to early-evaluation pair. Relative to `answer_content`, the extension excluded 94 more ranked problems and reduced the answer-diverse early-evaluation count by nine. The full-text read of 40 uniformly sampled new links found 12 rewordings, six close variants, and 22 different tasks. The draw used Python `random.Random(20261127).sample` over pairs sorted by both IDs. The dry-run tables are `assign_dry/content_nomination_{recall_cost,uses}.csv` and the 40 reads are in `screen/content_nomination_read40.parquet`, all under `$A/adapter/diag/task1_corpus`.

The separate residual sample draws 150 early-evaluation problems uniformly and searches all training and protected texts with any key. The reader should flag a sampled problem once if any displayed neighbor is a copy or close variant. Report that count out of 150 with a binomial interval. This estimates the rate detectable among the four displayed neighbors. A more distant paraphrase or an unrepresented benchmark can escape the search. Report the eventual early-evaluation result on the full set and again with flagged problems removed.

The independent reader’s copy is `$SCREEN/residual_sample.md`. To reproduce it separately for the recommended proposal, use the following command.

```bash
"$PY" corpus_screen.py residual "$W" --seed 20261127 \
    --assignment "$SCREEN/../assign_dry/content_nomination_clean_regen_0.50.parquet" \
    --output "$SCREEN/residual_sample_replay.md"
```

### 6. Assign uses and publish the filtered shards

```bash
: "${DRY_MANIFEST:?set the reviewed dry-run manifest for this selection}"
case "$TRY_SOURCE" in
    clean_regen|raw/all) chmod -R a-w "$W/$TRY_SOURCE" ;;
    *) exit 2 ;;
esac
"$PY" corpus_split.py assign "$W" --try-source "$TRY_SOURCE" --decisions "$DECISIONS" \
    --until "$TRAIN_END" "$EVAL_END" "$RESERVE_END" --compare-dry-run "$DRY_MANIFEST"
(cd "$W"
 sha256sum uses.parquet "$DECISIONS" > selection.sha256.tmp
 mv -f selection.sha256.tmp selection.sha256
 chmod a-w selection.sha256)
```

Real assignment requires `--compare-dry-run`. It checks the sealed source against all 48 source hashes, thresholds, decision hash, and proposed rows. It verifies token lists, publishes `uses.parquet`, then renames each complete filtered directory into place before sealing it. If publication stops between rename and sealing, repeat step 6 with identical inputs. Resume verifies the published prompt and omission hashes before sealing each existing directory. To generate a proposal before sealing the chosen source, use `--dry-run /absolute/path/outside/corpus/proposal.parquet` in place of `--compare-dry-run`.

### 7. Later, build the approved reader cache

Run this stage only after assignment succeeds and the reader-cache work and lane are approved. Keep `F` set to the new frozen continuation directory. The cue array writes only answer-diverse reader rows under `$W/work/<uses-file-SHA256>/`. It recomputes first-box categories from the verified reader tries. At the historical competition rate, budget about 2.8 GPU-hours and 4.75 GB per 1,000 answer-diverse reader problems, plus restart space. The recommended example selects 1,758 such problems, for about 4.9 productive GPU-hours and 8.4 GB of cue data. These estimates use historical competition throughput. The written stage is CPU-only and writes first-written positions. The CPU merge links old and new shards under `$W/enlarged/` and combines their flags and written tables. Train from this frozen copy with `PYTHONPATH="$F/src:$F"` after verifying both checksum lists.

```bash
cpu=(-p shared -A wattenberg_lab -c 2 --mem=24G -t 02:00:00)
common=(--wait --parsable --export=ALL --open-mode=append -o "$W/logs/%x-%A_%a.out")
case "${LANE:?set public-h200, public-h100 or kempner-h200}" in
    public-h200) gpu=(-p gpu_requeue -A wattenberg_lab --gres=gpu:nvidia_h200:1 --requeue) ;;
    public-h100) gpu=(-p gpu_requeue -A wattenberg_lab --gres=gpu:nvidia_h100_80gb_hbm3:1 --requeue) ;;
    kempner-h200) gpu=(-p kempner_h200 -A kempner_krajan_lab --gres=gpu:nvidia_h200:1 --requeue) ;;
    *) exit 2 ;;
esac
sbatch "${common[@]}" "${gpu[@]}" -c 12 --mem=100G -t 08:00:00 --array=0-11 \
    -J corpus-cues "$F/job.sh" cue
sbatch "${common[@]}" "${cpu[@]}" -J corpus-written "$F/job.sh" written
sbatch "${common[@]}" "${cpu[@]}" -J corpus-merge "$F/job.sh" merge
```

The early-credit builder checks the rollout directory and assigned roles before a real build. It accepts the pinned source or verified early-evaluation view. A plan-only invocation can price work before assignment. A role-free engine smoke requires both builder arguments `--engine-smoke-without-roles` and `--verify-smoke-plan PATH`. An available role file still takes precedence. The four-argument `early_credit_smoke.sh` wrapper does not supply the role-free flag. The builder caps the smoke at four selected problems, 32 draws per prefix, and one shard. Its manifest records `engine_smoke`, `role_file_used`, `uses_sha256`, and `permitted_scoring`. Use only restart checks on a smoke dataset. The current scorer needs its own guard to enforce that restriction.

Copies can survive if the texts share no rare shingle or their similarity falls below the cut. The protected inputs omit AMC, Minerva Math, OlympiadBench, the GSM8K test set, and the older ordinary-state cache. Historical reader rows and the new reader addition also use different answer-diversity rules, as described above.
