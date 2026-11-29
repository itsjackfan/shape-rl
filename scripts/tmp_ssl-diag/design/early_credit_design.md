# Measuring early credit within a reasoning try

Task 2 measures which early stretch of a single saved Qwen3.5-4B try most changes its chance of giving a correct answer. The population starts with every problem on a supplied list. Kaden has not chosen the open IDs, the sealed split, the sample size, or the final width. The commands below are a launch request.

## What the score estimates

Let $t$ count completion tokens after the prompt. For a saved prefix, $p_t$ is the probability that its first nonempty boxed answer is correct when the corpus policy continues it. Each draw receives the original remaining allowance, $16384-t$. Decode the prefix and suffix together. The first nonempty box wins even if a later box differs or the generation hits its cap. No box by termination scores zero.

A complete stretch from $a$ to $b$ has credit $p_b-p_a$. For a reader with value $v_t$, rank $v_b-v_a$ against the measured change over the early stretches **inside the same try**. The default primary statistic is the average of these within-try Spearman correlations, weighted by the number of scored stretches in each try. This retains the historical yardstick weighting with one try per problem. The target uses all draws. Its correlations are with finite-sample estimates of credit. Label noise and target-dependent rank eligibility both affect the result.

Early defaults to a complete stretch ending at or before half the token distance to the first written answer, and before any token of its paragraph. The onset is the first standalone match to the try's first boxed argument in its pre-box text, falling back to box onset. A short number can occur earlier as an intermediate result. The optional length cutoff switches short answers to the box onset and the start of the box's paragraph. The plan shows the coverage of each rule before sampling any continuation. Guarded `pre_box` ends at the start of the box paragraph, even when the answer first appears in an earlier paragraph. A try without a box has no answer-relative onset and remains in the denominator.

- **Three or more early stretches.** Round reader changes to 12 significant digits by default before ordering them. Sort the rounded changes and group those within an absolute tolerance of the smallest change in each group (default `1e-12`). This gives zero and floating-point noise near zero the same average rank and prevents chains of near ties from joining distant changes. The measured changes use integer success counts, so their ties are exact. Constant measured changes give no defined rank. A constant reader scores zero on an eligible try. Readers share support. Missing values at required endpoints remove the whole try from that comparison and are counted.
- **Two early stretches.** Score the order of their two changes. A reader tie gets half credit. A target tie leaves the order undefined. Report both tie counts.
- **One early stretch.** Report squared error on the probability-change scale for probability-valued readers. The token-length rule has no probability calibration.
- **Zero early stretches.** Count the problem. Provide geometric coverage and scored support separately, including missing labels when the empty prefix is disabled.
- **Longer stretches.** Merge stretches 1+2, 3+4, and so on from the original start. Use only the outer endpoints. An odd last stretch has no partner. These are disjoint pairs and their actual widths vary. The score reports their own zero/one/two/three-plus coverage.
- **Measurement reference.** Rank changes estimated from half A against changes from half B at the same endpoints. Both sets must vary for the reference correlation. Adjacent changes share an endpoint within each half. The two halves use disjoint draws. The reference has its own reported support.
- **Paragraph against line.** From every main stretch start, find the first admissible line end at or beyond the target. Preserve the display-math scan from the start of the try. Share identical endpoints and draws. Match early endpoints with a width difference within the configured fraction of the main width. The scorer reports the paragraph-minus-line difference on common support, including the split-half comparison. Identical ends provide no evidence that the boundary choice matters. Read the counts of identical and distinct ends alongside the interval.
- **Uncertainty.** The percentile bootstrap resamples whole selected problems with replacement, using the same multiplicities for both readers and both boundary rules. It preserves endpoint reuse. It describes variation over problems for the saved labels. It cannot remove Monte Carlo noise. Intervals require at least two contributing problems.

The historical reader comparison defines the weighting and constant-reader convention. The locked task makes early within-trajectory ranking primary. [Frozen yardstick](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/by_kind_0850/yardstick.py) · [Locked task](/n/home03/kzheng/shape-rl/STATE.md:952)

## What the builder saves

The source is one explicit rollout directory. The ordered ID file contains one lowercase, 16-hex-digit prompt ID per line. Its order determines the first N. Use an open list fixed independently of try length, correctness or reader performance. Before the first request, every worker checks the entire supplied file, including IDs beyond N and outside its slice. The source generator's rank mapping must locate each ID exactly once in an existing source file with eight saved tries. An available assignment manifest must authorize every selected ID for early-credit evaluation. When the default role file is absent the builder prints that it skipped the authorization check. The owner supplies the open designation and checks overlap with reader training problems.

For each ID, the sizing script's seeded uniform rule selects a try before inspecting outcomes. Measure every complete main boundary whose exclusive prefix contains no token of the first box. The offset at box onset is admissible. A trailing fragment has no complete stretch. An unboxed try contributes complete boundaries before the cap. Each scored start and end uses the exact saved tokens, including at $t=0$. Measuring the prompt once supplies the start of the first stretch and its line control. It costs at most 524,288 generated tokens at 32 draws. Only newly sampled continuations enter the two halves.

| Location | Contents |
|---|---|
| `manifest.json` | Ordered selected IDs, corpus source, hashes of the ranks, generation recipe and role assignment when available, resolved sampler, model snapshot, package versions, sampler source, measurement settings, shard count and storage ceiling. |
| `records/<first two ID digits>/<prompt_id>.json.gz` | One record per selected problem. Includes source shard, prompt ID, selected try index, exact prompt and selected response token IDs, other tries by original index, gold answer, first-box outcomes for all eight tries in source order, selected try's boxed argument and outcome, inferred termination, first box start/end, written onset, and the starts of both the written-answer and box paragraphs. Offsets count completion tokens. Null anchors indicate no box. |
| `token_hash` | SHA-256 of UTF-8 compact JSON `[prompt_ids, token_ids]` for the selected try. Recompute before joining external states or values. |
| `stretches` | Exclusive start/end, actual boundary kind, common-start line endpoint or null, and measurement availability. |
| `prefixes` | Unique prefix length `t`, boundary kind and its draws. Each draw has index, fixed half, request seed, binary outcome, suffix token count, raw engine finish reason and exact first boxed argument or null. |
| Publication | A problem holds its file lock while its draws are in flight. The builder publishes one complete gzip record by atomic rename. On restart it reuses completed problems and starts every unfinished problem from zero draws. The scorer requires complete records for every selected ID. |

Per-request seeds bind the draw namespace, prompt ID, try index, token hash, prefix length and draw index. Requests use one sample each, the frozen temperature, top-p 1, BF16, and the original stop IDs. Initialization reuses the corpus engine. Index ranges `[0,C/2)` and `[C/2,C)` fix the halves across retries. A rolling pool admits several problems to one engine. After each engine step, a completed problem frees its slot for the next one. Pool size changes the batch, while the selection, request seeds and token allowances stay fixed. Results are reproducible only up to the engine's batch-dependent numerics.

A preemption loses all work on at most `--problems-in-flight` unfinished problems **per interrupted worker** (four at the proposed setting). That loss includes short draws already returned to memory. In the first four heavily interrupted corpus shards, the saved tries reached the cap 8.5% of the time against 10.1% under uninterrupted generation. Retaining the fastest draws on retry would carry that selection into early-credit labels. Use the complete designated list for scoring. The manifest binds the source and measurement configuration. A worker can resume with a smaller pool. Each new attempt appends one byte to the problem’s lock file under the exclusive lock and logs the ID and cumulative attempt number before submitting requests. Reusing a complete record spends no attempt.

```text
Previous    One problem → periodic saves of finished draws → wait for last draw
Current     Validate all IDs → fill problem slots → publish each complete problem → refill
```

A reader can build a `credit.data.PointTask` from the selected prompt, response, and sorted stored offsets. Its held-out reference bank can use the other seven saved tries in original index order. It needs its existing checkpoint and readout. No retokenization or new generations are necessary. Supply CSV or Parquet columns `prompt_id,try_index,token_hash,t,value`, one row per reader prefix. Export IDs as strings to preserve leading zeros. The built-in length comparison uses `value=t`.

The only generated suffix content retained is the first boxed argument. The dataset drops suffix token IDs, remaining suffix text, logits, log probabilities, and hidden states. It keeps the much smaller source tries once per problem. The publisher enforces a shared limit strictly below 3,000,000,000 bytes by default, across compressed records, the manifest and its size ledger. Temporary replacements, filesystem allocation overhead and job logs can need extra disk space. A record that exceeds the remaining budget leaves the dataset incomplete and preserves the earlier record. The release also reports actual bytes and projects record size to 1,000 problems.

## Configuration

These scientific defaults are candidates for the open sample. The model, generation settings and success rule come from the saved corpus.

| Build option | Default and interpretation |
|---|---|
| `--ids`, `--limit` | An explicit open ID file is required. Use all lines unless N is supplied. No implicit split, filtering on outcome or replacement for a short try. |
| `--corpus`, `--rollout`, `--uses` | Corpus defaults to `corpus2-tries`. Specify exactly one approved source. The role file defaults to `<corpus>/uses.parquet` if present. An explicit file is required to exist. |
| `--try-seed`, `--try-index` | Seed 0 selects one uniform index per ID. An explicit common index overrides that draw. |
| `--rule`, `--target`, `--window` | Paragraph, 512 tokens, 128 tokens. A forward scan closes at an admissible paragraph end at or beyond target, falling back to a line at or beyond target + window. Line and fixed rules are available. A fallback can exceed the window. |
| `--include-empty`, `--control` | Both on. Use `--no-include-empty` or `--no-control` to disable either. Only the paragraph main rule buys extra line-control draws. |
| `--draws`, `--seed` | 32 draws per unique prefix, seed namespace 0. Use an even count of at least two. Each half has exactly C/2 draws. |
| `--problems-in-flight` | Four problems per engine. A smaller pool reduces work at risk on preemption. The pool size leaves the plan-only price unchanged. |
| `--shards`, `--shard` | One shard, index zero. Array workers own disjoint slices of the same selected ID order. One GPU per worker. |
| `--plan-only`, `--sizing`, `--tokens-per-second` | Planning reads saved tries, prints the shard price and prints and saves the coverage table for all selected IDs (the first N with `--limit`). It writes `OUT-plan-coverage.json` beside the dataset directory, with the request count per problem and the rule settings. Defaults are the named Task 2 sizing JSON and 9,500 generated tokens/s on one H200. |
| `--output`, `--max-bytes` | A new run directory is required, with the logged ablation as its basename. Default published-dataset limit is 3 decimal GB. |
| Inherited generation settings | Frozen Qwen3.5-4B snapshot `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Thinking off, temperature 1, cap 16,384, original prompt IDs, engine seed 0, prefix caching on. See the resolved sampler in the manifest. |

| Scoring option | Default and interpretation |
|---|---|
| `--dataset`, `--output`, `--values NAME=TABLE` | Dataset and output JSON required. Repeat values for multiple readers. With no table, report length, half agreement, and coverage. |
| `--coverage-only` | Print early-stretch coverage and write the record-only report, including the paired restart checks. This mode needs no reader values. |
| `--early-rule`, `--early-fraction` | `fraction`, 0.5. Alternative `pre_answer` uses the whole pre-written region. `pre_box` uses the box onset. |
| `--written-min-chars K` | Off by default. For `fraction` and `pre_answer`, a stripped boxed argument of at most K characters uses the box onset and box paragraph. Longer answers retain the written onset and its paragraph. |
| `--coverage-written-min-chars K` | With the scoring cutoff off, compare fallback coverage at K = 2 by default. Each report also prints the three original rules and the unguarded pre-box rule. Rows show the number of tries with 0, 1, 2, or 3+ early stretches by answer type and by the selected try's first-box correctness. |
| `--reader-tie-digits`, `--reader-tie-atol` | 12 significant digits followed by an absolute tolerance of `1e-12` for reader pair orders, tie counts and ranks. Zero absolute tolerance gives the relative-only ordering. Single-stretch squared errors use the original reader changes. |
| `--paragraph-guard` | On. Disable with `--no-paragraph-guard`. For a secondary all-pre-box view use `--early-rule pre_box --no-paragraph-guard`. |
| `--weighting` | `stretches`, following the yardstick. `problems` weights each eligible try equally. |
| `--control-tolerance` | 0.25 of the main stretch's actual width. Start positions match exactly. Report residual end-distance differences. |
| `--bootstrap`, `--seed` | 2,000 problem resamples, seed 0. Intervals use the 2.5th and 97.5th percentiles. |

## First-sample restart checks

The scorer uses the completed records alone. At the empty prefix, it computes **restarted success minus saved success** for each problem. The first share uses all 32 new draws at the proposed settings. The second uses all eight original tries, regraded with the same first-box rule. A positive mean means that restarted draws succeed more often.

At each measured depth it also computes **selected try outcome minus restarted success**. A positive mean means that the selected saved tries succeed more often than the continuations from those prefixes. The exact-token report includes shared and line-only endpoints. The 512-token bins cover positive prefix lengths 1–512, 513–1,024, and so on. Each problem contributes its mean draw success across its distinct measured prefixes in that bin. Token zero stays in the exact-depth report. For comparison with the policy smoke, read the 1–512 bin alongside the exact row for token 512 when available. The main-boundary report aligns problems after the first stretch, after the second, and so on, and gives the actual token depths. Read the contributing problem count at each depth because only longer tries reach the later boundaries.

Both checks average paired differences with equal weight per contributing problem. They report both success means, the paired standard error, and a 95% problem-bootstrap interval when at least two problems contribute. The interval measures uncertainty in the mean gap. The first sample estimates the gap on its contributing problems. A small smoke can have a wide interval or only one problem in a bin. Kaden has not set a numerical acceptance threshold.

## Cost of an open sample

For distinct measured offsets $U$, the hard suffix-token ceiling is $C\sum_{t\in U}(16384-t)$. Shared paragraph and line endpoints cost once. With target 512 and 32 draws, there are at most 31 complete main stretches, 31 line endpoints and the origin. The ceiling is **16,777,216 tokens per problem**, allowing for the decreasing remaining budget. At the historical 9,500 tokens/s it corresponds to 0.491 H200-hours. Prefill, grading, startup, smaller batches and preemption can increase wall time.

The 4,257-try sizing snapshot averaged 9.885 complete 512/128 stretches **over the entire saved try**, including post-answer text. Even charging a distinct line endpoint for each gives at most 20.77 distinct endpoints per problem on average in that snapshot, including the origin. Its measured widths averaged 603 tokens, with median 634. Only 993 problems had at least three early stretches. Two merged stretches therefore often span about 1,200 tokens. An exact 1,024-token reference may require other draws. [Boundary sizing table](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter/diag/task2_early_credit/stretch_boundaries_seed0.table.txt)

A direct `--plan-only` estimate on 40 shard-0 problems averaged 12.5 distinct prefixes, **2.26 million generated tokens and 0.066 H200-hours per problem** at 9,500 tokens/s. This sample included the long remaining continuations at early prefixes. The earlier 0.745–1.55 million-token scenarios used an unconditional historical mean of 2,329 tokens per draw. For the launch request, use **2.26 million × N tokens and 0.066 × N H200-hours** until the approved list has been priced. For example, 40 problems at that mix would cost about 90.4 million tokens and 2.64 H200-hours before overhead or preemption. The pool changes realized throughput. The proxy makes no assumed speedup. [Review and pricing evidence](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/reviews/audit_2026-11-26/opus_task2_builder_review.md)

Use `--plan-only` on the designated IDs for the list-specific estimate. For each distinct prefix the builder looks up the historical mean suffix length by **saved full try length minus prefix length**, clips it to the remaining allowance, and charges C draws. It prices one complete measurement of each selected problem, including previously completed records on resume. It excludes abandoned draws. The six means range from 574 to 9,392 tokens. They pool historical value and action-conditioned continuations. The total divided by 34.2 million gives estimated H200-hours at the historical rate. Use the first sample to calibrate that transfer.

## Engine smoke before the first open sample

From the worktree, submit one job after the smoke ID list, count, rollout source, and fresh logged output path are supplied. The output parent must exist. The wrapper prints the job ID.

```bash
scripts/tmp_ssl-diag/early_credit_smoke.sh "$IDS" "$N" "$OUT" "$ROLLOUT"
```

The smoke runs on one non-preemptible Kempner H200 for up to three hours, with four problems in flight. It inherits the provisional builder defaults. Use the smoke to exercise the engine and measure throughput and restart behavior. Early-credit ranking belongs to the open sample.

```text
Saved tries → plan and coverage → pooled engine → complete records → restart checks
```

Before the first open sample, inspect these outputs.

- **Request accounting.** The plan lists a request count for each selected ID. Each record must have that many draws. Total submitted and finished engine requests must both equal the planned total. The scorer reloads every selected record and checks completeness, prefix identities, draw indices and halves.
- **Throughput and occupancy.** The job log gives generated suffix tokens per elapsed worker second, including engine startup, grading and publication. It logs the engine’s unfinished sequence count about every 30 seconds during stepping. This includes waiting requests. If vLLM exposes scheduler statistics, the same log includes its running and waiting counts.
- **Storage.** Read the compressed byte count for each published record and the mean per problem in the job log.
- **Restart checks.** Read the empty-prefix draw success minus eight saved tries, and the selected try outcome minus restarted success by depth. The separate `OUT-restart-checks.json` gives both success means, the paired difference, problem count, standard error and 95% interval. Intervals require two contributing problems. Record the measured values and their intervals or missing support before the first open sample.

## First open sample request

Request approval for N problems from an outcome-independent open file, the chosen source generation, **one H200 per shard on Kempner requeue**, and the wall-time budget for those shards. A single shard suffices for a small sample. Use the checked uninterrupted source only if its owner designates it. Keep every selected try, including those with zero early stretches.

Run the following command from the worktree after the owner designates the IDs, source and budget and adds the experiment-log entry.

```bash
: "${N:?approved open count}" "${IDS:?absolute open ID file}" "${ROLLOUT:?approved rollout directory}"
: "${OUT:?new absolute netscratch run directory}" "${WALL:?approved per-shard HH:MM:SS}"
S=${S:-1}
POOL=${POOL:-4}
sbatch --array="0-$((S-1))" --time="$WALL" --job-name=early-credit-open \
  --output="$(dirname "$OUT")/early-credit-%A_%a.log" scripts/tmp_ssl-diag/early_credit_open.sbatch \
  --ids "$IDS" --limit "$N" --rollout "$ROLLOUT" --output "$OUT" --shards "$S" \
  --rule paragraph --target 512 --window 128 --include-empty --control --draws 32 --try-seed 0 --seed 0 \
  --problems-in-flight "$POOL"
```

The output parent must exist on lab storage. The batch file loads the corpus modules and fixed Python environment without reading credentials. Before buying continuations, pass the same builder arguments with `--plan-only` on a compute allocation. Read `OUT-plan-coverage.json` to compare all candidate early rules by answer type and own outcome. After sampling, run the two restart checks on the completed records.

```bash
PYTHONPATH="$PWD/src" "$PY" scripts/tmp_ssl-diag/early_credit_score.py \
  --dataset "$OUT" --restart-checks-only --output "$OUT-restart-checks.json"
```

After choosing the rule, pass its settings when scoring readers. This example uses the historical default.

```bash
PYTHONPATH="$PWD/src" "$PY" scripts/tmp_ssl-diag/early_credit_score.py \
  --dataset "$OUT" --output "$OUT-open-score.json" --early-rule fraction --early-fraction 0.5 \
  --values baseline="$BASELINE_VALUES" --values candidate="$CANDIDATE_VALUES"
```

Keep scored reader table hashes and checkpoints with the result.

**Before fixing a width, report** the selected and scored counts, no-box and cap rates, early zero/one/two/three-plus coverage, target ties, actual widths, line fallbacks, and shared versus extra endpoints. Compare single and merged split-half agreement with intervals. Compare paragraph and line on their common starts, actual widths, answer distances and jointly rankable problems. Report the paired reader difference and interval when readers are available. Show short numeric answers separately to expose sensitivity to the first-written convention. Compare fixed and first-eligible length, grade, cap rate and answer type from saved tries as a separately labeled selection sensitivity if that alternative is considered. Record compressed bytes, actual tokens and billed GPU time per problem, including restarts. A width with more rankable tries can still have too much label noise to distinguish readers.

**Open questions for Kaden.** Which clean or original source and which screened open IDs may we use? How many problems and H200-hours may the first sample spend? How far may a paragraph move the cut away from 512 tokens? What paired reader improvement would change a decision? Use the open result to choose a width, continuation count and sealed problem count at that resolution before opening sealed labels.
