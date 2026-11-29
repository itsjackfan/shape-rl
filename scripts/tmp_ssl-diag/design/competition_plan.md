# Competition-set scoring plan

The approved comparison produces one joint table for the extension, the original reader, and the frozen reader. Scoring awaits independent review and complete extractions.

The goal fixes both widths, both peer rules, all three readers, and every contrast. The second review checked the checkpoint identities and all 20 copy candidates. [Competition goal](/n/home03/kzheng/shape-rl/GOAL_2026-11-27.md:21) · [Independent review](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/reviews/audit_2026-11-26/codex_comp_plan_review.md)

## Readers and extraction

| Reader | Checkpoint or readout | Point and reference states |
|---|---|---|
| Extension | `adapter/runs_iter/ext_spr_s1/update_1800.pt`, seed 1, update 1,800 | `extension/`, job `64089796`, adapted states and checkpoint readout |
| Original | `adapter/runs/spr1_s1/checkpoint.pt`, seed 1, update 900 | `original/`, job `64089823`, adapted states and checkpoint readout |
| Frozen | `adapter/v2/readout0.pt`, frozen parameters | `extension/`, adapter-off `off` and `aoff` arrays, no learned handle |

Both checkpoints use Qwen3.5-4B, thinking off, bfloat16, saved token sequences, and a layer-32 final-answer cue. Rank-16 cue LoRA uses `alpha=16`. The prompt and response stream stay frozen. All three readers use point and reference normalization and the unmatched-answer grade from `readout0.pt`.

Each extraction specifies two ranks on one H200. Each must contain 16,554 unique point coordinates and 1,304 unique reference coordinates. The reviewed fast-kernel fingerprint is `2b0d0becc6882a8f`. The earlier original `best.pt` was update 750. The logged path above identifies the intended update 900.

## Copy exclusions and population

The 12 `points256r/points_*.parquet` shards identify the competition prompts. All 163 texts and recorded groups are present in `anscat/cache/pool.parquet`. Against 2,181 training and 439 held-out reader problems, the audit found zero exact prompt-ID or recorded-group overlaps.

The development rule excludes a training ID or group match, the same mathematical task, a near-copy retaining its distinctive construction, or a number-only variant. Shared exercise type and answer-format text do not qualify. Raw word-trigram Jaccard above 0.3 and number-masked Jaccard above 0.5 list candidates for text review. Held-out overlap is disclosed separately. The audit records all 20 distinct candidate pairs and their decisions.

| Excluded competition ID | Training ID | Reason |
|---|---|---|
| `5eb619dc3a58b033` | `293d684415ea7ac8` | Same PRINCETON letter-arrangement task and adjacency conditions. |
| `9316212f3ef4a2cb` | `7af6315391c5c187` | Same polynomial ideal and minimum total-degree question. |
| `744cde0014987e92` | `d7e1a112a211f3ba` | Same cubic, radical root, and requested integer sum. |
| `530bf25c5ac7129a` | `06f6518f36b5d6da` | Same distinctive derivative and minimum numerator-degree construction. The derivative order and polynomial constraint differ. This is the judgment call. |

`first` comes from `readout/comp_first.parquet`, joined by `trace_id`. Its generator searches decoded prefixes for the try’s literal answer string with token-text boundary checks. It returns `T1` when the answer is empty or absent through `T1`. This makes `first` a proxy for when the answer becomes visible. [Generator](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/61659548/cat_cuts.py:38)

Within each try, sort measured positions by `t`. Pair each position with the fourth following point for the primary width of 1,024 tokens, and the next point for the secondary width of 256. The measured grid has no gaps. For span `[a,b]`, keep **`first − b > 1024`**. An end exactly 1,024 tokens before `first` belongs to the middle cell. Both endpoints must be finite for every reader and both peer rules. The table reports each rule’s available coverage before taking that intersection.

| Width | Before exclusions, spans / tries / problems | After exclusions, spans / tries / problems |
|---|---:|---:|
| 1,024 | 5,214 / 364 / 125 | 5,046 / 354 / 122 |
| 256 | 6,458 / 450 / 139 | 6,260 / 440 / 136 |

These counts use metadata only. The retained set contains 159 problems, 636 tries, and 15,991 measured points. Finite coverage and rank eligibility are determined in the final invocation.

## Reads, ranks, and contrasts

- **Saved peers.** Centre a query on available states of other answered tries of the same problem at exactly its token position. Exclude its own try from centring, answer references, categories, and counts.
- **Strict peers.** Also require each centring peer’s `t < first` for **that peer**. Keep the same answer-reference bank. A missing coincident peer cannot be replaced by an earlier point. An endpoint with no eligible peer loses its value.
- **Prefix change.** Score `V(b) − V(a)` against the change in the fraction of eight continuations graded correct.
- **Length allocation.** Compute `L = ((b − a) / first) × (R − B)` directly per span. `R` is the try’s grade. `B` is the mean grade of its other answered tries. Report `L` alone and `L + V(b) − V(a)` at weight one for each reader.
- **References.** For counts and position, zero the frozen readout’s two cosine coefficients and retain its count and position terms. For continuation halves, rank the change from draws 1–4 against the change from draws 5–8.
- **Problem rank.** Compute Spearman correlation across a problem’s spans. Require at least three spans and variation in measured change. A constant prediction earns zero. Weight contributing problems by eligible spans.
- **Within-try rank.** Apply the same eligibility and tie rules inside each try. Average eligible try ranks equally within a problem, then weight problems by eligible spans. At fixed width, `L` is constant within a try. Its within-try rank is zero wherever that rank is defined.
- **Intervals.** Use 1,000 shared problem-bootstrap draws with seed 0 and percentile 95% intervals. Retain all spans and tries of each sampled problem. For prefix change and the weight-one sum, report extension minus frozen, original minus frozen, and extension minus original. Also report each sum minus length allocation. Show eligible problems, tries, and spans for each rank and shared problems for each contrast. Report coverage only if a cell has fewer than ten common spans.

## Commands

Use Bash in the worktree. Use a CPU compute node for the final invocation. The two extraction jobs and the copy audit already have their own records.

```bash
set -euo pipefail
cd /n/home03/kzheng/shape-rl-ssl-diag
ROOT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat
W=$ROOT/adapter/eval_iter/competition_far_20261127
S=scripts/tmp_ssl-diag
PY=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est/bin/python
export PYTHONPATH="$ROOT/code/64089796/src" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
unset EVAL_LIMIT CREDIT_KERNEL_TABLE
export FLA_DIR=/n/netscratch/kempner_krajan_lab/Lab/kzheng/pylibs/fla
```

### Source and exclusions

The first digest pins the extraction modules, the model loader, and every kernel table entry. It was computed from the reviewed worktree before a concurrent training edit to `src/credit/estimator.py`. Both job snapshots still match that pin. The development tests and final command import `credit` and `shape_rl` from snapshot `64089796/src`. Python loads the scoring scripts from this worktree.

```bash
extraction_pin() (
  cd "$1"
  sha256sum src/credit/{data,evaluate,encoder,estimator,kernels,_cache}.py \
    src/shape_rl/hidden.py src/credit/kernel_table/*.json | sha256sum | cut -d' ' -f1
)
expected_extraction=dc6c448804060413289f7b705cca41e5bec5ea07584e964dc096af38aecd2202
for tree in "$ROOT/code/64089796" "$ROOT/code/64089823"; do
  test "$(extraction_pin "$tree")" = "$expected_extraction"
done
```

The second digest covers the four scoring scripts and their four local dependencies. Check it in the worktree. The snapshots contain older scoring scripts. The extraction command uses none of them.

```bash
scoring_pin() (
  cd "$S"
  sha256sum {old_set_duplicates,mask_values,outcome_aware_credit,peer_box_check}.py \
    {yardstick,own_ending_floor,coverage_credit,peer_reference_read}.py | sha256sum | cut -d' ' -f1
)
test "$(scoring_pin)" = "524f41cfb43c039d0b015951ee19d4e2be04d22e833e2b3115cf604005b5c131"
printf '%s  %s\n' 36acd54709a0e441d759adea33544d155a3e1d7350d2d1b1de1222b6b948e27f \
  "$W/copies.json" | sha256sum --check
```

### Development validation

All four development tests passed. Run them from the setup above.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -Bs -m pytest -p no:cacheprovider -q "$S/test_competition_path.py"
```

- **Hand calculation.** Two synthetic problems and an excluded copy have known answer references, coincident states, and continuation counts. A peer at its own `first` drops out under the strict rule. One endpoint has no coincident peer. The test checks all eight endpoint arrays, the span keys, and the inputs to each rank. It checks every table number against closed-form values, tie-aware ranks, span weights, and paired intervals. The two widths have 14 and 26 common spans. A separate case checks the ten-span reporting threshold.
- **Original coordinates.** Five old queries have identical peer sets under the saved old and competition rules. Their prompt IDs and positions are `dfad31238bc20463` at 273 and `dbbce256393a3bcd` at 1,520. All three readers reproduce their archived old endpoints within absolute tolerance `1e-6`. The strict rule retains three queries and loses two.
- **Old points on a common grid.** The old set has no five consecutive measured points 256 tokens apart in one try. Use prompts `003ffe667e953384` and `00d4a658592d4608`, each with four measured tries and 16 points per try. Sort the real points within each try and relabel them 256, 512, …, 4,096. Map `first` to the first grid position following the native pre-answer points. Preserve states, answer banks, try grades, and all eight continuation labels. Both paths use these same relabelled positions. The distances are artificial and serve only to check the implementation.
- **Old-path parity.** Compare all eight endpoint arrays against the old peer forecast on 128 points. Use its original every-fourth-point span rule at width 1,024. At width 256, enumerate adjacent keys and use the old rank and interval code. Common support is 30 spans across six tries at 1,024 and 50 spans across seven tries at 256. Both cells contain two problems.

The earlier old-CLI replay matched `outcome_aware_credit_v2.json` and `peer_box_check_v2.npz`, as recorded by the project owner. Its separate compute-node command is below.

```bash
"$PY" -Bs "$S/replay_old_set.py" "$ROOT/adapter/diag/explore_2026-11-26"
```

### Final invocation

Run once after the source checks, independent review, and successful completion of both extractions.

```bash
"$PY" -Bs "$S/outcome_aware_credit.py" --set comp "$W/competition_far.json" "$W"
```

The scorer pins the bytes of `copies.json`. It compares the first `=== ` command in each named log with the expected two-rank extraction, checkpoint, and output folder. It requires ranks 0 and 1, the reviewed kernel fingerprint, and the full unique point and reference coordinates in each extraction.

The peer pass reads coordinates, first-answer positions, answer categories, and try grades. It skips excluded problems during valuation. It stages the eight endpoint arrays in a private temporary directory. After checking their keys and lengths, the table pass opens continuation outcomes and checks row alignment. It publishes the complete JSON table without overwriting an existing file. The temporary directory is removed on normal return or exception.

### Before the third reader releases the command

1. Run the source and audit checks above. Confirm that `PYTHONPATH` selects the reviewed snapshot and that the scoring scripts come from the worktree. Trace the frozen read to the extension’s adapter-off states and `readout0.pt`.
2. Inspect the development tests and their pass counts. Check the exact peer boundary, excluded problem, span keys, interval pairing, and the documented relabelling of old points.
3. Confirm both jobs finished successfully and each folder has ranks 0 and 1. Shards omit the checkpoint identity. Use the first command in `extension-64089796.out` and `original-64089823.out` to establish that mapping. Both commands matched during preparation. Confirm the final output path is unused. The scorer checks each shard fingerprint and both full coordinate sets before valuation.

## Interpretation

- A positive paired within-try contrast against frozen at width 1,024 supports better far-span placement by that checkpoint on the covered competition problems.
- A positive extension-minus-original interval supports an advantage for the extension over the original seed-1 checkpoint. Their training histories differ, so this comparison cannot isolate the effect of 900 additional updates.
- A negative paired interval supports the corresponding loss for the named checkpoint and read.
- A gain confined to problem rank can come from ordering different tries of the same problem. Within-try placement remains unresolved.
- A gain for the sum over length allocation supports added information from the prefix change under the fixed offline combination.
- A result that changes with strict peers is sensitive to peer content on identical spans. A result confined to width 256 is a secondary-width finding.
- An interval spanning gain and loss, thin coverage, or weak continuation-halves agreement limits what the comparison can resolve. Report all cells. This comparison makes no policy-learning claim and selects no later checkpoint, weight, or peer rule.
