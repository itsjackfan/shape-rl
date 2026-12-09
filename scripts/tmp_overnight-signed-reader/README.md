# Cue reader: step credit for GRPO from the policy's hidden states

GRPO gives every token of an attempt the same advantage. This folder holds a reader of the policy's hidden states that says how
much each paragraph of an attempt helped or hurt, and an estimator that turns its reads into signed, calibrated credit per
paragraph. The reader is self-supervised: it learns to forecast the answer the model itself will box. No reward and no answer key
enters its training.

A single read per paragraph, with the rewards GRPO already has, recovers 0.61 of the true step credit at 0.2% of the cost of
measuring it. With a small budget of sampled endings the same estimator recovers 0.83, which is 88 to 90% of the exhaustive
measurement at about 12% of its cost.

## Terms

- Attempt: one response of the policy to a question (a rollout in the code). GRPO grades eight attempts per question.
- Chunk: one paragraph of an attempt before its first boxed answer. Prefix: everything written up to a paragraph break.
- Value of a prefix: the chance that the policy finishes correctly from there. Credit of a chunk: the change in value across it.
- Ending: a fresh continuation of a prefix until an answer is boxed. Dense credit: the credit measured with 64 endings per prefix.
- Share of true credit of an estimate: 1 - E[(estimate - credit)^2] / E[credit^2]. It is 0 for no credit and 1 for the exact
  credit. The exact credit is measured with 32 held-back endings per prefix that no estimate reads. Dense credit itself scores
  0.93 to 0.94 because of its own sampling noise.

## Main results

Policy: Qwen3.5-4B, thinking off, temperature 1. Questions: SuperGPQA, graduate-level multiple choice without calculation, 4 to 10
options, chosen so that the policy solves them only some of the time. Both sets below are new questions from whole fields that
the reader never saw in training. Every constant is fitted on separate fitting questions, and each set was graded once: the
estimator with placed endings was fixed before set 1 was opened, and every row was fixed before set 2 was opened. Brackets are
95% intervals that resample whole fields.

| Credit given to each chunk | Set 1 (148 questions, 1,821 chunks) | Set 2 (149 questions, 1,851 chunks) | Both sets |
|---|---|---|---|
| GRPO alone (its advantage spread evenly over the tokens) | 0.350 [0.303, 0.406] | 0.341 | |
| Estimator on GRPO's rewards, no reader | 0.385 | 0.368 | 0.377 |
| **Estimator with the cue reader, no new ending** | **0.596 [0.537, 0.660]** | **0.619 [0.531, 0.699]** | **0.607 [0.549, 0.663]** |
| Cue reader and one new ending per prefix | 0.690 [0.615, 0.761] | 0.683 [0.620, 0.746] | |
| **Cue reader and placed endings** | **0.844 [0.811, 0.876]** | **0.815 [0.771, 0.859]** | **0.830 [0.801, 0.862]** |
| the same, as a share of dense credit | 90.1% [86.7, 93.6] | 87.7% [83.3, 92.5] | |
| the same, cost as a share of dense | 11.5% | 12.5% | |
| Eight new endings per prefix, no estimator (12.5% of dense cost) | 0.668 [0.591, 0.726] | 0.625 | |
| Dense credit, 64 new endings per prefix | 0.937 | 0.929 | |

### One read per paragraph lifts GRPO's credit from 0.35 to 0.61, with no new sampling

- The reader adds +0.211 [0.153, 0.265] on set 1 and +0.251 [0.178, 0.322] on set 2 to the same estimator without it.
- It beats one, two and four new endings per prefix on both sets (set 2: +0.420, +0.308 and +0.140 [0.028, 0.252]) and is level
  with eight on set 2 (0.619 against 0.625). One read costs one-eighth of one ending, so this is 0.2% of the dense cost.
- Inside the estimator one read is worth about two new endings per prefix, at one-sixteenth of their cost.
- The reader's credit on its own, outside the estimator, also beats GRPO's credit: 0.498 against 0.350 on set 1 and 0.536
  against 0.341 on set 2 (+0.195 [0.116, 0.274]).
- It calls the direction of 69.3% [67.2, 71.4] and 70.9% [65.9, 75.4] of the chunks that helped or hurt. Eight new endings per
  prefix call 53.1% on set 1.

### With placed endings the estimator recovers 88 to 90% of dense credit at about 12% of its cost

- Share of true credit 0.844 and 0.815, against 0.937 and 0.929 for dense credit. The plan reads the tokens of 7.3 and 7.9
  average endings per prefix, and the reads add 0.12, against 64 for dense credit.
- It beats eight new endings per prefix, which cost as much or more, by +0.176 [0.118, 0.246] and +0.190 [0.127, 0.256].
- It calls the direction of 73.5% [70.1, 76.9] and 77.2% [73.5, 80.6] of the chunks that helped or hurt (gains 77.2%, losses
  69.9% on set 1).
- Its sizes are calibrated. On set 1, chunks scored at -21.7 points lost 23.7, and chunks scored at +21.6 gained 19.4. Its error
  is 9.7 points, against 18.2 for giving no credit and 12.0 for eight new endings per prefix.

### Cost frontier

![Share of true credit against inference cost](figures/cost-frontier.png)

Set 1. Share of true credit with k new endings at every prefix (a cue read costs one-eighth of one ending):

| New endings per prefix | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Cue reader, rewards and endings | 0.596 | 0.690 | 0.718 | 0.746 | 0.760 | 0.781 | 0.794 | 0.808 | 0.820 |
| Rewards and endings, no reader | 0.385 | 0.520 | 0.605 | 0.674 | 0.712 | 0.746 | 0.768 | 0.794 | 0.812 |
| Endings alone | | 0.164 | 0.298 | | 0.471 | | | | 0.668 |

The reader replaces sampling: it gives +0.21 with no new ending, +0.17 with one and +0.07 with three. From about seven endings
per prefix the sampled endings carry the estimate and the two curves meet.

## Method

1. Cue. After every paragraph of an attempt the answer cue `\boxed{` is appended to the prompt and the response so far.
2. Cue reader. The reader is Qwen with the average of 14 rank-16 LoRA adapters (alpha 32) on every linear projection of every
   layer. There is no new output head: the forecast at a paragraph break is Qwen's own next-token distribution at the cue,
   restricted to the option letters of the question. One new token per break.
3. Training, self-supervised. The loss is the cross-entropy between the forecast and a target that the model itself makes. On
   half of the steps the input is one of Qwen's own attempts cut at a random paragraph break, and the target is the letter that
   attempt finally boxes. On the other half the input is a prefix with 64 sampled endings, and the target is the spread of
   letters over those endings. Eight of the 14 runs smooth the first target with the frozen model's forecasts at later breaks
   (`--td`). Each run takes 13 to 25 minutes on one H100. No grade and no reference answer enters the training.
4. Credit read. GRPO's rewards name the correct letter: any correct attempt of the group of eight boxes it (82% of chunks). The
   value read at a break is a logistic map of the forecast of that letter, and the read of a chunk is the change of this value
   across it. When no attempt of the group is correct, the read uses the letter the attempt itself boxes, with a negative sign.
5. Forward-backward estimator. For each attempt, the value at every break is a distribution over 51 levels (0, 0.02, ..., 1).
   GRPO's eight rewards set it at the question, and the attempt's own reward pins it at the end. Across a chunk a transition
   matrix moves the distribution: it shifts by the cue reader's read, then stays close or jumps (Beta distributions with that
   mean, concentration 100 or 1). A jump is likelier after a long chunk or a large read. New endings at a break reweight each
   level by how likely it makes their outcomes. A forward and a backward pass give the value at every break, and the credit of a
   chunk is 0.97 times its change in this value. The attempts of one question share what their endings say about the value at
   the question.
6. Placed endings. Every break first gets three new endings. Then a break gets one more ending, up to 32, while that ending is
   expected to cut the variance of the value by more than a threshold per token. On set 1, 65% of the breaks keep three endings
   and the mean is 5.7.

Every constant of steps 4 to 6 is fitted on the fitting questions only. The exact forms are in the docstrings of
`mcq_blend.py` (estimator) and `mcq_alloc.py` (placement).

With GRPO: the credit of a chunk is added to the advantage of its tokens. Training the policy with this credit is the next step.

## Run it

Environments: `gpu.sbatch` (reader's own forward pass), `gpu_vllm.sbatch` (sampling and the reader on the sampler's engine, vLLM
0.32.0) and `cpu.sbatch` (estimator and scoring) name them.

Credit for a set of attempts with the saved reader (reproduces all 1,821 scored credits of set 1 to 2e-7):

```
python mcq_merge.py --model <Qwen3.5-4B snapshot> --weights <dir>/soup/weights.pt --check-root <fitting folder> \
    --output <folded reader> --requests <cohort folder>                          # fold the reader; one request per break
python mcq_fast.py --model <folded reader> --requests <cohort folder>/reader-requests.jsonl --output <reads folder>
python mcq_credit.py --reads <reads folder>/soup.pt --maps <maps>/pilot3-steps32-budget7.7.json --pool \
    --rollouts <rollouts.jsonl> --output credits.jsonl                           # with placed endings
python mcq_credit.py --reads <reads folder>/soup.pt --maps <maps>/k0.json --pool \
    --rollouts <rollouts.jsonl> --output credits-k0.jsonl                        # no new ending
```

`mcq_credit.py` documents the fields of a rollout line; `--root <cohort folder> --paths N` builds them from a graded cohort.

Train and average the reader:

```
python mcq_adapt.py train --model <Qwen3.5-4B snapshot> --root <fitting folder> --output <dir> --half 0    # and --half 1
python mcq_adapt.py soup --model <Qwen3.5-4B snapshot> --root <fitting folder> --output <dir>              # weight average
```

Score an estimator on a new set of questions:

```
python mcq_apply.py --first <fitting folder> --cohort <new set> --readers <readers> --root <merged folder>
python mcq_blend.py --root <merged folder> --reads <reads> --readers <readers> --name <reader> --file <reader.pt> \
    --reader revealed --size both --tree --ks 0 1 --output blend.json --save <dir>
python mcq_alloc.py --root <merged folder> --reads <reads> --readers <readers> --name <reader> --file <reader.pt> \
    --reader revealed --size both --tree --per-token --pilots 3 --steps 32 --budgets 7.7 --output alloc.json --save <dir>
python mcq_confirm.py --root <merged folder> --reads <reads> --readers <readers> --reader <reader> --output <scorecard dir>
```

Saved artifacts (FASRC):
`/n/holylabs/LABS/kempner_krajan_lab/Lab/kzheng/durable/shape-rl/handoffs/overnight-signed-reader-20261208/mcq-reader-20261208/placed-estimator-third-cohort-20261209`
holds the folded reader (`folded-reader/`), the adapter average (`weights.pt`), the fitted maps (`maps/`), a worked example
from attempt tokens to credits (`example/`), the scorecards and per-chunk predictions of both sets (`third-cohort/`,
`fourth-cohort/`), the cost measurements, and the full experiment record.

## Files

| Step | File |
|---|---|
| Question pool, sampling, chunking, grading of endings | `mcq_pool.py`, `mcq_sample.py`, `mcq_plan.py`, `mcq_lengths.py` |
| Frozen cue reads | `mcq_extract.py` |
| Cue reader: training, averaging, folding, reads on the sampler's engine | `mcq_adapt.py`, `mcq_merge.py`, `mcq_fast.py` |
| Forward-backward estimator and placed endings | `mcq_blend.py`, `mcq_alloc.py` |
| Saved estimator, from attempt tokens to signed credit per chunk | `mcq_credit.py` |
| New question sets: merge, scorecard, GRPO's own credit, both sets together | `mcq_apply.py`, `mcq_join.py`, `mcq_confirm.py`, `mcq_stack.py`, `mcq_pooled.py` |
| Cost in GPU-seconds, cost-frontier figure | `mcq_cost.py`, `mcq_frontier_fig.py` |

The other modules are the data, filter and scoring helpers that these files import. Every file here is the version that
produced the numbers above.
