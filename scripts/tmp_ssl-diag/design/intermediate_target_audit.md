# A. The simple core

Teach the reader to predict where a try’s reasoning goes next, while several answers are still plausible. A substitution deserves credit if continuations succeed more often after it. [Kaden’s example](/n/home03/kzheng/shape-rl/STATE.md:951)

“Intermediate prediction for the Q” supports forecasting the try’s own later reasoning state or a nearer reasoning event. Kaden left the encoding open. Predicting the reader’s later **answer forecast** alone repeats an existing loss. The plainest use of this reader is to teach its cue which peers the try will resemble later, then score credit with its usual peer-grade read. [Owner’s follow-up](/n/home03/kzheng/shape-rl/STATE.md:957) · [Request for replacement](/n/home03/kzheng/shape-rl/STATE.md:1053)

## B. The six decisions

1. **Saved-state test and first design — aligned.** Comparing the try’s own future with a matched peer’s future was a cheap check. The early comparisons had only 3–16 rankable problems. Keep the soft peer target as a training candidate. [First design](later_state_design.md)
2. **My proposal — drift.** The own next stretch was the idea. I bundled a word-overlap match, a separate frozen pass over each block, and a new value rule into it. The overlap rule retained 4,156 of 11,846 sampled positions (35.1%), and choosing between blocks of one try never teaches the proposed weighting across tries. I should have changed the target first. [Proposal](intermediate_target_proposal.md)
3. **Dropping the first design — drift.** Real future weights raised squared grade error by 0.0110 over permuted grades [0.0030, 0.0185] on 276 mixed-grade training problems. Take that seriously for the direct grade-weighting rule at layer 32, tokens 512→1,024 and temperature 0.2. It measures one ending per try and says little about learned credit within a try. Keep the target and reuse the established value read. [Frozen comparison](/n/home03/kzheng/shape-rl-ssl-diag/scripts/tmp_ssl-diag/intermediate_target_proposal.md:49)
4. **Five-GPU-hour gate — sabotage in effect.** It made a trained forecast wait for a frozen-neighbor grade test that answers a different question. Save that diagnostic for a reader that learns the target yet gives poor credit.
5. **Recommending addition — drift.** Asking before spending compute was sound. Recommending another loss with the hard answer label still active at every early point dodged “instead of.” Replace that label where the intermediate target exists. Preserve the established later-answer self-prediction term as a separate part of the recipe. [Owner’s baseline instruction](/n/home03/kzheng/shape-rl/STATE.md:952)
6. **Requiring new problems and a new judge — sabotage in effect.** Six current-data launches already supply the comparison at update 900. Use them for a first result. The proposed 260-problem sample serves a separate measurement goal. [Baseline table](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter/diag/task1_baseline/band_table_900.txt:11)

## C. The smallest sound experiment

**One target change.** Use Qwen3.5-4B, thinking off, and the current 2,181 problems. For a prefix at token $t$, take its own frozen ordinary layer-32 state at $t+512$ from `cache_plain`. Compare it with at least two other tries’ ordinary states there. Require each future state to precede both its written answer and its reference cutoff. Subtract the peers’ mean, normalize, and apply softmax to the own-to-peer cosines divided by 0.2. These fixed weights are the training label. Neither grades nor answer identities set them. [Saved state comparison](/n/home03/kzheng/shape-rl-ssl-diag/scripts/tmp_ssl-diag/intermediate_target_proposal.md:49)

**One loss.** At $t$, use the rank-16 adapter’s live layer-32 cue and its usual adapted peer reference vectors. Take the reader’s centered cosines with those same peer identities, before it groups peers by answer. Softmax at 0.2 and fit the target weights by cross-entropy. Replace only the weight-one hard answer term on eligible rows. Keep the weight-two later-answer term on its original answer categories, the baseline loss elsewhere, and the same problem divisor. The cue cache supplies the baseline rows. Join the ordinary cache by shard, try and position. Reuse the existing per-peer cosine calculation. Estimated change including logging is **50–80 lines**. [Loss and geometry](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/64138971/src/credit/estimator.py:303)

**Same value read.** At scoring time the current cue sees only its prefix. Compare it with the usual peer references, group by answer, and weight each category’s mean peer grade by the existing readout, including its unmatched-answer term. Exclude the scored try’s reference and grade. Credit is the end value minus the start value. The peers’ future ordinary states enter training only. This tests transfer from the new target to today’s estimator. [Value calculation](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/64138971/src/credit/evaluate.py:258)

**Capacity and signal.** A typical eligible query predicts six weights. The cue adapter only needs to change a few relative scores, which its trainable maps can express. The frozen prefix still has to contain a clue to the next operation. There are **131,540** eligible prefix–future pairs on **1,471 of 2,181** training problems, with a median of **24** pairs per original problem, counting zeros. Adjacent pairs share text. Longer tries supply more labels.

**Expected failure.** I expect the reader may copy features already present at the current prefix. Log validation cross-entropy for the trained cue, the adapter-off cue against the same keys, and uniform weights on identical examples. Log target entropy, eligible counts and adapter gradient norm. If the targets vary and the trained cue tracks the frozen cue’s loss, the new target has taught little beyond copying. If forecast loss improves, the credit scores tell us whether that learning helped.

**Budget.** One launch, seed 1, through **900 updates** with the twin’s initialization, batch order, learning rate, standard routines and four ranks on two H200s. Score once on the same H100 setup. Budget roughly **10–12 H200-hours plus 1 H100-hour**. Per baseline, logged updates took 7.35–7.51 H200-hours and endpoint extraction took 0.53–0.77 H100-hours. The budget allows for startup, periodic checks, scoring and target lookup. It is an estimate. [Training and scoring scripts](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter/runs_iter)

**Read every launch.** Rank predicted and sampled changes over the same spans, first pooled within problem, then within each try. Report both at all distances and for spans ending more than 1,024 tokens before the first answer. Put the new row beside **all six** below. Show paired differences against *both* seed-1 twins with whole-problem intervals. Keep adapter off and the outcome-and-length rule visible. [Development yardstick](/n/home03/kzheng/shape-rl-ssl-diag/scripts/tmp_ssl-diag/yardstick.py:1) · [Full table](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter/diag/task1_baseline/band_table_900.txt:11)

| Seed / launch at 900 | Pooled (246 problems) | Within try (238) | Early pooled (71) | Early within try (66) |
|---|---:|---:|---:|---:|
| 1a | .1762 | .0972 | .1623 | .1180 |
| 1b | .1695 | .0973 | .1681 | .0729 |
| 2a | .1504 | .0876 | .0772 | .0207 |
| 2b | .1733 | .1032 | .1213 | .0337 |
| 3a | .1446 | .0862 | .0549 | −.0435 |
| 3b | .1297 | .0755 | .1199 | .0564 |

The six-launch mean early gain over adapter off was +.0207 [−.0730, +.1240]. This yardstick can reveal a large change and show whether the target trains. A small early difference with an interval this wide is unreadable. One new launch cannot establish repeatability, calibrated action values, or policy improvement. The saved 1,800 table contains four scored launches. Keep 1,800 as the baseline recipe’s endpoint. The 900-update result answers a smaller question. [Endpoint evidence](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter/diag/task1_baseline/band_table_1800.txt:11)

## D. What survives the first result

Keep the word-overlap observation. Try a matched opponent or isolated-block encoder only if shared text explains the learned forecast. Try a direct peer-grade read on the same saved readers if the forecast improves and the native value read loses it. A planted control earns its cost if the reader fails to fit and its capacity or wiring is in doubt. A second seed pair and 1,800 updates address repeatability and duration. New problems and better early labels address generalization and precision.

## E. Accountability

The request for permission was right. The choice put to Kaden was wrong. The main session asked him to fund a defense of my 74–124 GPU-hour proposal before offering a trained test of the idea he had raised three times. I supplied that complexity. The frozen veto, the added loss and the two missing prerequisites protected our explanation of a future failure. That is a judgment about the decisions and their effects. The record gives no evidence of deliberate sabotage. Ask Kaden about the single training launch. [Exchange](/n/home03/kzheng/shape-rl/STATE.md:1056)

**Checks run.** Read the owner’s dated messages, both designs, the saved trainer, launch scripts and score tables. On CPU, compared all 24 pairs of cache indices and metadata, read two array headers, counted eligible pairs, and summed update and extraction times from the six logs. Baseline ranks and intervals come from the saved tables. No model ran. No jobs were submitted. No `.env` file was opened and `rb` was never run.
