# Conditional hidden-state credit for GRPO

After one GRPO update, the conditional rule gained 2.73 percentage points
in seed zero and lost 0.43 in seed one against the matched stopping-status
policy. Across the two fixed seeds the gain was 1.15 points, with a 95%
question-bootstrap interval of [−0.50, 2.87]. Both seeds used the same
58 development questions and 12 draws. [Paired results](policy-results.json)

The policy keeps ordinary GRPO, the shared-prefix correction, and each
branch's observed stopping contribution. It adds the part of the frozen
reader's branch difference that remains after accounting for the factual
grade, the other seven grades, and stopping information. The signed
correction acts on tokens 256–767. It uses grades already available
during training and carries no interpretation as a prefix probability.
[Fit](fit.json) · [Production change](conditional-reader.patch)

## Sixteen-update policy test

After 16 live updates, the conditional rule gained 2.77 points in seed two
and lost 4.13 in seed three against ordinary GRPO. Across 262 questions,
two training seeds, and 16 draws per question, the mean was −0.68 points
[−1.78, 0.42]. Against stopping status, the mean was −0.42
[−1.50, 0.64]. The independent twelve-draw block reproduced the seed
split. [Canonical results](canonical-results.json)

In seed three, correct answers by token 2304 increased by 1.96 points
while later correct answers fell by 6.08 points versus ordinary GRPO.
Seed two showed the opposite timing pattern. These are differences in
when the trained policies solved the problems. [Timing](canonical-timing.json)

The frozen correction also added 0.00 [−2.20, 2.20] points of branch
choice value over stopping status on 91 held-out DAPO questions. The
DAPO refit selected a zero weight. The frozen readout favored branches
with earlier success and lost the same amount in later success on
this panel. Separate scalar calibration improved early gap prediction
and worsened eventual gap prediction on the same reporting questions.
[DAPO transfer](dapo-transfer-results.json) · [DAPO timing](dapo-timing.json) ·
[Timing calibration](dapo-timing-calibration.json)

## Reproduction on FASRC

The run root is
`$SCRATCHDIR/shape-rl/outputs/local-credit/sign/policy/factual-increment`.
The immutable actor base is its sibling
`bellman-divergence/production-source`, snapshot SHA-256
`67bd0bfbc05d637d5ea08cf0bd9598989d46193751ecdbc59383a115dd851f88`.
The patch applies to that snapshot. The resulting frozen actor is
`factual-increment/production-source`, SHA-256
`dcc20aae12e600ebecc194ca4c29b208d322612de6094aa6908a8d8bc3cc1459`.
The run root holds the frozen paired batches, per-draw outcomes, and
launcher scripts. This branch records the delta and analysis for that
existing actor and its archived inputs.

- `assess.py` and `prepare_replay.py` recover the dense branch archive and
  fit the correction on 632 pairs from 91 questions. The fit excludes
  the evaluation panels and all four first-update batches.
- `check_production.py` checks the live estimator on all 142 eligible
  rows from the two cached first batches. The largest coefficient
  discrepancy is 1.46e−10. [Parity results](production-parity.json)
- `aggregate.py` pairs evaluation results by question and request draw
  and bootstraps questions for the two completed replays.
- `grade_ties.py` measures incremental branch choice with existing
  grades. Outside the old development set the hidden-plus-status score
  added −0.02 [−0.45, 0.43] points over status when observed grades tied.
  [Grade-tie results](grade-tie-results.json)

The [frozen protocol](canonical_protocol.json) specifies the live
16-update comparison with the archived controls.
