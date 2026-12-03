# Conditional hidden-state credit for GRPO

The first replay improved sampled solve rate by 2.73 percentage points
over the matched stopping-status policy after one GRPO update. The 95%
question-bootstrap interval is [0.43, 5.17] points across 58 development
questions and 12 draws each. The four-draw and eight-draw blocks both
favored the conditional rule. The interval describes one fixed training seed.
See [the paired result](seed0-policy-results.json).

The policy keeps ordinary GRPO, the shared-prefix correction, and each
branch's observed stopping contribution. It adds the part of the frozen
reader's branch difference that remains after accounting for the factual
grade, the other seven grades, and stopping information. The signed
correction acts on tokens 256–767. It uses grades already available
during training and carries no interpretation as a prefix probability.
[Fit](fit.json) · [Production change](conditional-reader.patch)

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
  and bootstraps questions. The second replay is tracked in the run root.
- `grade_ties.py` measures incremental branch choice with existing
  grades. Outside the old development set the hidden-plus-status score
  added −0.02 [−0.45, 0.43] points over status when observed grades tied.
  [Grade-tie results](grade-tie-results.json)

The [prospective protocol](canonical_protocol.json) compares two live
16-update runs with archived ordinary GRPO and stopping-status actors.
