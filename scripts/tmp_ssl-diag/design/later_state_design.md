# Can a later reasoning state place credit earlier in the same try?

A substitution can simplify a derivation before its numerical answer is clear. We ask whether movement toward a later reasoning state helps identify the earlier stretches where independent continuations gained or lost success. [Kaden’s example](/n/home03/kzheng/shape-rl/STATE.md:951) · [Intermediate prediction for Q](/n/home03/kzheng/shape-rl/STATE.md:957)

## Three earlier tests

- **Own ending, November 10–11.** The contrastive objective rewarded identifying a particular try. Same-answer peers counted as negatives. The critic fit poorly, and the mean ending state represented answer identity weakly. [Objective](/n/home03/kzheng/shape-rl/STATE.md:237) · [Ending control](/n/home03/kzheng/shape-rl/STATE.md:239)
- **Later hidden state.** Adding a loss on later cue projections to the forecast objective made states persist within a try. The two seeds gave credit changes of opposite signs. [Loss](/n/home03/kzheng/shape-rl-ssl-diag/src/credit/estimator.py:559) · [Paired results](/n/home03/kzheng/shape-rl/STATE.md:819)
- **Span-change head.** A head on two endpoints recovered 93% of a known forecast change. With answer identity as the target, early rank was 0.047 against the frozen reader’s 0.041 on 35 exchange-eligible problems. [Development result](/n/home03/kzheng/shape-rl/STATE.md:913)

## The hindsight comparison

Take a stretch from measured point $i$ to $i+4$. Compare both endpoints with the **same** state $K$ measured points after the end, or the last strictly pre-answer measured point. Require a positive token lead and enforce both the first-answer and corrected reference cutoffs on each try. The default uses cue states, $K=1$, and an end over 1,024 tokens before the first written answer. The all-distance option includes every strictly pre-answer distance.

The exchanged state comes from another try of the same problem and grade. Its position must follow the recipient’s endpoint, lie within 128 tokens of the own future, and fall in the same distance-to-answer band (up to 256, 257–1,024, or over 1,024 tokens). At every horizon, including `last`, the donor pool contains all eligible measured points. Matching minimizes absolute position difference, then answer-distance difference, with ties broken by trace ID and position.

Ordinary geometry uses raw cosines from layer 32 of the released Qwen3.5-4B model, the deepest saved block. This gives one contextual representation chosen before scoring. The extractor saved layers 8, 16, 24 and 32 at sequence position `prompt length + t - 1`, after reading response tokens `[0,t)`. The state array follows parquet row order. Synthetic start and first-answer rows are excluded. Only the adapter-off reader supplies the value baseline and cue-based own-final-reference controls in this arm. [Extractor](/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/61659548/cat_bench.py)

Rank the predicted success changes inside each try. The positive control measures the paired gain from fitting timing, grades and final-reference cosines over the ordinary reader alone. The report also compares that fit with the reader plus the length rule. With `--read both`, linear and degree-two ridge each fit all three arms with penalty one, identical near-duplicate-group folds, training-fold scaling, stretches and bootstrap draws. Read each result with its own support and donor mismatches. Changing the horizon or distance can change which tries rank.

## What would change the target

- An early own-state gain over both exchange and controls motivates forecasting reachable intermediate states at that horizon. Prefix forecastability still needs testing.
- A gain confined to the last point or the all-distance population supports a later target there. Its use for early credit remains open.
- A gain confined to quadratic ridge motivates a nonlinear readout of the intermediate target. Check how many problems support that gain.
- Equal gains from own and exchanged states favor a shared peer-state target. A gain from controls alone favors timing, grades or final-reference geometry.
- A precise null or loss with a positive control weakens this layer, horizon and readout. Wide intervals, few rankable problems or weak controls leave the target unresolved.

For training, form a bank of other tries’ states at a common future horizon with a fixed encoder. Convert the realized later state’s cosines to those peers into softmax weights. Train the prefix reader by cross-entropy to predict those weights. Similar peers can share mass. Bank selection, targets, and fitting use no grades. At readout, weight the peers’ terminal rewards by the predicted weights, $V(s)=\sum_j p_j(s)r_j$. Reading the prefix after a token gives its continuation value. Differencing successive values gives credit. This assumes nearby intermediate states have similar prospects. A gain in hindsight leaves both that calibration and forecastability from a prefix open.
