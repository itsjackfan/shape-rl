"""Ceiling of an answer-shift reader: how much signed chunk credit follows from how the policy's final-answer
distribution moves across a chunk, without the reference answer. E=chunks, Q=questions.

Saved draws 0-63 of every measured prefix carry the last boxed answer and its grade. Draws 0-31 give the answer
distributions (the input a perfect forecaster of the policy's own answers would have); draws 32-63 give the target credit T,
independent of them. Predictors, all reference-free at prediction time:
  consensus   change in the share of endings that give the question's most common answer at the question alone
  soft        change in mean c(answer), c = chance that an answer is right given its share at the question alone
              (six bins, fitted on fitting-side questions with their grades)
  sampled_32  graded credit from draws 0-31 (the reference a reader cannot have)
share(P) = (2 mean(P T) - mean(P^2)) / mean(sampled_32 T), question-equal: the part of the true credit signal recovered.
  answer_shift.py --output JSON
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from osr_data import DATA, column, load_panel
from scorecard import bootstrap, question_mean, scores

EDGES = (0., .1, .25, .5, .75)   # root-share bins: [0], (0,.1], (.1,.25], (.25,.5], (.5,.75], (.75,1]


def norm(s):
    if s is None or not s.strip():
        return None
    for a, b in ((' ', ''), ('\\!', ''), ('\\,', ''), ('\\dfrac', '\\frac'), ('\\tfrac', '\\frac'), ('\\left', ''), ('\\right', ''), ('$', '')):
        s = s.replace(a, b)
    return s.rstrip('.')


def draws(split):
    """prefix id -> (64 normalized answers, 64 grades) for draws 0-63."""
    ans, grade = {}, {}
    for f in sorted((DATA/'final-answers'/split).glob('*64*-*.parquet')):
        t = pq.read_table(f, columns=['prefix_id', 'draw', 'final_box', 'final_grade'])
        t = t.filter(pc.less(t['draw'], 64))
        for pid, d, a, g in zip(*(t[c].to_pylist() for c in ('prefix_id', 'draw', 'final_box', 'final_grade'))):
            ans.setdefault(pid, [None] * 64)[d] = norm(a)
            grade.setdefault(pid, np.full(64, np.nan))[d] = g or 0
    return {k: (ans[k], grade[k]) for k in ans if np.isfinite(grade[k]).all()}


def roots(split):
    t = pq.read_table(DATA/'full'/split/'prefixes.parquet', columns=['prefix_id', 'prompt_id', 'end_token']).to_pylist()
    out = {}
    for r in t:
        if r['end_token'] == 0 and out.setdefault(r['prompt_id'], r['prefix_id']) != r['prefix_id']:
            raise ValueError('a question has two root prefixes')
    return out


def bin_of(share):
    return int(np.searchsorted(EDGES, share, side='left')) if share > 0 else 0


def build(rows, d, root):
    """Per chunk arrays from half A (draws 0-31) and the target from half B (draws 32-63)."""
    out = dict(T=[], s32=[], cons=[], tv=[], bins_after=[], bins_before=[], cons_right=[], root_value=[], local=[], local_bins=[], local_right=[], first=[])
    for r in rows:
        (ab, gb), (aa, ga) = d[r['before_id']], d[r['after_id']]
        ar, gr = d[root[r['question']]]
        share = Counter(a for a in ar[:32] if a is not None)
        top = share.most_common(1)[0][0] if share else None
        fa, fb = Counter(aa[:32]), Counter(ab[:32])
        out['T'].append(ga[32:].mean() - gb[32:].mean())
        out['s32'].append(ga[:32].mean() - gb[:32].mean())
        out['cons'].append((fa[top] - fb[top]) / 32 if top is not None else 0.)
        out['tv'].append(sum(abs(fa[k] - fb[k]) for k in set(fa) | set(fb)) / 64)
        hist = lambda ans: np.bincount([bin_of(share[a] / 32) if a is not None else 0 for a in ans[:32]], minlength=6) / 32
        out['bins_after'].append(hist(aa))
        out['bins_before'].append(hist(ab))
        # grade of the consensus answer, read from every draw of the question's root that gives it (diagnostic only)
        g_top = [g for a, g in zip(ar, gr) if a == top]
        out['cons_right'].append(float(np.mean(g_top)) if g_top else 0.)
        out['root_value'].append(gr.mean())
        # local: the most common answer of the prefix before the chunk (draws 0-15) and its share change in draws 16-31
        pre = Counter(a for a in ab[:16] if a is not None)
        ltop = pre.most_common(1)[0][0] if pre else None
        la, lb = Counter(aa[16:32]), Counter(ab[16:32])
        out['local'].append((la[ltop] - lb[ltop]) / 16 if ltop is not None else 0.)
        lhist = lambda ans: np.bincount([bin_of(pre[a] / 16) if a is not None else 0 for a in ans[16:32]], minlength=6) / 16
        out['local_bins'].append(lhist(aa) - lhist(ab))
        g_l = [g for a, g in zip(ab, gb) if a == ltop]
        out['local_right'].append(float(np.mean(g_l)) if g_l else 0.)
        out['first'].append(r['before_id'] == root[r['question']])
    return {k: np.array(v) for k, v in out.items()}


def calibrate(rows, d, root):
    """c per root-share bin: over all half-A draws of fitting-side prefixes, the mean grade of draws whose answer falls in the bin."""
    num, den = np.zeros(6), np.zeros(6)
    seen = set()
    for r in rows:
        ar, _ = d[root[r['question']]]
        share = Counter(a for a in ar[:32] if a is not None)
        for pid in (r['before_id'], r['after_id']):
            if pid in seen:
                continue
            seen.add(pid)
            a, g = d[pid]
            n_q = 1.   # pooled over draws
            for x, y in zip(a[:32], g[:32]):
                b = bin_of(share[x] / 32) if x is not None else 0
                num[b] += y * n_q
                den[b] += n_q
    return num / np.maximum(den, 1), den


def calibrate_local(rows, d):
    """c per bin of an answer's share at the prefix before the chunk (draws 0-15): mean grade of draws 16-31 of both endpoints in the bin."""
    num, den = np.zeros(6), np.zeros(6)
    for r in rows:
        pre = Counter(a for a in d[r['before_id']][0][:16] if a is not None)
        for pid in (r['before_id'], r['after_id']):
            a, g = d[pid]
            for x, y in zip(a[16:32], g[16:32]):
                b = bin_of(pre[x] / 16) if x is not None else 0
                num[b] += y
                den[b] += 1
    return num / np.maximum(den, 1), den


def report(P, T, s32, q, shrink=None):
    signal = question_mean(s32 * T, q)
    s = question_mean(P * T, q) / question_mean(P**2, q) if shrink is None else shrink
    share = lambda p: (2 * question_mean(p * T, q) - question_mean(p**2, q)) / signal
    sc = scores(P, T, q)
    return dict(share_raw=share(P), share_shrunk=share(s * P), shrink=s, corr=float(np.corrcoef(P, T)[0, 1]),
                gain_recall=sc['gain_recall'], loss_recall=sc['loss_recall'], balanced=sc['balanced_accuracy']), s


def main(args):
    panel = [r for r in load_panel() if r['primary']]
    d = {**draws('train'), **draws('development')}
    root = {**roots('train'), **roots('development')}
    ok = lambda r: r['before_id'] in d and r['after_id'] in d and root.get(r['question']) in d
    fit = [r for r in panel if r['split'] != 'development' and ok(r)]
    dev = [r for r in panel if r['split'] == 'development' and ok(r)]
    c, den = calibrate(fit, d, root)
    cl, denl = calibrate_local(fit, d)
    out = dict(calibration_of_answer_by_root_share=dict(edges=EDGES, chance_right=c.tolist(), draws=den.tolist()),
               calibration_of_answer_by_share_before_the_chunk=dict(edges=EDGES, chance_right=cl.tolist(), draws=denl.tolist()),
               dropped=dict(fit=sum(r['split'] != 'development' for r in panel) - len(fit), development=sum(r['split'] == 'development' for r in panel) - len(dev)))
    shrinks = {}
    for name, rows in (('fitting_side', fit), ('development', dev)):
        b, q = build(rows, d, root), column(rows, 'question')
        preds = dict(sampled_32=b['s32'], consensus=b['cons'], soft=(b['bins_after'] - b['bins_before']) @ c,
                     local=b['local'], local_soft=b['local_bins'] @ cl)
        res = {}
        for k, p in preds.items():
            res[k], s = report(p, b['T'], b['s32'], q, shrinks.get(k))
            shrinks.setdefault(k, s)   # the fitting side sets the shrink factor that development reuses
        right = b['cons_right'] > .5
        res['consensus_where_consensus_answer_is_right'], _ = report(b['cons'][right], b['T'][right], b['s32'][right], q[right])
        res['consensus_where_consensus_answer_is_wrong'], _ = report(b['cons'][~right], b['T'][~right], b['s32'][~right], q[~right])
        lr, later = b['local_right'] > .5, ~b['first'].astype(bool)
        res['local_where_the_answer_before_the_chunk_is_right'], _ = report(b['local'][lr], b['T'][lr], b['s32'][lr], q[lr])
        res['local_where_the_answer_before_the_chunk_is_wrong'], _ = report(b['local'][~lr], b['T'][~lr], b['s32'][~lr], q[~lr])
        res['later_chunks_only'] = {k: report(p[later], b['T'][later], b['s32'][later], q[later])[0] for k, p in preds.items()}
        res['share_of_squared_target_where_the_answer_before_is_right'] = float(np.sum(b['T'][lr]**2) / np.sum(b['T']**2))
        res['share_of_squared_target_in_later_chunks'] = float(np.sum(b['T'][later]**2) / np.sum(b['T']**2))
        res['questions_with_right_consensus'] = len(set(q[right]))
        res['questions'] = len(set(q))
        res['chunks'] = len(q)
        res['signal_rms_points'] = 100 * question_mean(b['s32'] * b['T'], q)**.5
        res['share_of_squared_target_in_right_consensus_questions'] = float(np.sum(b['T'][right]**2) / np.sum(b['T']**2))
        res['corr_total_variation_with_abs_target'] = float(np.corrcoef(b['tv'], abs(b['T']))[0, 1])
        res['corr_abs_sampled32_with_abs_target'] = float(np.corrcoef(abs(b['s32']), abs(b['T']))[0, 1])
        if name == 'development':
            def stat(i, rl):
                sig = question_mean(b['s32'][i] * b['T'][i], rl)
                return [(2 * question_mean(shrinks[k] * p[i] * b['T'][i], rl) - question_mean((shrinks[k] * p[i])**2, rl)) / sig for k, p in preds.items()]
            lo, hi = bootstrap(stat, q, args.draws)
            res['share_shrunk_interval'] = {k: [float(l), float(h)] for k, l, h in zip(preds, lo, hi)}
        out[name] = res
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=2000)
    main(parser.parse_args())
