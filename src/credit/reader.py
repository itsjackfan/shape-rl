"""Estimate value, the chance that a sampled response ends correctly, from other responses to the same problem (peers).
The reader applies a trained adapter to an appended answer prompt and maps state similarities to answer-category logits.

G sampled responses, B batched states, D hidden features, A answered peers, Q readout coefficients.
"""
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import torch

from shape_rl.rewards import answer_matches
from .estimator import Readout, STEP
from .evaluate import _peer_value, _value


def _normalized(answer):
    key = re.sub(r"\s+", "", answer)
    key = key.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    return key.replace(r"\left", "").replace(r"\right", "").rstrip(".")


@lru_cache(maxsize=8192)
def _equivalent(a, b):
    return answer_matches(a, b) or answer_matches(b, a)


def categories(answers):
    """Group answers linked by a math match in either direction. Missing answers receive category -1."""
    keys = [None if a is None else _normalized(a) for a in answers]
    unique = sorted(set(keys) - {None})
    labels = {a: i for i, a in enumerate(unique)}
    for i, a in enumerate(unique):
        for b in unique[i + 1:]:
            if labels[a] != labels[b] and _equivalent(a, b):
                old = labels[b]
                labels = {k: labels[a] if v == old else v for k, v in labels.items()}
    return [labels.get(k, -1) for k in keys]


def unmatched_grades(groups):
    """Return each group's prior grade for an answer absent from its bank. Pool individual singleton grades
    from groups of other problems. Exclude all groups with the same prompt tokens. Use 0.5 if the pool is empty."""
    totals, problem_of = {}, {}
    for group, rows in groups.items():
        problem = tuple(rows[0][0])
        problem_of[group] = problem
        cats = categories([arg for _, _, arg, _ in rows])
        counts = Counter(cats)
        grades = [row[3] for c, row in zip(cats, rows) if c >= 0 and counts[c] == 1]
        s, n = totals.get(problem, (0., 0))
        totals[problem] = (s + sum(grades), n + len(grades))
    total, count = map(sum, zip(*totals.values()))
    priors = {p: (total - s) / (count - n) if count > n else 0.5 for p, (s, n) in totals.items()}
    return {group: priors[p] for group, p in problem_of.items()}


def peer_values(points, references, answers, grades, query, stats, params_Q, unmatched, handle=None):
    """Score a stored query position when at least two answered peers supply references and at least one of those
    peers has a stored interior state at that exact position.
    Excluding the query from both counts keeps its final answer from determining eligibility. Centre its cue state
    on the same-position peers and the end states on the reference bank. Return {response token count: value}
    for eligible positions. Each answer probability weights its category's mean grade, with unmatched as the
    prior grade for the probability assigned to answers outside the bank."""
    peers = [j for j, ref in enumerate(references) if j != query and ref is not None]
    if len(peers) < 2:
        return {}
    cats_A = np.asarray(categories([answers[j] for j in peers]))
    grades_A = np.asarray([grades[j] for j in peers])
    refs_AD = np.stack([references[j] for j in peers])
    peer_match = len(params_Q) in (7, 8)
    if peer_match:
        readout = Readout.from_peer_checkpoint(params_Q)
    else:
        refs_AD = (refs_AD - stats["amu"]) / stats["asd"]
        centered_AD = refs_AD - refs_AD.mean(0)
    values = {}
    for t, point_D in points[query].items():
        same = [points[j][t] for j in peers if t in points[j]]
        if same:
            if peer_match:
                values[t] = _peer_value(point_D, np.stack(same), refs_AD, (stats["xsd"], stats["asd"]),
                                        cats_A, grades_A, t, readout, unmatched)
                continue
            x_D = (point_D - stats["xmu"]) / stats["xsd"]
            peer_AD = (np.stack(same) - stats["xmu"]) / stats["xsd"]
            centered_D = x_D - peer_AD.mean(0)
            absolute = (x_D, refs_AD)
            values[t] = _value(centered_AD, centered_D, cats_A, grades_A, t,
                               params_Q, unmatched, handle, absolute=absolute)
    return values


class GridReader:
    """Load a cue-only checkpoint with the active fast-kernel fingerprint. Supply its separate readout file
    with the prefix and reference statistics xmu, xsd, amu and asd.
    """
    def __init__(self, checkpoint, readout, device, flop_model):
        from credit import check_reader_args, kernels
        from credit.encoder import CUE, Encoder, MODEL
        from shape_rl.flops import _no_zero3
        from transformers import AutoTokenizer

        saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        check_reader_args(saved.get("args", {}))
        pin = kernels.fingerprint()
        if not kernels.FAST or saved["kernels"] != pin:
            raise ValueError(f"reader checkpoint requires {saved['kernels']}, loaded {pin}")
        tok = AutoTokenizer.from_pretrained(MODEL)
        rank = saved["lora"][0][0].shape[0]
        with _no_zero3(), torch.random.fork_rng(devices=[device]):
            self.encoder = Encoder(r=rank, alpha=rank, dev=device, tokenizer=tok)
        self.encoder.load_state_dict(saved)
        self.encoder.model.requires_grad_(False).eval()
        self.params_Q = saved["readout"].numpy()
        self.handle = saved.get("handle")
        fixed = torch.load(readout, map_location="cpu", weights_only=False)
        self.stats = {k: np.asarray(fixed[k], np.float32) for k in ("xmu", "xsd", "amu", "asd")}
        self.cue_len = len(tok.encode(CUE, add_special_tokens=False))
        self.adapter_params = sum(p.numel() for p in self.encoder.params())
        self.head_params = self.encoder.model.get_output_embeddings().weight.numel()
        self.cost = flop_model
        self.flops = 0.
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(f"[reader] kernel fingerprint {pin}", flush=True)

    def _charge(self, before, count, cue=False):
        # The output head scores one token per forward call, regardless of input length.
        p = self.cost.P - self.head_params + (self.adapter_params if cue else 0)
        attn = 2 * self.cost.F * self.cost.A * count * (2 * before + count + 1)
        self.flops += 2 * (p * count + self.head_params) + attn

    @torch.inference_mode()
    def _states(self, rows):
        """Return cue states at interior grid points and a final reference state for each response with an answer."""
        points, refs = [{} for _ in rows], [None] * len(rows)
        caches, ends = [], []
        for prompt, prefix, arg, _ in rows:
            caches.append(self.encoder.extend(prompt, None))
            ends.append(len(prefix))
            self._charge(0, len(prompt))
        for start in range(0, max(1, max(ends)), STEP):
            items, locations = [], []
            for i, (prompt, prefix, arg, _) in enumerate(rows):
                end = min(start + STEP, ends[i])
                if end < start or (end == start and start != 0):
                    continue
                if end == ends[i] and arg is None:
                    continue
                if end > start:
                    caches[i] = self.encoder.extend(prefix[start:end], caches[i])
                    self._charge(len(prompt) + start, end - start)
                items.append((caches[i], None))
                locations.append((i, end))
                self._charge(len(prompt) + end, self.cue_len, cue=True)
            if not items:
                continue
            states_BD = self.encoder.branch_batch(items, adapter="cue").cpu().numpy()
            for (i, t), state_D in zip(locations, states_BD):
                if t == ends[i]:
                    refs[i] = state_D
                else:
                    points[i][t] = state_D
        return points, refs

    def values(self, rows, unmatched, smoke=False):
        """Read one problem's (prompt tokens, response prefix tokens, answer or None, grade) rows in try order.
        Return one position-to-value map per try and a list of absolute endpoint errors from the optional check."""
        points, refs = self._states(rows)
        answers = [row[2] for row in rows]
        grades = [row[3] for row in rows]
        def read(i, points, refs):
            return peer_values(points, refs, answers, grades, i, self.stats, self.params_Q, unmatched, self.handle)
        values = [read(i, points, refs) for i in range(len(rows))]
        errors = self._compare_offline(rows, values, read) if smoke and any(values) else []
        return values, errors

    @torch.inference_mode()
    def _compare_offline(self, rows, values, read):
        """Read states again for the first span with unequal predictions. Return absolute errors at its endpoints."""
        from .evaluate import _state_pairs

        spans = [(i, t - STEP, t) for i, points in enumerate(values) for t in points
                 if t - STEP in points and points[t] != points[t - STEP]]
        if not spans:
            return []
        i, begin, end = spans[0]
        times = [begin, end]
        points, refs = [{} for _ in rows], []
        for j, (prompt, prefix, arg, _) in enumerate(rows):
            def offline(positions):
                pairs = _state_pairs(self.encoder, prompt, prefix, positions)
                return [on for on, _ in pairs]
            grid = range(STEP, min(times[-1] + 1, len(prefix)), STEP)
            if j == i or arg is not None:
                points[j] = dict(zip(grid, offline(grid))) if grid else {}
            refs.append(offline([len(prefix)])[0] if arg is not None else None)
        expected = read(i, points, refs)
        errors = []
        for t in times:
            observed = values[i][t]
            error = abs(expected[t] - observed)
            errors.append(error)
            print(f"[smoke] prefix {t} offline={expected[t]:.8f} online={observed:.8f} "
                  f"abs_error={error:.3g}", flush=True)
        return errors
