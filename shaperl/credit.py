"""Chunk credit from cue-reader forecasts, the group's rewards and optional continuations at chunk ends."""
import json
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from shaperl.data import LETTERS
from shaperl.hmm import LEVELS, ValueChain, outcomes

REWARD_WEIGHT = 50


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def value_features(p, prefix_tokens):
    return np.stack([logit(p), np.log1p(prefix_tokens), np.ones(len(p))], 1)


def value_read(weights, record, probs, letter):
    """v_j = g(p_j[letter]) at every chunk end."""
    tokens = len(record['prompt_ids']) + endpoints(record)
    return sigmoid(value_features(np.asarray(probs)[:, LETTERS.index(letter)], tokens) @ np.asarray(weights))


def endpoints(record):
    """Token offsets of the chunk ends of a rollout: the question alone, every paragraph end, the whole response."""
    return np.array([0] + record['ends'] + [len(record['tokens'])])


def reference(record):
    """An answer the group's rewards reveal as correct, if any rollout of the group is rewarded."""
    return record['answer'] if record['answer'] in record['group'] else None


def reward(record):
    return float(record['letter'] == record['answer'])


@dataclass
class Estimator:
    reference_map: list
    reference_scale: float
    own_map: list
    own_scales: list
    mean_tokens: float
    mean_abs_read: float
    prior: list
    jump: float = .4
    shrink: float = 1.
    use_reader: bool = True
    pilot: int = 0
    threshold: float | None = None
    length_line: list | None = None
    cap: int = 32
    narrow: float = 100.
    broad: float = 1.

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

    def credit_read(self, record, probs):
        """r_j = m (v_j - v_{j-1}) for the answer revealed by the group's rewards. When no rollout of the group is
        rewarded, the forecast of the rollout's own (wrong) answer stands in, with its own scale."""
        answer = reference(record)
        if answer is not None:
            return self.reference_scale * np.diff(value_read(self.reference_map, record, probs, answer))
        if record['letter'] in LETTERS[:record['options']]:
            return self.own_scales[0 if reward(record) else 1] * np.diff(value_read(self.own_map, record, probs, record['letter']))
        return np.zeros(len(record['ends']) + 1)

    def transitions(self, record, read):
        """Shift r_j and broad-component weight pi_j of every chunk."""
        size = np.diff(endpoints(record)) / self.mean_tokens
        if not self.use_reader:
            return np.zeros_like(read), np.minimum(1., self.jump * size)
        return read, np.minimum(1., self.jump * (size + abs(read) / self.mean_abs_read) / 2)

    def evidence(self, record, counts):
        """Outcome likelihood at every chunk end: the group at the question, the first counts[j] continuations at
        paragraph end j, and the rollout's own reward at the end."""
        rows = [outcomes(sum(g == record['answer'] for g in record['group']), len(record['group']))]
        for letters, n in zip(record['continuations'], counts):
            rows.append(outcomes(sum(g == record['answer'] for g in letters[:n]), n))
        rows.append(outcomes(REWARD_WEIGHT * reward(record), REWARD_WEIGHT))
        return np.stack(rows)

    def chain(self):
        return ValueChain(self.narrow, self.broad)

    def length_weight(self, record):
        """Mean continuation length over the expected length of a continuation from each paragraph end."""
        start, slope, mean = self.length_line
        remaining = len(record['tokens']) - np.array(record['ends'])
        return mean / np.maximum(start + slope * remaining, mean / 10)

    def allocate(self, record, read):
        """Continuations per paragraph end: the pilot, then each further one whose expected cut of the posterior variance
        of the value, per expected token, exceeds the threshold."""
        counts = np.full(len(record['ends']), self.pilot)
        if self.threshold is None:
            return counts
        prior = np.array(self.prior)
        g = self.chain().posterior(self.evidence(record, counts), *self.transitions(record, read), prior / prior.sum())[1:-1]
        mean = g @ LEVELS
        var = g @ LEVELS**2 - mean**2
        noise = np.maximum(mean * (1 - mean) - var, 1e-6)
        var, noise, k = var[:, None], noise[:, None], np.arange(1, self.cap + 1)
        cut = var**2 * noise / ((noise + (k - 1) * var) * (noise + k * var)) * self.length_weight(record)[:, None]
        return np.minimum(counts + (cut > self.threshold).sum(1), self.cap)

    def __call__(self, records, forecasts, counts=None):
        """Credit of every chunk of each rollout. Rollouts of one question share what their continuations say about the
        value at the question."""
        chain, prior = self.chain(), np.array(self.prior) / np.sum(self.prior)
        reads = [self.credit_read(r, forecasts[key(r)]) for r in records]
        counts = counts or [self.allocate(r, read) for r, read in zip(records, reads)]
        inputs = [(self.evidence(r, n), *self.transitions(r, read)) for r, read, n in zip(records, reads, counts)]
        messages = []
        for evidence, shifts, jumps in inputs:
            without_reward = np.vstack([evidence[:-1], np.ones(len(LEVELS))])
            messages.append(chain.backward(without_reward, shifts, jumps)[0])
        siblings = defaultdict(list)
        for i, r in enumerate(records):
            siblings[r['question']].append(i)
        credits = []
        for i, (r, (evidence, shifts, jumps)) in enumerate(zip(records, inputs)):
            pooled = prior * np.prod([messages[b] for b in siblings[r['question']] if b != i] or [1.], 0)
            value = chain.posterior(evidence, shifts, jumps, pooled / pooled.sum()) @ LEVELS
            credits.append(self.shrink * np.diff(value))
        return credits, counts


def key(record):
    return f"{record['question']}/{record['rollout']}"


def token_advantages(advantage, record, credit):
    """GRPO's advantage of every response token, plus the credit of the chunk that contains it."""
    out = np.full(len(record['tokens']), float(advantage))
    for start, end, c in zip(endpoints(record)[:-1], endpoints(record)[1:], credit):
        out[start:end] += c
    return out
