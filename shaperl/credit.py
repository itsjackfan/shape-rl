"""Chunk credit from cue-reader forecasts, the group's rewards, and optional continuations at chunk ends."""
import json
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from shaperl.data import LETTERS
from shaperl.hmm import LEVELS, ValueChain, outcomes


def endpoints(record):
    """Token offsets of the chunk ends of a rollout: the question alone, every paragraph end, the whole response."""
    return np.array([0] + record['ends'] + [len(record['tokens'])])


def key(record):
    return f"{record['question']}/{record['rollout']}"


def reward(record):
    return float(record['letter'] == record['answer'])


def reference(record):
    """The correct answer if the group's rewards reveal it, that is, if any rollout of the group is rewarded."""
    return record['answer'] if record['answer'] in record['group'] else None


def value_features(p, prefix_tokens):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.stack([np.log(p / (1 - p)), np.log1p(prefix_tokens), np.ones(len(p))], 1)


def value_read(weights, record, probs, letter):
    """v_j = g(p_j[letter]) at every chunk end."""
    tokens = len(record['prompt_ids']) + endpoints(record)
    x = value_features(np.asarray(probs)[:, LETTERS.index(letter)], tokens) @ np.asarray(weights)
    return 1 / (1 + np.exp(-x))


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
    reward_weight: float = 50.
    narrow: float = 100.
    broad: float = 1.
    pilot: int = 0
    cap: int = 32
    threshold: float | None = None
    length_line: list | None = None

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
            own_scale = self.own_scales[0 if reward(record) else 1]
            return own_scale * np.diff(value_read(self.own_map, record, probs, record['letter']))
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
        correct = lambda letters: sum(c == record['answer'] for c in letters)
        rows = [outcomes(correct(record['group']), len(record['group']))]
        rows += [outcomes(correct(letters[:n]), n) for letters, n in zip(record['continuations'], counts)]
        rows.append(outcomes(self.reward_weight * reward(record), self.reward_weight))
        return np.stack(rows)

    def allocate(self, record, read):
        """Continuations per paragraph end: the pilot, then each further one whose expected cut of the posterior variance
        of the value, per expected token, exceeds the threshold."""
        counts = np.full(len(record['ends']), self.pilot)
        if self.threshold is None:
            return counts
        chain = ValueChain(self.narrow, self.broad)
        g = chain.posterior(self.evidence(record, counts), *self.transitions(record, read), np.asarray(self.prior))[1:-1]
        mean = g @ LEVELS
        var = (g @ LEVELS**2 - mean**2)[:, None]
        noise = np.maximum(mean * (1 - mean) - var[:, 0], 1e-6)[:, None]
        k = np.arange(1, self.cap + 1)
        cut = var**2 * noise / ((noise + (k - 1) * var) * (noise + k * var))
        start, slope, mean_length = self.length_line
        length = np.maximum(start + slope * (len(record['tokens']) - np.array(record['ends'])), 1.)
        return np.minimum(counts + (cut * (mean_length / length)[:, None] > self.threshold).sum(1), self.cap)

    def __call__(self, records, forecasts, counts=None):
        """Credit of every chunk of each rollout, and the continuations it used. Rollouts of one question share what
        their continuations say about the value at the question."""
        chain = ValueChain(self.narrow, self.broad)
        reads = [self.credit_read(r, forecasts[key(r)]) for r in records]
        counts = counts or [self.allocate(r, read) for r, read in zip(records, reads)]
        inputs = [(self.evidence(r, n), *self.transitions(r, read)) for r, read, n in zip(records, reads, counts)]
        messages = [question_message(chain, *x) for x in inputs]
        siblings = defaultdict(list)
        for i, r in enumerate(records):
            siblings[r['question']].append(i)
        credits = []
        for i, r in enumerate(records):
            pooled = [messages[s] for s in siblings[r['question']] if s != i]
            prior = np.asarray(self.prior) * np.prod(pooled or [1.], 0)
            value = chain.posterior(*inputs[i], prior) @ LEVELS
            credits.append(self.shrink * np.diff(value))
        return credits, counts


def question_message(chain, evidence, shifts, pi):
    """What the continuations of a rollout say about the value at the question; its own reward is left out."""
    without_reward = np.vstack([evidence[:-1], np.ones(len(LEVELS))])
    return chain.backward(without_reward, shifts, pi)[0]


def token_advantages(advantage, record, credit):
    """GRPO's advantage of every response token, plus the credit of the chunk that contains it."""
    out = np.full(len(record['tokens']), float(advantage))
    for start, end, c in zip(endpoints(record)[:-1], endpoints(record)[1:], credit):
        out[start:end] += c
    return out
