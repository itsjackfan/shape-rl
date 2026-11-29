"""Forecast an answer from a prefix and its peers, then weight each answer by its mean grade.

N peer prefixes, A answered references, C represented answer categories, D hidden features, Q readout coefficients.
"""
import math

import numpy as np
import torch

from .estimator import Readout, STEP, peer_cosines, peer_scores


def reference_bank(query, answered):
    """An eligible bank contains at least two answered tries with end states, excluding the query."""
    peers = [j for j in answered if j != query]
    return peers if len(peers) >= 2 else []


def prefix_peers(bank, interiors, t, tolerance=0):
    """Select one interior state per reference try. Break equal-distance ties in saved order."""
    peers = {}
    for j, positions in interiors.items():
        if j not in bank or not positions:
            continue
        if t in positions:
            peers[j] = positions[t]
        elif tolerance:
            nearest = min(positions, key=lambda position: abs(position - t))
            if abs(nearest - t) <= tolerance:
                peers[j] = positions[nearest]
    return peers


def _cosines(point_D, bank_AD):
    point, bank = (torch.as_tensor(a, dtype=torch.float32) for a in (point_D, bank_AD))
    return peer_cosines(point, bank).numpy()


class Forecast:
    """Apply one saved readout to either extracted or online cue states."""

    def __init__(self, stats, params_Q, unmatched, handle=None):
        self._xmu, self._xsd, self._amu, self._asd = (stats[k] for k in ("xmu", "xsd", "amu", "asd"))
        self._params = params_Q
        self._unmatched = unmatched
        self._handle = handle
        self._peer_readout = None
        if len(params_Q) in (7, 8):
            self._peer_readout = Readout.from_peer_checkpoint(params_Q)

    @torch.no_grad()
    def __call__(self, point_D, peers_ND, refs_AD, categories_A, grades_A, t, peer_order=None):
        membership_CA = np.unique(categories_A)[:, None] == categories_A
        grades_C = np.array([grades_A[mask_A].mean() for mask_A in membership_CA])
        if self._peer_readout is not None:
            if peer_order is not None:
                peers_ND = peers_ND[peer_order]
            point, peers, refs, xsd, asd = (torch.as_tensor(a, dtype=torch.float32)
                                            for a in (point_D, peers_ND, refs_AD, self._xsd, self._asd))
            scores_C, counts_C, miss = peer_scores(point, peers, refs, (xsd, asd), torch.from_numpy(membership_CA))
            position = scores_C.new_tensor([math.log1p(t / STEP)])
            logits = self._peer_readout.logits(scores_C[None], counts_C[None], position, unseen_cos=miss[None])
            return float(logits[0].softmax(0).numpy() @ np.append(grades_C, self._unmatched))

        point_D = (point_D - self._xmu) / self._xsd
        peers_ND = (peers_ND - self._xmu) / self._xsd
        refs_AD = (refs_AD - self._amu) / self._asd
        x_D = point_D - peers_ND.mean(0)
        bank_AD = refs_AD - refs_AD.mean(0)
        cosine_A = _cosines(x_D, bank_AD)
        scores_C = np.array([cosine_A[mask_A].mean() for mask_A in membership_CA])
        counts_C = membership_CA.sum(1).astype(float)
        q = self._params
        u = np.log1p(t / STEP)
        logits_C = (q[0] + q[1] * u) * scores_C
        logits_C = logits_C + (q[2] + q[3] * u) * np.log(counts_C)
        unmatched = q[4] + (q[5] * u if len(q) > 5 else 0.0)
        if self._handle is not None:
            (a, b), mismatch = self._unseen_feature(point_D, refs_AD, membership_CA)
            unmatched = unmatched + (a + b * u) * mismatch
        logits_C = np.append(logits_C, unmatched)
        probability_C = np.exp(logits_C - logits_C.max())
        probability_C /= probability_C.sum()
        return float(probability_C[:-1] @ grades_C + probability_C[-1] * self._unmatched)

    def _unseen_feature(self, point_D, refs_AD, membership_CA):
        handle = self._handle
        x_D = point_D - np.asarray(handle["point_centre"])
        bank_AD = refs_AD - np.asarray(handle["reference_centre"])
        cosine_A = _cosines(x_D, bank_AD)
        return np.asarray(handle["unseen"]), 1 - max(cosine_A[mask_A].mean() for mask_A in membership_CA)
