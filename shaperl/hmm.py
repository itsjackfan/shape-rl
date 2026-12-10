"""Forward-backward inference of the value V_j on a grid of levels, given outcome evidence at every chunk end."""
import numpy as np

LEVELS = np.linspace(0, 1, 51)
CLIPPED = np.clip(LEVELS, .005, .995)


def beta_kernel(concentration):
    """Row u spreads the value as a Beta distribution with mean u and the given concentration."""
    a, b = concentration * CLIPPED[:, None], concentration * (1 - CLIPPED[:, None])
    log_p = (a - 1) * np.log(CLIPPED[None]) + (b - 1) * np.log1p(-CLIPPED[None])
    k = np.exp(log_p - log_p.max(1, keepdims=True))
    return k / k.sum(1, keepdims=True)


def outcomes(correct, total):
    """Likelihood of each level given correct of total graded outcomes."""
    return CLIPPED**correct * (1 - CLIPPED)**(total - correct)


def shift(r):
    """Every level moves by r, split between its two nearest neighbours."""
    t = np.clip(LEVELS + r, 0, 1) * (len(LEVELS) - 1)
    lower = np.minimum(t.astype(int), len(LEVELS) - 2)
    return lower, t - lower


class ValueChain:
    """T_j = S_{r_j} [(1 - pi_j) B_narrow + pi_j B_broad] across chunk j."""

    def __init__(self, narrow=100., broad=1.):
        self.narrow, self.broad = beta_kernel(narrow), beta_kernel(broad)

    def forward_step(self, alpha, r, pi):
        lower, f = shift(r)
        moved = np.bincount(lower, alpha * (1 - f), len(LEVELS)) + np.bincount(lower + 1, alpha * f, len(LEVELS))
        return (1 - pi) * moved @ self.narrow + pi * moved @ self.broad

    def backward_step(self, beta, r, pi):
        lower, f = shift(r)
        spread = (1 - pi) * self.narrow @ beta + pi * self.broad @ beta
        return spread[lower] * (1 - f) + spread[lower + 1] * f

    def backward(self, evidence, reads, jumps):
        """Backward messages beta_0..beta_J, normalized."""
        beta = np.ones((len(evidence), len(LEVELS)))
        for j in range(len(evidence) - 2, -1, -1):
            b = self.backward_step(evidence[j + 1] * beta[j + 1], reads[j], jumps[j])
            beta[j] = b / b.sum()
        return beta

    def posterior(self, evidence, reads, jumps, prior):
        """Posterior over levels at every chunk end. evidence has one row per chunk end (the question first)."""
        alpha = np.empty((len(evidence), len(LEVELS)))
        a = prior * evidence[0]
        alpha[0] = a / a.sum()
        for j in range(1, len(evidence)):
            a = self.forward_step(alpha[j - 1], reads[j - 1], jumps[j - 1]) * evidence[j]
            alpha[j] = a / a.sum()
        gamma = alpha * self.backward(evidence, reads, jumps)
        return gamma / gamma.sum(1, keepdims=True)
