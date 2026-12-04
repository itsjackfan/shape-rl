"""Frozen calibrated covariance and sparse conditioning for prefix values.

Each panel is one observed prefix tree. Draw allocation uses prior covariance
and predicted cost only; measured outcomes enter exclusively in posterior().
"""
import heapq

import numpy as np
from scipy.special import expit, logit


def calibrated(scores, calibration):
    a,b=calibration
    return expit(a+b*logit(np.clip(scores,.002,.998))).clip(.002,.998)


def distances(parents):
    """Return tree distances, allowing a virtual common parent of two siblings."""
    ancestors=[]
    for i,p in enumerate(parents):
        if p>=i:
            raise ValueError('Parents must precede children')
        ancestors.append([i]+(ancestors[p] if p>=0 else [-1]))
    return np.array([[min(a.index(j)+b.index(j) for j in set(a).intersection(b))
                      for b in ancestors] for a in ancestors])


def prior_at(values, parents, known, fitted, flat=False):
    m=calibrated(values,fitted['calibration'])
    if flat and (~known).any():
        m[~known]=m[~known].mean()
    m[known]=np.asarray(values)[known]
    u=m*(1-m)
    sd=np.sqrt(u*fitted['eta'])
    sd[known]=0
    covariance=np.outer(sd,sd)*fitted['rho']**distances(parents)
    costs=np.array(fitted['cost_table'])[np.searchsorted(fitted['cost_edges'],m)]
    noise=np.maximum(u-np.diag(covariance),1e-9)
    return m,covariance,noise,costs


def choose_counts(priors, contrasts, limit, max_count):
    """Greedy expected contrast variance reduction per predicted generated token."""
    post=[v[1].copy() for v in priors]
    counts=[np.zeros(len(m),int) for m,*_ in priors]
    heap=[]
    def offer(i,remaining):
        _,_,noise,cost=priors[i]
        cov=post[i]
        score=np.sum((contrasts[i]@cov)**2,axis=0)/((np.diag(cov)+noise)*cost)
        eligible=(counts[i]<max_count)&(cost<=remaining)
        score=np.where(eligible,score,0.)
        j=int(np.argmax(score))
        if score[j]>0:
            heapq.heappush(heap,(-float(score[j]),i,j))
    for i in range(len(priors)):
        offer(i,limit)
    remaining=limit
    while heap:
        _,i,j=heapq.heappop(heap)
        _,_,noise,cost=priors[i]
        if cost[j]<=remaining:
            col=post[i][:,j].copy()
            post[i]-=np.outer(col,col)/(post[i][j,j]+noise[j])
            counts[i][j]+=1
            remaining-=cost[j]
        offer(i,remaining)
    return counts


def posterior(prior, repeats, outcomes):
    m,cov,noise,_=prior
    measured=np.flatnonzero(repeats)
    if not len(measured):
        return m
    observed=np.array([outcomes[j,:repeats[j]].mean() for j in measured])
    system=cov[np.ix_(measured,measured)]+np.diag(noise[measured]/repeats[measured])
    update=cov[:,measured]@np.linalg.solve(system,observed-m[measured])
    return np.clip(m+update,0,1)


def uniform_counts(priors, limit, max_count, seed):
    """Cycle through a fixed random order of eligible endpoints before seeing outcomes."""
    counts = [np.zeros(len(p[0]), dtype=int) for p in priors]
    points = [(i, j) for i, p in enumerate(priors) for j in np.flatnonzero(np.diag(p[1]) > 0)]
    order = np.random.default_rng(seed).permutation(len(points))
    remaining = limit
    for _ in range(max_count):
        paid = False
        for k in order:
            i, j = points[k]
            cost = priors[i][3][j]
            if cost <= remaining:
                counts[i][j] += 1
                remaining -= cost
                paid = True
        if not paid:
            break
    return counts
