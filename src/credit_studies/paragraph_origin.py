"""Matched paragraph-origin and future-vector objectives on precomputed features.

Each example has four boundary states (before and after two paragraphs), measured
success rates at those boundaries, and four independently sampled futures per
boundary. Pass a training mask to prepare and train so scaling and the future
basis use training data only. predict returns the first credit minus the second.
"""
import numpy as np
import torch
import torch.nn.functional as TF

COEF = np.array([-1., 1., 1., -1.])
DTYPE = torch.float64


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE)


def prepare(x, y, widths, future, mask):
    center = x[mask].mean((0, 1))
    reward_center = y[mask].mean()
    reward_scale = y[mask].std().clip(1e-5)
    raw = future[mask].reshape(-1, future.shape[-1])
    fcenter = raw.mean(0)
    # Fold-only unsupervised snippet basis; both auxiliary objectives see identical vectors.
    _, _, axes = np.linalg.svd(raw - fcenter, full_matrices=False)
    axes = axes[:64].T
    projected = (future - fcenter) @ axes
    fscale = projected[mask].std((0, 1, 2)).clip(1e-5)
    projected /= fscale
    normalized_x = x - center
    normalized_y = (y - reward_center) / reward_scale
    gap_x = np.einsum('ned,e->nd', normalized_x, COEF)
    gap_y = normalized_y @ COEF
    span_x = normalized_x[:, [1, 3]] - normalized_x[:, [0, 2]]
    # Each family and each span has equal origin weight; each source has four draws.
    z = projected.reshape(len(x), 2, 2, 4, -1)
    signed_source = np.broadcast_to(np.array([-1., 1.])[None, None, :, None], z.shape[:-1])
    origin_x = np.broadcast_to(span_x[:, :, None, None, :], (*z.shape[:-1], x.shape[-1]))
    reg_z = z[:, :, 1] - z[:, :, 0]
    reg_x = np.broadcast_to(span_x[:, :, None, :], (*reg_z.shape[:-1], x.shape[-1]))
    arrays = dict(gap_x=gap_x, gap_y=gap_y, gap_w=widths.prod(1),
                  ox=origin_x.reshape(len(x), -1, x.shape[-1]),
                  z=z.reshape(len(x), -1, z.shape[-1]),
                  source=signed_source.reshape(len(x), -1),
                  rx=reg_x.reshape(len(x), -1, x.shape[-1]),
                  rz=reg_z.reshape(len(x), -1, reg_z.shape[-1]))
    anchor = dict(center=center, reward_center=reward_center, reward_scale=reward_scale)
    return arrays, anchor, dict(future_center=fcenter, future_axes=axes, future_scale=fscale)


def losses(a, heads, data, arm):
    beta = a @ heads
    value = (data['gap_w'] * (data['gap_x'] @ beta[:, 0] - data['gap_y']).square()).mean()
    if arm == 'origin':
        logits = ((data['ox'] @ beta[:, 1:]) * data['z']).sum(-1) / data['z'].shape[-1] ** .5
        auxiliary = TF.softplus(-data['source'] * logits).mean()
    else:
        auxiliary = ((data['rx'] @ beta[:, 1:]) - data['rz']).square().mean()
    return value, auxiliary, beta


def positive_qr(a):
    q, r = torch.linalg.qr(a, mode='reduced')
    signs = torch.sign(torch.diag(r))
    return q * signs, signs[:, None] * r


def conditional_parts(q, c, data, arm, ridge, weight):
    identity = torch.eye(q.shape[1], dtype=DTYPE)
    value_gram = q.T @ data['rg'] @ q + ridge * identity
    v = torch.linalg.solve(value_gram, q.T @ data['rc'])
    if arm == 'regression':
        future_gram = q.T @ data['fg'] @ q + ridge * identity
        c = torch.linalg.solve(future_gram, (weight / data['z'].shape[-1]) ** .5 * q.T @ data['fc'])
    value = (data['gap_w'] * (data['gap_x'] @ q @ v - data['gap_y']).square()).mean()
    if arm == 'origin':
        logits = ((data['ox'] @ q @ c) * data['z']).sum(-1) / weight ** .5
        auxiliary = TF.softplus(-data['source'] * logits).mean()
    else:
        prediction = data['rx'] @ q @ c * (data['z'].shape[-1] / weight) ** .5
        auxiliary = (prediction - data['rz']).square().mean()
    penalty = ridge * (v.square().sum() + c.square().sum())
    return value + weight * auxiliary + penalty, value, auxiliary, v, c


def warm_start(arrays, mask, arm, rank, ridge, weight):
    data = {key: tensor(value[mask]) for key, value in arrays.items()}
    d, f = arrays['gap_x'].shape[-1], arrays['z'].shape[-1]
    if weight == 0:
        gx, gy, gw = (arrays[k][mask] for k in ['gap_x', 'gap_y', 'gap_w'])
        beta = np.linalg.solve(gx.T @ (gw[:, None] * gx) / len(gx) + ridge * np.eye(d), gx.T @ (gw * gy) / len(gx))
        return beta[:, None], np.ones((1, 1)), dict(iterations=1, finite=True, converged=True)
    rng = np.random.default_rng(20261203)
    a = torch.nn.Parameter(tensor(np.linalg.qr(rng.normal(size=(d, rank)))[0]))
    heads = torch.nn.Parameter(torch.zeros((rank, f + 1), dtype=DTYPE))
    optimizer = torch.optim.LBFGS([a, heads], lr=1., max_iter=300, tolerance_grad=1e-7,
                                tolerance_change=1e-10, line_search_fn='strong_wolfe')
    calls = []

    def closure():
        optimizer.zero_grad()
        value, auxiliary, beta = losses(a, heads, data, arm)
        value_penalty = beta[:, 0].square().sum()
        auxiliary_penalty = weight * beta[:, 1:].square().sum() / f
        penalty = ridge * (value_penalty + auxiliary_penalty)
        objective = value + weight * auxiliary + penalty
        objective.backward()
        calls.append(float(objective.detach()))
        return objective

    optimizer.step(closure)
    value, auxiliary, beta = losses(a, heads, data, arm)
    vg = torch.autograd.grad(value, a, retain_graph=True)[0]
    ag = torch.autograd.grad(weight * auxiliary, a, retain_graph=True)[0]
    gradient_ratio = float(ag.norm() / vg.norm().clamp_min(1e-15))
    closure()
    gradient = max(float(p.grad.abs().max()) for p in (a, heads))
    state = optimizer.state[a]
    finite = bool(torch.isfinite(beta).all() and np.isfinite(calls).all())
    assert finite
    health = dict(iterations=int(state['n_iter']), evaluations=len(calls), finite=finite,
                  terminated_before_cap=bool(state['n_iter'] < 300), gradient_max=gradient,
                  initial_loss=calls[0], final_loss=calls[-1], value_loss=float(value.detach()),
                  auxiliary_loss=float(auxiliary.detach()), auxiliary_encoder_gradient_ratio=gradient_ratio)
    return a.detach().numpy(), heads.detach().numpy(), health


def train(arrays, mask, arm, rank, ridge, weight):
    if arm not in ('origin', 'regression'):
        raise ValueError(f'Unknown future objective: {arm}')
    data = {key: tensor(value[mask]) for key, value in arrays.items()}
    gx, gy, gw = (data[k] for k in ['gap_x', 'gap_y', 'gap_w'])
    data['rg'] = gx.T @ (gw[:, None] * gx) / len(gx)
    data['rc'] = gx.T @ (gw * gy) / len(gx)
    rx = data['rx'].flatten(0, 1)
    rz = data['rz'].flatten(0, 1)
    data['fg'] = rx.T @ rx / len(rx)
    data['fc'] = rx.T @ rz / len(rx)
    d, f = arrays['gap_x'].shape[-1], arrays['z'].shape[-1]
    if weight == 0:
        beta = torch.linalg.solve(data['rg'] + ridge * torch.eye(d, dtype=DTYPE), data['rc'])
        return beta.numpy()[:, None], np.ones((1, 1)), dict(iterations=1, finite=True, converged=True)
    old_a, old_h, warm_health = warm_start(arrays, mask, arm, rank, ridge, weight)
    initial_q, initial_r = positive_qr(tensor(old_a))
    initial_heads = initial_r @ tensor(old_h)
    a = torch.nn.Parameter(initial_q.contiguous())
    c = torch.nn.Parameter((initial_heads[:, 1:] * (weight / f) ** .5).contiguous())
    parameters = [a, c] if arm == 'origin' else [a]
    optimizer = torch.optim.LBFGS(parameters, lr=1., max_iter=2000, tolerance_grad=1e-8,
                                tolerance_change=1e-12, line_search_fn='strong_wolfe')
    calls = []

    def closure():
        optimizer.zero_grad()
        q = positive_qr(a)[0]
        objective, *_ = conditional_parts(q, c, data, arm, ridge, weight)
        objective.backward()
        calls.append(float(objective.detach()))
        return objective

    optimizer.step(closure)
    q = positive_qr(a)[0]
    objective, value, auxiliary, v, fitted_c = conditional_parts(q, c, data, arm, ridge, weight)
    # Hold fitted heads fixed for the encoder-gradient comparison, as in the original fit.
    detached_q = q.detach().requires_grad_()
    heads = torch.column_stack([v.detach(), fitted_c.detach() * (f / weight) ** .5])
    fixed_value, fixed_aux, beta = losses(detached_q, heads, data, arm)
    vg = torch.autograd.grad(fixed_value, detached_q, retain_graph=True)[0]
    ag = torch.autograd.grad(weight * fixed_aux, detached_q)[0]
    gradient_ratio = float(ag.norm() / vg.norm().clamp_min(1e-15))
    value_residual = (q.T @ data['rg'] @ q + ridge * torch.eye(rank, dtype=DTYPE)) @ v - q.T @ data['rc']
    closure()
    gradient = max(float(p.grad.abs().max()) for p in parameters)
    state = optimizer.state[a]
    finite = bool(torch.isfinite(beta).all() and np.isfinite(calls).all())
    assert finite
    health = dict(iterations=int(state['n_iter']), evaluations=len(calls), finite=finite,
                  terminated_before_cap=bool(state['n_iter'] < 2000), gradient_max=gradient,
                  initial_loss=calls[0], final_loss=calls[-1], value_loss=float(value.detach()),
                  auxiliary_loss=float(auxiliary.detach()), auxiliary_encoder_gradient_ratio=gradient_ratio,
                  conditional_value_residual=float(value_residual.detach().abs().max()),
                  warm_start_health=warm_health, warm_start_objective=warm_health['final_loss'])
    assert health['final_loss'] <= warm_health['final_loss'] + 1e-7
    return q.detach().numpy(), heads.detach().numpy(), health


def predict(x, model):
    raw = (x - model['center']) @ (model['encoder'] @ model['decoder'][:, 0])
    values = np.clip(raw * model['reward_scale'] + model['reward_center'], 0, 1)
    return values @ COEF


def diagnostics(arrays, mask, a, h):
    beta = a @ h
    if beta.shape[1] == 1:
        return dict(origin_ce=float(np.log(2)), origin_accuracy=.5, vector_mse=1., generic_origin_ce=float(np.log(2)), generic_origin_accuracy=.5)
    z = arrays['z'][mask]
    logits = ((arrays['ox'][mask] @ beta[:, 1:]) * z).sum(-1) / z.shape[-1] ** .5
    signed = arrays['source'][mask] * logits
    generic_x = arrays['ox'][~mask].mean((0, 1))
    generic_logits = (z * (generic_x @ beta[:, 1:])).sum(-1) / z.shape[-1] ** .5
    generic_signed = arrays['source'][mask] * generic_logits
    generic_accuracy = float(((generic_signed > 0) + .5 * (generic_signed == 0)).mean())
    return dict(generic_origin_ce=float(np.logaddexp(0, -generic_signed).mean()),
                generic_origin_accuracy=generic_accuracy, origin_ce=float(np.logaddexp(0, -signed).mean()),
                origin_accuracy=float(((signed > 0) + .5 * (signed == 0)).mean()),
                vector_mse=float(((arrays['rx'][mask] @ beta[:, 1:]) - arrays['rz'][mask]).var() +
                                 ((arrays['rx'][mask] @ beta[:, 1:]) - arrays['rz'][mask]).mean() ** 2))
