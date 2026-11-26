"""One training loop for all credit arms. N: points, D: state width, J: tries."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
import torch.distributed as dist

from . import kernels
from .data import pool, plant_marks, load_tries
from .estimator import AuxPredictor, BINS, LatentPredictor, Pass, Readout


class TrainingStep:
    """Own parameter order, Adam groups, reduction, and arm-specific clipping."""
    def __init__(self, encoder, readout, args, aux=None):
        self.readout = readout
        auxiliary = list(aux.parameters()) if aux is not None else []
        cue = encoder.params('cue')
        self.main = cue + list(readout.parameters()) + auxiliary
        self.stream = encoder.params('stream') if args.stream else []
        self.parameters = self.main + self.stream
        groups = [{'params': cue + auxiliary, 'lr': args.lr},
                  {'params': list(readout.parameters()), 'lr': args.readout_lr}]
        if self.stream:
            groups.append({'params': self.stream, 'lr': args.stream_lr})
        self._optimizer = torch.optim.AdamW(groups, weight_decay=0.)
        self.group_clip = args.stream and args.clip == 'group'

    def state_dict(self):
        return self._optimizer.state_dict()

    def load_state_dict(self, state):
        self._optimizer.load_state_dict(state)

    def broadcast(self):
        for param in self.parameters:
            dist.broadcast(param.data, 0)

    def step(self, ps, problem, norm, world=1):
        self._optimizer.zero_grad(set_to_none=True)
        result = ps.run(problem, ro_on=self.readout, grad=True, norm=norm)
        main_norm, stream_norm = self.apply_gradients(world)
        return result, main_norm, stream_norm

    def apply_gradients(self, world=1):
        for param in self.parameters:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            if world > 1:
                dist.all_reduce(param.grad)
                param.grad /= world
        gm = self._norm(self.main)
        gs = self._norm(self.stream)
        if self.group_clip:
            torch.nn.utils.clip_grad_norm_(self.main, 1.)
            if self.stream:
                torch.nn.utils.clip_grad_norm_(self.stream, 1.)
        else:
            norm_all = torch.nn.utils.clip_grad_norm_(self.parameters, 1.)
            if not self.stream:
                gm = float(norm_all)
        self._optimizer.step()
        return gm, gs

    @staticmethod
    def _norm(params):
        return float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in params))) if params else 0.


class _Order:
    def __init__(self, data, args, world):
        self.seed, self.world = args.seed, world
        self.train = sorted(p for p, v in data.problems.items() if v.split == 'train')
        val = sorted(p for p, v in data.problems.items() if v.split != 'train')
        checking = self._sample(val, args.eval_problems, 1234)
        fit = self._sample(self.train, args.fit_problems, 4321)
        self._samples = {'checking': checking, 'training (fit check)': fit}
        self.norm = float(np.mean([data.problems[p].loss_points for p in self.train]))
        self.sizes = {p: data.problems[p].tokens for p in self.train}
        self.per_pass = math.ceil(len(self.train) / world)
        self.max_updates = args.passes * self.per_pass if args.max_updates <= 0 else args.max_updates
        self.largest = args.largest

    @staticmethod
    def _sample(problems, size, seed):
        rng = np.random.default_rng(seed)
        selected = rng.choice(problems, size=min(size, len(problems)), replace=False)
        return sorted(selected.tolist())

    def samples(self):
        return self._samples.items()

    def required_problems(self):
        return self.train + self._samples['checking']

    def problem(self, update, rank):
        pas, k = divmod(update, self.per_pass)
        rng = np.random.default_rng(self.seed * 1000 + pas)
        ordered = sorted(rng.permutation(self.train).tolist(), key=lambda p: self.sizes[p])
        groups = [ordered[j:j + self.world] for j in range(0, len(ordered), self.world)]
        group = groups[rng.permutation(len(groups))[k]]
        if self.largest and update == 0:
            group = sorted(self.train, key=lambda p: -self.sizes[p])[:self.world]
        return group[rank % len(group)]


class _Checkpoint:
    def __init__(self, out, args, encoder, readout, aux, step, rank):
        self.out, self.args, self.encoder = out, args, encoder
        self.readout, self.aux, self.step, self.rank = readout, aux, step, rank
        self.state = {'update': 0, 'log': {'updates': [], 'evals': []}, 'best': None}

    def resume(self, dev):
        path = self.out / 'checkpoint.pt'
        if not path.exists():
            return
        checkpoint = torch.load(path, weights_only=False, map_location=dev)
        self._check_arguments(checkpoint['args'])
        if checkpoint.get('kernels', 'unrecorded') != kernels.fingerprint():
            raise ValueError(f"checkpoint computed with kernels {checkpoint.get('kernels', 'unrecorded')}, "
                             f"this run uses {kernels.fingerprint()}")
        self.encoder.load_state_dict(checkpoint)
        self.readout.load_coefficients(checkpoint['readout'])
        if checkpoint.get('handle') is not None:
            self.readout.load_handle(checkpoint['handle'])
        if self.aux is not None:
            self.aux.load_state_dict(checkpoint['aux'])
        self.step.load_state_dict(checkpoint['opt'])
        self.state = checkpoint['state']

    def _check_arguments(self, saved):
        names = ['refs', 'rank', 'lr', 'readout_lr', 'passes', 'max_updates', 'spr_beta',
                 'spr_k', 'spr_boundary', 'seed', 'plant', 'plant_acc', 'eval_problems',
                 'fit_problems', 'aux_k', 'aux_w', 'aux_rank', 'force_td', 'cache', 'readout0',
                 'eval_every', 'largest', 'coverage', 'latent_w', 'latent_dim', 'spr_reach']
        defaults = dict(aux_k=0, aux_w=1., aux_rank=16, force_td=False, plant_acc=.75, coverage=False, latent_w=0.,
                        latent_dim=64, spr_reach='')
        if self.args.stream:
            names += ['no_stream', 'stream_rank', 'stream_lr', 'stream_prompt', 'stream_cue', 'clip']
        defaults['largest'] = False
        changes = {}
        for key in names:
            previous, current = saved.get(key, defaults.get(key)), getattr(self.args, key)
            if key in ('cache', 'readout0'):
                previous, current = str(previous), str(current)
            if previous != current:
                changes[key] = (previous, current)
        previous_stream = saved.get('stream', 'stream_rank' in saved)
        if previous_stream != self.args.stream:
            changes['stream'] = (previous_stream, self.args.stream)
        if 'world_size' in saved and saved['world_size'] != self.args.world_size:
            changes['world_size'] = (saved['world_size'], self.args.world_size)
        if changes and not (set(changes) == {'max_updates'} and self.args.tag.startswith('smoke')):
            raise ValueError(f'resume with changed settings: {changes}')

    def save(self, name):
        if self.rank != 0:
            return
        path = self.out / name
        auxiliary = None
        if self.aux is not None:
            auxiliary = {key: value.detach().cpu() for key, value in self.aux.state_dict().items()}
        payload = {**self.encoder.state_dict(), 'readout': self.readout.coefficients().detach().cpu(),
                   'handle': self.readout.handle(), 'aux': auxiliary, 'opt': self.step.state_dict(), 'kernels': kernels.fingerprint(),
                   'state': self.state, 'args': vars(self.args)}
        tmp = path.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.rename(path)

    def evaluated(self, result):
        if self.rank != 0:
            return
        self.state['log']['evals'].append(result)
        best = self.state['best']
        loss = result['checking']['all']['on']
        update = self.state['update']
        if best is None or loss < best['loss']:
            self.state['best'] = {'update': update, 'loss': loss}
            self.save('best.pt')
        if self.args.stream:
            self.save(f'update_{update}.pt')

    def rolling(self):
        kernels.verify()  # every rank, before rank 0 writes
        self.save('checkpoint.pt')
        if self.rank == 0:
            (self.out / 'log.json').write_text(json.dumps(self.state['log'], indent=1))


def _paired_summary(records, off, marks, data, include_marks):
    prob = np.array([x[0] for x in records])
    rows = np.array([x[1] for x in records])
    bins = np.array([x[2] for x in records])
    lon = np.array([x[3] for x in records])
    loff = np.array([off[r] for r in rows])
    unique, inverse = np.unique(prob, return_inverse=True)
    bootstrap = np.random.default_rng(0).integers(len(unique), size=(1000, len(unique)))

    def paired(selected):
        delta = (lon - loff)[selected]
        sums = np.bincount(inverse[selected], weights=delta, minlength=len(unique))
        counts = np.bincount(inverse[selected], minlength=len(unique)).astype(float)
        means = sums[bootstrap].sum(1) / np.maximum(counts[bootstrap].sum(1), 1)
        return {'on': round(float(lon[selected].mean()), 4), 'off': round(float(loff[selected].mean()), 4),
                'on minus off': round(float(delta.mean()), 4),
                'ci95': [round(float(np.percentile(means, q)), 4) for q in (2.5, 97.5)],
                'points': int(selected.sum())}

    selections = {'all': np.ones(len(rows), bool), **{BINS[k]: bins == k for k in range(3)}}
    if marks and include_marks:
        marked = np.array([int(data.tri_N[r]) in marks for r in rows])
        selections.update({'marked, far': marked & (bins == 2), 'unmarked, far': ~marked & (bins == 2),
                           'marked': marked, 'unmarked': ~marked})
    summary = {key: paired(value) for key, value in selections.items() if value.any()}
    return summary, dict(prob=prob, rows=rows, bins=bins, on=lon, off=loff)


def _evaluate(ps, ro, ro0, order, checkpoint, encoder, marks, data, rank, world, say):
    state = checkpoint.state
    result = {'update': state['update']}
    if checkpoint.args.stream:
        result['sizes'] = encoder.sizes()
    for name, problems in order.samples():
        need_off = not state.get('off_done', {}).get(name, False)
        records = []
        for p in problems[rank::world]:
            passed = ps.run(p, ro_on=ro, ro_off=ro0 if need_off else None)
            records += [(p,) + row for row in passed.records]
        kernels.verify()  # every rank, before rank 0 writes points or saves the best checkpoint
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, records)
        else:
            gathered = [records]
        state.setdefault('off_done', {})[name] = True
        if rank != 0:
            continue
        records = [row for part in gathered for row in part]
        if need_off:
            state.setdefault('off', {})[name] = {row[1]: row[4] for row in records}
        summary, arrays = _paired_summary(records, state['off'][name], marks, data, not checkpoint.args.stream)
        np.savez(checkpoint.out / f"points_{name.split()[0]}_{state['update']}.npz", **arrays)
        result[name] = summary
        say(f"[eval] update {state['update']} | {name}: {json.dumps(summary)}")
    return result


def _record(result, gm, gs, update, started, dev, world, stream):
    lon = np.array([x[2] for x in result.records])
    drift = result.drift or (np.nan, np.nan)
    values = torch.tensor([lon.sum(), result.aux_sum, len(lon), result.tokens, result.aux_n, *drift, result.copy_sum],
                          device=dev, dtype=torch.float64)
    cuda = str(dev).startswith('cuda')
    memory = torch.tensor([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                           torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.], device=dev, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(values)
        if stream:
            dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    record = {'update': update, 'on': float(values[0] / values[2]), 'points': int(values[2]),
              'tokens': int(values[3]), 'sec': round(time.time() - started, 2),
              'grad_norm': round(gm, 3), 'peak_gb': round(float(memory[1]), 1)}
    if stream:
        record.update(grad_norm_stream=round(gs, 3), drift=float(values[5] / world),
                      drift_cos=float(values[6] / world), host_gb=round(float(memory[0]), 1))
    else:
        record.update(aux=float(values[1] / max(float(values[4]), 1.)), aux_points=int(values[4]),
                      copy=float(values[7] / max(float(values[4]), 1.)))
    return record


def run(args, encoder=None, data=None, tries=None, readout_state=None):
    """Run the real loop; optional dependencies also support small CPU regression fixtures."""
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world > 1:
        dist.init_process_group('nccl')
    rank = dist.get_rank() if world > 1 else 0
    args.world_size = world
    if encoder is None:
        from .encoder import Encoder
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        torch.cuda.set_device(local_rank)
        torch.manual_seed(args.seed)
        encoder = Encoder(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank,
                          stream=args.stream and not args.no_stream, dev=f'cuda:{local_rank}')
    dev = encoder.dev
    say = print if rank == 0 else lambda *a, **kw: None
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    data = pool(Path(args.cache)) if data is None else data
    r0 = torch.load(Path(args.readout0), weights_only=False) if readout_state is None else readout_state
    stats = [torch.tensor(r0[k], device=dev) for k in ('xmu', 'xsd', 'amu', 'asd')]
    ro = Readout(r0['params'], width=len(stats[0]) if args.coverage else None).to(dev)
    ro0 = Readout(r0['params']).to(dev)
    aux = AuxPredictor(len(stats[0]), args.aux_rank, stats[0], stats[1]).to(dev) if args.aux_k > 0 else None
    latent = LatentPredictor(len(stats[0]), args.latent_dim).to(dev) if args.latent_w > 0 else None
    assert aux is None or latent is None, 'the separate output and future cue-state prediction are separate arms'
    extra = aux if aux is not None else latent  # trained with the cue adapter, saved as 'aux'
    step = TrainingStep(encoder, ro, args, extra)
    if world > 1:
        step.broadcast()
    order = _Order(data, args, world)
    marks = plant_marks(data, args.plant, args.plant_acc) if args.plant > 0 else {}
    if tries is None:
        selected = order.required_problems()
        prompts = sorted(set(data.meta.prompt_id.values[np.isin(data.pcode_J, selected)]))
        tries = load_tries(prompts, set(data.meta.source.values))
    ps = Pass(data, encoder, tries, args.refs, *stats, marks=marks, beta=args.spr_beta,
              k=args.spr_k, boundary=args.spr_boundary, aux=aux, aux_k=args.aux_k,
              aux_w=args.aux_w, force_td=args.force_td, stream_prompt=bool(args.stream_prompt),
              stream_cue=bool(args.stream_cue), drift=args.stream, chunked=args.stream,
              latent=latent, latent_w=args.latent_w,
              reach=[int(o) for o in args.spr_reach.split(',')] if args.spr_reach else ())
    checkpoint = _Checkpoint(out, args, encoder, ro, extra, step, rank)
    checkpoint.resume(dev)
    state = checkpoint.state
    say(f"[train] world {world}; {len(order.train)} training problems; {order.max_updates} updates; norm {order.norm:.2f}", flush=True)
    cuda = str(dev).startswith('cuda')
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    window, start = [], state['update']
    while state['update'] < order.max_updates:
        update = state['update']
        problem = order.problem(update, rank)
        started = time.time()
        result, gm, gs = step.step(ps, problem, order.norm, world)
        if update == start:
            kernels.verify()  # stop on the first update if a training kernel ran without a fixed setting
        if cuda:
            torch.cuda.synchronize()
        state['update'] = update + 1
        record = _record(result, gm, gs, update + 1, started, dev, world, args.stream)
        state['log']['updates'].append(record)
        window.append(record)
        if (update + 1) % args.log_every == 0 or update == 0:
            report = {key: float(np.mean([row[key] for row in window])) for key in record if key != 'update'}
            say(f"[train] update {update + 1}: {json.dumps(report)} | readout {ro.coefficients().detach().tolist()}"
                + (f" | unseen handle {ro.unseen.detach().tolist()}" if ro.unseen is not None else ''), flush=True)
            if args.stream:
                say(f'[train] sizes {encoder.sizes()}', flush=True)
            window = []
        final = state['update'] == order.max_updates
        if (update + 1) % args.eval_every == 0 or final:
            evaluation = _evaluate(ps, ro, ro0, order, checkpoint, encoder, marks, data, rank, world, say)
            checkpoint.evaluated(evaluation)
        if (update + 1) % args.ckpt_every == 0 or final:
            checkpoint.rolling()
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()
    return state


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train'])
    ap.add_argument('cache')
    ap.add_argument('out')
    ap.add_argument('--stream', action='store_true', help='use the legacy stream recipe and defaults')
    ap.add_argument('--readout0', default=None)
    ap.add_argument('--refs', choices=['adapted', 'frozen'], default='adapted')
    integers = dict(rank=16, passes=3, max_updates=0, eval_every=250, eval_problems=200,
                    fit_problems=100, log_every=10, spr_k=5, aux_k=0, aux_rank=16,
                    stream_rank=16, stream_prompt=1, stream_cue=0, latent_dim=64)
    floats = dict(lr=1e-4, readout_lr=1e-3, plant=0., plant_acc=.75, aux_w=1., stream_lr=1e-4, latent_w=0.)
    for name, default in integers.items():
        ap.add_argument('--' + name.replace('_', '-'), type=int, default=default)
    for name, default in floats.items():
        ap.add_argument('--' + name.replace('_', '-'), type=float, default=default)
    for name in ('largest', 'force_td', 'no_stream', 'coverage'):
        ap.add_argument('--' + name.replace('_', '-'), action='store_true')
    ap.add_argument('--clip', choices=['joint', 'group'], default='group')
    ap.add_argument('--spr-boundary', choices=['full', 'one'], default=None)
    ap.add_argument('--spr-beta', type=float, default=None)
    ap.add_argument('--ckpt-every', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--spr-reach', default='', help='comma-separated self-prediction offsets in 256-token positions')
    return ap


def parse_args(argv=None):
    args = parser().parse_args(argv)
    defaults = dict(spr_beta=2. if args.stream else 0., spr_boundary='one' if args.stream else 'full',
                    ckpt_every=3 if args.stream else 10, seed=1 if args.stream else 0,
                    tag='smoke_stream' if args.stream else 'smoke')
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


if __name__ == '__main__':
    run(parse_args())
