"""Train a cue adapter and a readout that maps hidden-state similarities to answer-category logits.

Usage: python -m credit.train train CACHE OUT --readout0 READOUT [options]
CACHE holds saved cue states. READOUT supplies the initial coefficients and separate standardization statistics for
prefixes and end states. Peers are other tries for the same problem. With --refs adapted, the current adapter
reads their end states. With --refs frozen, training uses the saved end states.
--spr-beta sets the weight of later forecasts in the target.

OUT/<tag>/checkpoint.pt holds the latest saved update. --extend resumes from this file with a changed update limit
or learning-rate decay. best.pt keeps the earliest checkpoint with the lowest mean checking loss on observed answer
categories after rounding to four decimals. log.json contains update and evaluation records. Each points_*.npz aligns
adapted and adapter-off losses by cache row.
N points, D hidden features, J tries (sampled responses per problem).
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from . import check_reader_args, kernels
from .data import pool, plant_marks, load_tries
from .estimator import BINS, Pass, Readout


class TrainingStep:
    """Average gradients across ranks, clip their joint norm, and update the cue adapter and readout."""
    def __init__(self, encoder, readout, args):
        self.readout = readout
        self.cue = encoder.params()
        self.parameters = self.cue + list(readout.parameters())
        groups = [{'params': self.cue, 'lr': args.lr},
                  {'params': list(readout.parameters()), 'lr': args.readout_lr}]
        self._optimizer = torch.optim.AdamW(groups, weight_decay=0.)
        self._rates = [group['lr'] for group in groups]
        self._decay = (args.decay_from, args.decay_factor)
        self.bank_seed = args.seed if getattr(args, 'paired_banks', False) else None
        self.skip_singleton_pairs = getattr(args, 'skip_singleton_pairs', False)

    def set_rates(self, update, total):
        """Count updates from zero. Keep each base rate through decay_from, then apply cosine decay toward
        decay_factor times that rate at update total - 1. A factor of one keeps rates fixed. Return the cue rate."""
        start, factor = self._decay
        progress = min(max((update - start) / max(total - 1 - start, 1), 0.), 1.)
        scale = factor + (1 - factor) * 0.5 * (1 + math.cos(math.pi * progress))
        for group, base in zip(self._optimizer.param_groups, self._rates):
            group['lr'] = base * scale
        return self._rates[0] * scale

    def state_dict(self):
        return self._optimizer.state_dict()

    def load_state_dict(self, state):
        self._optimizer.load_state_dict(state)

    def broadcast(self):
        for param in self.parameters:
            dist.broadcast(param.data, 0)

    def step(self, ps, problem, norm, world=1, update=0):
        self._optimizer.zero_grad(set_to_none=True)
        bank_rng = np.random.default_rng([self.bank_seed, update, problem]) if self.bank_seed is not None else None
        result = ps.run(problem, ro_on=self.readout, grad=True, norm=norm, bank_rng=bank_rng,
                        skip_singleton_pairs=self.skip_singleton_pairs)
        main_norm = self.apply_gradients(world, result)
        totals = result.centre_totals
        if totals is not None:
            if world > 1:
                dist.all_reduce(totals)
            self.readout.update_centres(totals)
        return result, main_norm

    def apply_gradients(self, world, result):
        for param in self.parameters:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            if world > 1:
                dist.all_reduce(param.grad)
                param.grad /= world
        if 'future_n' in result.sums:
            result.add(adapter_grad_norm=self._norm(self.cue))
        norm_all = float(torch.nn.utils.clip_grad_norm_(self.parameters, 1.))
        self._optimizer.step()
        return norm_all

    @staticmethod
    def _norm(params):
        return float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in params))) if params else 0.


class _Order:
    def __init__(self, data, args, world):
        self.args, self.world = args, world
        self.train = sorted(p for p, v in data.problems.items() if v.split == 'train')
        val = sorted(p for p, v in data.problems.items() if v.split != 'train')
        checking = self._sample(val, args.eval_problems, 1234)
        fit = self._sample(self.train, args.fit_problems, 4321)
        self._samples = {'checking': checking, 'training (fit check)': fit}
        self.norm = float(np.mean([data.problems[p].loss_points for p in self.train]))
        self.train = self._subset(self.train, fit, args.train_fraction)
        self.sizes = {p: data.problems[p].tokens for p in self.train}
        self.per_pass = math.ceil(len(self.train) / world)
        self.max_updates = args.passes * self.per_pass if args.max_updates <= 0 else args.max_updates
        self._pass_index, self._batches = None, []

    @staticmethod
    def _subset(train, fit, fraction):
        """Return nested training subsets that all include the sample used to measure training fit."""
        if fraction >= 1:
            return train
        rest = np.random.default_rng(2718).permutation(sorted(set(train) - set(fit))).tolist()
        return sorted(fit + rest[:max(round(fraction * len(train)) - len(fit), 0)])

    @staticmethod
    def _sample(problems, size, seed):
        rng = np.random.default_rng(seed)
        selected = rng.choice(problems, size=min(size, len(problems)), replace=False)
        return sorted(selected.tolist())

    def samples(self):
        return self._samples.items()

    def required_problems(self):
        return self.train + self._samples['checking']

    def _pass_batches(self, pass_index):
        rng = np.random.default_rng(self.args.seed * 1000 + pass_index)
        ordered = sorted(rng.permutation(self.train).tolist(), key=lambda p: self.sizes[p])
        groups = [ordered[j:j + self.world] for j in range(0, len(ordered), self.world)]
        return [groups[k] for k in rng.permutation(len(groups))]

    def problem(self, update, rank):
        pass_index, k = divmod(update, self.per_pass)
        if pass_index != self._pass_index:
            self._batches = self._pass_batches(pass_index)
            self._pass_index = pass_index
        group = self._batches[k]
        return group[rank % len(group)]


class _Checkpoint:
    """Save the cue factors, readout, optimizer and training state. Check the recipe and kernels on resume."""
    def __init__(self, out, args, encoder, readout, step, rank):
        self.out, self.args, self.encoder = out, args, encoder
        self.readout, self.step, self.rank = readout, step, rank
        self.state = {'update': 0, 'log': {'updates': [], 'evals': []}, 'best': None}

    def resume(self, dev):
        path = self.out / 'checkpoint.pt'
        if not path.exists():
            if self.args.extend:
                raise FileNotFoundError(f'--extend continues a finished run, and {path} is missing')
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
        self.step.load_state_dict(checkpoint['opt'])
        self.state = checkpoint['state']

    def _check_arguments(self, saved):
        check_reader_args(saved)
        names = ['refs', 'rank', 'lr', 'readout_lr', 'passes', 'max_updates', 'spr_beta',
                 'spr_k', 'spr_boundary', 'seed', 'plant', 'plant_acc', 'eval_problems',
                 'fit_problems', 'cache', 'readout0', 'eval_every', 'decay_from', 'decay_factor',
                 'train_fraction', 'unseen_match', 'paired_banks', 'peer_match', 'skip_singleton_pairs',
                 'future_horizon', 'future_label', 'future_keys']
        defaults = dict(plant_acc=.75, decay_from=0, decay_factor=1., train_fraction=1., unseen_match=False,
                        paired_banks=False, peer_match=False, skip_singleton_pairs=False, future_horizon=0,
                        future_label='single', future_keys='answer')
        changes = {}
        for key in names:
            previous = saved.get(key, defaults.get(key))
            current = getattr(self.args, key, defaults.get(key))
            if key in ('cache', 'readout0'):
                previous, current = str(previous), str(current)
            if previous != current:
                changes[key] = (previous, current)
        if 'world_size' in saved and saved['world_size'] != self.args.world_size:
            changes['world_size'] = (saved['world_size'], self.args.world_size)
        smoke = set(changes) == {'max_updates'} and self.args.tag.startswith('smoke')
        extended = self.args.extend and set(changes) <= {'max_updates', 'decay_from', 'decay_factor'}
        if changes and not (smoke or extended):
            raise ValueError(f'resume with changed settings: {changes}')

    def save(self, name):
        if self.rank != 0:
            return
        path = self.out / name
        payload = {**self.encoder.state_dict(), 'readout': self.readout.coefficients().detach().cpu(),
                   'handle': self.readout.handle(), 'opt': self.step.state_dict(),
                   'kernels': kernels.fingerprint(),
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
        if self.args.keep_evals:
            self.save(f'update_{update}.pt')

    def rolling(self):
        kernels.verify()  # Kernel verification is collective even though only rank zero saves.
        self.save('checkpoint.pt')
        if self.rank == 0:
            (self.out / 'log.json').write_text(json.dumps(self.state['log'], indent=1))


def _paired_summary(records, off, marks, data):
    """Report point-weighted answer losses and the paired on-minus-off difference. For each of 1,000 bootstrap
    draws, sample whole problems with replacement and divide the sum of selected differences by their point count
    (zero if empty). ci95 is the middle 95% of those means. The point arrays give the problem code, cache row,
    distance bin and paired losses. Count tokens to the recorded first written answer. If that position is missing,
    count to T1, the retained prefix endpoint."""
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
    if marks:
        marked = np.array([int(data.tri_N[r]) in marks for r in rows])
        selections.update({'marked, far': marked & (bins == 2), 'unmarked, far': ~marked & (bins == 2),
                           'marked': marked, 'unmarked': ~marked})
    summary = {key: paired(value) for key, value in selections.items() if value.any()}
    return summary, dict(prob=prob, rows=rows, bins=bins, on=lon, off=loff)


def _mismatch_report(totals):
    unseen, other, squares, n_unseen, n_other = totals
    n = n_unseen + n_other
    spread = math.sqrt(max(squares / n - ((unseen + other) / n) ** 2, 0.)) if n else None
    return {'unseen_mean': unseen / n_unseen if n_unseen else None,
            'other_mean': other / n_other if n_other else None,
            'std': spread, 'unseen_points': int(n_unseen), 'other_points': int(n_other)}


def _evaluate(ps, ro, ro0, order, checkpoint, encoder, marks, data, rank, world, say):
    state = checkpoint.state
    result = {'update': state['update'], 'adapter size': round(encoder.total_size(), 3)}
    for name, problems in order.samples():
        need_off = not state.get('off_done', {}).get(name, False)
        records, sums = [], {}
        mismatch = ro.mismatch_totals()
        for p in problems[rank::world]:
            passed = ps.run(p, ro_on=ro, ro_off=ro0 if need_off else None)
            records += [(p,) + row for row in passed.records]
            if mismatch is not None:
                mismatch += passed.mismatch_totals
            for key, value in passed.sums.items():
                sums[key] = sums.get(key, 0.) + value
            if passed.sums.get('future_n', 0):
                sums['future_problems'] = sums.get('future_problems', 0) + 1
        if mismatch is not None:
            sums['mismatch'] = mismatch.cpu().numpy()
        kernels.verify()
        gathered, gathered_sums = [None] * world, [None] * world
        if world > 1:
            dist.all_gather_object(gathered, records)
            dist.all_gather_object(gathered_sums, sums)
        else:
            gathered, gathered_sums = [records], [sums]
        state.setdefault('off_done', {})[name] = True
        if rank != 0:
            continue
        records = [row for part in gathered for row in part]
        if need_off:
            state.setdefault('off', {})[name] = {row[1]: row[4] for row in records}
        summary, arrays = _paired_summary(records, state['off'][name], marks, data)
        np.savez(checkpoint.out / f"points_{name.split()[0]}_{state['update']}.npz", **arrays)
        if getattr(checkpoint.args, 'future_horizon', 0):
            count = int(sum(part.get('future_n', 0.) for part in gathered_sums))
            summary['future'] = {
                'rows': count,
                'problems': sum(part.get('future_problems', 0) for part in gathered_sums)
            }
            for key in ('on', 'off', 'uniform', 'entropy'):
                summed = sum(part.get('future_' + key, 0.) for part in gathered_sums)
                summary['future'][key] = summed / count if count else None
        if mismatch is not None:
            summary['mismatch'] = _mismatch_report(sum(part['mismatch'] for part in gathered_sums))
        result[name] = summary
        say(f"[eval] update {state['update']} | {name}: {json.dumps(summary)}")
    return result


def _record(result, gm, update, started, dev, world):
    lon = np.array([x[2] for x in result.records])
    sum_keys = ('future_n', 'future_on') if 'future_on' in result.sums else ('future_n',)
    # The collective can choose its summation order by message length and element position.
    # Loss, points and tokens occupy slots 0, 2 and 3. Future totals start at slot 24.
    values = torch.tensor([lon.sum(), 0., len(lon), result.tokens, *([0.] * 20),
                           *(result.sums.get(key, 0.) for key in sum_keys)], device=dev, dtype=torch.float64)
    if result.mismatch_totals is not None:
        values = torch.cat((values, result.mismatch_totals))
    cuda = str(dev).startswith('cuda')
    memory = torch.tensor(torch.cuda.max_memory_allocated() / 2**30 if cuda else 0., device=dev, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(values)
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    record = {'update': update, 'on': float(values[0] / values[2]), 'points': int(values[2]),
              'tokens': int(values[3]), 'sec': round(time.time() - started, 2),
              'grad_norm': round(gm, 3), 'peak_gb': round(float(memory), 1)}
    sums = dict(zip(sum_keys, values[24:].tolist()))
    if 'future_n' in result.sums:
        record['future_rows'] = int(sums['future_n'])
    if 'future_on' in sums:
        record['future'] = {'on': sums['future_on'] / sums['future_n'] if sums['future_n'] else None}
    if 'adapter_grad_norm' in result.sums:
        record['adapter_grad_norm'] = result.sums['adapter_grad_norm']
    if result.mismatch_totals is not None:
        record['mismatch_totals'] = values[-5:].tolist()
    return record


def run(args, encoder=None, data=None, tries=None, readout_state=None):
    """Train from the latest checkpoint when available and return the final state with update and evaluation records."""
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world > 1:  # NCCL requires a separate GPU for each local rank.
        dist.init_process_group('gloo' if world > torch.cuda.device_count() else 'nccl')
    rank = dist.get_rank() if world > 1 else 0
    args.world_size = world
    if encoder is None:
        from .encoder import Encoder
        local_rank = int(os.environ.get('LOCAL_RANK', '0')) % torch.cuda.device_count()
        torch.cuda.set_device(local_rank)
        torch.manual_seed(args.seed)
        encoder = Encoder(r=args.rank, alpha=args.rank, dev=f'cuda:{local_rank}')
    dev = encoder.dev
    say = print if rank == 0 else lambda *a, **kw: None
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = pool(Path(args.cache), getattr(args, 'future_horizon', 0), args.future_label)
    r0 = torch.load(Path(args.readout0), weights_only=False) if readout_state is None else readout_state
    stats = [torch.tensor(r0[k], device=dev) for k in ('xmu', 'xsd', 'amu', 'asd')]
    match = getattr(args, 'unseen_match', False)
    peer_match = getattr(args, 'peer_match', False)
    width = len(stats[0]) if match else None
    ro = Readout(r0['params'], width=width, unseen_match=match, peer_match=peer_match).to(dev)
    ro0 = Readout(r0['params']).to(dev)
    step = TrainingStep(encoder, ro, args)
    if world > 1:
        step.broadcast()
    order = _Order(data, args, world)
    marks = plant_marks(data, args.plant, args.plant_acc) if args.plant > 0 else {}
    if tries is None:
        selected = order.required_problems()
        prompts = sorted(set(data.meta.prompt_id.values[np.isin(data.pcode_J, selected)]))
        tries = load_tries(prompts, set(data.meta.source.values))
    ps = Pass(data, encoder, tries, args.refs, *stats, marks=marks, beta=args.spr_beta,
              k=args.spr_k, boundary=args.spr_boundary, future_keys=args.future_keys)
    checkpoint = _Checkpoint(out, args, encoder, ro, step, rank)
    checkpoint.resume(dev)
    state = checkpoint.state
    say(
        f"[train] world {world}; {len(order.train)} training problems; {order.max_updates} updates; norm {order.norm:.2f}",
        flush=True
    )
    cuda = str(dev).startswith('cuda')
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    window, start = [], state['update']
    while state['update'] < order.max_updates:
        update = state['update']
        problem = order.problem(update, rank)
        started = time.time()
        rate = step.set_rates(update, order.max_updates)
        result, gm = step.step(ps, problem, order.norm, world, update)
        if update == start:
            kernels.verify()
        if cuda:
            torch.cuda.synchronize()
        state['update'] = update + 1
        record = _record(result, gm, update + 1, started, dev, world)
        if match or peer_match:
            totals = np.add(state.get('mismatch_window', 0.), record.pop('mismatch_totals'))
            state['mismatch_window'] = totals.tolist()
        record['rate'] = rate
        state['log']['updates'].append(record)
        window.append(record)
        if (update + 1) % args.log_every == 0 or update == 0:
            arms = {key: value for key, value in record.items() if isinstance(value, dict)}
            report = {key: float(np.mean([row[key] for row in window])) for key in record
                      if key != 'update' and key not in arms}
            if match or peer_match:
                arms['mismatch'] = _mismatch_report(state.pop('mismatch_window'))
            say(f"[train] update {update + 1}: {json.dumps(report)} | readout {ro.coefficients().detach().tolist()}"
                + ro.handle_log()
                + (f" | {json.dumps(arms)}" if arms else ''), flush=True)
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
    ap.add_argument('--readout0', default=None)
    ap.add_argument('--refs', choices=['adapted', 'frozen'], default='adapted')
    integers = dict(rank=16, passes=3, max_updates=0, eval_every=250, eval_problems=200,
                    fit_problems=100, log_every=10, spr_k=5, decay_from=0)
    floats = dict(lr=1e-4, readout_lr=1e-3, plant=0., plant_acc=.75, decay_factor=1., train_fraction=1.)
    for name, default in integers.items():
        ap.add_argument('--' + name.replace('_', '-'), type=int, default=default)
    for name, default in floats.items():
        ap.add_argument('--' + name.replace('_', '-'), type=float, default=default)
    handle = ap.add_mutually_exclusive_group()
    handle.add_argument('--unseen-match', action='store_true', default=argparse.SUPPRESS,
                        help='use the mismatch with the closest answer in the unseen logit')
    handle.add_argument('--peer-match', action='store_true', default=argparse.SUPPRESS,
                        help='use one minus the best peer-centred answer score in the unseen logit')
    ap.add_argument('--paired-banks', action='store_true', default=argparse.SUPPRESS,
                    help='fit self-prediction on matched present and absent peer banks')
    ap.add_argument('--skip-singleton-pairs', action='store_true', default=argparse.SUPPRESS,
                    help='with --paired-banks, use the full natural bank once if each matched bank has one reference')
    ap.add_argument('--keep-evals', action='store_true')
    ap.add_argument('--future-horizon', type=int, default=argparse.SUPPRESS,
                    help='replace eligible hard labels with peer weights from sibling cache_plain at this token offset')
    ap.add_argument('--future-label', choices=['single', 'mean512'], default='single')
    ap.add_argument('--future-keys', choices=['answer', 'ordinary', 'none'], default='answer',
                    help='none removes the eligible answer label and logs the frozen-key forecast')
    ap.add_argument('--extend', action='store_true')
    ap.add_argument('--spr-boundary', choices=['full', 'one'], default='full')
    ap.add_argument('--spr-beta', type=float, default=0.)
    ap.add_argument('--ckpt-every', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='smoke')
    return ap


def parse_args(argv=None):
    ap = parser()
    args = ap.parse_args(argv)
    if not hasattr(args, 'future_horizon') and (args.future_label != 'single' or args.future_keys != 'answer'):
        ap.error('nondefault --future-label and --future-keys choices require --future-horizon')
    if args.future_label == 'mean512' and args.future_horizon != 512:
        ap.error('--future-label mean512 requires --future-horizon 512 for the t+32 through t+512 window')
    if hasattr(args, 'future_horizon'):
        if args.future_horizon <= 0:
            ap.error('--future-horizon must be positive')
        if getattr(args, 'paired_banks', False):
            ap.error('--future-horizon uses the cue reader with the natural peer bank')
    if getattr(args, 'unseen_match', False) and args.refs == 'frozen':
        ap.error('--unseen-match requires adapted references')
    if getattr(args, 'skip_singleton_pairs', False) and not getattr(args, 'paired_banks', False):
        ap.error('--skip-singleton-pairs requires --paired-banks')
    if getattr(args, 'paired_banks', False) and not args.spr_beta > 0:
        ap.error('--paired-banks requires self-prediction (--spr-beta > 0)')
    return args


if __name__ == '__main__':
    run(parse_args())
