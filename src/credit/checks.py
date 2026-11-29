"""Check adapter gradients and measure runtime, peak memory and precision on sampled responses.
The cue adapter acts on an appended answer prompt and the stream adapter acts on the response text.

Usage: python -m credit.checks {gradcheck,profile,memory,precision} CACHE OUT --readout0 READOUT [options]
gradcheck compares two ways to differentiate the same loss. One replays chunks in reverse. The other rebuilds
one prefix graph per cue. The JSON gives norms, cosine and ||g_replay - g_reference|| / ||g_reference|| for each
parameter group. Repeat noise uses a second pass of the same method as the reference. The .pt file holds both
sets of flattened gradients. --check-pick indexes eligible problems by increasing response token count.
--check-chunked rebuilds reference prefixes in 256-token chunks. --check-long instead saves gradients of weighted
cue states at cuts of 2,048 and 4,096 tokens, using the same try for both cuts.

profile reports synchronized seconds and peak allocated GPU memory at four quantiles of problem size after warm-up.
memory records GPU and process memory peaks in GiB for selected problems. precision saves gradients by problem and
parameter group for comparison across arithmetic settings. --check-fp32 selects float32 in place of bfloat16.
N positions, D hidden width, P flattened parameters.
"""
import argparse
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import kernels
from .data import load_tries, pool


def _gradients(groups, cpu=False):
    result = {}
    for name, parameters in groups.items():
        flat_P = torch.cat([
            (p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
            for p in parameters
        ]).double().clone()
        result[name] = flat_P.cpu() if cpu else flat_P
    return result


def _clear(groups):
    for parameters in groups.values():
        for parameter in parameters:
            parameter.grad = None


def chunk_gradients(encoder, prompt, response, length, weights_ND, *, reference=False,
                    chunked=True, stream_prompt=True, stream_cue=False):
    """Return adapter gradients of a weighted sum of cue states. Two weight rows select token 256 and the end.
    With more rows, supply one per interior 256-token boundary and one for the end. Both paths use the supplied
    weights. The result maps cue and stream to flattened float64 gradients in encoder parameter order."""
    groups = {name: encoder.params(name) for name in ('cue', 'stream')}
    _clear(groups)
    assert len(response) >= length > 256
    positions = [256] if len(weights_ND) == 2 else list(range(256, length, 256))
    handle = encoder.read(prompt, response, length, stream=True, stream_prompt=stream_prompt,
                          grad=True, reference=reference, chunked=chunked)
    mode = 'both' if stream_cue else 'cue'
    for position, weight_D in zip(positions + [None], weights_ND):
        (encoder.cue([(handle, position)], adapter=mode, grad=True)[0] @ weight_D).backward()
    handle.backward()
    return _gradients(groups)


class _Diagnostic:
    def __init__(self, args, randomize=False):
        from .encoder import Encoder
        from .estimator import Readout

        self.args = args
        self.data = pool(Path(args.cache))
        saved = torch.load(Path(args.readout0), weights_only=False)
        torch.manual_seed(args.seed)
        dtype = torch.float32 if args.check_fp32 else torch.bfloat16
        self.encoder = Encoder(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank, dtype=dtype, stream=True)
        self.generator = torch.Generator(device=self.encoder.dev).manual_seed(11)
        if randomize:
            self.encoder.randomize(args.check_b, self.generator)
        self.stats = [torch.tensor(saved[k], device=self.encoder.dev) for k in ('xmu', 'xsd', 'amu', 'asd')]
        self.readout = Readout(saved['params']).to(self.encoder.dev)
        self._groups = {name: self.encoder.params(name) for name in ('cue', 'stream')}
        self._groups['readout'] = list(self.readout.parameters())
        self.train = sorted(p for p, problem in self.data.problems.items() if problem.split == 'train')
        self.sizes = {p: self.data.problems[p].tokens for p in self.train}
        self.norm = float(np.mean([self.data.problems[p].loss_points for p in self.train]))

    def rows(self, code):
        return self.data.problems[code].try_rows_J

    def prompt_for(self, code):
        return self.data.meta.prompt_id.values[self.rows(code)[0]]

    def load_text(self, codes):
        return load_tries(sorted({self.prompt_for(p) for p in codes}), set(self.data.meta.source.values))

    def pass_for(self, tries, **kwargs):
        from .estimator import Pass

        args = self.args
        kwargs.setdefault('stream_cue', bool(args.stream_cue))
        return Pass(self.data, self.encoder, tries, 'adapted', *self.stats,
                    beta=args.spr_beta, k=args.spr_k, boundary=args.spr_boundary,
                    stream_prompt=bool(args.stream_prompt), **kwargs)

    def run(self, passage, code, synchronize=False):
        _clear(self._groups)
        if synchronize:
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        result = passage.run(code, ro_on=self.readout, grad=True, norm=self.norm)
        if synchronize:
            torch.cuda.synchronize()
        return result, time.time() - start, torch.cuda.max_memory_allocated() / 2**30

    def gradients(self, cpu=False):
        return _gradients(self._groups, cpu=cpu)

    def ids(self, row, tries):
        meta = self.data.meta
        _, prompt, responses, _ = tries[meta.prompt_id.values[row]]
        response = responses[int(meta.g.values[row])]
        return list(map(int, prompt)), list(map(int, response))


def _tag(args):
    return f"{'fp32' if args.check_fp32 else 'bf16'}_{'fla' if kernels.FAST else 'torch'}"


def _write(args, name, value):
    """Verify the kernel settings before saving measurements as JSON or gradient tensors with torch.save."""
    kernels.verify()
    path = Path(args.out)
    path.mkdir(parents=True, exist_ok=True)
    if name.endswith('.json'):
        (path / name).write_text(json.dumps(value, indent=1))
    else:
        torch.save(value, path / name)


def _relative(x_P, y_P):
    return float((x_P - y_P).norm() / max(float(y_P.norm()), 1e-30))


def _proxy(diag, row, tries, length, weights_ND, reference=False):
    prompt, response = diag.ids(row, tries)
    return chunk_gradients(diag.encoder, prompt, response, length, weights_ND,
                           reference=reference, chunked=bool(diag.args.check_chunked),
                           stream_prompt=bool(diag.args.stream_prompt), stream_cue=bool(diag.args.stream_cue))


def _long_check(diag):
    meta, args = diag.data.meta, diag.args
    length, row = min((int(meta.T1.values[i]), int(i)) for p in diag.train for i in diag.rows(p)
                      if meta.T1.values[i] >= 4200)
    tries = load_tries([meta.prompt_id.values[row]], set(meta.source.values))
    output = {'try': f'{meta.prompt_id.values[row]}/{int(meta.g.values[row])}', 'T1': length}
    for end in (2048, 4096):
        weights_ND = torch.randn(end // 256, len(diag.stats[0]), device=diag.encoder.dev,
                                 generator=diag.generator) / 50
        output[end] = {k: v.cpu() for k, v in _proxy(diag, row, tries, end, weights_ND).items()}
        norms = {name: float(value.norm()) for name, value in output[end].items()}
        print(f"[gradcheck] long try {output['try']} cut at {end}: norms {norms}", flush=True)

    _write(args, f'long_{_tag(args)}.pt', output)


def _chunk_checks(diag, rows, tries):
    row = int(rows[np.argmax(diag.data.meta.T1.values[rows])])
    output = {}
    for end in (257, 300, 512, 513):
        weights_ND = torch.randn(2, len(diag.stats[0]), device=diag.encoder.dev,
                                 generator=diag.generator) / 50
        two_P = _proxy(diag, row, tries, end, weights_ND)['stream']
        one_P = _proxy(diag, row, tries, end, weights_ND, True)['stream']
        result = {'relative difference': float((two_P - one_P).norm() / one_P.norm()),
                  'cosine': float(F.cosine_similarity(two_P, one_P, dim=0)), 'norm': float(one_P.norm())}
        print(f'[gradcheck] chunk test, one try cut at {end} tokens (state-stream add-on): {json.dumps(result)}', flush=True)
        output[str(end)] = result
    return output


def mode_gradcheck(args):
    diag = _Diagnostic(args, randomize=True)
    if args.check_long:
        _long_check(diag)
        return
    candidates = sorted((diag.sizes[p], p) for p in diag.train
                        if len(diag.rows(p)) >= 3 and len(diag.data.problems[p].groups) >= 3)
    code = candidates[args.check_pick][1]
    rows = diag.rows(code)
    print(f'[gradcheck] problem {diag.prompt_for(code)}: {len(rows)} kept tries, '
          f'T1 {sorted(diag.data.meta.T1.values[rows].tolist())}, '
          f'positions {sorted(diag.data.problems[code].groups)}; {_tag(args)}', flush=True)
    tries = diag.load_text([code])
    result = {'chunk test': _chunk_checks(diag, rows, tries)}
    passes = [diag.pass_for(tries, reference=ref, reference_chunked=bool(args.check_chunked))
              for ref in (False, True)]
    measurements = []
    for passage in passes:
        record, seconds, _ = diag.run(passage, code)
        first = diag.gradients()
        memory = torch.cuda.max_memory_allocated() / 2**30  # Peak memory includes the copy of the gradients.
        diag.run(passage, code)
        measurements.append((first, diag.gradients(), float(np.mean([x[2] for x in record.records])), seconds, memory))
    two, two_repeat, loss_a, sec_a, mem_a = measurements[0]
    one, one_repeat, loss_b, sec_b, mem_b = measurements[1]
    norms = {name: float(value.norm()) for name, value in two.items()}
    noise = {name: _relative(two[name], two_repeat[name]) for name in two}
    print(f'[gradcheck] two-sweep: loss {loss_a:.6f}, {sec_a:.1f} s, peak {mem_a:.1f} GB; '
          f'norms {norms}; repeat noise {noise}', flush=True)
    for name in two:
        result[name] = {'norm two-sweep': float(two[name].norm()), 'norm single-graph': float(one[name].norm()),
                        'relative difference two-sweep vs single-graph': _relative(two[name], one[name]),
                        'cosine': float(F.cosine_similarity(two[name], one[name], dim=0)),
                        'repeat noise two-sweep': _relative(two[name], two_repeat[name]),
                        'repeat noise single-graph': _relative(one[name], one_repeat[name])}
        print(f'[gradcheck] {name}: {json.dumps(result[name])}', flush=True)
    result['loss'] = {'two-sweep': loss_a, 'single-graph': loss_b}
    result['seconds, peak GB'] = {'two-sweep': [round(sec_a, 2), round(mem_a, 1)],
                                 'single-graph': [round(sec_b, 2), round(mem_b, 1)]}
    print(f"[gradcheck] loss {result['loss']}; {result['seconds, peak GB']}", flush=True)
    tag = f'{_tag(args)}_p{args.stream_prompt}c{args.stream_cue}_pick{args.check_pick}'
    tag += '_chunked' if args.check_chunked else ''
    _write(args, f'gradcheck_{tag}.json', result)
    _write(args, f'grads_{tag}.pt', {'two-sweep': {k: v.cpu() for k, v in two.items()},
                                     'single-graph': {k: v.cpu() for k, v in one.items()}})


def mode_profile(args):
    diag = _Diagnostic(args)
    ordered = sorted((diag.sizes[p], p) for p in diag.train)
    picks = [ordered[int(q * (len(ordered) - 1))] for q in (0.5, 0.25, 0.5, 0.75, 0.9)]
    tries = diag.load_text([p for _, p in picks])
    passages = [('comparator', diag.pass_for(tries, stream=False, chunked=False, stream_cue=False)),
                ('state-stream', diag.pass_for(tries, profile=True, drift=True))]
    output = []
    for n, (size, code) in enumerate(picks):
        row = {'text tokens': size, 'tries': len(diag.rows(code)), 'positions': len(diag.data.problems[code].groups)}
        for name, passage in passages:
            result, seconds, memory = diag.run(passage, code, synchronize=True)
            row[name], row[name + ' peak GB'] = round(seconds, 2), round(memory, 1)
            if name == 'state-stream':
                row['phases'] = {k: round(v, 2) for k, v in result.timings.items()}
        row['ratio'] = round(row['state-stream'] / row['comparator'], 2)
        print(f"[profile] {'warm-up ' if n == 0 else ''}{json.dumps(row)}", flush=True)
        if n:
            output.append(row)
    _write(args, f"profile{'_fp32' if args.check_fp32 else ''}.json", output)


def _memory_candidates(diag):
    longest = {p: int(diag.data.meta.T1.values[diag.rows(p)].max()) for p in diag.train}
    per_pass = math.ceil(len(diag.train) / 4)
    candidates = {}
    for update in (3, 453, 711):
        epoch, index = divmod(update - 1, per_pass)
        rng = np.random.default_rng(diag.args.seed * 1000 + epoch)
        order = sorted(rng.permutation(diag.train).tolist(), key=lambda p: diag.sizes[p])
        groups = [order[j:j + 4] for j in range(0, len(order), 4)]
        group = [groups[j] for j in rng.permutation(len(groups))][index]
        for rank, code in enumerate(group):
            candidates.setdefault(code, []).append(f'update {update} rank {rank}')
    product = {p: longest[p] * len(diag.rows(p)) for p in diag.train}
    for name, key in (('total text', diag.sizes), ('longest try', longest), ('tries x longest', product)):
        for code in sorted(diag.train, key=lambda p: -key[p])[:4]:
            candidates.setdefault(code, []).append(f'top {name}')
    return candidates, longest


def mode_memory(args):
    diag = _Diagnostic(args)
    candidates, longest = _memory_candidates(diag)
    passage = diag.pass_for(diag.load_text(candidates), drift=True)
    output = []
    for code, why in sorted(candidates.items(), key=lambda item: diag.sizes[item[0]]):
        _, seconds, memory = diag.run(passage, code, synchronize=True)
        row = {'why': why, 'text tokens': diag.sizes[code], 'longest try': longest[code],
               'kept tries': len(diag.rows(code)), 'positions': len(diag.data.problems[code].groups),
               'seconds': round(seconds, 1), 'peak GB': round(memory, 1),
               'host GB': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
        print(f'[memory] {json.dumps(row)}', flush=True)
        output.append(row)
    _write(args, f"memory{'_fp32' if args.check_fp32 else ''}.json", output)


def mode_precision(args):
    diag = _Diagnostic(args, randomize=True)
    data = diag.data
    ordered = sorted((diag.sizes[p], p) for p in diag.train)
    far = [(size, p) for size, p in ordered if any(
        t < int(data.first_J[data.tri_N[group.rows_N[group.loss_N]]].max()) - 1024
        for t, group in data.problems[p].groups.items())]
    picks = [far[int(q * (len(far) - 1))][1] for q in (0.5, 0.65, 0.75)]
    passage = diag.pass_for(diag.load_text(picks))
    output = {}
    for code in picks:
        start = time.time()  # Elapsed time includes the gradient transfer to the host.
        diag.run(passage, code)
        output[str(diag.prompt_for(code))] = diag.gradients(cpu=True)
        longest = int(data.meta.T1.values[diag.rows(code)].max())
        print(f'[precision] problem {diag.prompt_for(code)}: text {diag.sizes[code]} tokens, '
              f'longest try {longest}, {time.time() - start:.1f} s', flush=True)

    _write(args, f'precision_{_tag(args)}.pt', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['gradcheck', 'profile', 'memory', 'precision'])
    parser.add_argument('cache')
    parser.add_argument('out')
    parser.add_argument('--readout0', required=True)
    for flag, default in (('rank', 16), ('stream-rank', 16), ('seed', 1), ('spr-k', 5),
                          ('stream-prompt', 1), ('stream-cue', 0), ('check-pick', 0)):
        parser.add_argument('--' + flag, type=int, default=default)
    parser.add_argument('--spr-beta', type=float, default=2.0)
    parser.add_argument('--spr-boundary', choices=['full', 'one'], default='one')
    parser.add_argument('--check-b', type=float, default=0.01)
    for flag in ('check-fp32', 'check-long', 'check-chunked'):
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    modes = {'gradcheck': mode_gradcheck, 'profile': mode_profile,
             'memory': mode_memory, 'precision': mode_precision}
    modes[args.mode](args)


if __name__ == '__main__':
    main()
