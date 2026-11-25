"""Compare credit with saved results and the legacy loader. N denotes flattened elements."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd


class Difference(Exception):
    """First difference between the saved or legacy value and the new one."""


def _arrays(label, old, new):
    old, new = np.asarray(old), np.asarray(new)
    if old.shape != new.shape:
        raise Difference(f"{label} shape {old.shape} != {new.shape}")
    if old.dtype != new.dtype:
        raise Difference(f"{label} dtype {old.dtype} != {new.dtype}")

    # The complete state matrix can be many gigabytes. Bound comparison memory.
    block = 1 << 20
    for start in range(0, old.size, block):
        a_N, b_N = old.flat[start:start + block], new.flat[start:start + block]
        equal_N = a_N == b_N
        if a_N.dtype.kind in "fc":
            equal_N |= np.isnan(a_N) & np.isnan(b_N)
        elif a_N.dtype.kind == "O":
            equal_N |= pd.isna(a_N) & pd.isna(b_N)
        if not equal_N.all():
            offset = np.flatnonzero(~equal_N)[0]
            index = tuple(map(int, np.unravel_index(start + offset, old.shape)))
            raise Difference(f"{label}{index} {a_N[offset]!r} != {b_N[offset]!r}")


def _table(old, new):
    for name in ("columns", "index"):
        a, b = getattr(old, name), getattr(new, name)
        if not a.identical(b):
            _arrays(f"meta {name}", a, b)
            raise Difference(f"meta {name} metadata {a!r} != {b!r}")
    for col in old.columns:
        a, b = old[col], new[col]
        if a.dtype != b.dtype:
            raise Difference(f"meta[{col!r}] dtype {a.dtype} != {b.dtype}")
        if not a.equals(b):
            for i in range(len(a)):
                if not a.iloc[i:i + 1].equals(b.iloc[i:i + 1]):
                    raise Difference(f"meta[{col!r}][{i}] {a.iloc[i]!r} != {b.iloc[i]!r}")
    print("EQUAL meta")


def _problems(old, new):
    _arrays("problem order", list(old["struct"]), list(new.problems))
    for code, (tries, groups) in old["struct"].items():
        label = f"problem[{code}]"
        p = new.problems[code]
        _arrays(f"{label} kept tries", tries, p.try_rows_J)
        _arrays(f"{label} reference rows", old["t1_row"][tries], p.reference_rows_J)
        _arrays(f"{label} first appearances", old["first"][tries], p.first_J)
        _arrays(f"{label} positions", list(groups), list(p.groups))
        for t, (rows, loss) in groups.items():
            _arrays(f"{label} position {t} rows", rows, p.groups[t].rows_N)
            _arrays(f"{label} position {t} loss", loss, p.groups[t].loss_N)
    print("EQUAL problems")


def check_data(cache):
    import cat_adapter
    from credit import data

    old, new = cat_adapter.pool(cache), data.pool(cache)
    _table(old["meta"], new.meta)
    fields = {
        "tri": new.tri_N, "tt": new.tt_N, "t1_row": new.t1_row_J,
        "kept": new.kept_J, "first": new.first_J, "pcode": new.pcode_J,
        "S": new.states_ND, "xmu": new.xmu_D, "xsd": new.xsd_D,
        "amu": new.amu_D, "asd": new.asd_D, "unm_grade": new.unm_grade,
    }
    for name, value in fields.items():
        _arrays(name, old[name], value)
        print(f"EQUAL {name}")
    _problems(old, new)

    legacy = cat_adapter.plant_marks(old, 0.5, 0.75)
    marks = data.plant_marks(new, 0.5, 0.75)
    _arrays("planted marks (try, mark)", list(legacy.items()), list(marks.items()))
    print("EQUAL planted marks")


def _keys(label, old, new):
    for key in old:
        if key not in new:
            raise Difference(f"{label} missing key {key!r}")
    for key in new:
        if key not in old:
            raise Difference(f"{label} unexpected key {key!r}")


def _json(label, old, new):
    if type(old) is not type(new):
        raise Difference(f"{label} type {type(old).__name__} != {type(new).__name__}")
    if isinstance(old, dict):
        _keys(label, old, new)
        for key in old:
            _json(f"{label}[{key!r}]", old[key], new[key])
    elif isinstance(old, list):
        if len(old) != len(new):
            raise Difference(f"{label} length {len(old)} != {len(new)}")
        for i, (a, b) in enumerate(zip(old, new)):
            _json(f"{label}[{i}]", a, b)
    elif old != new and not (isinstance(old, float) and math.isnan(old) and math.isnan(new)):
        raise Difference(f"{label} {old!r} != {new!r}")


_ARMS = {
    'main': {},
    'frozen': {'refs': 'frozen'},
    'planted': {'plant': .5},
    'spr-full': {'spr_beta': 2., 'spr_boundary': 'full'},
    'spr-one': {'spr_beta': 2., 'spr_boundary': 'one'},
    'separate': {'aux_k': 4},
    'stream': {'stream': True},
    'stream-no-prompt': {'stream': True, 'stream_prompt': 0},
    'stream-cue': {'stream': True, 'stream_cue': 1},
    'stream-response-cue': {'stream': True, 'stream_prompt': 0, 'stream_cue': 1},
    'stream-joint': {'stream': True, 'clip': 'joint'},
    'no-stream': {'stream': True, 'no_stream': True},
}


def _update_selection(meta, structures, tri, marks):
    """Shortest training problem that exercises stopped peers and forecast boundaries."""
    eligible = []
    for problem, (tries, groups) in structures.items():
        if meta.split.values[tries[0]] != 'train' or len(tries) < 3:
            continue
        if len(set(meta.cat.values[tries])) < 2:
            continue
        future = set()
        has_future = has_terminal = has_stopped = False
        for _, (rows, loss) in sorted(groups.items(), reverse=True):
            has_stopped |= bool((~loss).any())
            loss_tries = set(int(i) for i in tri[rows[loss]])
            has_future |= bool(loss_tries & future)
            has_terminal |= bool(loss_tries - future)
            future.update(int(i) for i in tri[rows])
        if has_future and has_terminal and has_stopped and any(int(i) in marks for i in tries):
            eligible.append((int(meta.T1.values[tries].sum()), problem))
    if not eligible:
        raise Difference('no training problem covers categories, a marked try, stopped peer, and both forecast boundaries')
    return min(eligible)[1]


def _update_arguments(arm, cache, readout0):
    from credit.train import parse_args
    args = parse_args(['train', str(cache), '.', '--readout0', str(readout0)] +
                      (['--stream'] if _ARMS[arm].get('stream') else []))
    for key, value in _ARMS[arm].items():
        setattr(args, key, value)
    return args


def _update_names(encoder, cue, stream, readout, auxiliary):
    """Map parameter identities back to matrix names, in the original target order."""
    names = {}
    for name, parameter in encoder.model.named_parameters():
        names[id(parameter)] = name.replace('linear_attn.layer.', 'linear_attn.')
    output = {}
    for group, parameters in (('cue', cue), ('stream', stream)):
        for index, parameter in enumerate(parameters):
            name = names[id(parameter)]
            for suffix in ('.cue.0', '.cue.1', '.stream.0', '.stream.1', '.As', '.Bs', '.A', '.B'):
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
                    break
            output[f'{group}.{name}.{("A", "B")[index % 2]}'] = parameter
    output['readout'] = next(readout.parameters())
    if auxiliary is not None:
        output.update({f'aux.{name}': parameter for name, parameter in auxiliary.named_parameters()})
    return output


def _update_inputs(side, args):
    from credit import data
    if side == 'old':
        import cat_adapter
        dataset = cat_adapter.pool(Path(args.cache))
        meta, structures, tri = dataset['meta'], dataset['struct'], dataset['tri']
        marks = cat_adapter.plant_marks(dataset, .5, args.plant_acc)
    else:
        dataset = data.pool(Path(args.cache))
        meta, tri = dataset.meta, dataset.tri_N
        structures = {p: (v.try_rows_J, v.groups) for p, v in dataset.problems.items()}
        marks = data.plant_marks(dataset, .5, args.plant_acc)
    problem = _update_selection(meta, structures, tri, marks)
    train = [p for p, (rows, _) in structures.items() if meta.split.values[rows[0]] == 'train']
    norm = float(np.mean([sum(int(loss.sum()) for _, loss in structures[p][1].values()) for p in train]))
    rows = structures[problem][0]
    tries = data.load_tries([meta.prompt_id.values[rows[0]]], set(meta.source.values))
    return dataset, problem, structures[problem], tri, tries, marks, norm


def _update_model(side, args, dtype):
    from credit.estimator import AuxPredictor, Pass, Readout
    from credit.encoder import Encoder
    if side == 'new':
        encoder = Encoder(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank,
                          stream=args.stream and not args.no_stream, dtype=dtype)
        readout_class, auxiliary_class, pass_class = Readout, AuxPredictor, Pass
    else:
        import cat_adapter
        if args.stream:
            import cat_stream
            encoder = cat_stream.StreamReader(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank,
                                              stream=not args.no_stream, dtype=dtype)
            pass_class = cat_stream.StreamPass
        else:
            encoder = cat_adapter.Reader(r=args.rank, alpha=args.rank, dtype=dtype)
            pass_class = cat_adapter.Pass
        readout_class, auxiliary_class = cat_adapter.Readout, cat_adapter.AuxPredictor
    return encoder, readout_class, auxiliary_class, pass_class


def _update_components(side, args, dtype, r0, dataset, tries, marks):
    import torch
    from credit.train import TrainingStep
    torch.manual_seed(args.seed)
    encoder, readout_class, auxiliary_class, pass_class = _update_model(side, args, dtype)
    stats = [torch.tensor(r0[key], device=encoder.dev) for key in ('xmu', 'xsd', 'amu', 'asd')]
    readout = readout_class(r0['params']).to(encoder.dev)
    auxiliary = auxiliary_class(len(stats[0]), args.aux_rank, *stats[:2]).to(encoder.dev) if args.aux_k else None
    options = dict(marks=marks if args.plant else {}, beta=args.spr_beta, k=args.spr_k,
                   boundary=args.spr_boundary)
    if args.stream:
        options.update(stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue))
    else:
        options.update(aux=auxiliary, aux_k=args.aux_k, aux_w=args.aux_w)
    if side == 'new':
        options['chunked'] = args.stream
        step = TrainingStep(encoder, readout, args, auxiliary)
        cue, stream = encoder.params('cue'), encoder.params('stream')
    else:
        cue = encoder.params()
        stream = encoder.stream_params() if args.stream else []
        aux_params = list(auxiliary.parameters()) if auxiliary is not None else []
        groups = [{'params': cue + aux_params, 'lr': args.lr},
                  {'params': list(readout.parameters()), 'lr': args.readout_lr}]
        if stream:
            groups.append({'params': stream, 'lr': args.stream_lr})
        step = torch.optim.AdamW(groups, weight_decay=0.)
    passed = pass_class(dataset, encoder, tries, args.refs, *stats, **options)
    named = _update_names(encoder, cue, stream, readout, auxiliary)
    return encoder, readout, auxiliary, passed, step, named


def _legacy_optimizer_step(args, named, optimizer):
    import torch
    main = [p for name, p in named.items() if not name.startswith('stream.')]
    stream = [p for name, p in named.items() if name.startswith('stream.')]
    for p in main + stream:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    if args.stream and args.clip == 'group':
        torch.nn.utils.clip_grad_norm_(main, 1.)
        if stream:
            torch.nn.utils.clip_grad_norm_(stream, 1.)
    else:
        torch.nn.utils.clip_grad_norm_(main + stream, 1.)
    optimizer.step()


def _update_side(side, arm, directory, cache, readout0, fp32):
    import torch
    args = _update_arguments(arm, cache, readout0)
    dataset, problem, structure, tri, tries, marks, norm = _update_inputs(side, args)
    r0 = torch.load(readout0, weights_only=False)
    dtype = torch.float32 if fp32 else torch.bfloat16
    encoder, readout, auxiliary, passed, step, named = _update_components(
        side, args, dtype, r0, dataset, tries, marks)
    generator = torch.Generator(device=encoder.dev).manual_seed(11)
    # Interleave B and Bs draws in target order, exactly as the old gradient check.
    cue = [p for name, p in named.items() if name.startswith('cue.') and name.endswith('.B')]
    stream = [p for name, p in named.items() if name.startswith('stream.') and name.endswith('.B')]
    with torch.no_grad():
        for index, parameter in enumerate(cue):
            parameter.normal_(0., .01, generator=generator)
            if stream:
                stream[index].normal_(0., .01, generator=generator)
    payload = {f'initial/{name}': p.detach().cpu().clone() for name, p in named.items()}
    result = passed.run(problem, readout, grad=True, norm=norm)
    for name, parameter in named.items():
        if parameter.grad is not None:
            payload[f'gradient/{name}'] = parameter.grad.detach().cpu()
    if side == 'new':
        step.apply_gradients()
        records, tokens, aux_points = result.records, result.tokens, result.aux_n
    else:
        records, tokens = result
        _legacy_optimizer_step(args, named, step)
        aux_points = passed.aux_n
    if arm == 'separate' and aux_points == 0:
        raise Difference('selected separate-output update has no auxiliary loss points')
    for name, parameter in named.items():
        payload[f'clipped/{name}'] = parameter.grad.detach().cpu()
        payload[f'updated/{name}'] = parameter.detach().cpu().clone()
    rows, groups = structure
    payload.update(problem=torch.tensor(problem), tries=torch.as_tensor(rows.copy()),
                   tokens=torch.tensor(tokens), aux_points=torch.tensor(aux_points),
                   norm=torch.tensor(norm, dtype=torch.float64),
                   record_ids=torch.tensor([row[:2] for row in records], dtype=torch.int64),
                   answer_losses=torch.tensor([row[2] for row in records], dtype=torch.float64))
    for t, (points, loss) in groups.items():
        payload[f'input/{t}/rows'] = torch.as_tensor(points.copy())
        payload[f'input/{t}/tries'] = torch.as_tensor(tri[points].copy())
        payload[f'input/{t}/loss'] = torch.as_tensor(loss.copy())
    payload['marks'] = torch.tensor([(int(row), marks[int(row)]) for row in rows if int(row) in marks], dtype=torch.int64)
    Path(directory).mkdir(parents=True, exist_ok=True)
    torch.save(payload, Path(directory) / 'update.pt')


def _compare_json(saved, output):
    _json(saved.name, json.loads(saved.read_text()), json.loads(output.read_text()))
    print(f"EQUAL {saved.name}")


def _compare_values(saved, output):
    with np.load(saved, allow_pickle=True) as old, np.load(output, allow_pickle=True) as new:
        _keys(saved.name, old.files, new.files)
        for key in old.files:
            label = f"{saved.name}[{key!r}]"
            _arrays(label, old[key], new[key])
            print(f"EQUAL {label}")


def _cache_check_text(cache):
    from credit.data import load_tries

    prompt_id = 'ef09979d84334682'
    frames = [pd.read_parquet(path, columns=['prompt_id', 'g', 'T1', 'source'],
                              filters=[('prompt_id', '==', prompt_id)])
              for path in sorted(Path(cache).glob('meta_*.parquet'))]
    meta = pd.concat(frames, ignore_index=True)
    row = meta.loc[(meta.g == 1) & (meta.T1 == 978)].iloc[0]
    tries = load_tries([prompt_id], {row.source})[prompt_id]
    return [int(v) for v in tries[1]], [int(v) for v in tries[2][int(row.g)]]


def _cache_tensors(saved, label):
    import torch

    result = {}
    for layer, state in enumerate(saved):
        if state[0] == 'att':
            result[f'{label}/{layer}/length'] = torch.tensor(state[1])
        else:
            for name, tensors in zip(('conv', 'recurrent'), state[1:]):
                for index, value in tensors.items():
                    result[f'{label}/{layer}/{name}/{index}'] = value.detach().cpu().clone()
    return result


def _legacy_proxy(passage, prompt, response, length, weights):
    import torch

    reader = passage.R
    groups = {'cue': reader.params(), 'stream': reader.stream_params()}
    for parameters in groups.values():
        for parameter in parameters:
            parameter.grad = None
    final, snapshots = passage.read(prompt, response, length, True)
    buffers, leaves = passage.leafify(final), [[]]
    (reader.branch_batch([(final, snapshots[256])], leaves=leaves)[0] @ weights[0]).backward()
    cue_grad = {256: {k: (cv.grad, rc.grad) for k, cv, rc in leaves[0]}}
    (reader.branch_batch([(final, None)])[0] @ weights[1]).backward()
    passage.sweep(final, snapshots, cue_grad, buffers, prompt, response, length)
    result = {}
    for name, parameters in groups.items():
        gradients = [p.grad if p.grad is not None else torch.zeros_like(p) for p in parameters]
        result[name] = torch.cat([g.flatten() for g in gradients]).double().detach().cpu()
    return result


def _cache_states(side, reader, passage, prompt, response, length):
    import torch

    with torch.no_grad():
        if side == 'old':
            from cat_adapter import snapshot

            final, snapshots = passage.read(prompt, response, length, True)
            short, _ = passage.read(prompt, response, length - 1, True)
            states = reader.branch_batch([(final, snapshots[256]), (short, None), (final, None)])
            saved, end = snapshots[256], snapshot(final)
        else:
            handle = reader.read(prompt, response, length, stream=True)
            short = reader.read(prompt, response, length - 1, stream=True)
            states = reader.cue([(handle, 256), (short, None), (handle, None)])
            saved, end = handle.snapshot_states(256), handle.snapshot_states(None)
        # Pinned snapshots must complete before their CPU tensors are inspected.
        torch.cuda.synchronize()
        result = {'states/unequal_prefixes': states.detach().cpu()}
        result.update(_cache_tensors(saved, 'snapshot'))
        result.update(_cache_tensors(end, 'final'))
    return result


def _run_cache_check(side, mode, directory, cache, fp32):
    import torch

    prompt, response = _cache_check_text(cache)
    torch.manual_seed(1)
    dtype = torch.float32 if fp32 else torch.bfloat16
    generator = torch.Generator(device='cuda').manual_seed(11)
    passage = None
    if side == 'old':
        from cat_stream import StreamPass, StreamReader

        torch.manual_seed(1)
        reader = StreamReader(r=16, alpha=16, stream_rank=16, dtype=dtype)
        with torch.no_grad():
            for adapter in reader.lora:
                adapter.B.normal_(0, .01, generator=generator)
                adapter.Bs.normal_(0, .01, generator=generator)
        passage = StreamPass(None, reader, None, 'adapted', None, None, None, None, stream_prompt=True)
    else:
        from credit.encoder import Encoder

        torch.manual_seed(1)
        reader = Encoder(r=16, alpha=16, stream_rank=16, dtype=dtype, stream=True)
        reader.randomize(.01, generator)
    width = reader.model.config.get_text_config().hidden_size
    for length in (257, 300, 512, 513):
        result = _cache_states(side, reader, passage, prompt, response, length)
        if mode == 'chunks':
            weights = torch.randn(2, width, device='cuda', generator=generator) / 50
            if side == 'old':
                gradients = _legacy_proxy(passage, prompt, response, length, weights)
            else:
                from credit.checks import chunk_gradients

                gradients = chunk_gradients(reader, prompt, response, length, weights)
            result.update({f'gradient/{name}': value.detach().cpu() for name, value in gradients.items()})
        torch.save(result, Path(directory) / f'{length}.pt')


def _score_calls(folder):
    """Recover the actual score command for each saved set, including checkpoint audits."""
    logs = folder.parents[2] / "logs"
    pattern = "*smoke*.out" if "smoke" in folder.name else "*score*.out"
    calls = {}
    for log in sorted(logs.glob(pattern)):
        with log.open() as stream:
            for line in stream:
                if not line.startswith("=== ") or "cat_adapter_eval.py score " not in line:
                    continue
                fields = line.split("cat_adapter_eval.py score ", 1)[1].split()
                which, states, readout, checkpoint, saved = fields
                if Path(states) == folder:
                    calls.setdefault(Path(saved), set()).add((which, readout, checkpoint))
    return calls


def _output(saved, out_dir):
    out = out_dir / saved.name
    if out.resolve() == saved.resolve():
        raise ValueError(f"choose an output directory distinct from {saved.parent}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out


def check_score(folder, out_dir):
    from credit.evaluate import score

    folder = folder.resolve()
    calls = _score_calls(folder)
    saved_scores = sorted(set(folder.glob("score_*.json")) | calls.keys())
    if not saved_scores:
        raise FileNotFoundError(f"no saved scores in {folder}")
    for saved in saved_scores:
        if not saved.is_file():
            raise FileNotFoundError(f"missing logged score {saved}")
        inputs = calls.get(saved, set())
        if len(inputs) != 1:
            raise ValueError(f"{saved} has {len(inputs)} distinct input sets in its job logs")
        (which, readout, checkpoint), = inputs
        out = _output(saved, out_dir)
        with redirect_stdout(None):
            score(which, folder, Path(readout), Path(checkpoint), out)
        _compare_values(saved.with_suffix(".values.npz"), out.with_suffix(".values.npz"))
        _compare_json(saved, out)


def _resume_launch(saved, source, folder, world, modern, *, through, cadence):
    import shutil
    import subprocess
    import sys

    tag = saved['args']['tag']
    run = folder / tag
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source, run / 'checkpoint.pt')
    args = dict(saved['args'])
    args.update(max_updates=through, eval_every=cadence)
    fields = ('readout0', 'refs', 'rank', 'lr', 'readout_lr', 'passes', 'max_updates',
              'eval_every', 'eval_problems', 'fit_problems', 'ckpt_every', 'log_every',
              'plant', 'plant_acc', 'spr_beta', 'spr_k', 'spr_boundary', 'seed', 'tag',
              'stream_rank', 'stream_lr', 'stream_prompt', 'stream_cue', 'clip')
    target = 'credit.train' if modern else str(Path(__file__).with_name('cat_stream.py').resolve())
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={world}',
               str(Path(__file__).resolve()), 'deterministic', target, 'train', str(args['cache']), str(folder)]
    for name in fields:
        if args.get(name) is not None:
            command += ['--' + name.replace('_', '-'), str(args[name])]
    for name in ('largest', 'force_td', 'no_stream'):
        if args.get(name):
            command.append('--' + name.replace('_', '-'))
    if modern:
        command.append('--stream')
    (folder / 'command.json').write_text(json.dumps(command, indent=1))
    with (folder / 'run.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return run


def _deterministic(target, argv):
    """Run a training entry point (script path or module) with strict deterministic algorithms, so two runs of one
    code can match exactly; the flash and memory-efficient attention backward is otherwise nondeterministic."""
    import os
    import runpy
    import sys

    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch

    torch.use_deterministic_algorithms(True)
    sys.argv = [target, *argv]
    if target.endswith('.py'):
        runpy.run_path(target, run_name='__main__')
    else:
        runpy.run_module(target, run_name='__main__', alter_sys=True)


def _resume_tree(value, prefix=''):
    import torch

    if isinstance(value, dict):
        for key, item in value.items():
            yield from _resume_tree(item, f'{prefix}/{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _resume_tree(item, f'{prefix}/{index}')
    elif isinstance(value, torch.Tensor):
        yield prefix, value.detach().cpu().numpy()
    else:
        yield prefix, np.asarray(value)


def _resume_outputs(folder):
    import torch

    saved = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=False)
    output = {k: saved[k] for k in ('lora', 'stream', 'readout', 'opt')}
    state = saved['state']
    output['state'] = {k: state.get(k) for k in ('update', 'best', 'off', 'off_done')}
    output['training'] = {k: v for k, v in state['log']['updates'][-1].items()
                          if k in ('update', 'points', 'tokens', 'on', 'grad_norm', 'grad_norm_stream', 'drift', 'drift_cos')}
    for path in sorted(folder.glob(f"points_*_{state['update']}.npz")):
        with np.load(path) as data:
            output[path.name] = {k: data[k] for k in data.files}
    assert any(name.startswith('points_') for name in output), 'resume did not evaluate'
    assert state['log']['evals'][-1]['update'] == state['update']
    return dict(_resume_tree(output))


def _resume_compare(old, new, uninterrupted, repeat):
    """New must equal legacy exactly where the legacy resume repeats exactly. Integer leaves and adapter-off losses
    must also equal the uninterrupted run. Every leaf is printed before the comparison fails."""
    runs = (new, uninterrupted, repeat)
    if any(run.keys() != old.keys() for run in runs):
        raise Difference('resume result keys differ')
    failures, unrepeatable, inherited = [], [], 0
    for key, reference in old.items():
        if any(run[key].shape != reference.shape or run[key].dtype != reference.dtype for run in runs):
            raise Difference(f'resume {key} shape or dtype')
        floating = reference.dtype.kind in 'fc'
        same = [np.array_equal(reference, run[key], equal_nan=floating) for run in runs]
        if all(same):
            continue
        legacy = np.asarray(reference, np.float64).ravel()
        distances = [np.linalg.norm(np.asarray(run[key], np.float64).ravel() - legacy) for run in runs]
        exact = not floating or key.startswith('/state/off/') or key.endswith('/off')
        if not exact and not same[2]:
            unrepeatable.append(key)
            verdict = 'UNREPEATABLE'
        elif exact or not same[0]:
            failures.append(key)
            verdict = 'DIFFERENT'
        else:
            inherited += 1
            verdict = 'INHERITED'
        print(f'{verdict} resume {key}: L2 from legacy, new {distances[0]:.6g}, uninterrupted {distances[1]:.6g}, '
              f'legacy repeat {distances[2]:.6g}')
    if failures or unrepeatable:
        raise Difference(f'resume: {len(failures)} leaves differ from legacy, {len(unrepeatable)} legacy leaves do not '
                         f'repeat (first {(failures + unrepeatable)[0]})')
    return inherited


def _resume_partial_order(world):
    from types import SimpleNamespace
    from credit.train import _Order

    count = world + 1
    problems = {p: SimpleNamespace(split='train', tokens=p + 1, loss_points=1) for p in range(count)}
    data = SimpleNamespace(problems=problems)
    args = SimpleNamespace(seed=1, eval_problems=0, fit_problems=0, passes=1, max_updates=0, largest=False)
    order = _Order(data, args, world)
    rng = np.random.default_rng(1000)
    train = sorted(rng.permutation(list(problems)).tolist(), key=lambda p: problems[p].tokens)
    groups = [train[j:j + world] for j in range(0, count, world)]
    groups = [groups[j] for j in rng.permutation(len(groups))]
    for update, group in enumerate(groups):
        _arrays(f'resume partial group {update}', [group[r % len(group)] for r in range(world)],
                [order.problem(update, r) for r in range(world)])
    print('EQUAL resume partial final group and repeated spare ranks')


def check_resume(checkpoint, work, world=4):
    import torch

    checkpoint, work = Path(checkpoint), Path(work)
    saved = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    if not saved['args']['tag'].startswith('smoke'):
        raise ValueError('one-update resume requires an original smoke checkpoint; scientific settings stay unchanged')
    if world != 4:
        raise ValueError('the historical smoke checkpoint used four ranks; preserve world=4')
    # A preempted job restarts from the first command; each attempt gets a fresh folder.
    work.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(dir=work, prefix='attempt-'))
    _resume_partial_order(world)
    # Evaluate every step in this isolated legacy continuation. It leaves a true
    # intermediate checkpoint and the uninterrupted result of the following step.
    pivot = saved['state']['update'] + 1
    final = pivot + 1
    continuous = _resume_launch(saved, checkpoint, work / 'uninterrupted', world, False,
                                through=final, cadence=1)
    del saved
    intermediate = continuous / f'update_{pivot}.pt'
    saved = torch.load(intermediate, map_location='cpu', mmap=True, weights_only=False)
    old_run = _resume_launch(saved, intermediate, work / 'legacy', world, False, through=final, cadence=1)
    repeat_run = _resume_launch(saved, intermediate, work / 'legacy_repeat', world, False, through=final, cadence=1)
    new_run = _resume_launch(saved, intermediate, work / 'new', world, True, through=final, cadence=1)
    for file in ('best.pt', f'update_{final}.pt', 'checkpoint.pt'):
        if len({(run / file).exists() for run in (old_run, repeat_run, new_run)}) > 1:
            raise Difference(f'legacy and new resume retained different {file}')
    inherited = _resume_compare(*map(_resume_outputs, (old_run, new_run, continuous, repeat_run)))
    print(f'PASS resume update {final}: new identical to legacy on every leaf, legacy repeat identical; '
          f'{inherited} float leaves differ from the uninterrupted run in legacy and new alike')


def check_pair(saved, out_dir):
    from credit.evaluate import pair

    inputs = json.loads(saved.read_text())
    out = _output(saved, out_dir)
    with redirect_stdout(None):
        pair(inputs["A"], inputs["B"], out, inputs["value A"], inputs["value B"])
    _compare_json(saved, out)



_ROOT = Path('/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat')


def _gpu_worker(side, mode, directory, cache, readout0, fp32, arm):
    import os
    import torch

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if bool(os.environ.get('FLA_DIR')) == fp32:
        raise ValueError('Set FLA_DIR for bfloat16 fast kernels and unset it for float32 torch kernels.')
    # Strict: the flash and memory-efficient attention backward kernels are otherwise nondeterministic,
    # so two runs of one code differ and exact equality cannot be tested.
    torch.use_deterministic_algorithms(True)
    directory.mkdir()
    if mode == 'update':
        _update_side(side, arm, directory, cache, readout0, fp32)
    else:
        _run_cache_check(side, mode, directory, cache, fp32)


def _relative_l2(old, new):
    delta = (old.double() - new.double()).norm().item()
    scale = old.double().norm().item()
    return 0. if delta == 0 else delta / scale if scale else math.inf


def _compare_tensors(label, old, new, relative, repeat=None):
    """Print one comparison; return its failure message or None. repeat: the old code run again."""
    import torch
    if old.shape != new.shape or old.dtype != new.dtype:
        return f'{label} tensor shape or dtype'
    if old.is_floating_point() and not (torch.isfinite(old).all() and torch.isfinite(new).all()):
        return f'{label} contains a nonfinite value'
    noise = '' if repeat is None else f'; old repeat {_relative_l2(old, repeat):.8g}'
    if torch.equal(old, new):
        print(f'EQUAL {label}{noise}')
        return None
    error = _relative_l2(old, new)
    verdict = 'DIFFERENT' if error > relative else 'WITHIN'
    print(f'{verdict} {label} relative L2 {error:.8g}, allowed {relative:.8g}{noise}')
    return f'{label} relative L2 {error:.8g}, allowed {relative:.8g}' if verdict == 'DIFFERENT' else None


def _compare_gpu(mode, work, cache, readout0, fp32, arm=None):
    from multiprocessing import get_context
    from tempfile import TemporaryDirectory
    import torch

    # Historical FP32 chunk-matched error and BF16 FLA two-sweep repeat noise,
    # respectively (jobs 63002687 and 63002690). Forward states are exact.
    bounds = {'cue': 5e-6, 'stream': 4e-6} if fp32 else {'cue': .002122, 'stream': .01338}
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work, prefix=f'{mode}-') as scratch:
        root = Path(scratch)
        # cat_stream replaces a transformers function on import. Isolate each run in its own process.
        # The old code runs twice, so each comparison also shows the old code's repeat difference.
        for folder, side in (('old', 'old'), ('repeat', 'old'), ('new', 'new')):
            args = (side, mode, root / folder, cache, readout0, fp32, arm)
            job = get_context('spawn').Process(target=_gpu_worker, args=args)
            job.start()
            job.join()
            if job.exitcode:
                raise Difference(f'{folder} {mode} worker exited {job.exitcode}')
        files = ['update.pt'] if mode == 'update' else [f'{n}.pt' for n in (257, 300, 512, 513)]
        failures = []
        for name in files:
            # Read fully: a memory-mapped file on netscratch (NFS) blocks removal of the folder.
            old, repeat, new = (torch.load(root / folder / name, weights_only=True)
                                for folder in ('old', 'repeat', 'new'))
            _keys(name, old, new)
            for key, tensor in old.items():
                kind, _, factor = key.partition('/')
                group = factor.split('.')[0]
                tolerance = bounds.get(group, 0.) if kind in ('gradient', 'clipped') else 0.
                failures.append(_compare_tensors(f'{Path(name).stem}/{key}', tensor, new[key],
                                                 tolerance, repeat[key]))
        failures = [f for f in failures if f]
        if failures:
            raise Difference(f'{len(failures)} comparisons, first: {failures[0]}')


def _selected_states(shards, problems, references):
    columns = ('akeys_p', 'akeys_g') if references else ('keys', 'ts')
    names = ('aon', 'aoff') if references else ('on', 'off')
    arrays, keys = {k: [] for k in names}, []
    for filename in shards:
        with np.load(filename, allow_pickle=True) as data:
            pairs = list(zip(data[columns[0]], data[columns[1]]))
            rows = [i for i, (key, _) in enumerate(pairs)
                    if (str(key) if references else str(key).rsplit('-', 1)[0]) in problems]
            keys.extend((str(pairs[i][0]), int(pairs[i][1])) for i in rows)
            if rows:
                for name in names:
                    arrays[name].append(data[name][rows])
    if len(keys) != len(set(keys)) or not keys:
        raise Difference('duplicate or missing saved extraction keys')
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return [keys[i] for i in order], {k: np.concatenate(v)[order] for k, v in arrays.items()}


def check_extract(which, checkpoint, saved, work, problems=3, limit=None):
    from tempfile import TemporaryDirectory
    from credit.evaluate import extract

    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work, prefix='extract-') as scratch:
        path = extract(which, checkpoint, scratch, problems=problems, limit=limit)
        with np.load(path, allow_pickle=True) as new:
            selected = {str(k).rsplit('-', 1)[0] for k in new['keys']}
        if len(selected) != problems:
            raise Difference(f'expected {problems} problems, extracted {len(selected)}')
        for references in (False, True):
            saved_shards = sorted(saved.glob(f'states_{which}_*.npz'))
            old_keys, old = _selected_states(saved_shards, selected, references)
            new_keys, new = _selected_states([path], selected, references)
            _arrays('ordered extraction keys', np.array(old_keys, object), np.array(new_keys, object))
            print(f'EQUAL {which} {len(old_keys)} {"reference" if references else "point"} keys')
            for name in old:
                _arrays(name, old[name], new[name])
                print(f'EQUAL {which}/{name}')


def _gpu_commands(commands):
    for mode in ('states', 'chunks', 'update'):
        command = commands.add_parser(mode)
        command.set_defaults(run=_compare_gpu, mode=mode)
        if mode == 'update':
            command.add_argument('arm', choices=sorted(_ARMS))
        command.add_argument('--cache', type=Path, default=_ROOT / 'cache_cue')
        command.add_argument('--readout0', type=Path, default=_ROOT / 'adapter/v2/readout0.pt')
        command.add_argument('--work', type=Path, required=True)
        command.add_argument('--fp32', action='store_true')

    extract = commands.add_parser('extract')
    extract.set_defaults(run=check_extract)
    extract.add_argument('which', choices=('comp', 'old'))
    for name in ('checkpoint', 'saved', 'work'):
        extract.add_argument(name, type=Path)
    extract.add_argument('--problems', type=int, default=3)
    extract.add_argument('--limit', type=int)

    deterministic = commands.add_parser('deterministic')
    deterministic.set_defaults(run=_deterministic)
    deterministic.add_argument('target')
    deterministic.add_argument('argv', nargs=argparse.REMAINDER)

    resume = commands.add_parser('resume')
    resume.set_defaults(run=check_resume)
    resume.add_argument('checkpoint', type=Path)
    resume.add_argument('work', type=Path)
    resume.add_argument('--world', type=int, default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, run, args in (
        ("data", check_data, ("cache",)),
        ("score", check_score, ("folder", "out_dir")),
        ("pair", check_pair, ("saved", "out_dir")),
    ):
        command = commands.add_parser(name)
        command.set_defaults(run=run)
        for arg in args:
            command.add_argument(arg, type=Path)
    _gpu_commands(commands)
    values = vars(parser.parse_args())
    run = values.pop("run")
    try:
        run(**values)
    except Difference as diff:
        parser.exit(1, f"DIFFERENT {diff}\n")


if __name__ == "__main__":
    main()
