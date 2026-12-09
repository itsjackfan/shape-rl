"""Extract frozen-Qwen states along exact saved paths.

T=solution tokens kept, N=input tokens, L=33 hidden states (embeddings + 32 layers), D=2560,
P=prefix endpoints on a path, C=chunks between consecutive endpoints.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch

REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
TOK_LAYERS = (16, 24, 32)


def prefix_hash(prompt, sol):
    return hashlib.sha256(json.dumps([prompt, sol]).encode()).hexdigest()


def primary_paths(root, split):
    ends = {}
    for r in pq.read_table(root/'full'/split/'prefixes.parquet', columns=['solution_id', 'prefix_id', 'end_token']).to_pylist():
        ends.setdefault(r['solution_id'], {})[r['end_token']] = r['prefix_id']
    cols = ['solution_id', 'prompt_id', 'formatted_question_ids', 'solution_ids', 'preanswer_tokens', 'chunk_ends']
    for s in pq.read_table(root/'full'/split/'solutions.parquet', columns=cols).to_pylist():
        prompt, sol = s['formatted_question_ids'], s['solution_ids'][:s['preanswer_tokens']]
        marks = {0, *[e for e in s['chunk_ends'] if e <= len(sol)], *[e for e in ends[s['solution_id']] if e <= len(sol)]}
        bnd = [(e, prefix_hash(prompt, sol[:e])) for e in sorted(marks)]
        for e, pid in bnd:
            if ends[s['solution_id']].get(e, pid) != pid:
                raise ValueError(f'prefix id mismatch {s["solution_id"]} end={e}')
        yield dict(path_id=s['solution_id'], kind=split, prompt_id=s['prompt_id'], prompt=prompt, sol=sol, bnd=bnd, tok_from=0)


def alt_paths(root):
    base = root/'same-prefix-alternatives/train'
    pre = {r['prefix_id']: r for r in pq.read_table(base/'prefixes.parquet', columns=['prefix_id', 'formatted_question_ids', 'prefix_ids']).to_pylist()}
    seen = set()
    for r in pq.read_table(base/'chunks.parquet', columns=['prompt_id', 'before_id', 'after_id']).to_pylist():
        if r['after_id'] in seen:
            continue
        seen.add(r['after_id'])
        parent, child = pre[r['before_id']], pre[r['after_id']]
        prompt, sol, n = child['formatted_question_ids'], child['prefix_ids'], len(parent['prefix_ids'])
        if sol[:n] != parent['prefix_ids'] or prompt != parent['formatted_question_ids'] or n >= len(sol):
            raise ValueError('alternative chunk does not extend its parent')
        if prefix_hash(prompt, sol[:n]) != r['before_id'] or prefix_hash(prompt, sol) != r['after_id']:
            raise ValueError('alternative prefix id mismatch')
        yield dict(path_id=r['after_id'], kind='alt', prompt_id=r['prompt_id'], prompt=prompt, sol=sol,
                   bnd=[(n, r['before_id']), (len(sol), r['after_id'])], tok_from=n)


def archived_states(root, split):
    out = {}
    for f in sorted((root/'hidden-states'/split).glob('prefixes-*.parquet')):
        t = pq.read_table(f, columns=['prefix_id', 'state'])
        x = torch.from_numpy(t['state'].combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(len(t), -1).copy())
        out.update(zip(t['prefix_id'].to_pylist(), x))
    return out


@torch.inference_mode()
def run_path(lm, head, p, device):
    prompt, sol = p['prompt'], p['sol']
    n0, ids = len(prompt), torch.tensor([prompt + sol], device=device)
    # HF returns hidden_states[i] = input of block i for i < 32 and the post-norm state last; the hooks give block 31's raw output.
    block31, norm_in = [], []
    handles = [lm.layers[31].register_forward_hook(lambda m, a, o: block31.append(o)),
               lm.norm.register_forward_pre_hook(lambda m, a: norm_in.append(a[0]))]
    try:
        out = lm(input_ids=ids, use_cache=False, output_hidden_states=True)
    finally:
        for h in handles:
            h.remove()
    final_ND = out.last_hidden_state[0]
    if len(block31) != 1 or not torch.equal(block31[0], norm_in[0]) or not torch.equal(out.hidden_states[32][0], final_ND):
        raise ValueError('block-31 output is not the final norm input, or the last hidden state is not post-norm')
    H_LND = torch.stack([h[0] for h in out.hidden_states[:32]] + [block31[0][0]])
    if H_LND.shape != (33, n0 + len(sol), 2560) or not torch.isfinite(H_LND).all():
        raise ValueError(f'unexpected hidden states {tuple(H_LND.shape)}')
    ends = [e for e, _ in p['bnd']]
    bnd_PLD = H_LND[:, [n0 - 1 + e for e in ends]].transpose(0, 1)
    spans = list(zip(ends[:-1], ends[1:]))
    cmean_CLD = torch.stack([H_LND[:, n0 + a:n0 + b].float().mean(1) for a, b in spans]).to(torch.bfloat16)
    qmean_LD = H_LND[:, :n0].float().mean(1).to(torch.bfloat16)
    lo = n0 - 1 + p['tok_from']
    stats, tops = [], []
    for a in range(lo, ids.shape[1] - 1, 2048):
        b = min(a + 2048, ids.shape[1] - 1)
        lsm = torch.log_softmax(head(final_ND[a:b]).float(), -1)
        lp = lsm.gather(1, ids[0, a + 1:b + 1, None])[:, 0]
        pr = lsm.exp()
        stats.append(torch.stack([lp, -(pr * lsm).sum(-1), pr.max(-1).values, (lsm > lp[:, None]).sum(-1).float(),
                                  (pr * lsm * lsm).sum(-1)], 1))
        tops.append(pr.topk(4, -1).values.half())
    small = dict(path_id=p['path_id'], kind=p['kind'], prompt_id=p['prompt_id'], n_prompt=n0, tok_from=p['tok_from'],
                 bnd_end=ends, bnd_id=[i for _, i in p['bnd']], spans=spans, bnd=bnd_PLD.cpu(), cmean=cmean_CLD.cpu(),
                 qmean=qmean_LD.cpu(), stats=torch.cat(stats).cpu(), top4=torch.cat(tops).cpu(),
                 stat_names=['logp', 'entropy', 'pmax', 'rank', 'second_moment'])
    tok_TKD = H_LND[list(TOK_LAYERS), lo:].transpose(0, 1).contiguous().cpu()
    return small, tok_TKD


def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def main(args):
    import transformers
    from transformers import AutoConfig
    if Path(args.model).name != REVISION:
        raise ValueError('Expected pinned Qwen checkpoint')
    paths = [p for split in ('train', 'development', 'test') for p in primary_paths(args.dataset, split)] + list(alt_paths(args.dataset))
    paths.sort(key=lambda p: (-len(p['sol']), p['path_id']))
    mine = paths[args.shard::args.shards]
    print(json.dumps(dict(total=len(paths), mine=len(mine), tokens=sum(len(p['sol']) for p in mine))), flush=True)
    refs = {s: archived_states(args.dataset, s) for s in ('train', 'development', 'test')}
    refs['alt'] = refs['train']
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    lm, head = full.model.language_model, full.get_output_embeddings()
    for i, p in enumerate(mine):
        out = args.output/p['kind']
        out.mkdir(parents=True, exist_ok=True)
        small_path, tok_path = out/f"{p['path_id']}.small.pt", out/f"{p['path_id']}.tok.pt"
        if small_path.exists() and tok_path.exists():
            continue
        small, tok = run_path(lm, head, p, 'cuda')
        rel = []
        for pid, x in zip(small['bnd_id'], small['bnd'][:, 32].float()):
            if pid in refs[p['kind']]:
                ref = refs[p['kind']][pid]
                rel.append(float((x - ref).norm() / ref.norm()))
        small['archive_relative_l2'] = rel
        save(tok, tok_path)
        save(small, small_path)
        print(json.dumps(dict(done=i + 1, of=len(mine), path=p['path_id'][:12], kind=p['kind'], tokens=len(p['sol']),
                              endpoints=len(p['bnd']), max_rel=max(rel, default=None))), flush=True)
    (args.output/f'done-{args.shard}-of-{args.shards}').write_text('ok\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    main(parser.parse_args())
