"""Write a reader value for each measured prefix of one saved try per problem.

Run on a GPU, or use torchrun to divide complete problems among GPUs. Each process
keeps one problem's cue states in memory. Rank zero publishes the complete table.
G saved tries, D hidden features, Q readout coefficients.
"""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from credit import kernels
from credit.evaluate import cue_states, extraction_device
from credit.reader import peer_values
from shape_rl.rewards import first_answer
from early_credit_measure import _digest
from early_credit_score import identity, selected_records


def _positions(record):
    prompt, response = record["prompt_ids"], record["token_ids"]
    if _digest([prompt, response]) != record["token_hash"]:
        raise ValueError(f"Token hash mismatch for {record['prompt_id']}")
    positions = sorted(point["t"] for point in record["prefixes"])
    if len(set(positions)) != len(positions) or any(t < 0 or t > len(response) for t in positions):
        raise ValueError(f"Invalid measured positions for {record['prompt_id']}")
    return positions


def _values(record, positions, tokenizer, encoder, stats, saved):
    query = record["try_index"]
    grades = record["saved_try_outcomes"]
    siblings = record["sibling_token_ids"]
    peer_ids = {str(i) for i in range(8)} - {str(query)}
    if len(grades) != 8 or len(peer_ids) != 7 or set(siblings) != peer_ids:
        raise ValueError(f"Expected the seven siblings of try {query} for {record['prompt_id']}")
    mode = "off" if saved is None else "cue"

    def read(tokens, offsets):
        states = cue_states(encoder, record["prompt_ids"], tokens, offsets, (mode,))
        return {t: state_D for t, (state_D,) in zip(offsets, states)}

    points = [{} for _ in grades]
    refs = [None] * len(grades)
    answers = [None] * len(grades)
    for index, tokens in siblings.items():
        i = int(index)
        start, _, answers[i] = first_answer(tokenizer, tokens, record["stops"])
        if answers[i] is not None:
            refs[i] = read(tokens, [start])[start]
            points[i] = read(tokens, [t for t in positions if t < start])

    prompt_peers = [peer for peer in points if 0 in peer]
    points[query] = read(record["token_ids"], positions)
    if prompt_peers:
        # Every eligible peer shares the bare prompt. One copy gives its exact mean.
        prompt_peers[0][0] = points[query][0]
        for peer in prompt_peers[1:]:
            del peer[0]

    params_Q = np.asarray(stats["params"]) if saved is None else saved["readout"].numpy()
    handle = None if saved is None else saved.get("handle")
    return peer_values(points, refs, answers, grades, query, stats, params_Q, stats["unm_grade"], handle)


def problem_values(record, tokenizer, encoder, stats, saved=None):
    """Use exact same-position interior peer prefixes and first-box references. Keep unsupported rows as NaN."""
    positions = _positions(record)
    values = _values(record, positions, tokenizer, encoder, stats, saved) if positions else {}
    return [(*identity(record, t), values.get(t, np.nan)) for t in positions]


def _publish(output, rows, metadata):
    table = pd.DataFrame(rows, columns=["prompt_id", "try_index", "token_hash", "t", "value"])
    table.attrs.update(metadata)
    table.sort_values(["prompt_id", "t"], inplace=True)
    with NamedTemporaryFile(dir=output.parent) as temporary:
        table.to_parquet(temporary.name, index=False)
        # Link the completed file while the temporary name is still owned by the context manager.
        output.hardlink_to(temporary.name)


@torch.no_grad()
def run(dataset, readout, output, checkpoint=None):
    """Extract cue states in bfloat16 and apply the matching CPU readout on each rank."""
    if output.suffix != ".parquet":
        raise ValueError("Reader table requires a .parquet path")
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((dataset / "manifest.json").read_text())
    device, rank, world = extraction_device()
    from credit.encoder import extraction_encoder
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(manifest["model"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint else None
    encoder = extraction_encoder(saved, device, model_path=manifest["model"], tokenizer=tokenizer)
    stats = torch.load(readout, map_location="cpu", weights_only=False)
    for key in ("xmu", "xsd", "amu", "asd"):
        stats[key] = np.asarray(stats[key], np.float32)

    rows = []
    for record in selected_records(dataset, manifest, rank, world):
        rows.extend(problem_values(record, tokenizer, encoder, stats, saved))
    kernels.verify()
    if world > 1:
        shards = [None] * world if rank == 0 else None
        dist.gather_object(rows, shards, dst=0)
        if rank == 0:
            rows = [row for shard in shards for row in shard]
        dist.destroy_process_group()
    if rank == 0:
        _publish(output, rows, dict(model=manifest["model"], precision="bfloat16", kernels=kernels.fingerprint(),
                                    checkpoint=str(checkpoint.resolve()) if checkpoint else None,
                                    readout=str(readout.resolve()), dataset=str(dataset.resolve())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("readout", type=Path, help="Training statistics and adapter-off coefficients (readout0.pt)")
    parser.add_argument("output", type=Path, help="New Parquet table")
    parser.add_argument("--checkpoint", type=Path, help="Cue adapter and readout. Omit for the released model.")
    run(**vars(parser.parse_args()))
