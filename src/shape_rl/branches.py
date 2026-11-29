"""Sample continuations from a prefix, a sampled response cut at a token position, to estimate its chance of success.
N sampled responses (tries), T completion tokens, C continuations per position. Grade each prefix plus its new
suffix by its first nonempty boxed answer, even when the try reaches the token cap."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

from shape_rl.rewards import _first_box
from shape_rl.stretch_boundaries import fixed_ends, stretch_boundaries


DIAGNOSTIC_POSITION = 512


def point_seed(branch_seed, training_seed, step, row, position):
    # The engine offsets the request seed by the continuation index.
    key = f"sampled-credit/{branch_seed}/{training_seed}/{step}/{row}/{position}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") >> 1


def diagnostic_eligible(ids, grader, cap):
    """Use only the first 512 tokens to test for a stop token or a complete nonempty box.
    Require all 512 tokens and room under the cap for a continuation, regardless of the group's rewards."""
    prefix = ids[:DIAGNOSTIC_POSITION]
    if cap <= DIAGNOSTIC_POSITION or len(prefix) < DIAGNOSTIC_POSITION or any(t in grader.stops for t in prefix):
        return False
    return grader.boundaries([prefix])[0][2] is None


def credit_positions(obs, rule, grid, target, window):
    """Return scored prefix lengths strictly before the first box or response end, and count scans ending in open
    displays."""
    starts = [start for start, _, _ in obs["boxes"]]
    if rule == "fixed":
        return [fixed_ends(start, grid) for start in starts], 0

    tokenizer = obs["first_box_grader"].tokenizer
    positions = []
    open_displays = 0
    for ids, start in zip(obs["completion_ids"], starts, strict=True):
        # A scored prefix must end strictly before the first box or the end of the try.
        prefix = ids[:max(0, start - 1)].tolist()
        cuts = list(stretch_boundaries(prefix, tokenizer, rule, target, window))
        positions.append([cut.end for cut in cuts if cut.kind != "fragment"])
        open_displays += bool(cuts and cuts[-1].in_display)
    return positions, open_displays


def _outcome(ids, score, reason, grader):
    return dict(
        score=score, total_length=len(ids), has_box=_first_box(grader.tokenizer, ids, grader.stops)[2] is not None,
        finish_reason=reason if reason in ("stop", "length") else "unknown"
    )


def _calibration_row(obs, i, first_row, original, cap, restarts, scores, outputs, reward):
    grader = obs["first_box_grader"]
    # The original completion lacks finish metadata. Infer only stops and token-limit finishes.
    if original[-1] in grader.stops:
        reason = "stop"
    elif len(original) == cap:
        reason = "length"
    elif len(original) < cap:
        reason = "unknown"
    else:
        raise ValueError(f"original row {first_row + i} ended without a stop ID at {len(original)} of {cap} tokens")
    score, = grader.grade_ids([original], [obs["answers"][i]])
    return dict(update=obs["step"] + 1, rank=obs["rank"], global_row=first_row + i, prompt_id=obs["prompt_keys"][i],
                trainer_reward=reward, original=_outcome(original, score, reason, grader),
                draws=[_outcome(ids, value, draw.finish_reason, grader)
                       for ids, value, draw in zip(restarts, scores, outputs, strict=True)])


def save_calibration(rows, output_dir, update, rank):
    """Write one JSON line per eligible diagnostic try. original and draws report first-box score, box presence,
    full response length in tokens and finish reason. trainer_reward is the reward used for the original update.
    Group by prompt_id across processes to compare the original and restarted tries at the same prefix."""
    job = os.getenv("SLURM_JOB_ID")
    attempt = (
        f"slurm/{job}/{os.getenv('SLURM_RESTART_COUNT', '0')}" if job
        else f"process/{psutil.Process().create_time()}"
    )
    directory = Path(output_dir) / "calibration"
    directory.mkdir(exist_ok=True)
    path = directory / f"update_{update:05d}_rank_{rank}.jsonl"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            print(json.dumps(dict(row, attempt_id=attempt)), file=stream)
    temporary.replace(path)
    mismatches = [row["global_row"] for row in rows if row["trainer_reward"] != row["original"]["score"]]
    if mismatches:
        print(f"ERROR: SAMPLED CREDIT GRADER MISMATCH on global rows {mismatches}; see {path}",
              file=sys.stderr, flush=True)


def sample_values(obs, first_row, draw_n, positions, draws, seed, diagnostic, rewards_n):
    """Return two success rates from disjoint draws at each scored position, calibration rows, counts and FLOPs.
    Each half maps prefix length to the fraction correct in half the draws for one try. A diagnostic-only prefix
    contributes a calibration row even in a constant-reward group, and never enters either credit map.
    Counts give credit positions, diagnostic positions, diagnostic-only positions, distinct requested positions,
    draws, generated tokens, repeated input tokens and engine seconds, in order. FLOPs charge the prompt,
    prefix and continuation for each draw without a discount for cached prefixes."""
    from vllm import SamplingParams

    generation = obs["generation"]
    grader = obs["first_box_grader"]
    if generation.mode != "colocate" or generation.tensor_parallel_size != 1 or generation.enable_sleep_mode:
        raise ValueError("sampled credit requires one awake colocated vLLM engine per rank")
    prompts = [ids[mask.bool()].tolist() for ids, mask in zip(obs["prompt_ids"], obs["prompt_mask"])]
    completions = [ids[:length].tolist() for ids, length in
                   zip(obs["completion_ids"], obs["completion_lengths"].tolist())]
    decoding = dict(repetition_penalty=generation.repetition_penalty, temperature=generation.temperature,
                    top_p=generation.top_p, top_k=generation.top_k, min_p=generation.min_p or 0.)
    decoding.update(generation.generation_kwargs)
    cap = decoding.pop("max_tokens", generation.max_completion_length)

    credit_points = {(i, t) for i, ends in enumerate(positions) if draw_n[i] for t in ends}
    diagnostic_points = set()
    if diagnostic:
        diagnostic_points = {
            (i, DIAGNOSTIC_POSITION) for i, ids in enumerate(completions)
            if diagnostic_eligible(ids, grader, cap)
        }

    points = sorted(credit_points | diagnostic_points)
    requests = [{"prompt_token_ids": prompts[i] + completions[i][:t]} for i, t in points]
    params = [SamplingParams(**dict(decoding, n=draws, max_tokens=cap - t, logprobs=None, detokenize=False,
                                    seed=point_seed(seed, obs["training_seed"], obs["step"], first_row + i, t)))
              for i, t in points]

    start = time.perf_counter()
    outputs = generation.llm.generate(requests, sampling_params=params, use_tqdm=False) if points else []
    seconds = time.perf_counter() - start

    halves = ([{} for _ in completions], [{} for _ in completions])
    records = []
    lengths, generated, half = [], 0, draws // 2
    for (i, t), result in zip(points, outputs, strict=True):
        outputs_by_index = sorted(result.outputs, key=lambda draw: draw.index)
        suffixes = [draw.token_ids for draw in outputs_by_index]
        if len(suffixes) != draws:
            raise RuntimeError(f"sampled point {(first_row + i, t)} returned {len(suffixes)} draws, expected {draws}")
        ids = [completions[i][:t] + list(suffix) for suffix in suffixes]
        scores = grader.grade_ids(ids, [obs["answers"][i]] * draws)
        if (i, t) in credit_points:
            halves[0][i][t] = sum(scores[:half]) / half
            halves[1][i][t] = sum(scores[half:]) / half
        if (i, t) in diagnostic_points:
            records.append(_calibration_row(obs, i, first_row, completions[i], cap, ids, scores, outputs_by_index,
                                            rewards_n[i]))
        generated += sum(map(len, suffixes))
        lengths.extend(len(prompts[i]) + len(row) for row in ids)
    flops = obs["flop_model"].forward(torch.tensor(lengths))
    counts = (len(credit_points), len(diagnostic_points), len(diagnostic_points - credit_points), len(points),
              len(lengths), generated, sum(lengths) - generated, seconds)
    return halves, records, counts, flops
