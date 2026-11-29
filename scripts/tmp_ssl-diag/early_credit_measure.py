"""Measure capped first-box success at saved prefixes of one seeded try.

Token offsets are exclusive completion-token lengths. Each draw samples from
prompt + completion[:t], with cap - t tokens left. Success means that the first
nonempty boxed answer anywhere in prefix + suffix matches the gold answer.
A length-capped draw without such an answer has outcome zero. Draw indices
[0, C/2) and [C/2, C) define fixed, disjoint continuation halves.
The selected token IDs and every sibling try are stored once per problem so
reader reference banks can be rebuilt after source shards are removed. Sibling
keys are decimal try indices. Only the selected try receives measurements.
The token hash is SHA-256 of compact JSON [prompt_ids, selected_token_ids].
"""
import fcntl
import gzip
import hashlib
import json
import random
import re
import time
from bisect import bisect_left
from contextlib import ExitStack

from shape_rl.rewards import _first_box, first_answer, first_grade
from shape_rl.stretch_boundaries import stretch_boundaries, validate_rule


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _answer_positions(tokenizer, tokens, stops):
    box_start, box_end, argument = first_answer(tokenizer, tokens, stops)
    if argument is None:
        return dict(first_box_start=None, first_box_end=None, first_written_start=None,
                    answer_paragraph_start=None, box_paragraph_start=None, own_first_box=None)
    _, text, box = _first_box(tokenizer, tokens, stops)
    pattern = r"(?<![0-9A-Za-z.])" + re.escape(argument) + r"(?![0-9A-Za-z])"
    written = re.compile(pattern).search(text, 0, box[0])
    onset = written.start() if written else box[0]

    def paragraph_start(char):
        breaks = re.finditer(r"\n(?:[ \t]*\r?\n)+", text[:char])
        return max((match.end() for match in breaks), default=0)

    def before(char):
        prefix = text[:char + 1]
        end = bisect_left(range(len(tokens) + 1), True, key=lambda n:
                         tokenizer.decode(tokens[:n], clean_up_tokenization_spaces=False).startswith(prefix)) - 1
        while end > 0 and not text[:char].startswith(
                tokenizer.decode(tokens[:end], clean_up_tokenization_spaces=False)):
            end -= 1
        return max(0, end)

    return dict(first_box_start=box_start, first_box_end=box_end,
                first_written_start=before(onset), answer_paragraph_start=before(paragraph_start(onset)),
                box_paragraph_start=before(paragraph_start(box[0])),
                own_first_box=argument)


def plan(row, tokenizer, stops, config):
    """Select without outcomes and retain every complete pre-box boundary.

    The line control starts at each main stretch's start. Its first admissible
    line end is obtained from a full-try scan, which preserves display state.
    Unboxed tries retain all complete boundaries and explicit missing anchors.
    """
    validate_rule(config["rule"], config["target"], config["window"])
    if config["draws"] < 2 or config["draws"] % 2:
        raise ValueError("draws must be positive and divisible into two equal halves")
    index = config.get("try_index")
    if index is None:
        index = random.Random(f"{config['try_seed']}/{row['prompt_id']}").randrange(len(row["sample_ids"]))
    if not 0 <= index < len(row["sample_ids"]):
        raise ValueError("try_index must name an existing try")
    tokens = [int(t) for t in row["sample_ids"][index]]
    prompt = [int(t) for t in row["prompt_ids"]]
    positions = _answer_positions(tokenizer, tokens, stops)
    content = tokens[:-1] if tokens and tokens[-1] in stops else tokens
    limit = positions["first_box_start"]
    limit = len(content) + 1 if limit is None else limit
    if len(content) > config["cap"]:
        raise ValueError("selected try exceeds configured completion cap")
    boundaries = list(stretch_boundaries(content, tokenizer, config["rule"],
                                        config["target"], config["window"]))
    lines = []
    if config["control"]:
        lines = [b.end for b in stretch_boundaries(content, tokenizer, "line", 1, 0)
                 if b.kind != "fragment" and b.end <= limit and b.end < config["cap"]]
    prefixes = {0: "empty"} if config["include_empty"] else {}
    stretches = []
    start = 0
    for boundary in boundaries:
        end = boundary.end
        if boundary.kind == "fragment" or end > limit or end >= config["cap"]:
            continue
        prefixes[end] = boundary.kind
        line_index = bisect_left(lines, start + config["target"])
        line_end = lines[line_index] if line_index < len(lines) else None
        if line_end is not None:
            prefixes.setdefault(line_end, "line_control")
        stretches.append(dict(start=start, end=end, kind=boundary.kind, line_end=line_end))
        start = end

    for stretch in stretches:
        stretch["measured"] = stretch["start"] in prefixes
        stretch["line_measured"] = stretch["start"] in prefixes and stretch["line_end"] is not None

    token_hash = _digest([prompt, tokens])
    siblings = {str(i): [int(token) for token in sample]
                for i, sample in enumerate(row["sample_ids"]) if i != index}
    return dict(schema_version=2, prompt_id=str(row["prompt_id"]), try_index=index,
                token_hash=token_hash, source_file=str(row["source_file"]),
                prompt_ids=prompt, token_ids=tokens, sibling_token_ids=siblings,
                gold=str(row["answer"]), try_length=len(tokens),
                own_outcome=int(first_grade(row["answer"], positions["own_first_box"])),
                own_finish_reason="stop" if tokens and tokens[-1] in stops else "length_or_missing_stop",
                **positions, config=dict(config), stops=sorted(stops),
                tokenizer=str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__)),
                prefixes=[dict(t=t, kind=kind, draws=[]) for t, kind in sorted(prefixes.items())],
                stretches=stretches, complete=False)


class _Problem:
    """Hold all unpublished draws for a single locked problem in memory."""

    def __init__(self, row, tokenizer, stops, config, records_dir, lock_scope):
        record = plan(row, tokenizer, stops, config)
        record["identity"] = _digest(record)
        pid = record["prompt_id"]
        self._path = records_dir / pid[:2] / f"{pid}.json.gz"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock = lock_scope.enter_context(self._path.with_suffix(".gz.lock").open("ab"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        if self._path.exists():
            with gzip.open(self._path, "rt", encoding="utf-8") as stream:
                previous = json.load(stream)
            if previous["identity"] != record["identity"]:
                raise ValueError(f"incompatible resume record at {self._path}")
            if previous["complete"]:
                record = previous
        if not record["complete"]:
            # One byte per admission survives a killed worker. The lock serializes appenders.
            lock.write(b"+")
            lock.flush()
            print(json.dumps(dict(prompt_id=pid, attempt=lock.tell())), flush=True)

        self._record = record
        self._tokenizer = tokenizer
        self._stops = stops
        self._prefixes = {point["t"]: point for point in record["prefixes"]}
        self._pending = {}

    def start(self, engine, publish):
        """Return a ready record immediately, or submit draws and wait for collection."""
        record = self._record
        if record["complete"]:
            return record
        selected = record["try_index"]
        outcomes = [record["own_outcome"]] * (1 + len(record["sibling_token_ids"]))
        for index, tokens in record["sibling_token_ids"].items():
            box = _first_box(self._tokenizer, tokens, self._stops)[2]
            outcomes[int(index)] = int(first_grade(record["gold"], box and box[2]))
        record["saved_try_outcomes"] = outcomes

        cfg = record["config"]
        for offset in self._prefixes:
            tokens = record["prompt_ids"] + record["token_ids"][:offset]
            for index in range(cfg["draws"]):
                identity = [cfg["seed"], record["prompt_id"], selected, record["token_hash"], offset, index]
                seed = int(_digest(identity)[:16], 16) % (2**63)
                self._pending[offset, index] = seed
                engine.add((record["prompt_id"], offset, index), tokens, seed,
                           cfg["cap"] - offset, cfg["temperature"])
        if not self._pending:
            return self.publish(publish)

    def collect(self, offset, index, suffix, reason):
        if reason not in {"stop", "length"}:
            raise RuntimeError(f"continuation ended with unsupported finish reason {reason!r}")
        record = self._record
        seed = self._pending.pop((offset, index))
        completion = record["token_ids"][:offset] + list(suffix)
        box = _first_box(self._tokenizer, completion, self._stops)[2]
        argument = box and box[2]
        self._prefixes[offset]["draws"].append(dict(
            index=index, half=int(index >= record["config"]["draws"] // 2),
            seed=seed, outcome=int(first_grade(record["gold"], argument)),
            length=len(suffix), finish_reason=reason, first_box=argument))
        return not self._pending

    def publish(self, publish):
        for prefix in self._prefixes.values():
            prefix["draws"].sort(key=lambda draw: draw["index"])
        self._record["complete"] = True
        temporary = self._path.with_name(self._path.name + ".part")
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump(self._record, stream, separators=(",", ":"), allow_nan=False)
        publish(temporary, self._path)
        return self._record


def measure(rows, *, tokenizer, stops, engine, config, records_dir, publish, problems_in_flight):
    """Fill free problem slots between engine steps. Only complete records survive a restart."""
    if problems_in_flight < 1:
        raise ValueError("problems_in_flight must be positive")
    rows = iter(rows)
    active = {}
    with ExitStack() as locks:
        # Each slot owns one reusable lock scope, also released on interruption.
        free = [locks.enter_context(ExitStack()) for _ in range(problems_in_flight)]
        while True:
            while free and (row := next(rows, None)) is not None:
                slot = free[-1]
                problem = _Problem(row, tokenizer, stops, config, records_dir, slot)
                ready = problem.start(engine, publish)
                if ready is None:
                    active[row["prompt_id"]] = problem, free.pop()
                    continue
                slot.close()
                yield ready

            if not active:
                return
            for (pid, offset, index), suffix, reason in engine.step():
                problem, slot = active[pid]
                if not problem.collect(offset, index, suffix, reason):
                    continue
                ready = problem.publish(publish)
                del active[pid]
                slot.close()
                free.append(slot)
                yield ready


class ContinuationEngine:
    """A shared one-GPU corpus engine. Every request owns its sampling seed."""

    def __init__(self, generation_config, stops):
        self._config = generation_config
        self._stops = stops
        self._engine = None
        self._keys = {}
        self._submitted = self._finished = self._tokens = 0
        self._started = self._next_sample = time.monotonic()

    def add(self, key, prompt_ids, seed, max_tokens, temperature):
        from shape_rl.rollout import Engine
        from vllm import SamplingParams, TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        if self._engine is None:
            self._engine = Engine(self._config, self._stops)
        request_id = f"early-credit-{next(self._engine.ids)}"
        params = SamplingParams(
            n=1, seed=seed, temperature=temperature, top_p=1.0,
            max_tokens=max_tokens, stop_token_ids=self._engine.stops,
            detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)
        self._engine.llm.llm_engine.add_request(request_id, TokensPrompt(prompt_token_ids=prompt_ids), params)
        self._keys[request_id] = key
        self._submitted += 1

    def step(self):
        backend = self._engine.llm.llm_engine
        if not backend.has_unfinished_requests():
            raise RuntimeError(f"engine stopped with {len(self._keys)} unfinished draws")
        now = time.monotonic()
        if now >= self._next_sample:
            print(json.dumps(dict(seconds=now - self._started,
                                  unfinished_sequences=backend.get_num_unfinished_requests())), flush=True)
            if backend.log_stats:
                backend.do_log_stats()
            self._next_sample = now + 30
        for output in backend.step():
            if output.finished:
                completion = output.outputs[0]
                self._finished += 1
                self._tokens += len(completion.token_ids)
                yield self._keys.pop(output.request_id), list(completion.token_ids), completion.finish_reason

    def report(self):
        seconds = time.monotonic() - self._started
        return dict(submitted_requests=self._submitted, finished_requests=self._finished,
                    generated_tokens=self._tokens, elapsed_seconds=seconds,
                    generated_tokens_per_second=self._tokens / seconds)
