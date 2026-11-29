"""Test continuation sampling from prefixes, which are sampled responses cut at a token position.
A fake engine supplies known endings and can interrupt a batch before all problems finish.
"""
import gzip
import json
import itertools
import sys
from types import SimpleNamespace

import pytest

from early_credit_measure import ContinuationEngine, measure, plan


class CharacterTokenizer:
    name_or_path = "unit-character-tokenizer"

    def decode(self, tokens, **kwargs):
        return "".join(chr(token) for token in tokens if token)


class FakeEngine:
    def __init__(self, fail_after=None, outputs=None):
        self.requests = []
        self.pending = []
        self.finished = 0
        self.fail_after = fail_after
        self.outputs = outputs

    def add(self, key, prompt_ids, seed, max_tokens, temperature):
        self.requests.append(dict(key=key, prompt_ids=prompt_ids, seed=seed,
                                  max_tokens=max_tokens, temperature=temperature))
        self.pending.append(key)

    def step(self):
        if self.finished == self.fail_after:
            raise RuntimeError("interrupted")
        self.finished += 1
        key = self.pending.pop()  # Completing requests in reverse order lets a later problem finish first.
        text, reason = self.outputs[key[2]] if self.outputs else (r"\boxed{2}", "stop")
        return [(key, list(map(ord, text)), reason)]

    def report(self):
        return dict(submitted_requests=len(self.requests), finished_requests=self.finished)


def one(source, *, root, config, engine):
    records = measure([source], tokenizer=CharacterTokenizer(), stops={0},
                      engine=engine, config=config, records_dir=root,
                      publish=lambda temp, path: temp.replace(path), problems_in_flight=1)
    record, = records
    return record


@pytest.fixture
def config():
    return dict(seed=17, try_seed=0, try_index=None, rule="paragraph", target=4,
                window=2, include_empty=True, control=True, draws=4, cap=100,
                temperature=1.0)


def row(text="aa\n\nbb\n\ncc\n\n\\boxed{2}\n\ndd\n\n"):
    return dict(prompt_id="problem-a", prompt_ids=[99], sample_ids=[list(map(ord, text))],
                answer="2", source_file="fixture.parquet")


def test_boundaries_stop_at_box_and_control_uses_common_starts(config):
    config.update(target=3, window=4)
    record = plan(row("ab\ncd\n\nef\ngh\n\n\\boxed{2}\n\nij\n\n"), CharacterTokenizer(), {0}, config)
    assert record["first_box_start"] == 14
    assert [(s["start"], s["end"], s["line_end"]) for s in record["stretches"]] == [
        (0, 7, 3), (7, 14, 10)]
    assert [p["t"] for p in record["prefixes"]] == [0, 3, 7, 10, 14]
    assert record["first_written_start"] == 14
    assert record["answer_paragraph_start"] == 14


def test_line_control_preserves_display_state(config):
    config.update(rule="fixed", target=3, window=0)
    record = plan(row("$$x\ny\nz$$\n\na\n\n\\boxed{2}"), CharacterTokenizer(), {0}, config)
    assert record["stretches"][0]["line_end"] == 10
    assert record["stretches"][1]["line_end"] == 10


def test_try_selection_ignores_outcomes_and_supports_explicit_index(config):
    source = row()
    source["sample_ids"] *= 8
    source["sample_ids"][3] = list(map(ord, "x\n\n\\boxed{3}"))
    first = plan(source, CharacterTokenizer(), {0}, config)
    changed = dict(source, answer="3", sample_rewards=[1] * 8, pass_rate=1)
    second = plan(changed, CharacterTokenizer(), {0}, config)
    assert first["try_index"] == second["try_index"]
    assert first["token_ids"] == second["token_ids"]
    config["try_index"] = 3
    chosen = plan(changed, CharacterTokenizer(), {0}, config)
    assert chosen["try_index"] == 3
    assert chosen["own_outcome"] == 1
    reconstructed = [chosen["token_ids"] if i == 3 else chosen["sibling_token_ids"][str(i)]
                     for i in range(8)]
    assert reconstructed == source["sample_ids"]


def test_rolling_pool_and_interruption_preserve_only_complete_problems(tmp_path, config, capsys):
    config.update(control=False, target=100, temperature=0.7)
    sources = [dict(row(), prompt_id=pid) for pid in ("aa", "bb", "cc")]
    args = dict(tokenizer=CharacterTokenizer(), stops={0}, config=config,
                records_dir=tmp_path, publish=lambda temp, path: temp.replace(path))
    interrupted = FakeEngine(fail_after=5, outputs=[(r"\boxed{3}", "stop")] * 4)
    pool = measure(sources, engine=interrupted, problems_in_flight=2, **args)
    assert next(pool)["prompt_id"] == "bb"
    assert (tmp_path / "bb/bb.json.gz").is_file()
    assert {r["key"][0] for r in interrupted.requests} == {"aa", "bb"}
    with pytest.raises(RuntimeError, match="interrupted"):
        next(pool)
    assert {r["key"][0] for r in interrupted.requests} == {"aa", "bb", "cc"}
    assert not (tmp_path / "aa/aa.json.gz").exists()
    assert not (tmp_path / "cc/cc.json.gz").exists()

    continued = FakeEngine()
    records = list(measure(sources, engine=continued, problems_in_flight=1, **args))

    admissions = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    for pid, expected in (("aa", [1, 2]), ("bb", [1]), ("cc", [1, 2])):
        assert [a["attempt"] for a in admissions if a["prompt_id"] == pid] == expected
    original = {r["key"]: r["seed"] for r in interrupted.requests if r["key"][0] != "bb"}
    assert {r["key"]: r["seed"] for r in continued.requests} == original
    for record in records:
        draws = record["prefixes"][0]["draws"]
        assert [d["index"] for d in draws] == [0, 1, 2, 3]
        assert [d["half"] for d in draws] == [0, 0, 1, 1]
        assert [d["outcome"] for d in draws] == [int(record["prompt_id"] != "bb")] * 4


def test_compatible_incomplete_record_discards_all_old_draws(tmp_path, config):
    config.update(target=100)
    src = row()
    record = one(src, root=tmp_path, config=config, engine=FakeEngine())
    record["complete"] = False
    record["prefixes"][0]["draws"] = record["prefixes"][0]["draws"][:1]
    path = tmp_path / "pr/problem-a.json.gz"
    with gzip.open(path, "wt") as stream:
        json.dump(record, stream)
    replacement = FakeEngine(outputs=[(r"\boxed{3}", "stop")] * 4)
    result = one(src, root=tmp_path, config=config, engine=replacement)
    assert [d["outcome"] for d in result["prefixes"][0]["draws"]] == [0, 0, 0, 0]


def test_first_box_grade_and_cap_outcomes(tmp_path, config):
    config.update(target=100, control=False)
    engine = FakeEngine(outputs=[(r"\boxed{2} \boxed{3}", "length"),
                                 (r"\boxed{3} \boxed{2}", "stop"),
                                 ("unfinished", "length"), ("no answer", "stop")])
    record = one(row(), root=tmp_path, engine=engine, config=config)

    draws = record["prefixes"][0]["draws"]
    assert [d["outcome"] for d in draws] == [1, 0, 0, 0]
    assert [d["first_box"] for d in draws] == ["2", "3", None, None]
    assert [d["finish_reason"] for d in draws] == ["length", "stop", "length", "stop"]
    assert draws[2]["length"] == 10
    assert record["own_outcome"] == 1


def test_grading_joins_prefix_and_suffix_before_finding_box(tmp_path, config):
    config.update(rule="fixed", target=5, control=False)
    source = row("a\\box nope\n\n\\boxed{2}")
    engine = FakeEngine(outputs=[("ed{2}", "stop")] * 4)
    record = one(source, root=tmp_path, engine=engine, config=config)
    for request in engine.requests:
        _, offset, _ = request["key"]
        assert request["prompt_ids"] == source["prompt_ids"] + source["sample_ids"][0][:offset]
        assert request["max_tokens"] == 100 - offset
        assert request["temperature"] == config["temperature"]
    draws = {prefix["t"]: prefix["draws"] for prefix in record["prefixes"]}
    assert [draw["outcome"] for draw in draws[0]] == [0, 0, 0, 0]
    assert [draw["outcome"] for draw in draws[5]] == [1, 1, 1, 1]
    assert [draw["first_box"] for draw in draws[5]] == ["2", "2", "2", "2"]


def test_written_answer_anchor_precedes_later_box(config):
    record = plan(row("aa\n\n2 is the answer.\n\n\\boxed{2}"), CharacterTokenizer(), {0}, config)
    assert record["first_written_start"] == 4
    assert record["answer_paragraph_start"] == 4
    assert record["first_box_start"] == 22


def test_no_box_keeps_population_and_avoids_zero_token_requests(config):
    config.update(rule="fixed", target=4, cap=8, control=False)
    record = plan(row("abcdefgh"), CharacterTokenizer(), {0}, config)
    assert record["first_box_start"] is None
    assert record["own_outcome"] == 0
    assert [p["t"] for p in record["prefixes"]] == [0, 4]
    assert record["stretches"] == [dict(start=0, end=4, kind="fixed", line_end=None,
                                        measured=True, line_measured=False)]


def test_missing_empty_prefix_preserves_unmeasured_geometry(config):
    config["include_empty"] = False
    record = plan(row(), CharacterTokenizer(), {0}, config)
    assert [p["t"] for p in record["prefixes"]] == [4, 8, 12]
    assert [s["measured"] for s in record["stretches"]] == [False, True, True]


def test_cancelled_draw_does_not_become_failure(tmp_path, config):
    config.update(target=100, control=False)
    with pytest.raises(RuntimeError, match="unsupported finish reason"):
        one(row(), root=tmp_path, config=config,
            engine=FakeEngine(outputs=[("", "abort")] * 4))
    assert not (tmp_path / "pr/problem-a.json.gz").exists()


@pytest.mark.parametrize("change", ["gold", "tokens", "settings"])
def test_resume_rejects_changed_input(tmp_path, config, change):
    source = row()
    arguments = dict(root=tmp_path, config=config)
    one(source, engine=FakeEngine(), **arguments)
    if change == "gold":
        source["answer"] = "9"
    elif change == "tokens":
        source["sample_ids"][0][0] = ord("z")
    else:
        config["temperature"] = 0.7
    with pytest.raises(ValueError, match="incompatible resume"):
        one(source, engine=FakeEngine(), **arguments)


def test_answer_offsets_for_multi_character_tokens(config):
    pieces = ["abc", "\n\nStep ", "1", " follows.\n\n", "Thus \\", "boxed{1}"]
    class Pieces:
        def decode(self, tokens, **kwargs):
            return "".join(pieces[i] for i in tokens)

    source = dict(row(), sample_ids=[list(range(len(pieces)))])
    record = plan(source, Pieces(), set(), config)
    assert record["first_written_start"] == 2
    assert record["answer_paragraph_start"] == 1
    assert record["first_box_start"] == 4
    assert record["box_paragraph_start"] == 4
    assert record["first_box_end"] == 6


def test_saved_outcomes_use_each_original_first_box(tmp_path, config):
    samples = [r"\boxed{3} \boxed{2}", "unfinished", r"\boxed{2} \boxed{3}"]
    source = dict(row(), sample_ids=[list(map(ord, text)) for text in samples])
    config.update(try_index=2, target=100)
    record = one(source, root=tmp_path, config=config, engine=FakeEngine())
    assert record["saved_try_outcomes"] == [0, 0, 1]
    assert record["own_outcome"] == 1


def test_backend_receives_seeded_corpus_sampling_parameters(monkeypatch, capsys):
    from shape_rl import rollout

    requests = []
    backend = SimpleNamespace(add_request=lambda *args: requests.append(args),
                              get_num_unfinished_requests=lambda: 1, has_unfinished_requests=lambda: True,
                              log_stats=False)
    corpus = SimpleNamespace(llm=SimpleNamespace(llm_engine=backend), ids=itertools.count(), stops=[3, 7])
    monkeypatch.setattr(rollout, "Engine", lambda cfg, stops: corpus)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict, TokensPrompt=dict))
    kind = SimpleNamespace(FINAL_ONLY="final")
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=kind))

    engine = ContinuationEngine({}, {3, 7})
    engine.add(("aa", 15, 2), [4, 8], 1234, 61, 0.75)
    (_, prompt, params), = requests
    assert prompt == {"prompt_token_ids": [4, 8]}
    assert params == dict(n=1, seed=1234, temperature=0.75, top_p=1.0, max_tokens=61,
                          stop_token_ids=[3, 7], detokenize=False, output_kind="final")
    suffix = SimpleNamespace(token_ids=[1, 2, 3], finish_reason="length")
    backend.step = lambda: [SimpleNamespace(request_id=requests[0][0], finished=True, outputs=[suffix])]
    assert list(engine.step()) == [(("aa", 15, 2), [1, 2, 3], "length")]
    assert json.loads(capsys.readouterr().out)["unfinished_sequences"] == 1
    report = engine.report()
    assert report["submitted_requests"] == report["finished_requests"] == 1
    assert report["generated_tokens"] == 3
    assert report["generated_tokens_per_second"] * report["elapsed_seconds"] == pytest.approx(3)
