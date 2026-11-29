"""Test continuation sampling from prefixes, which are sampled responses cut at a token position.
A fake engine supplies known endings and can interrupt a batch before all problems finish.
"""
import pytest

from early_credit_measure import measure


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
