import datasets
import pytest
from hydra.utils import instantiate

from shape_rl import data

RAW = {
    "openai/gsm8k": {"question": ["1+1?", "2+2?"], "answer": ["so #### 2", "so #### 4"]},
    "DigitalLearningGmbH/MATH-lighteval": {"problem": ["x?"], "solution": ["thus $\\boxed{\\frac{1}{2}}$."]},
}


@pytest.fixture(autouse=True)
def fake_hub(monkeypatch):
    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, **k: datasets.Dataset.from_dict(RAW[path]))


@pytest.mark.parametrize("name,answer", [("gsm8k", "2"), ("math", "\\frac{1}{2}")])
def test_loader_schema(cfg_factory, name, answer):
    ds = instantiate(cfg_factory(overrides=[f"data/train=[{name}]"]).data.train[name])
    assert set(ds.column_names) == {"prompt", "answer", "suite"}
    row = ds[0]
    assert row["prompt"][-1]["role"] == "user"
    assert row["answer"] == answer and row["suite"] == "math"


def test_load_train_gates(cfg_factory):
    assert len(data.load_train(cfg_factory(overrides=["data/train=[gsm8k,math]"]).data.train)) == 3
    assert len(data.load_train(cfg_factory(overrides=["data/train=[gsm8k]"]).data.train)) == 2


CIRCLE_PROBLEM = (
    "In the complex plane, the graph of $|z - 3| = 2|z + 3|$ intersects the graph of $|z| = k$ "
    "in exactly one point.  Find all possible values of $k.$\n\n"
    "Enter all possible values, separated by commas."
)


def test_math_source_erratum_preserves_both_terminal_radii(monkeypatch):
    monkeypatch.setitem(RAW, "DigitalLearningGmbH/MATH-lighteval", {
        "problem": [CIRCLE_PROBLEM, "Different problem", "Missing answer"],
        "solution": [r"The circles with radius $\boxed{1}$ and $\boxed{9}$ are tangent.",
                     r"Intermediate $\boxed{1}$, final $\boxed{9}$.", "No box"],
    })
    rows = data.math()
    assert rows[0]["answer"] == "1,9"
    assert rows[1]["answer"] == "9"
    assert len(rows) == 2
    key = data.prompt_id(data._chat(CIRCLE_PROBLEM))
    assert data.correct_reference_answer(key, "1,9") == "1,9"


def test_cached_pool_uses_same_reference_erratum(monkeypatch, tmp_path):
    import pandas as pd

    pool = pd.DataFrame({"text": [CIRCLE_PROBLEM, "Unrelated"], "answer": ["9", "9"],
                         "prompt_id": ["40cfc2dc6301ac06", "other"], "group": [3997, 1]})
    monkeypatch.setattr(pd, "read_parquet", lambda path: pool)
    monkeypatch.setattr(data, "answer_diverse_candidates", lambda cache, split, pool: pool)
    monkeypatch.setattr(data.ReaderExclusions, "split", lambda self, pool, candidates, split: (candidates, {}))
    reader = object.__new__(data.ReaderExclusions)
    assert list(reader.dataset(tmp_path, "train")["answer"]) == ["1,9", "9"]
