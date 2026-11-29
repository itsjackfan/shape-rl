"""Test how token and paragraph boundaries determine which spans precede a written answer and how much sampling costs.
Each span connects two positions in the same sampled response.
"""
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from stretch_boundaries_report import survey


def test_finished_shard_report_uses_content_tokens_and_prices_the_open_plan():
    vocab = {"x": 0, "ĊĊ": 1, r"\boxed{2}": 2, "<stop>": 3}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    ids = ([0]*1023 + [1])*6 + [2, 3]
    sink = pa.BufferOutputStream()
    pq.write_table(pa.table({"prompt_id": ["p"], "sample_ids": [[ids]]}), sink)
    report = survey([sink.getvalue()], tok, {3}, 0, {"p"})

    row = report["rules"]["paragraph-1024-256"]
    assert row["final_fragment_tokens"]["max"] == 1
    assert row["early"]["early_ends_per_measured_problem"]["mean"] == 3
    matched = report["three_way"]["paragraph-1024-256"]
    assert matched["sampling"]["distinct_endpoints_total"] == 4
    assert matched["endpoints_saved_by_sharing"] == 8
    assert matched["matched_stretches"][0]["arms"]["paragraph"][-1] == (2048, 3072)
