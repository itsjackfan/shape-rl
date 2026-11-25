"""Two reference rows for the corrected efficiency reading of the 'where' chart (descriptive; added 2026-11-12 after the run).
(1) random0..2: the same selection rule with random scores. It shows what a selection of 25% of the tokens costs by itself.
(2) mix_<name>: half of the credit spread evenly (GRPO), half on the selection: the soft form that published methods use.
Runs where_extra.py's code first (same selections). Usage: python where_extra2.py D WHERE_OUT SURPRISE_OUT
"""
from pathlib import Path

import numpy as np

exec(compile((Path(__file__).parent / "where_extra.py").read_text().split('(OUT / "where_extra.json")')[0], "where_extra.py (selections)", "exec"))
r2 = np.random.default_rng(1)
for s in range(3):
    sel[f"random{s}"] = select(r2.random((N, 17)))  # noqa: F821
norm = lambda f: np.where(f.sum(1, keepdims=True) > 0, f / np.maximum(f.sum(1, keepdims=True), 1e-12), 1 / 17)  # noqa: E731
path = lambda w: (LOO[:, None] + (Y - LOO)[:, None] * np.cumsum(w, 1))[:, :16][have]  # noqa: E731,F821
for name in ("random0", "random1", "random2"):
    np.savez(OUT / f"locfix_{name}.npz", trace_id=tids[have], t=TS[have], V=path(norm(sel[name])))  # noqa: F821
for name in ("surp", "ent", "set_contrast", "band_contrast", "lex_contrast", "last", "oracleB", "random0"):
    np.savez(OUT / f"locfix_mix_{name}.npz", trace_id=tids[have], t=TS[have], V=path(0.5 / 17 + 0.5 * norm(sel[name])))  # noqa: F821
print("[where extra2] wrote 3 random and 8 mixed locators; mean segments touched by random0:", float((sel["random0"] > 0).sum(1).mean()), flush=True)
