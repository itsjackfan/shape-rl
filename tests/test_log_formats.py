import pytest

from shape_rl import paths

LOG = """## ssl-1
- 2026-11-17 17:07 `ssl-1`: the experiment
    - 2026-11-18 09:17 `s0-data`: indented, backticks
- 2026-11-18 09:17 EST — s0-belief: the original form
- 2026-11-18 09:17 s0-smoke-2: a longer name that contains another
"""


def test_check_logged_accepts_both_forms(tmp_path):
    log = tmp_path / "EXPERIMENT_LOG.md"
    log.write_text(LOG)
    for abl in ("ssl-1", "s0-data", "s0-belief", "s0-smoke-2"):
        paths.check_logged(log, "ssl-1", abl)
    for abl in ("s0", "s0-smoke", "data"):  # a name must match whole
        with pytest.raises(RuntimeError):
            paths.check_logged(log, "ssl-1", abl)
