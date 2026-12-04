from shape_rl import paths


def test_exp_name_from_gitinfo(tmp_path, monkeypatch):
    (tmp_path / ".gitinfo").write_text("geo-adv abc123\n")
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    assert paths.exp_name() == "geo-adv"


def test_run_registry_requires_the_requested_pair_and_purpose(tmp_path):
    import pytest

    path = tmp_path / 'runs.tsv'
    path.write_text('experiment\tablation\trecorded_at\tpurpose\n'
                    'credit\tmatched\t2026-12-04 12:00\tmeasure local credit\n'
                    'other\tblank\t2026-12-04 12:00\t\n')
    paths.check_logged(path, 'credit', 'matched')
    for exp, arm in [('other', 'matched'), ('credit', 'blank'), ('other', 'blank')]:
        with pytest.raises(RuntimeError):
            paths.check_logged(path, exp, arm)
