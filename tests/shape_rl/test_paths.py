from shape_rl import paths


def test_exp_name_from_gitinfo(tmp_path, monkeypatch):
    (tmp_path / ".gitinfo").write_text("geo-adv abc123\n")
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    assert paths.exp_name() == "geo-adv"
