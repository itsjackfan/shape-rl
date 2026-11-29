"""Test how training assigns credit, the change in predicted chance of success across a span of response tokens.
The reader forecasts answers from hidden states and other responses to the same problem.

G sampled responses (tries), T loss tokens, D reader features."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from credit.data import A_ROOT
from credit.reader import peer_values, unmatched_grades
from shape_rl.advantage import ConservedStep, group_relative
from shape_rl.rewards import FirstBoxCorrectness


@pytest.mark.parametrize("pieces,expected,keep", [
    (["text ", r"\bo", "xed{", "3}", " tail ", r"\boxed{4}"], 1, 4),
    (["text ", r"\boxed{3"], 0, 2),
    ([r"\boxed{}", " text"], 0, 2),
    ([r"\boxed{}", " then ", r"\boxed{", "3}", " tail"], 1, 4),
])
def test_first_answer_loss(monkeypatch, pieces, expected, keep):
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "".join(pieces[i] for i in ids)

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: Tokenizer())
    monkeypatch.setattr("shape_rl.rewards.stop_ids", lambda *args: set())
    reward = FirstBoxCorrectness("test")
    assert reward([list(range(len(pieces)))], ["3"]) == [expected]
    ids = [list(range(len(pieces)))]
    assert reward.loss_mask(ids, reward.boundaries(ids)) == [[int(i < keep) for i in range(len(pieces))]]


@pytest.fixture(scope="module")
def qwen_reward():
    from huggingface_hub import try_to_load_from_cache

    tokenizer_file = try_to_load_from_cache("Qwen/Qwen3.5-4B", "tokenizer.json")
    if not isinstance(tokenizer_file, str):
        pytest.skip("Qwen3.5-4B tokenizer is not cached")
    return FirstBoxCorrectness(str(Path(tokenizer_file).parent))


def test_terminal_stop_delimits_answer(qwen_reward):
    tok = qwen_reward.tokenizer
    answered = tok.encode(r"Answer: \boxed x", add_special_tokens=False)
    unfinished = tok.encode(r"Answer: \boxed{", add_special_tokens=False)
    for stop in qwen_reward.stops:
        ids = [answered, answered + [stop], unfinished + [stop]]
        boxes = qwen_reward.boundaries(ids)
        assert qwen_reward(ids, ["x"] * 3, boxes) == [1., 1., 0.]
        keep = [1] * len(answered)
        assert qwen_reward.loss_mask(ids, boxes) == [keep, keep + [0], [1] * len(ids[2])]


def test_loss_includes_complete_unicode_answer(qwen_reward):
    tok = qwen_reward.tokenizer
    text = r"Answer: \boxed 𝜋"
    ids = tok.encode(text + " tail", add_special_tokens=False)
    boxes = qwen_reward.boundaries([ids])
    assert qwen_reward([ids], ["𝜋"], boxes) == [1.]
    mask, = qwen_reward.loss_mask([ids], boxes)
    assert tok.decode([token for token, keep in zip(ids, mask) if keep]) == text


@pytest.mark.parametrize("window,clip", [(None, None), (1024, None), (1024, .4)])
def test_conserved_coefficients(window, clip):
    mask = torch.arange(1350)[None] < torch.tensor([1320, 1130, 1270, 1000])[:, None]
    boxes = [(1300, 1320, "1"), (1110, 1130, "2"), (1270, 1270, None), (980, 1000, "3")]
    values = [{256: .2, 512: .8, 768: .4, 1024: .1}] * 4
    plain, std = torch.tensor([1., -1., -.5, 0.]), torch.tensor([.5, .5, .5, 0.])
    est = ConservedStep("", "", weight=1., window=window, clip=clip)
    adv, delta, _ = est.coefficients(plain, std, mask, boxes, values)
    torch.testing.assert_close(adv.sum(1) / mask.sum(1), plain)
    assert not adv[~mask].any() and not adv[3].any()
    assert delta[0, 400] > delta[0, 700]
    if window:
        assert not delta[0, :276].any()
        assert not delta[0, 1300:].any() and not delta[2].any()
    if clip:
        assert (delta.abs() * (std[:, None] + 1e-4)).max() <= clip + 1e-6


def test_correction_magnitude():
    est = ConservedStep("", "", weight=.25)
    mask_nT = torch.ones(1, 1024, dtype=torch.bool)
    adv_nT, _, _ = est.coefficients(torch.tensor([.5]), torch.tensor([.4999]), mask_nT,
                                    [(1020, 1024, "1")], [{256: .25, 512: .75}])
    # The slope is 0.5/256 on the span and zero elsewhere. Subtract its mean over 1024 tokens and multiply by 1024
    # to get 1.5 on the span and -0.5 elsewhere. The weight divided by the adjusted reward spread is 0.5.
    expected_nT = torch.full((1, 1024), .25)
    expected_nT[:, 256:512] = 1.25
    torch.testing.assert_close(adv_nT, expected_nT)


def test_weight_zero_is_plain():
    rewards = torch.tensor([0., 0., 1., 0., 1., 0., 1., 1.])
    local = slice(2, 6)  # This slice takes two responses from each of two prompt groups.
    plain = group_relative(rewards, 4)[local]
    mask = torch.arange(8)[None] < torch.tensor([6, 2, 8, 3])[:, None]
    obs = dict(plain=plain, completion_mask=mask, boxes=[(2, 3, "3")] * 4, smoke=False)
    est = ConservedStep("", "", weight=0)
    result = est(rewards, 4, local, obs)
    assert torch.equal(result, plain[:, None] * mask)
    assert np.isnan(est.metrics["supported_share"])


@pytest.mark.parametrize("rank", [0, 1])
def test_reader_returns_split_group_by_trajectory(monkeypatch, rank):
    # The response token doubles as the expected value, so a swapped response receives a visibly wrong value.
    indexed = [(i, ([i // 8], [1000 + i], "1", 1.)) for i in range(120)]
    mine = slice(rank * 60, (rank + 1) * 60)
    other = slice((1 - rank) * 60, (2 - rank) * 60)
    other_values = [(i, {256: row[1][0]}) for i, row in indexed if i // 8 % 2 != rank]
    other_rank = iter([indexed[other], [0.], other_values])
    def gather(ours):
        theirs = next(other_rank)
        return theirs + ours if rank else ours + theirs

    class Reader:
        def values(self, rows, unmatched, smoke):
            return [{256: prefix[0]} for _, prefix, _, _ in rows], [0.] if smoke else []

    monkeypatch.setattr("credit.reader.GridReader", lambda *args: Reader())
    monkeypatch.setattr("accelerate.utils.gather_object", gather)
    monkeypatch.setattr("credit.kernels.verify", lambda forward_only=False: None)
    monkeypatch.setattr("credit.kernels._tuners", lambda: [SimpleNamespace(cache={0: True})])
    est = ConservedStep("", "", weight=.1)
    rows = [row for _, row in indexed[mine]]
    obs = dict(prompt_ids=torch.tensor([r[0] for r in rows]), prompt_mask=torch.ones(60, 1),
               completion_ids=torch.tensor([r[1] for r in rows]), boxes=[(1, 1, "1")] * 60,
               rank=rank, world=2, smoke=True, flop_model=None)
    values = est._read(obs, torch.ones(120), 8, mine)
    assert [row[256] for row in values] == list(range(1000 + mine.start, 1000 + mine.stop))


def test_query_reference_excluded():
    points = [{256: np.array(x)} for x in ([2., 1.], [0., 1.], [3., 2.])]
    refs = [np.array(x) for x in ([0., 9.], [4., 2.], [1., 3.])]
    stats = dict(xmu=0., xsd=1., amu=0., asd=1.)
    def read(own_answer, own_grade):
        return peer_values(points, refs, [own_answer, "1", "2"], [own_grade, 0, 1], 0,
                           stats, np.ones(5), 0.25)
    expected = read("1", 0)
    refs[0] = np.array([99., -17.])
    assert np.isfinite(expected[256]) and read("8", 1) == expected


def test_reader_requires_two_answered_peers():
    points = [{256: np.array([1.])}] * 3
    refs = [None, np.array([2.]), None]
    stats = dict(xmu=0., xsd=1., amu=0., asd=1.)
    def read():
        return peer_values(points, refs, [None, "1", "2" if refs[2] is not None else None],
                           [0., 1., 0.], 0, stats, np.ones(5), .5)
    assert read() == {}
    refs[2] = np.array([3.])
    assert np.isfinite(read()[256])


@pytest.mark.parametrize("peers", [1, 2, 3])
def test_query_ending_never_changes_its_prefix_value(peers):
    rng = np.random.default_rng(peers)
    points = [{256: rng.normal(size=4), 512: rng.normal(size=4)} for _ in range(peers + 1)]
    answers, grades = ["1", "2", "1"][:peers], [1., 0., 1.][:peers]
    stats = dict(xmu=0., xsd=1., amu=0., asd=1.)
    def read(own_ref, own_answer, own_grade):
        refs = [own_ref, *(rng_refs[:peers])]
        return peer_values(points, refs, [own_answer, *answers], [own_grade, *grades], 0, stats, np.ones(5), .5)
    rng_refs = [rng.normal(size=4) for _ in range(3)]
    without = read(None, None, 0.)
    assert read(rng.normal(size=4), "1", 1.) == without and read(rng.normal(size=4), "7", 0.) == without
    assert (without == {}) == (peers < 2)


def test_unmatched_uses_singletons_of_other_problems():
    def rows(prompt, answers, grades):
        return [([prompt], [], a, g) for a, g in zip(answers, grades)]
    groups = {0: rows(17, ["1", "1", "2", None], [1, 1, 0, 0]), 1: rows(23, ["1", "2"], [1, 1])}
    assert unmatched_grades(groups) == {0: 1., 1: 0.}
    assert unmatched_grades({0: groups[0]}) == {0: .5}


@pytest.mark.skipif(not (A_ROOT / "adapter/eval_iter/ext_spr_s1/states_old_0.npz").exists(),
                    reason="stored old-set reader states are on Kempner")
def test_saved_grid_values():
    """Use each response's nearest state within 128 tokens to reproduce three saved development values."""
    root = A_ROOT / "adapter"
    fixed = torch.load(root / "v2/readout0.pt", map_location="cpu", weights_only=False)
    stats = {k: np.asarray(fixed[k], np.float32) for k in ("xmu", "xsd", "amu", "asd")}
    saved = torch.load(root / "runs_iter/ext_spr_s1/update_1800.pt", mmap=True, map_location="cpu", weights_only=False)
    folder = root / "eval_iter/ext_spr_s1"
    meta = pd.read_parquet(A_ROOT / "bench/bench_meta.parquet").set_index(["prompt_id", "g"])
    with np.load(folder / "states_old_0.npz", allow_pickle=True) as z:
        ids, ts, states = z["keys"], z["ts"], z["on"]
        anchors = dict(zip(zip(z["akeys_p"], z["akeys_g"]), z["aon"]))
    with np.load(folder / "score_old.values.npz", allow_pickle=True) as scored:
        keys, times, expected = scored["keys"], scored["t"], scored["on"]
    eligible = np.flatnonzero((times % 256 == 0) & np.isfinite(expected))
    assert len(eligible) >= 3

    for row in eligible[:3]:
        key, t = keys[row], int(times[row])
        problem, query = key.rsplit("-", 1)
        peers = meta.loc[problem].sort_index()
        points, refs = [], []
        for j, peer in peers.iterrows():
            hits = np.flatnonzero((ids == f"{problem}-{j}") & (np.abs(ts - t) <= 128))
            points.append({t: states[hits[np.argmin(np.abs(ts[hits] - t))]]} if len(hits) else {})
            refs.append(anchors.get((problem, j)) if peer["cat"] >= 0 else None)
        value = peer_values(points, refs, peers.ans.tolist(), peers.y1.tolist(), int(query),
                            stats, saved["readout"].numpy(), fixed["unm_grade"])[t]
        print(f"[saved prefix {key} t={t}] offline={expected[row]:.8f} online={value:.8f}")
        assert value == pytest.approx(expected[row], abs=1e-6)


def test_reader_training_list_uses_checkpoint_subset(tmp_path, monkeypatch):
    import runpy

    ids = ["f", "e", "d", "c", "b", "a", "ff"]
    problems = dict.fromkeys(range(6), SimpleNamespace(split="train", loss_points=1, tokens=10))
    problems[6] = SimpleNamespace(split="val")
    pool = SimpleNamespace(meta=pd.DataFrame({"prompt_id": ids}), problems=problems)
    monkeypatch.setattr("credit.data.pool", lambda cache: pool)
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame({"prompt_id": ids, "group": range(7)}).to_parquet(cache / "pool.parquet")

    reader = tmp_path / "reader.pt"
    args = dict(cache=str(cache), seed=1, eval_problems=0, fit_problems=2, train_fraction=.5,
                passes=1, max_updates=0, world_size=2, largest=False, tag="subset")
    torch.save({"args": args}, reader)
    log = tmp_path / "train.out"
    log.write_text("[train] world 2; 3 training problems; 2 updates\n")

    script = Path(__file__).parents[2] / "scripts/tmp_ssl-diag/reader_training_list.py"
    rebuild = runpy.run_path(str(script))["main"]
    target = tmp_path / "trained.json"
    extras = tmp_path / "extras.json"
    extras.write_text(json.dumps([
        dict(prompt_id="copy", reason="Same question as b.", reader_prompt_id="b"),
        dict(prompt_id="unused", reason="Same question as a.", reader_prompt_id="a"),
    ]))
    rebuild(target, reader, extras)
    record = json.loads(target.read_text())
    # The seed selects problems 0 and 4 for fit checks and problem 3 for the rest of the training subset.
    assert record["prompt_ids"] == ["b", "c", "f"] and record["groups"] == [0, 3, 4]
    assert record["checkpoint"] == str(reader) and record["arguments"] == args
    assert record["extra_excluded_prompt_ids"] == ["copy"]
    assert record["extra_excluded_reasons"] == {"copy": "Same question as b."}
    assert record["held_out_prompt_ids"] == ["ff"]
    assert record["checkpoint_sha256"] == hashlib.sha256(reader.read_bytes()).hexdigest()
    assert record["reviewed_pairs"] == [
        dict(prompt_id="copy", reason="Same question as b.", reader_prompt_id="b",
             reader_selected=True, excluded=True),
        dict(prompt_id="unused", reason="Same question as a.", reader_prompt_id="a",
             reader_selected=False, excluded=False),
    ]
    log.write_text("[train] world 2; 4 training problems; 2 updates\n")
    with pytest.raises(AssertionError, match="training count differs"):
        rebuild(target, reader)


@pytest.fixture
def pilot_cache(tmp_path):
    """Only c0 qualifies for training. The reader trained on a0, b0 shares its group and d0 is a copy."""
    cache = tmp_path / "cache"
    cache.mkdir()
    pool = pd.DataFrame([
        ("a0", 1, "train"), ("b0", 1, "train"), ("c0", 2, "train"), ("d0", 8, "train"),
        ("ab", 3, "val"), ("cd", 4, "val"), ("ff", 4, "train"),
    ], columns=["prompt_id", "group", "split"])
    pool["out"] = np.where(pool.prompt_id == "ff", "ineligible", "")
    pool["text"] = ["find the value of 123 now", "sibling", "find the value of 456 now",
                    "other copy", "find the value of 123 now", "sum of squares", "held elsewhere"]
    pool.assign(source="math", answer="1").to_parquet(cache / "pool.parquet")
    tries = [(p, g, g % 2) for p in pool.prompt_id for g in range(8)]
    pd.DataFrame(tries, columns=["prompt_id", "g", "cat"]).to_parquet(cache / "meta_test.parquet")
    reader = tmp_path / "reader.pt"
    reader.write_bytes(b"first reader")
    training_list = tmp_path / "trained.json"
    training_list.write_text(json.dumps(dict(
        checkpoint=str(reader), checkpoint_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),
        groups=[1], prompt_ids=["a0"], held_out_prompt_ids=["ab"],
        extra_excluded_prompt_ids=["d0"], extra_excluded_reasons={"d0": "Cross-group copy."},
        arguments={"cache": str(tmp_path / "cache_cue")},
        reviewed_pairs=[dict(prompt_id="d0", reason="Cross-group copy.", reader_prompt_id="a0",
                             reader_selected=True, excluded=True)],
    )))
    readout = tmp_path / "readout.pt"
    readout.write_bytes(b"normalization statistics")
    from shape_rl.data import ordered_ids_sha256

    return [f"+train_ids_sha256={ordered_ids_sha256(['c0'])}",
            f"+val_ids_sha256={ordered_ids_sha256(['ab', 'cd'])}",
            f"+exclusion_list_sha256={hashlib.sha256(training_list.read_bytes()).hexdigest()}",
            f"+readout_sha256={hashlib.sha256(readout.read_bytes()).hexdigest()}",
            f"objective.estimator.readout={readout}", f"data.train.answer_diverse.cache={cache}",
            f"data.train.answer_diverse.reader_training_list={training_list}",
            f"objective.estimator.checkpoint={reader}"]


@pytest.mark.parametrize("weight", [0, .1])
def test_reader_disjoint_train_rows(cfg_factory, pilot_cache, monkeypatch, capsys, weight):
    from shape_rl.train import train_dataset

    cfg = cfg_factory(overrides=["+pilot=train", f"objective.estimator.weight={weight}", *pilot_cache])
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: None)
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [42])
    rows = train_dataset(cfg)
    assert list(rows["prompt_id"]) == ["c0"]
    expected = dict(before=4, removed_by_id=1, removed_by_group=1, removed_by_extra_id=1, left=1)
    counts = json.loads(rows.info.description)
    assert {key: counts[key] for key in expected} == expected
    assert rows.info.description in capsys.readouterr().out


def change_record(path, **fields):
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, **fields}))


@pytest.mark.parametrize("field,ids,groups", [
    ("prompt_ids", ["ab"], [3]), ("prompt_ids", ["ff"], [4]), ("extra_excluded_prompt_ids", ["ab"], [1]),
])
def test_reader_overlap_refused_on_validation(cfg_factory, pilot_cache, field, ids, groups):
    from shape_rl import evaluate

    cfg = cfg_factory("eval", overrides=["+pilot=eval", *pilot_cache])
    path = Path(cfg.data.train.answer_diverse.reader_training_list)
    change_record(path, groups=groups, **{field: ids})
    active = ids if field == "extra_excluded_prompt_ids" else ["d0"]
    twin = ids[0] if field == "prompt_ids" else "a0"
    change_record(path, reviewed_pairs=[dict(prompt_id=pid, reason="Reviewed copy.", reader_prompt_id=twin,
                                           reader_selected=True, excluded=True) for pid in active],
                  extra_excluded_reasons={pid: "Reviewed copy." for pid in active})
    cfg.exclusion_list_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="overlap reader training"):
        evaluate.run(cfg)


@pytest.mark.parametrize("split", ["train", "val"])
@pytest.mark.parametrize("defect", ["missing group", "unknown id", "null trained group", "null candidate group"])
def test_group_guard_before_success(cfg_factory, pilot_cache, capsys, split, defect):
    from shape_rl.data import answer_diverse

    cfg = cfg_factory(overrides=["+pilot=train", *pilot_cache])
    source = cfg.data.train.answer_diverse
    record = Path(source.reader_training_list)
    table = Path(source.cache) / "pool.parquet"
    pool = pd.read_parquet(table)
    # Prompt ff is ineligible, but its group also contains validation prompt cd and must be checked for overlap.
    if defect == "missing group":
        change_record(record, prompt_ids=["a0", "ff"], groups=[1])
    elif defect == "unknown id":
        change_record(record, prompt_ids=["a0", "unknown"])
    elif defect == "null trained group":
        pool.loc[pool.prompt_id == "ff", "group"] = None
        change_record(record, prompt_ids=["a0", "ff"])
    else:
        candidate = "c0" if split == "train" else "ab"
        pool.loc[pool.prompt_id == candidate, "group"] = None
    pool.to_parquet(table)
    with pytest.raises(ValueError, match="group"):
        answer_diverse(source.cache, record, source.reader_checkpoint, split)
    assert "[answer_diverse]" not in capsys.readouterr().out


def test_reader_checkpoint_mismatch(cfg_factory, pilot_cache):
    from shape_rl.train import train_dataset

    cfg = cfg_factory(overrides=["+pilot=train", *pilot_cache, "objective.estimator.checkpoint=/different-reader.pt"])
    with pytest.raises(ValueError, match="checkpoint differs"):
        train_dataset(cfg)


@pytest.fixture
def local_trainer(monkeypatch):
    from shape_rl import train

    trainer = Mock(first_box=None)
    logger = Mock()
    monkeypatch.setattr(train, "ShapeTrainer", lambda **kwargs: trainer)
    monkeypatch.setattr(train, "WandbLogger", lambda *args: logger)
    monkeypatch.setattr(train, "GRPOConfig", lambda **kwargs: None)
    monkeypatch.setattr(train, "instantiate", lambda spec: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: None)
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [42])
    return trainer, logger


@pytest.fixture
def saved_policy(cfg_factory, pilot_cache, local_trainer):
    from shape_rl import paths, train

    cfg = cfg_factory(overrides=["+pilot=train", "objective.estimator.weight=.1", *pilot_cache])
    train.run(cfg)
    checkpoint = paths.run_dir(cfg) / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "shape_state.pt").touch()
    (checkpoint / "flops.json").write_text('{"step": 1, "flops": 8}')
    return checkpoint


@pytest.mark.parametrize("operation", ["resume", "evaluate"])
@pytest.mark.parametrize("change", ["reader and list", "list contents", "checkpoint contents", "ordinary config"])
def test_policy_reader_is_pinned(cfg_factory, saved_policy, pilot_cache, monkeypatch, operation, change):
    from shape_rl import evaluate, train

    monkeypatch.setattr(evaluate.lm_eval, "simple_evaluate", lambda **kw: pytest.fail("reached lm-eval"))
    monkeypatch.setattr(train.data, "load_train", lambda cfg: pytest.fail("reached ordinary training data"))
    config = saved_policy.parent / "config.yaml"
    original = config.read_bytes()
    entry = "eval" if operation == "evaluate" else "train"
    options = ["ckpt=checkpoint-1"] if entry == "eval" else ["objective.estimator.weight=.1"]
    cfg = cfg_factory(entry, overrides=[f"+pilot={entry}", *options, *pilot_cache])
    source = cfg.data.train.answer_diverse
    path = Path(source.reader_training_list)
    if change == "reader and list":
        reader = path.with_name("second.pt")
        reader.write_bytes(b"second reader")
        second_list = path.with_name("second.json")
        second_list.write_bytes(path.read_bytes())
        change_record(second_list, checkpoint=str(reader))
        source.reader_training_list = str(second_list)
        cfg.objective.estimator.checkpoint = str(reader)
    elif change == "list contents":
        change_record(path, extra_excluded_prompt_ids=["c0", "d0"])
    elif change == "checkpoint contents":
        Path(source.reader_checkpoint).write_bytes(b"replaced weights")
    else:
        cfg = cfg_factory(entry, overrides=["ckpt=checkpoint-1"] if entry == "eval" else [])

    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    run = evaluate.run if entry == "eval" else train.run
    with pytest.raises(ValueError, match="policy reader identity|digest|exclusion"):
        run(cfg)
    assert config.read_bytes() == original
    assert not (saved_policy.parent / "eval").exists()


def test_unchanged_policy_resumes(cfg_factory, saved_policy, pilot_cache, local_trainer, monkeypatch):
    from shape_rl import train

    cfg = cfg_factory(overrides=["+pilot=train", "objective.estimator.weight=.1", *pilot_cache])
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    train.run(cfg)
    local_trainer[0].train.assert_called_with(resume_from_checkpoint=str(saved_policy))


def test_disabled_diagnostics_finishes(cfg_factory, local_trainer, monkeypatch):
    from shape_rl import train

    cfg = cfg_factory(overrides=["diag=null"])
    monkeypatch.setattr(train, "train_dataset", lambda cfg: [])
    trainer, logger = local_trainer
    assert train.run(cfg) is trainer
    logger.finish.assert_called_once()


@pytest.mark.parametrize("draws", [0, 1, 5])
def test_pilot_refuses_changed_draw_count(cfg_factory, monkeypatch, draws):
    from shape_rl import evaluate

    monkeypatch.setattr(evaluate.lm_eval, "simple_evaluate", lambda **kw: pytest.fail("reached lm-eval"))
    cfg = cfg_factory("eval", overrides=["+pilot=eval", f"eval.first_box_draws={draws}"])
    with pytest.raises(ValueError, match="four first-box draws"):
        evaluate.run(cfg)
    assert not evaluate.eval_dir(cfg).exists()


def test_policy_validation_draws(cfg_factory, pilot_cache, saved_policy, monkeypatch):
    from shape_rl import evaluate, paths

    cfg = cfg_factory("eval", overrides=["+pilot=eval", "ckpt=checkpoint-1", "seed=7", *pilot_cache])
    class Tokenizer:
        def decode(self, ids, **kwargs):
            pieces = {3: r"\boxed 1", 9: "<stop>"}
            return "".join(pieces[token] for token in ids)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: Tokenizer())
    monkeypatch.setattr("shape_rl.rewards.stop_ids", lambda *args: {9})
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [42])
    class Engine:
        def __init__(self, cfg, stops, pretrained):
            assert pretrained == paths.run_dir(cfg) / "checkpoint-1"
        def run(self, prompts, n, caps, temperature, keys, collect, save, seeds):
            assert n == 4 and temperature == 1 and list(caps) == [16384, 16384]
            assert seeds == {"ab": 0xab ^ 7, "cd": 0xcd ^ 7}
            for i, key in enumerate(keys):
                collect(key, [([3, 9], True)] * i + [([], False)] * (n-i))
    monkeypatch.setattr("shape_rl.rollout.Engine", Engine)
    assert evaluate.run(cfg)["test/mean_score"] == 1/8
    records = [json.loads(line) for line in (evaluate.eval_dir(cfg) / "outcomes.jsonl").read_text().splitlines()]
    assert [(r["group"], len(r["draws"])) for r in records] == [(3, 4), (4, 4)]
    assert records[1]["draws"][0]["loss_length"] == 1
    expected = dict(reader_training_list=cfg.data.train.answer_diverse.reader_training_list,
                    checkpoint=cfg.objective.estimator.checkpoint, split="val", before=2,
                    removed_by_id=0, removed_by_group=0, removed_by_extra_id=0, left=2)
    assert all(r["reader_overlap"] == expected for r in records)


def test_fractional_overlap_report(cfg_factory, pilot_cache, tmp_path, monkeypatch):
    import runpy

    cfg = cfg_factory(overrides=["+pilot=train", *pilot_cache])
    source = cfg.data.train.answer_diverse
    table_path = Path(source.cache) / "pool.parquet"
    pool = pd.read_parquet(table_path)
    pool["text"] += "." * 440
    # Two training prompts for the reader share text and a group. Only a0 can enter policy training.
    twin = pool[pool.prompt_id == "a0"].assign(prompt_id="ef", source="dapo")
    pd.concat([pool, twin]).to_parquet(table_path)
    record = Path(source.reader_training_list)
    change_record(record, prompt_ids=["a0", "ef"])
    scripts = Path(__file__).parents[2] / "scripts/tmp_ssl-diag"
    monkeypatch.syspath_prepend(str(scripts))
    audit = runpy.run_path(str(scripts / "pilot_overlap.py"))["main"]
    report_path = tmp_path / "overlap.json"
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: None)
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [42])
    audit(report_path, source.reader_checkpoint, record, overrides=pilot_cache)
    report = json.loads(report_path.read_text())

    train, val = report["pilot train"], report["pilot val"]
    columns = ["prompts", "trained on by the reader (same prompt id)", "share a recorded reader training group",
               "in the reader held-out split", "in neither reader split (by id)"]
    for block, before, left in [(train, [4, 1, 2, 0, 3], [1, 0, 0, 0, 1]),
                                (val, [2, 0, 0, 1, 1], [2, 0, 0, 1, 1])]:
        assert [block["before filter"][key] for key in columns] == before
        assert [block["left after filter"][key] for key in columns] == left

    train_sim = train["3-gram Jaccard similarity for prompts left"]
    val_sim = val["3-gram Jaccard similarity for prompts left"]
    assert train_sim["as written"]["largest similarity per prompt"] == {"c0": pytest.approx(1 / 3)}
    assert train_sim["numbers masked"]["largest similarity per prompt"] == {"c0": 1.0}
    for kind in ("as written", "numbers masked"):
        assert val_sim[kind]["largest similarity per prompt"] == {"ab": 1.0, "cd": 0.0}
        for sims, pid in [(train_sim, "c0"), (val_sim, "ab")]:
            pairs = sims[kind]["pairs"]
            assert sorted((p["prompt_id"], p["reader_prompt_id"]) for p in pairs) == [(pid, "a0"), (pid, "ef")]
            for pair in pairs:
                assert pair["prompt"] == pool.set_index("prompt_id").text[pid][:400]
                assert pair["reader_prompt"] == twin.iloc[0].text[:400]


@pytest.mark.parametrize("route", ["wrapper", "direct", "optimized"])
def test_pilot_refuses_home_before_slurm_logs(tmp_path, monkeypatch, route, frozen_launch_root):
    import os
    import subprocess
    import sys

    # The uv stand-in forwards only the Python invocation so the test uses its own environment.
    uv = tmp_path / "uv"
    uv.write_text(f'#!/bin/sh\nwhile [ "$1" != python ]; do shift; done\nshift\nexec "{sys.executable}" -s "$@"\n')
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path), os.environ["PATH"]]))
    alias = tmp_path / "linked-output"
    alias.symlink_to(Path.home(), target_is_directory=True)
    prefix = ["bash", "cluster/run.sbatch", "--launch"] if route == "wrapper" else [
        sys.executable, *(["-O"] if route == "optimized" else []), "cluster/launch.py"]
    monkeypatch.setenv("PYTHONPATH", str(frozen_launch_root / "src"))
    result = subprocess.run([
        *prefix, "train", "+pilot=smoke", "ablation=smoke",
        f"output_root={alias}", f"log_path={tmp_path / 'unlogged'}", "--gpus", "2",
    ], cwd=frozen_launch_root, capture_output=True, text=True)
    assert result.returncode and "output_root must be outside home" in result.stderr


@pytest.mark.parametrize("pilot,prompts", [("train", 16), ("smoke", 15)])
def test_pilot_optimizer_batch(cfg_factory, monkeypatch, pilot, prompts):
    from omegaconf import OmegaConf
    from shape_rl.train import grpo_kwargs

    monkeypatch.setenv("WORLD_SIZE", "2")
    cfg = cfg_factory(overrides=[f"+pilot={pilot}"])
    kwargs = grpo_kwargs(cfg)
    assert kwargs["gradient_accumulation_steps"] * kwargs["per_device_train_batch_size"] * 2 == prompts * 8
    assert kwargs["num_generations"] == 8 and cfg.diag.reader_smoke == (pilot == "smoke")
    assert list(cfg.data.train) == ["answer_diverse"] and kwargs["loss_type"] == "grpo"
    assert kwargs["max_completion_length"] == 16384 and cfg.budget.max_flops == (3.75e17 if pilot == "train" else None)
    assert OmegaConf.is_missing(cfg.objective.estimator, "weight")
    assert OmegaConf.is_missing(cfg.data.train.answer_diverse, "reader_training_list")


@pytest.mark.parametrize("change", ["checkpoint", "edited record", "missing active IDs", "missing pin"])
def test_fresh_pilot_requires_reviewed_record(cfg_factory, pilot_cache, local_trainer, change):
    from omegaconf import open_dict
    from shape_rl import train

    cfg = cfg_factory(overrides=["+pilot=train", "objective.estimator.weight=.1", *pilot_cache])
    record = Path(cfg.data.train.answer_diverse.reader_training_list)
    if change == "checkpoint":
        Path(cfg.objective.estimator.checkpoint).write_bytes(b"different reader")
    elif change == "edited record":
        change_record(record, prompt_ids=[], groups=[])
    elif change == "missing active IDs":
        contents = json.loads(record.read_text())
        del contents["extra_excluded_prompt_ids"]
        record.write_text(json.dumps(contents))
        cfg.exclusion_list_sha256 = hashlib.sha256(record.read_bytes()).hexdigest()
    else:
        with open_dict(cfg):
            del cfg.exclusion_list_sha256
    with pytest.raises(ValueError, match="digest|sha256|extra_excluded|exclusion"):
        train.run(cfg)
    local_trainer[0].train.assert_not_called()


@pytest.mark.parametrize("entry", ["train", "eval"])
@pytest.mark.parametrize("split", ["train", "val"])
def test_each_entry_checks_both_ordered_lists(cfg_factory, pilot_cache, local_trainer, monkeypatch, entry, split):
    from shape_rl import evaluate, train
    from shape_rl.data import ordered_ids_sha256

    cfg = cfg_factory(entry, overrides=[f"+pilot={entry}", "objective.estimator.weight=.1", *pilot_cache])
    # The digest includes prompt order.
    cfg[f"{split}_ids_sha256"] = ordered_ids_sha256(["cd", "ab"] if split == "val" else ["c0", "new"])
    monkeypatch.setattr(evaluate, "first_box_eval", lambda *args: pytest.fail("dispatched evaluation"))
    with pytest.raises(ValueError, match=f"{split}.*digest|{split}.*sha256|ordered.*{split}"):
        (train.run if entry == "train" else evaluate.run)(cfg)
    local_trainer[0].train.assert_not_called()


@pytest.mark.parametrize("pilot", [True, False])
def test_model_path_policy_alias_requires_ckpt(cfg_factory, saved_policy, pilot_cache, monkeypatch, pilot):
    from shape_rl import evaluate

    options = ["+pilot=eval", *pilot_cache] if pilot else []
    cfg = cfg_factory("eval", overrides=[*options, f"model.path={saved_policy}"])
    monkeypatch.setattr(evaluate, "first_box_eval", lambda *args: pytest.fail("dispatched pilot"))
    monkeypatch.setattr(evaluate.lm_eval, "simple_evaluate", lambda **kw: pytest.fail("dispatched ordinary eval"))
    with pytest.raises(ValueError, match="use ckpt="):
        evaluate.run(cfg)


@pytest.mark.parametrize("change", ["weight", "readout path", "readout bytes"])
def test_resume_preserves_credit_mathematics(cfg_factory, saved_policy, pilot_cache, local_trainer, monkeypatch, change):
    from shape_rl import train

    cfg = cfg_factory(overrides=["+pilot=train", "objective.estimator.weight=.1", *pilot_cache])
    original = (saved_policy.parent / "config.yaml").read_bytes()
    if change == "weight":
        cfg.objective.estimator.weight = 0
    elif change == "readout path":
        target = saved_policy.parent / "another-readout.pt"
        target.write_bytes(Path(cfg.objective.estimator.readout).read_bytes())
        cfg.objective.estimator.readout = str(target)
    else:
        Path(cfg.objective.estimator.readout).write_bytes(b"changed statistics")
    cfg.readout_sha256 = hashlib.sha256(Path(cfg.objective.estimator.readout).read_bytes()).hexdigest()
    local_trainer[0].reset_mock()
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    with pytest.raises(ValueError, match="identity|estimator|treatment|readout"):
        train.run(cfg)
    local_trainer[0].train.assert_not_called()
    assert (saved_policy.parent / "config.yaml").read_bytes() == original


def test_evaluation_preserves_readout_digest(cfg_factory, saved_policy, pilot_cache, monkeypatch):
    from shape_rl import evaluate

    cfg = cfg_factory("eval", overrides=["+pilot=eval", "ckpt=checkpoint-1", *pilot_cache])
    Path(cfg.objective.estimator.readout).write_bytes(b"changed normalization")
    cfg.readout_sha256 = hashlib.sha256(Path(cfg.objective.estimator.readout).read_bytes()).hexdigest()
    monkeypatch.setattr(evaluate, "first_box_eval", lambda *args: pytest.fail("dispatched evaluation"))
    with pytest.raises(ValueError, match="identity|readout"):
        evaluate.run(cfg)


@pytest.mark.parametrize("checkpoint", ["/n/home03/kzheng/policy/checkpoint-1", "../escaped"])
def test_eval_output_cannot_escape_run(cfg_factory, checkpoint):
    from shape_rl.evaluate import eval_dir

    cfg = cfg_factory("eval", overrides=[f"ckpt={checkpoint}"])
    with pytest.raises(ValueError, match="checkpoint|ckpt|eval"):
        eval_dir(cfg)


def test_audit_matches_length_filtered_training(cfg_factory, pilot_cache, tmp_path, monkeypatch):
    import runpy
    from shape_rl.data import ordered_ids_sha256

    cfg = cfg_factory(overrides=["+pilot=train", *pilot_cache])
    source = cfg.data.train.answer_diverse
    scripts = Path(__file__).parents[2] / "scripts/tmp_ssl-diag"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: None)
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [1, 2])
    audit = runpy.run_path(str(scripts / "pilot_overlap.py"))["main"]
    target = tmp_path / "audit.json"
    audit(target, source.reader_checkpoint, source.reader_training_list,
          overrides=[*pilot_cache, "max_prompt_len=1"])
    report = json.loads(target.read_text())
    assert report["cache"] == str(Path(source.cache).resolve())
    assert report["pilot train"]["left after filter"]["prompts"] == 1
    assert report["pilot train"]["final prompts"]["prompts"] == 0
    assert report["pilot train"]["removed by prompt length"] == 1
    assert report["train_ids_sha256"] == ordered_ids_sha256([])
    assert report["val_ids_sha256"] == ordered_ids_sha256(["ab", "cd"])


@pytest.fixture
def selection_record(tmp_path):
    args = dict(cache=str(tmp_path / "cache_cue"), seed=1, eval_problems=0, fit_problems=2,
                train_fraction=.5, passes=1, max_updates=0, world_size=2, largest=False, tag="subset")
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame({"prompt_id": ["a", "b"], "group": [1, 2]}).to_parquet(cache / "pool.parquet")
    reader = tmp_path / "reader-1.pt"
    torch.save({"args": args}, reader)
    record = tmp_path / "selected.json"
    record.write_text(json.dumps(dict(
        checkpoint=str(reader), checkpoint_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),
        arguments=args, prompt_ids=["a"], groups=[1], held_out_prompt_ids=["b"],
        reviewed_pairs=[], extra_excluded_prompt_ids=[], extra_excluded_reasons={},
    )))
    return args, reader, record


def reader_list_builder(monkeypatch):
    import runpy

    monkeypatch.setattr("credit.data.pool", lambda *args: pytest.fail("--like reconstructed the pool"))
    monkeypatch.setattr(pd, "read_parquet", lambda *args, **kw: pytest.fail("--like opened the pool table"))
    script = Path(__file__).parents[2] / "scripts/tmp_ssl-diag/reader_training_list.py"
    return runpy.run_path(str(script))["main"]


def test_like_reuses_selection_without_loading_pool(selection_record, tmp_path, monkeypatch):
    args, _, record = selection_record
    next_reader = tmp_path / "reader-2.pt"
    torch.save({"args": args}, next_reader)
    target = tmp_path / "next.json"
    reader_list_builder(monkeypatch)(target, next_reader, like=record,
                                     like_sha256=hashlib.sha256(record.read_bytes()).hexdigest())
    result = json.loads(target.read_text())
    assert result["prompt_ids"] == ["a"] and result["held_out_prompt_ids"] == ["b"]
    assert result["checkpoint_sha256"] == hashlib.sha256(next_reader.read_bytes()).hexdigest()
    assert result["selection_source"]["sha256"] == hashlib.sha256(record.read_bytes()).hexdigest()


@pytest.mark.parametrize("field", ["cache", "tag", "seed", "world_size", "eval_problems", "fit_problems",
                                   "train_fraction", "passes", "max_updates", "largest", "mixed_lengths", "loss_power"])
def test_like_rejects_changed_selection(selection_record, tmp_path, monkeypatch, field):
    args, _, record = selection_record
    changed = dict(args)
    value = ({"mixed_lengths": False, "loss_power": 1.} | args)[field]
    if isinstance(value, bool):
        changed[field] = not value
    elif isinstance(value, (float, int)):
        changed[field] = value + 1
    else:
        changed[field] = value + "-other"
    next_reader = tmp_path / "reader-2.pt"
    torch.save({"args": changed}, next_reader)
    with pytest.raises(ValueError, match=f"selection argument differs: {field}"):
        reader_list_builder(monkeypatch)(tmp_path / "unused.json", next_reader, like=record)


@pytest.mark.parametrize("change", ["other run", "stale checkpoint", "edited arguments"])
def test_like_rejects_untrusted_source(selection_record, tmp_path, monkeypatch, change):
    args, reader, record = selection_record
    folder = tmp_path / "other" if change == "other run" else tmp_path
    folder.mkdir(exist_ok=True)
    next_reader = folder / "reader-2.pt"
    torch.save({"args": args}, next_reader)
    if change == "stale checkpoint":
        torch.save({"args": args, "new": True}, reader)
    elif change == "edited arguments":
        change_record(record, arguments={**args, "seed": 99})
    with pytest.raises(ValueError, match="same reader run|source checkpoint digest|recorded arguments"):
        reader_list_builder(monkeypatch)(tmp_path / "unused.json", next_reader, like=record)


def test_launcher_refuses_home_inductor_cache(cfg_factory, tmp_path, monkeypatch):
    import runpy

    alias = tmp_path / "home-cache"
    alias.symlink_to(Path.home(), target_is_directory=True)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(alias))
    cfg = cfg_factory(overrides=["+pilot=smoke"])
    launcher = runpy.run_path(str(Path(__file__).parents[2] / "cluster/launch.py"))
    with pytest.raises(ValueError, match="TORCHINDUCTOR_CACHE_DIR must be outside home"):
        launcher["pilot_storage"](cfg)


@pytest.mark.parametrize("change", ["source bytes", "source symlink", "import root"])
def test_frozen_launcher_refuses_changed_provenance(tmp_path, monkeypatch, change):
    import runpy
    from shape_rl import paths

    launcher = runpy.run_path(str(Path(__file__).parents[2] / "cluster/launch.py"))
    check = launcher["check_frozen"]
    check.__globals__["ROOT"] = tmp_path
    source = tmp_path / "source.py"
    source.write_bytes(b"version one")
    (tmp_path / "frozen.json").write_text(json.dumps({"files": {
        "source.py": hashlib.sha256(source.read_bytes()).hexdigest(),
    }}))
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    check()
    if change == "source bytes":
        source.write_bytes(b"version two")
    elif change == "source symlink":
        target = tmp_path / "other.py"
        source.rename(target)
        source.symlink_to(target)
    else:
        monkeypatch.setattr(paths, "ROOT", tmp_path / "different-checkout")
    with pytest.raises(RuntimeError, match="Frozen pilot"):
        check()


def test_launcher_honors_explicit_nonpreemptible_queue(cfg_factory, tmp_path, monkeypatch, frozen_launcher):
    import runpy
    import subprocess
    import time
    from shape_rl import paths

    cfg = cfg_factory()
    launcher = frozen_launcher
    calls = []
    def scheduler(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stderr="to start at 2026-11-27T12:00:00")
    monkeypatch.setattr(subprocess, "run", scheduler)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(paths, "code_hash", lambda: "frozen-source")
    launcher["main"]([
        "train", "+pilot=smoke", f"exp={cfg.exp}", f"ablation={cfg.ablation}", f"log_path={cfg.log_path}",
        f"output_root={tmp_path / 'outputs'}", "--gpus=2", "--sbatch=--no-requeue",
        "--queues=kempner_h200:kempner_krajan_lab:nvidia_h200",
    ])
    assert len(calls) == 2
    for command in calls:
        assert "--partition=kempner_h200" in command
        assert "--account=kempner_krajan_lab" in command
        assert "--gres=gpu:nvidia_h200:2" in command
        assert "--no-requeue" in command


@pytest.mark.parametrize("option", [
    "--rtx", "--queues=kempner_requeue:kempner_krajan_lab:nvidia_h200",
    "--sbatch=--partition=kempner_requeue", "--sbatch=--export=NONE",
])
def test_pilot_launcher_refuses_unauthorized_route(cfg_factory, tmp_path, monkeypatch, option, frozen_launcher):
    import runpy
    import subprocess

    cfg = cfg_factory()
    launcher = frozen_launcher
    monkeypatch.setattr(subprocess, "run", lambda *args, **kw: pytest.fail("reached scheduler"))
    with pytest.raises(ValueError, match="requires --queues|pilot --sbatch accepts"):
        launcher["main"]([
            "train", "+pilot=smoke", f"exp={cfg.exp}", f"ablation={cfg.ablation}",
            f"log_path={cfg.log_path}", f"output_root={tmp_path / 'outputs'}", option,
        ])


@pytest.fixture
def frozen_launch_root(tmp_path):
    import shutil

    source = Path(__file__).parents[2]
    root = tmp_path / "frozen"
    shutil.copytree(source / "configs", root / "configs")
    names = ["cluster/launch.py", "cluster/run.sbatch", "src/shape_rl/__init__.py",
             "src/shape_rl/data.py", "src/shape_rl/paths.py"]
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    (root / ".gitinfo").write_text("test-exp frozen-source\n")
    files = [*names, ".gitinfo", *[str(p.relative_to(root)) for p in (root / "configs").rglob("*") if p.is_file()]]
    (root / "frozen.json").write_text(json.dumps({"files": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }}))
    return root


@pytest.fixture
def frozen_launcher(frozen_launch_root, monkeypatch):
    import runpy
    from shape_rl import paths

    monkeypatch.setattr(paths, "ROOT", frozen_launch_root)
    monkeypatch.setenv("HF_HOME", str(frozen_launch_root.parent / "hf"))
    return runpy.run_path(str(frozen_launch_root / "cluster/launch.py"))


def test_pilot_launch_requires_frozen_snapshot(cfg_factory, tmp_path, monkeypatch, frozen_launcher, frozen_launch_root):
    import subprocess

    (frozen_launch_root / "frozen.json").unlink()
    cfg = cfg_factory()
    monkeypatch.setattr(subprocess, "run", lambda *args, **kw: pytest.fail("reached scheduler"))
    with pytest.raises(RuntimeError, match="requires a frozen snapshot"):
        frozen_launcher["main"]([
            "train", "+pilot=smoke", f"exp={cfg.exp}", f"ablation={cfg.ablation}",
            f"log_path={cfg.log_path}", f"output_root={tmp_path / 'outputs'}",
        ])
    assert not (tmp_path / "outputs" / cfg.exp / "slurm").exists()


@pytest.mark.parametrize("field,index", [
    ("missing", None), ("reader_selected", 0), ("excluded", 0), ("reader_selected", 1), ("excluded", 1),
])
def test_reviewed_pairs_must_support_active_exclusions(cfg_factory, pilot_cache, local_trainer, field, index):
    from shape_rl import train

    cfg = cfg_factory(overrides=["+pilot=train", "objective.estimator.weight=.1", *pilot_cache])
    path = Path(cfg.data.train.answer_diverse.reader_training_list)
    record = json.loads(path.read_text())
    record["reviewed_pairs"].append(dict(
        prompt_id="unused", reason="Twin was not selected.", reader_prompt_id="unselected",
        reader_selected=False, excluded=False,
    ))
    if field == "missing":
        del record["reviewed_pairs"]
    else:
        record["reviewed_pairs"][index][field] = not record["reviewed_pairs"][index][field]
    path.write_text(json.dumps(record))
    cfg.exclusion_list_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="reviewed|exclusion|reader_selected"):
        train.run(cfg)
    local_trainer[0].train.assert_not_called()


@pytest.mark.parametrize("entry", ["train", "eval"])
@pytest.mark.parametrize("change", ["missing pin", "changed bytes"])
def test_fresh_entry_requires_readout_pin(cfg_factory, pilot_cache, local_trainer, monkeypatch, entry, change):
    from omegaconf import open_dict
    from shape_rl import evaluate, train

    cfg = cfg_factory(entry, overrides=[f"+pilot={entry}", "objective.estimator.weight=.1", *pilot_cache])
    if change == "missing pin":
        with open_dict(cfg):
            del cfg.readout_sha256
    else:
        Path(cfg.objective.estimator.readout).write_bytes(b"unreviewed statistics")
    monkeypatch.setattr(evaluate, "first_box_eval", lambda *args: pytest.fail("dispatched evaluation"))
    with pytest.raises(ValueError, match="readout.*digest|readout.*sha256"):
        (train.run if entry == "train" else evaluate.run)(cfg)
    local_trainer[0].train.assert_not_called()


def test_like_rejects_edited_reviewed_bytes(selection_record, tmp_path, monkeypatch):
    args, _, record = selection_record
    digest = hashlib.sha256(record.read_bytes()).hexdigest()
    record.write_text(record.read_text() + "\n")
    next_reader = tmp_path / "reader-2.pt"
    torch.save({"args": args}, next_reader)
    with pytest.raises(ValueError, match="record digest differs from --like-sha256"):
        reader_list_builder(monkeypatch)(tmp_path / "unused.json", next_reader, like=record, like_sha256=digest)


@pytest.mark.parametrize("link", ["eval", "checkpoint-1"])
def test_eval_requeue_refuses_home_output_symlink(cfg_factory, saved_policy, pilot_cache, monkeypatch, link):
    from shape_rl import evaluate

    cfg = cfg_factory("eval", overrides=["+pilot=eval", "ckpt=checkpoint-1", *pilot_cache])
    destination = saved_policy.parent / "eval"
    if link == "checkpoint-1":
        destination.mkdir()
        destination /= link
    destination.symlink_to(Path.home(), target_is_directory=True)
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    monkeypatch.setattr(evaluate, "first_box_eval", lambda *args: pytest.fail("dispatched evaluation"))
    with pytest.raises(ValueError, match="evaluation output escapes"):
        evaluate.run(cfg)
