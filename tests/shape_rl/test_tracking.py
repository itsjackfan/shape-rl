from shape_rl import tracking


def test_logger_on_log(cfg_factory, tmp_path, monkeypatch):
    logged = []
    logger = tracking.WandbLogger(cfg_factory(), tmp_path)
    monkeypatch.setattr(logger, "log", lambda m: logged.append(m))

    class State:
        global_step = 2

    logger.on_log(None, State(), None, logs={"loss": 1.0, "learning_rate": 1e-6, "num_tokens": 100.0, "kl": 0.1})
    State.global_step = 4
    logger.on_log(None, State(), None, logs={"loss": 0.5, "num_tokens": 300.0})
    first, second = logged
    assert first["train/loss"] == 1.0 and first["optim/lr"] == 1e-6 and first["policy/kl"] == 0.1
    assert first["progress/step"] == 2
    assert first["progress/num_tokens"] == 100.0 and "policy/num_tokens" not in first
    assert second["perf/tokens_per_sec"] > 0 and second["perf/steps_per_sec"] > 0
    assert (tmp_path / "wandb_id").exists()
    logger.finish()


def test_logger_recovers_token_throughput_after_missing_count(cfg_factory, tmp_path, monkeypatch):
    logged = []
    logger = tracking.WandbLogger(cfg_factory(), tmp_path)
    monkeypatch.setattr(logger, "log", logged.append)
    times = iter([1., 2., 3., 5.])
    monkeypatch.setattr(tracking.time, "perf_counter", lambda: next(times))

    class State:
        global_step = 0

    for step, tokens in enumerate([100., None, 300., 500.], start=1):
        State.global_step = step
        logs = {} if tokens is None else {"num_tokens": tokens}
        logger.on_log(None, State(), None, logs=logs)
    assert "perf/tokens_per_sec" not in logged[1]
    assert "perf/tokens_per_sec" not in logged[2]
    assert logged[2]["perf/steps_per_sec"] == 1.
    assert logged[3]["perf/tokens_per_sec"] == 100.
    assert logged[3]["perf/steps_per_sec"] == .5
    logger.finish()
