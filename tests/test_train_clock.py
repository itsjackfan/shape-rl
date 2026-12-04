"""Clock checkpoints retain policies around the comparator's elapsed update budget."""
from types import SimpleNamespace

from shape_rl.train import ClockCheckpoint


def test_clock_checkpoint_keeps_half_budget_through_crossing(monkeypatch):
    monkeypatch.setattr('shape_rl.train.broadcast_object_list', lambda values: values)
    callback = ClockCheckpoint(100.)
    state = SimpleNamespace(log_history=[])
    selected = []
    for duration in (20., 35., 30., 30., 10.):
        logs = {'step_time': duration}
        state.log_history.append(logs)
        control = SimpleNamespace(should_save=False)
        selected.append(callback.on_log(None, state, control, logs).should_save)
    assert selected == [False, True, True, True, False]
    control = SimpleNamespace(should_save=True)
    assert callback.on_log(None, state, control, {'loss': .2}).should_save
