"""N prefix rows, J tries, D features. Tensor oracles for the intermediate target."""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

from credit import data


def test_future_join_and_strict_cutoffs(tmp_path, monkeypatch):
    meta = pd.DataFrame(dict(prompt_id='p', g=range(6), cat=range(6), split='train',
                             y1=False, T1=[1024, 1024, 1024, 768, 1024, 1024]))
    cue, plain = tmp_path / 'cache_cue', tmp_path / 'cache_plain'
    means = tmp_path / 'cache_plain_mean512_l32'
    means.mkdir()
    for folder, tries in [(cue, meta), (plain, meta.iloc[::-1])]:
        folder.mkdir()
        tries.to_parquet(folder / 'meta_0.parquet', index=False)
        # Row order and local try numbers differ between the caches. Try 5 lacks its ordinary future.
        pairs = [(j, t) for j, row in enumerate(tries.itertuples()) for t in sorted({256, 768, row.T1})
                 if (folder, row.g, t) != (plain, 5, 768)]
        pd.DataFrame(pairs, columns=['try', 't']).to_parquet(folder / 'index_0.parquet')
        if folder == plain:
            vectors = np.array([[tries.iloc[j].g, t] for j, t in pairs], dtype=np.float16)
            np.save(means / 'states_0.npy', vectors)
        (folder / 'done_0').touch()
    (tmp_path / 'readout').mkdir()
    meta.assign(t_written=[900, 900, 900, 900, 768, 900]).to_parquet(tmp_path / 'readout/written.parquet')
    monkeypatch.setattr(data, 'A_ROOT', tmp_path)
    pooled = data.pool(cue, 512)
    rows = pooled.problems[0].groups[256].rows_N
    selected, vectors = pooled.future.bank(rows[::-1])
    np.testing.assert_array_equal(selected, [3, 4, 5])
    np.testing.assert_array_equal(vectors, [[2, 768], [1, 768], [0, 768]])
    assert pooled.future.bank(rows[1:]) is None


def test_window_mean_follows_try_and_position_across_shards(tmp_path):
    script = Path(__file__).parents[2] / 'src/credit_studies/intermediate_target/future_window_means.py'
    build = runpy.run_path(str(script))['build_means']
    source, plain, output = (tmp_path / name for name in ('cache', 'cache_plain', 'cache_plain_mean512_l32'))
    tries = [('p', 0), ('q', 0), ('p', 1)]
    source.mkdir()
    plain.mkdir()

    def shard(folder, number, identities, pairs):
        pd.DataFrame(identities, columns=['prompt_id', 'g']).to_parquet(folder / f'meta_{number}.parquet')
        pd.DataFrame(pairs, columns=['try', 't']).to_parquet(folder / f'index_{number}.parquet')
        (folder / f'done_{number}').touch()

    for number, ticks in [(2, range(8, -1, -1)), (1, range(17, 8, -1))]:
        pairs = [(i, 256 + 32 * k) for k in ticks for i in range(3) if (i, k) != (2, 3)]
        shard(source, number, tries, pairs)
        vectors = np.zeros((len(pairs), 4, 2), np.float16)
        vectors[:, 3] = [[(t - 256) // 32 + 20 * i, 12000] for i, t in pairs]
        np.save(source / f'states_{number}.npy', vectors)

    shard(plain, 8, tries[::-1], [(0, 768), (2, 768)])
    shard(plain, 4, tries[1:2], [(0, 768)])
    assert build(source, plain, output, layer=32, batch_size=3) == (3, 1)
    saved = np.load(output / 'states_8.npy')
    assert saved.dtype == np.float16
    np.testing.assert_array_equal(saved, [[np.nan, np.nan], [8.5, 12000]])
    np.testing.assert_array_equal(np.load(output / 'states_4.npy'), [[28.5, 12000]])
    identities = pd.read_parquet(output / 'rows_8.parquet')
    assert list(identities.itertuples(index=False, name=None)) == [('p', 1, 768), ('p', 0, 768)]

    meta = pd.DataFrame(tries, columns=['prompt_id', 'g'])
    index = pd.DataFrame({'try': [0, 2], 't': 256})
    valid, labels = data._future_shard(plain, '8', meta, index, 512)
    assert valid.all()
    np.testing.assert_array_equal(labels, saved[::-1])
    unchanged = (output / 'states_8.npy').stat()
    (output / 'states_4.npy').unlink()
    assert build(source, plain, output) == (1, 0)
    assert (output / 'states_8.npy').stat().st_mtime_ns == unchanged.st_mtime_ns
    np.testing.assert_array_equal(np.load(output / 'states_4.npy'), [[28.5, 12000]])


def test_future_label_rejects_a_try_in_another_shard(tmp_path):
    import pytest

    plain = tmp_path / 'cache_plain'
    plain.mkdir()
    meta = pd.DataFrame({'prompt_id': ['p'], 'g': [0]})
    ordinary_meta = pd.DataFrame({'prompt_id': ['q'], 'g': [0]})
    ordinary_meta.to_parquet(plain / 'meta_0.parquet')
    pd.DataFrame({'try': [0], 't': [768]}).to_parquet(plain / 'index_0.parquet')
    (plain / 'done_0').touch()
    means = tmp_path / 'cache_plain_mean512_l32'
    means.mkdir()
    np.save(means / 'states_0.npy', np.array([[1., 2.]]))
    with pytest.raises(ValueError, match='try identities'):
        data._future_shard(plain, '0', meta, pd.DataFrame({'try': [0], 't': [256]}), 512)


def test_future_label_checks_recorded_row_identity(tmp_path):
    import pytest

    plain = tmp_path / 'cache_plain'
    plain.mkdir()
    meta = pd.DataFrame({'prompt_id': ['p'], 'g': [0]})
    meta.to_parquet(plain / 'meta_0.parquet')
    pd.DataFrame({'try': [0], 't': [768]}).to_parquet(plain / 'index_0.parquet')
    (plain / 'done_0').touch()
    means = tmp_path / 'cache_plain_mean512_l32'
    means.mkdir()
    np.save(means / 'states_0.npy', np.array([[1., 2.]]))
    for changed in ({'prompt_id': 'q'}, {'g': 1}, {'t': 1024}):
        identity = dict(prompt_id='p', g=0, t=768)
        identity.update(changed)
        pd.DataFrame([identity]).to_parquet(means / 'rows_0.parquet')
        with pytest.raises(ValueError, match='row identities'):
            data._future_shard(plain, '0', meta, pd.DataFrame({'try': [0], 't': [256]}), 512)


def test_future_label_rejects_invalid_local_try_indices(tmp_path):
    import pytest

    plain = tmp_path / 'cache_plain'
    plain.mkdir()
    meta = pd.DataFrame({'prompt_id': ['p'], 'g': [0]})
    meta.to_parquet(plain / 'meta_0.parquet')
    (plain / 'done_0').touch()
    means = tmp_path / 'cache_plain_mean512_l32'
    means.mkdir()
    np.save(means / 'states_0.npy', np.array([[1., 2.]]))
    for cue_try, ordinary_try in [(-1, 0), (0, -1), (1, 0), (0, 1)]:
        pd.DataFrame({'try': [ordinary_try], 't': [768]}).to_parquet(plain / 'index_0.parquet')
        index = pd.DataFrame({'try': [cue_try], 't': [256]})
        with pytest.raises(ValueError, match='invalid local try index'):
            data._future_shard(plain, '0', meta, index, 512)
