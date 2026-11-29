"""Extraction identity must match the requested reader before saved states are scored."""
import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from credit import evaluate


@pytest.mark.parametrize('mismatch', ['checkpoint', 'shard_checkpoint', 'world_size', 'missing_rank', 'mixed'])
def test_score_rejects_inconsistent_extraction(tmp_path, monkeypatch, mismatch):
    checkpoint, readout = _score_inputs(tmp_path, monkeypatch)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    metadata = dict(checkpoint_sha256=digest, world_size=2)
    _shard(tmp_path, 0, metadata)
    changes = {'shard_checkpoint': {'checkpoint_sha256': 'another checkpoint'},
               'world_size': {'world_size': 3}}
    metadata.update(changes.get(mismatch, {}))
    if mismatch == 'mixed':
        metadata = {}
    if mismatch != 'missing_rank':
        _shard(tmp_path, 1, metadata)
    if mismatch == 'checkpoint':
        torch.save({'readout': torch.tensor([2., 0., 1., 0., -2.])}, checkpoint)
    with pytest.raises(ValueError, match='checkpoint|process|provenance'):
        evaluate.main(['score', 'old', str(tmp_path), str(readout), str(checkpoint), str(tmp_path / 'score.json')])


@pytest.mark.parametrize('recorded', [False, True])
def test_score_accepts_matching_and_legacy_extractions(tmp_path, monkeypatch, recorded):
    checkpoint, readout = _score_inputs(tmp_path, monkeypatch)
    metadata = {}
    if recorded:
        metadata = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), world_size=1)
    _shard(tmp_path, 0, metadata)
    evaluate.main(['score', 'old', str(tmp_path), str(readout), str(checkpoint), str(tmp_path / 'score.json')])
    with np.load(tmp_path / 'score.values.npz', allow_pickle=True) as values:
        assert np.isfinite(values['on']).all()


def _score_inputs(folder, monkeypatch):
    points = pd.DataFrame(dict(prompt_id='p', trace_id=['p0', 'p1', 'p2'], g=range(3),
                               t=256, first=1024, T1=1024, v=0.5, v_out=[[0, 1] * 4] * 3))
    meta = pd.DataFrame(dict(prompt_id='p', g=range(3), cat=[0, 1, 1], y1=[0., 1., 1.]))
    monkeypatch.setattr(evaluate, 'score_points', lambda which: (points, meta))
    checkpoint, readout = folder / 'reader.pt', folder / 'readout.pt'
    coefficients = np.array([1., 0., 1., 0., -2.])
    torch.save({'readout': torch.tensor(coefficients)}, checkpoint)
    torch.save(dict(xmu=np.zeros(2), xsd=np.ones(2), amu=np.zeros(2), asd=np.ones(2),
                    params=coefficients, comparator=coefficients, unm_grade=0.5), readout)
    return checkpoint, readout


def _shard(folder, rank, metadata):
    states = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    np.savez(folder / f'states_old_{rank}.npz', keys=['p0', 'p1', 'p2'], ts=[256] * 3,
             on=states, off=states, akeys_p=['p'] * 3, akeys_g=range(3), aon=states, aoff=states, **metadata)


def test_extraction_records_checkpoint_and_process_count(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from credit import encoder, extract
    import torch.distributed as dist

    checkpoint = tmp_path / 'reader.pt'
    torch.save({}, checkpoint)
    monkeypatch.setattr(encoder, 'extraction_encoder', lambda *args: SimpleNamespace(width=2))
    monkeypatch.setattr(extract, 'extraction_device', lambda: ('cpu', 0, 3))
    monkeypatch.setattr(extract, 'tasks', lambda which: ([], []))
    monkeypatch.setattr(dist, 'barrier', lambda: None)
    monkeypatch.setattr(dist, 'destroy_process_group', lambda: None)
    path = extract.extract('old', checkpoint, tmp_path)
    with np.load(path) as shard:
        assert str(shard['checkpoint_sha256']) == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert int(shard['world_size']) == 3


def test_score_binds_digest_to_loaded_checkpoint_during_replacement(tmp_path, monkeypatch):
    checkpoint, readout = _score_inputs(tmp_path, monkeypatch)
    replacement = tmp_path / 'replacement.pt'
    torch.save({'readout': torch.tensor([2., 0., 1., 0., -2.])}, replacement)
    digest = hashlib.sha256(replacement.read_bytes()).hexdigest()
    _shard(tmp_path, 0, dict(checkpoint_sha256=digest, world_size=1))
    load = torch.load

    def replace_after_load(source, **kwargs):
        saved = load(source, **kwargs)
        if str(getattr(source, 'name', source)) == str(checkpoint):
            replacement.replace(checkpoint)
        return saved

    monkeypatch.setattr(torch, 'load', replace_after_load)
    with pytest.raises(ValueError, match='checkpoint'):
        evaluate.main(['score', 'old', str(tmp_path), str(readout), str(checkpoint), str(tmp_path / 'score.json')])
