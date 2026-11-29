"""Group saved hidden states by try (one sampled response to a problem) and token position for training and scoring.
An ordinary state comes from the prompt and response prefix. A cue state also includes an appended answer prompt.
Each completed shard has a done marker, a meta row per try and an index row per (try, t). Within a shard, index.try
is the zero-based row number in meta. Row i of states belongs to row i of index. The other state axes are layer slot
and feature. g is the try number within its problem. t counts response tokens.
T1 gives the reference position at the end of the retained prefix. cat is the answer category (-1 for no answer),
and y1 is the try's grade.

N state rows, J tries, L layers, D hidden width.
"""
from dataclasses import dataclass
import glob
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_OUT_ROOT = Path('/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs')
A_ROOT = _OUT_ROOT / 'ssl-diag/anscat'
CF = _OUT_ROOT / 'cf-data/full'
_DAPO = _OUT_ROOT / 'ssl-diag/hard16c-dapo'
CAP = 16384
_CANDIDATE_SLOTS = 8
_UNMATCHED = _CANDIDATE_SLOTS
_NO_ANSWER = _CANDIDATE_SLOTS + 1


class PositionGroup(NamedTuple):
    rows_N: np.ndarray
    loss_N: np.ndarray


class FutureStates(NamedTuple):
    valid_N: np.ndarray
    states_ND: np.ndarray

    def bank(self, loss_rows):
        """Return indices into loss_rows and aligned future ordinary states when at least three rows qualify."""
        selected = np.flatnonzero(self.valid_N[loss_rows])
        if len(selected) >= 3:
            states_ND = self.states_ND[loss_rows[selected]]
            if np.isnan(states_ND[:, 0]).any():
                raise ValueError('eligible future row is missing its label vector')
            return selected, states_ND


@dataclass(frozen=True)
class Problem:
    try_rows_J: np.ndarray
    groups: dict[int, PositionGroup]
    reference_rows_J: np.ndarray
    first_J: np.ndarray
    split: str  # Split of the first retained try.
    tokens: int  # Sum of retained prefix lengths T1 across kept tries.
    loss_points: int


@dataclass(frozen=True)
class TrainingData:
    meta: pd.DataFrame
    tri_N: np.ndarray
    tt_N: np.ndarray
    t1_row_J: np.ndarray
    kept_J: np.ndarray
    first_J: np.ndarray
    pcode_J: np.ndarray
    states_ND: np.ndarray
    problems: dict[int, Problem]
    xmu_D: np.ndarray
    xsd_D: np.ndarray
    amu_D: np.ndarray
    asd_D: np.ndarray
    unm_grade: float
    future: FutureStates | None = None


class PointTask(NamedTuple):
    key: str
    prompt_ids: list[int]
    response_ids: list[int]
    positions: list[int]


class ReferenceTask(NamedTuple):
    key: tuple[str, int]
    prompt_ids: list[int]
    response_ids: list[int]
    position: int


def _future_shard(plain, shard, meta, index, horizon, label):
    """Match (prompt_id, g, t + horizon) in the ordinary cache. single reads that row's layer-32 state.
    mean512 reads the separately cached window mean for that row. Use only rows marked valid in the returned mask.
    """
    if not (plain / f'done_{shard}').is_file():
        raise FileNotFoundError(f'incomplete ordinary cache shard {plain}/{shard}')
    keys = ['prompt_id', 'g']
    ordinary_meta = pd.read_parquet(plain / f'meta_{shard}.parquet', columns=keys)
    ordinary = pd.read_parquet(plain / f'index_{shard}.parquet')
    try_J = pd.MultiIndex.from_frame(ordinary_meta).get_indexer(pd.MultiIndex.from_frame(meta[keys]))
    wanted = pd.MultiIndex.from_arrays([try_J[index['try']], index.t + horizon])
    row_N = pd.MultiIndex.from_frame(ordinary[['try', 't']]).get_indexer(wanted)
    valid_N = row_N >= 0
    filename = f'states_{shard}.npy'
    if label == 'mean512':
        saved_ND = np.load(plain.with_name('cache_plain_mean512_l32') / filename, mmap_mode='r')
    else:
        saved_ND = np.load(plain / filename, mmap_mode='r')[:, 3]
    states_ND = np.empty((len(index), saved_ND.shape[-1]), dtype=saved_ND.dtype)
    states_ND[valid_N] = saved_ND[row_N[valid_N]]
    return valid_N, states_ND


def _training_rows(cache: Path, horizon, label):
    metas, indices, states = [], [], []
    futures = []
    offset = 0
    files = sorted(cache.glob('meta_*.parquet'), key=lambda f: int(f.stem.split('_')[1]))
    for file in files:
        shard = file.stem.split('_')[1]
        if not (cache / f'done_{shard}').exists():
            continue
        meta = pd.read_parquet(file)
        index = pd.read_parquet(cache / f'index_{shard}.parquet')
        saved_NLD = np.load(cache / f'states_{shard}.npy', mmap_mode='r')
        # Cache slot 3 holds layer 32.
        states.append(np.asarray(saved_NLD[np.arange(len(index)), 3]))
        if horizon:
            futures.append(_future_shard(cache.with_name('cache_plain'), shard, meta, index, horizon, label))
        indices.append(index.assign(**{'try': index['try'] + offset}))
        metas.append(meta)
        offset += len(meta)
    future = FutureStates(*map(np.concatenate, zip(*futures))) if futures else None
    return pd.concat(metas, ignore_index=True), pd.concat(indices, ignore_index=True), np.concatenate(states), future


def _targets(meta: pd.DataFrame):
    target_J = np.zeros(len(meta), np.int64)
    unmatched = []
    for _, group in meta.groupby('prompt_id', sort=False):
        rows_J, cat_J = group.index.values, group.cat.values
        grade_J = group.y1.values.astype(float)
        real = sorted(set(cat_J) - {-1})
        for local, row in enumerate(rows_J):
            category = cat_J[local]
            if category == -1:
                target_J[row] = _NO_ANSWER
            elif ((cat_J == category) & (rows_J != row)).any():
                target_J[row] = real.index(category)
            else:
                target_J[row] = _UNMATCHED
                unmatched.append((meta.split.values[row], grade_J[local]))
    return meta.assign(target=target_J), unmatched


def _problems(cen_N, tri_N, tt_N, pcode_J, kept_J, first_J, t1_row_J, split_J, end_J):
    points_N = cen_N[tt_N[cen_N] < first_J[tri_N[cen_N]]]
    is_point_N = np.zeros(len(tt_N), bool)
    is_point_N[points_N] = True
    problems = {}
    for code, rows in pd.Series(cen_N).groupby(pcode_J[tri_N[cen_N]]):
        rows_N = rows.values
        if not is_point_N[rows_N].any():
            continue
        groups = {}
        for position, group in pd.Series(rows_N).groupby(tt_N[rows_N]):
            group_N = np.sort(group.values)
            if is_point_N[group_N].any():
                groups[int(position)] = PositionGroup(group_N, is_point_N[group_N])
        tries_J = np.flatnonzero((pcode_J == code) & kept_J)
        loss_points = sum(int(g.loss_N.sum()) for g in groups.values())
        problems[int(code)] = Problem(tries_J, groups, t1_row_J[tries_J], first_J[tries_J],
                                      split_J[tries_J[0]], int(end_J[tries_J].sum()), loss_points)
    return problems


def pool(cache: Path, future_horizon=0, future_label='single') -> TrainingData:
    """Keep answered tries with a state at T1. A positive, nonfinal position needs two kept tries at that position.
    All such peers can centre a prefix. Only rows before the first written answer contribute a loss (T1 if unknown).
    Future labels also require a matching ordinary row strictly before both the first answer and T1 at t + horizon.

    Compute xmu and xsd on all training rows eligible to centre a prefix, before applying the first-written-answer
    loss mask. amu and asd describe all kept training reference states.
    Each scale is the feature's population standard deviation plus 0.001. unm_grade averages training grades for
    answers that occur only once among the problem's tries in meta.
    """
    meta, index, states_ND, future = _training_rows(Path(cache), future_horizon, future_label)
    meta, unmatched = _targets(meta)
    tri_N, tt_N = index['try'].values, index.t.values
    end_J = meta.T1.values
    is_end_N = tt_N == end_J[tri_N]
    t1_row_J = np.full(len(meta), -1)
    t1_row_J[tri_N[is_end_N]] = np.flatnonzero(is_end_N)
    kept_J = (t1_row_J >= 0) & (meta.cat.values >= 0)

    written = pd.read_parquet(A_ROOT / 'readout/written.parquet').set_index(['prompt_id', 'g'])
    keys = pd.MultiIndex.from_arrays([meta.prompt_id.values, meta.g.values])
    written_J = written.t_written.reindex(keys).values
    first_J = np.where(
        np.nan_to_num(written_J, nan=-1) >= 0, written_J, end_J,
    ).astype(np.int64)
    if future is not None:
        future.valid_N[:] &= tt_N + future_horizon < np.minimum(first_J, end_J)[tri_N]
    pcode_J = pd.factorize(meta.prompt_id.values)[0]
    train_J = meta.split.values == 'train'

    candidates_N = np.flatnonzero(~is_end_N & kept_J[tri_N] & (tt_N > 0))
    key_N = pcode_J[tri_N[candidates_N]].astype(np.int64) * 100000 + tt_N[candidates_N]
    _, inverse_N, counts_N = np.unique(key_N, return_inverse=True, return_counts=True)
    cen_N = candidates_N[counts_N[inverse_N] > 1]
    stats_N = cen_N[train_J[tri_N[cen_N]]]
    xmu_D = states_ND[stats_N].astype(np.float32).mean(0)
    xsd_D = states_ND[stats_N].astype(np.float32).std(0) + 1e-3
    references_J = t1_row_J[kept_J & train_J]
    amu_D = states_ND[references_J].astype(np.float32).mean(0)
    asd_D = states_ND[references_J].astype(np.float32).std(0) + 1e-3
    problems = _problems(cen_N, tri_N, tt_N, pcode_J, kept_J, first_J, t1_row_J, meta.split.values, end_J)
    unm_grade = float(np.mean([grade for split, grade in unmatched if split == 'train']))
    return TrainingData(meta, tri_N, tt_N, t1_row_J, kept_J, first_J, pcode_J, states_ND,
                        problems, xmu_D, xsd_D, amu_D, asd_D, unm_grade, future)


def plant_marks(data: TrainingData, frac: float, acc: float, seed: int = 777) -> dict[int, int]:
    """Use 1 for an answer shared by another kept try and 0 for a unique answer.
    Flip each sampled mark with probability 1 - acc."""
    rng = np.random.default_rng(seed)
    pick_J = rng.random(len(data.meta)) < frac
    flip_J = rng.random(len(data.meta)) >= acc
    marks = {}
    for problem in data.problems.values():
        cats_J = data.meta.cat.values[problem.try_rows_J]
        for row, category in zip(problem.try_rows_J, cats_J):
            if pick_J[row]:
                matched = int((cats_J == category).sum() > 1)
                marks[int(row)] = matched ^ int(flip_J[row])
    return marks


def load_tries(prompt_ids, sources):
    """Map each prompt ID to its answer, prompt tokens, eight responses capped at CAP tokens, and their full lengths."""
    want, out, files = set(prompt_ids), {}, []
    if {'math', 'gsm8k'} & set(sources):
        files += sorted(glob.glob(f'{CF}/rollout/s*.prompts.parquet'))
    if 'dapo' in sources:
        files += sorted(glob.glob(f'{_DAPO}/rollout/s*.prompts.parquet'))
    for file in files:
        table = pq.read_table(file, columns=['prompt_id', 'answer', 'prompt_ids', 'sample_ids'],
                              filters=[('prompt_id', 'in', list(want))]).to_pandas()
        for row in table.itertuples():
            if row.prompt_id not in out and len(row.sample_ids) == 8:
                out[row.prompt_id] = (
                    row.answer, np.asarray(row.prompt_ids, np.int32),
                    [np.asarray(sample[:CAP], np.int32) for sample in row.sample_ids],
                    [len(sample) for sample in row.sample_ids],
                )
    return out


def comp_points() -> pd.DataFrame:
    files = sorted(glob.glob(str(A_ROOT / "points256r/points_*.parquet")))
    columns = ["prompt_id", "trace_id", "g", "t", "T1", "y1", "v_out"]
    points = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    points["v"] = [float(np.mean(np.asarray(x) == 1)) for x in points.v_out]
    first = pd.read_parquet(A_ROOT / "readout/comp_first.parquet").set_index("trace_id")
    points["first"] = first["first"].reindex(points.trace_id).values
    points["ans_len"] = first.ans_len.reindex(points.trace_id).values
    return points.sort_values(["trace_id", "t"]).reset_index(drop=True)


def _competition_meta(columns):
    files = glob.glob(str(A_ROOT / "cache/meta_*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files])


def _bench_flags():
    flags = pd.read_parquet(A_ROOT / "flags.parquet")
    return flags[flags["where"] == "bench"]


def _old_ends(prompt_ids, gs, ends):
    """Use the flagged end position for a development try when available, otherwise keep its supplied end."""
    corrections = _bench_flags().set_index(["prompt_id", "g"]).T1_new
    return [int(corrections.get((p, int(g)), t)) for p, g, t in zip(prompt_ids, gs, ends)]


def _competition_tasks():
    files = sorted(glob.glob(str(A_ROOT / "points256r/tries_*.parquet")))
    selected = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    points = []
    for row in selected.itertuples():
        positions = list(range(256, int(row.T1), 256))
        if positions:
            points.append(PointTask(row.trace_id, [int(v) for v in row.prompt_ids],
                                    [int(v) for v in row.resp], positions))
    anchors = pd.read_parquet(A_ROOT / "anchors/anchors_comp.parquet")
    source = _competition_meta(["prompt_id", "source"]).drop_duplicates("prompt_id")
    sources = set(source[source.prompt_id.isin(set(anchors.prompt_id))].source)
    return points, anchors, sources


def _old_tasks():
    points = pd.read_parquet(A_ROOT / "bench/bench_points.parquet")
    points = points[points.row.values >= 0]
    index = pd.read_parquet(f"{CF}/index.parquet", columns=["trace_id", "prompt_len"])
    index = index.drop_duplicates("trace_id").set_index("trace_id")
    files = sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))
    traces = pd.concat([pd.read_parquet(f, columns=["trace_id", "token_ids"]) for f in files])
    traces = traces[traces.trace_id.isin(set(points.trace_id))]
    traces = traces.drop_duplicates("trace_id").set_index("trace_id")
    tasks = []
    for trace_id, group in points.groupby("trace_id", sort=False):
        ids = [int(x) for x in traces.loc[trace_id, "token_ids"]]
        prompt_length = int(index.loc[trace_id, "prompt_len"])
        tasks.append(PointTask(trace_id, ids[:prompt_length], ids[prompt_length:],
                               sorted(int(t) for t in group.t.values)))

    anchors = pd.read_parquet(A_ROOT / "anchors/anchors_old.parquet")
    anchors["T1"] = _old_ends(anchors.prompt_id, anchors.g, anchors.T1)
    meta = pd.read_parquet(A_ROOT / "bench/bench_meta.parquet")
    return tasks, anchors, set(meta.source)


def tasks(which: str) -> tuple[list[PointTask], list[ReferenceTask]]:
    """Return prefix and final-state requests for development problems (old) or held-out competition problems (comp)."""
    points, anchors, sources = _competition_tasks() if which == "comp" else _old_tasks()
    tries = load_tries(list(anchors.prompt_id.unique()), sources)
    references = []
    for row in anchors.itertuples():
        references.append(ReferenceTask(
            (row.prompt_id, int(row.g)),
            [int(v) for v in tries[row.prompt_id][1]],
            [int(v) for v in tries[row.prompt_id][2][int(row.g)]], int(row.T1),
        ))
    return points, references


def _old_score_points():
    points = pd.read_parquet(A_ROOT / "bench/bench_points.parquet")
    points = points[points.row.values >= 0].reset_index(drop=True)
    index = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "v_out", "sample_idx"])
    selected = index.loc[points.row.values].reset_index(drop=True)
    points["prompt_id"], points["g"] = selected.prompt_id.values, selected.sample_idx.values
    points["v_out"] = selected.v_out.values
    points["v"] = [float(np.mean(np.asarray(x) == 1)) for x in points.v_out]
    points["T1"] = _old_ends(points.prompt_id, points.g, points.T1)
    first = pd.read_parquet(A_ROOT / "readout/bench_first.parquet").set_index("trace_id")
    points["first"] = first["first"].reindex(points.trace_id.values).values
    meta = pd.read_parquet(A_ROOT / "bench/bench_meta.parquet")[["prompt_id", "g", "cat", "y1"]]
    return points, meta


def score_points(which: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the points and try metadata. At each (trace_id, t), v is the fraction of continuation outcomes
    in v_out equal to 1. first locates the first answer. Join (prompt_id, g) to meta for the try's cat and y1."""
    if which != "comp":
        return _old_score_points()
    points = comp_points()
    meta = _competition_meta(["prompt_id", "g", "cat", "y1"])
    return points, meta[meta.prompt_id.isin(set(points.prompt_id.values))]
