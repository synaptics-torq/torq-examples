# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Speaker turns from a powerset segmentation model and RedimNet, with the algorithm of
pyannote/speaker-diarization-3.1.

All positions are in 16 kHz samples. The pipeline is:

  1. ``chunk_starts``      10 s chunks with a fixed step. The segmentation model gives up
                           to 3 local speakers for each chunk (``local_speakers``).
  2. ``embedding_inputs``  RedimNet inputs for each (chunk, local speaker), from the
                           samples where that speaker speaks alone.
  3. ``cluster``           centroid-linkage clustering of the embeddings, then each local
                           speaker of each chunk goes to one cluster (a global speaker).
  4. ``build_turns``       the chunks go back on the timeline of the file, and runs of
                           one speaker become turns. Two speakers can speak at the same time.

The segmentation models have different frame grids (``FrameGrid``). The number of
frames of a chunk tells which grid an output uses (``frame_grid``).

Only NumPy is used, so this runs on the board without SciPy or scikit-learn.
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

SAMPLE_RATE = 16000
CHUNK       = 10 * SAMPLE_RATE


@dataclass(frozen=True)
class FrameGrid:
    """The output frames of a segmentation model for one 10 s chunk."""
    num_frames: int   # frames in a chunk
    step:       int   # samples from one frame to the next
    dur:        int   # samples of one frame

    def centre(self, frame):
        """The centre sample of ``frame``: the boundary of a turn that starts or ends there."""
        return frame * self.step + self.dur // 2

    def count(self, num_samples: int) -> int:
        """Frames of ``num_samples`` of audio."""
        return int(np.ceil((num_samples - self.dur) / self.step)) + 1


# segmentation-3.0: 589 frames, step 270 samples, receptive field 991 samples.
SEG30_GRID = FrameGrid(589, 270, 991)
# MelResNet34 (v7) and MelFastDiaPer (v8): 500 frames of 20 ms.
MEL_GRID = FrameGrid(500, 320, 320)


def frame_grid(num_frames: int) -> FrameGrid:
    """The grid of a segmentation output with ``num_frames`` frames for each chunk."""
    return {g.num_frames: g for g in (SEG30_GRID, MEL_GRID)}[num_frames]


# Powerset classes of 3 speakers with at most 2 at a time, in pyannote order.
POWERSET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                     [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.uint8)
MIN_CLEAN_FRAMES = 3     # with fewer frames alone, embed all frames of the speaker
MIN_ACTIVE_RATIO = 0.2   # clean speech in a chunk that an embedding needs for clustering


@dataclass
class Turn:
    start:   int   # first sample
    end:     int   # one past the last sample
    speaker: int   # 0-based speaker index, in order of first appearance


# ── Segmentation ─────────────────────────────────────────────────────────────

def chunk_starts(num_samples: int, step: int) -> np.ndarray:
    """Chunk starts as in pyannote: full chunks, then one zero-padded chunk at the end."""
    last_full = max(num_samples - CHUNK, 0)
    starts = list(range(0, last_full + 1, step))
    if starts[-1] + CHUNK < num_samples:
        starts.append(starts[-1] + step)
    return np.asarray(starts, dtype=np.int64)


def chunk_audio(audio: np.ndarray, start: int) -> np.ndarray:
    piece = audio[start:start + CHUNK]
    return np.pad(piece, (0, CHUNK - len(piece)))


def local_speakers(logits: np.ndarray) -> np.ndarray:
    """Powerset logits (chunks, frames, 7) to binary local speaker activity
    (chunks, frames, 3)."""
    return POWERSET[np.argmax(logits, axis=-1)]


# ── Embedding inputs ─────────────────────────────────────────────────────────

def _sample_mask(frame_mask: np.ndarray) -> np.ndarray:
    """Frame activity to sample activity: each sample takes the frame with the nearest centre."""
    grid = frame_grid(len(frame_mask))
    frame = np.rint((np.arange(CHUNK) - grid.dur / 2) / grid.step).astype(np.int64)
    return frame_mask[np.clip(frame, 0, grid.num_frames - 1)].astype(bool)


def _speaker_samples(chunk: np.ndarray, seg: np.ndarray, speaker: int) -> np.ndarray:
    """Samples where ``speaker`` speaks alone, or all its samples if it never speaks alone."""
    clean = seg[:, speaker] * (seg.sum(axis=1) < 2)
    mask = clean if clean.sum() > MIN_CLEAN_FRAMES else seg[:, speaker]
    return chunk[_sample_mask(mask)]


def _pieces(samples: np.ndarray, win: int, max_pieces: int) -> list[np.ndarray]:
    """``win``-sample model inputs: up to ``max_pieces`` pieces, or the samples
    repeated to ``win`` when there are fewer."""
    if len(samples) < win:
        return [np.resize(samples, win)]
    count = min(len(samples) // win, max_pieces)
    return [samples[i * win:(i + 1) * win] for i in range(count)]


def embedding_inputs(audio: np.ndarray, starts: np.ndarray, seg: np.ndarray, win: int,
                     max_pieces: int) -> tuple[np.ndarray, np.ndarray]:
    """RedimNet inputs (n, win) for all active (chunk, local speaker) pairs, and the
    pair of each input as ``chunk * 3 + speaker``."""
    inputs, owners = [], []
    for c, start in enumerate(starts):
        chunk = chunk_audio(audio, start)
        for speaker in np.flatnonzero(seg[c].any(axis=0)):
            pieces = _pieces(_speaker_samples(chunk, seg[c], speaker), win, max_pieces)
            inputs += pieces
            owners += [c * 3 + speaker] * len(pieces)
    return (np.asarray(inputs, dtype=np.float32).reshape(-1, win),
            np.asarray(owners, dtype=np.int64))


def combine_embeddings(rows: np.ndarray, owners: np.ndarray, num_chunks: int) -> np.ndarray:
    """(chunks, 3, dim): the mean of the L2-normalized embeddings of each pair; NaN for
    a local speaker that is not active."""
    rows = _normalize(rows.astype(np.float64))
    total = np.zeros((num_chunks * 3, rows.shape[1]))
    np.add.at(total, owners, rows)
    count = np.bincount(owners, minlength=num_chunks * 3)[:, None]
    with np.errstate(invalid="ignore"):
        return (total / count).reshape(num_chunks, 3, -1)


# ── Clustering ───────────────────────────────────────────────────────────────

def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1 - _normalize(a) @ _normalize(b).T


def _training_mask(seg: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """(chunk, speaker) pairs with enough clean speech for clustering, and an embedding."""
    single = seg.sum(axis=2, keepdims=True) == 1
    clean_frames = (seg * single).sum(axis=1)
    return (clean_frames >= MIN_ACTIVE_RATIO * seg.shape[1]) & ~np.isnan(emb).any(axis=2)


def _merged_row(d2: np.ndarray, sizes: np.ndarray, a: int, b: int) -> np.ndarray:
    """Lance-Williams update for centroid linkage: the squared distances from the
    centroid of clusters ``a`` and ``b`` to all clusters."""
    na, nb = sizes[a], sizes[b]
    return (na * d2[a] + nb * d2[b]) / (na + nb) - na * nb * d2[a, b] / (na + nb) ** 2


def centroid_linkage(x: np.ndarray) -> list[tuple[int, int, float]]:
    """Agglomerative clustering with centroid linkage on Euclidean distances (as SciPy
    ``linkage(method="centroid")``). Returns the merges (a, b, distance) in order;
    cluster ``len(x) + i`` is the result of merge ``i``.

    Each row keeps its nearest neighbour, so a merge does not search the full matrix."""
    n, x = len(x), x.astype(np.float64)
    sq = np.sum(x * x, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None] - 2 * x @ x.T, 0)
    np.fill_diagonal(d2, np.inf)
    nn = np.argmin(d2, axis=1)
    nn_d2 = d2[np.arange(n), nn]
    ids, sizes, merges = list(range(n)), np.ones(n), []
    for i in range(n - 1):
        a = int(np.argmin(nn_d2))
        a, b = sorted((a, int(nn[a])))
        merges.append((ids[a], ids[b], float(np.sqrt(d2[a, b]))))
        row = _merged_row(d2, sizes, a, b)
        row[a] = row[b] = np.inf
        d2[a], d2[:, a] = row, row
        d2[b], d2[:, b] = np.inf, np.inf
        ids[a], sizes[a], nn_d2[b] = n + i, sizes[a] + sizes[b], np.inf
        # Rows that pointed to a or b, and row a: search again. Other rows: a can be nearer.
        stale = np.flatnonzero((nn == a) | (nn == b))
        stale = stale[stale != b]
        closer = row < nn_d2
        nn[closer], nn_d2[closer] = a, row[closer]
        nn[stale] = np.argmin(d2[stale], axis=1)
        nn_d2[stale] = d2[stale, nn[stale]]
        nn[a] = np.argmin(d2[a])
        nn_d2[a] = d2[a, nn[a]]
    return merges


def _root(parent: list[int], i: int) -> int:
    while parent[i] != i:
        i = parent[i]
    return i


def _labels(parent: list[int], n: int) -> np.ndarray:
    """Cluster labels 0, 1, ... of the leaves, from the top node of each leaf."""
    return np.unique([_root(parent, i) for i in range(n)], return_inverse=True)[1]


def _cut_at_distance(merges: list[tuple[int, int, float]], n: int, threshold: float) -> np.ndarray:
    """Flat clusters as SciPy ``fcluster(criterion="distance")``: a cluster keeps a merge
    when no merge inside it is above ``threshold``."""
    parent = list(range(2 * n - 1))
    highest = [0.0] * (2 * n - 1)
    for i, (a, b, dist) in enumerate(merges):
        highest[n + i] = max(dist, highest[a], highest[b])
        if highest[n + i] <= threshold:
            parent[a] = parent[b] = n + i
    return _labels(parent, n)


def _cut_at_count(merges: list[tuple[int, int, float]], n: int, count: int) -> np.ndarray:
    """Flat clusters as SciPy ``fcluster(criterion="maxclust")``: undo the last merges
    until there are ``count`` clusters."""
    parent = list(range(2 * n - 1))
    for i, (a, b, _) in enumerate(merges[:n - count]):
        parent[a] = parent[b] = n + i
    return _labels(parent, n)


def _centroids(x: np.ndarray, labels: np.ndarray, keys: np.ndarray) -> np.ndarray:
    return np.stack([x[labels == k].mean(axis=0) for k in keys])


def _merge_small_clusters(x: np.ndarray, labels: np.ndarray, min_size: int) -> np.ndarray:
    """Move each cluster with fewer than ``min_size`` members to the nearest large cluster."""
    ids, sizes = np.unique(labels, return_counts=True)
    large, small = ids[sizes >= min_size], ids[sizes < min_size]
    if len(large) == 0:
        return np.zeros_like(labels)
    if len(small):
        dist = _cosine_distance(_centroids(x, labels, large), _centroids(x, labels, small))
        for k, target in zip(small, large[np.argmin(dist, axis=0)]):
            labels[labels == k] = target
    return np.unique(labels, return_inverse=True)[1]


def _cut_large_clusters(merges, n: int, num_speakers: int, min_size: int) -> np.ndarray:
    """The first tree cut (from the top) with ``num_speakers`` clusters of ``min_size``
    or more members."""
    for count in range(num_speakers, n + 1):
        labels = _cut_at_count(merges, n, count)
        if (np.bincount(labels) >= min_size).sum() >= num_speakers:
            return labels
    return labels


def _cluster_training(x: np.ndarray, threshold: float, min_cluster_size: int,
                      num_speakers: int | None) -> np.ndarray:
    """pyannote AgglomerativeClustering: centroid linkage of the normalized embeddings,
    then small clusters join the nearest large cluster."""
    if len(x) < 2:
        return np.zeros(len(x), dtype=np.int64)
    merges = centroid_linkage(x)
    # A single embedding is not a speaker, except in the first few windows of a stream
    min_size = min(min_cluster_size, max(2 if len(x) >= 4 else 1, round(0.1 * len(x))))
    if num_speakers:
        labels = _cut_large_clusters(merges, len(x), num_speakers, min_size)
    else:
        labels = _cut_at_distance(merges, len(x), threshold)
    return _merge_small_clusters(x, labels, min_size)


def _best_assignments(score: np.ndarray) -> np.ndarray:
    """For each chunk, the cluster of each of the 3 local speakers with the highest
    total score, with no cluster used twice (-2 = no cluster). ``score`` is
    (chunks, 3, clusters). With fewer than 3 clusters, some speakers get none."""
    num_clusters = score.shape[2]
    hard = np.full(score.shape[:2], -2, dtype=np.int64)
    if num_clusters >= 3:
        perms = np.array(list(permutations(range(num_clusters), 3)))
        total = sum(score[:, s, perms[:, s]] for s in range(3))
        hard[:] = perms[np.argmax(total, axis=1)]
        return hard
    perms = np.array(list(permutations(range(3), num_clusters)))
    total = sum(score[:, perms[:, k], k] for k in range(num_clusters))
    rows = perms[np.argmax(total, axis=1)]
    for k in range(num_clusters):
        hard[np.arange(len(score)), rows[:, k]] = k
    return hard


def cluster(seg: np.ndarray, emb: np.ndarray, threshold: float, min_cluster_size: int,
            num_speakers: int | None = None) -> np.ndarray:
    """The global speaker of each (chunk, local speaker) as a (chunks, 3) array; -2 for
    a local speaker with no speech.

    The embeddings with enough clean speech are clustered (centroid-linkage distance
    ``threshold``, or ``num_speakers`` large clusters). Then each local speaker goes
    to the nearest cluster centroid, with one cluster per speaker in a chunk."""
    keep = _training_mask(seg, emb)
    if keep.sum() < 2:
        centroids = np.nanmean(emb.reshape(-1, emb.shape[-1]), axis=0, keepdims=True)
    else:
        train = _normalize(emb[keep])
        labels = _cluster_training(train, threshold, min_cluster_size, num_speakers)
        centroids = _centroids(train, labels, np.arange(labels.max() + 1))
    flat = np.nan_to_num(emb.reshape(-1, emb.shape[-1]))
    score = 2 - _cosine_distance(flat, centroids).reshape(len(seg), 3, -1)
    score[np.isnan(emb).any(axis=2)] = np.nanmin(score)
    hard = _best_assignments(score)
    hard[seg.sum(axis=1) == 0] = -2
    return hard


# ── Turns ────────────────────────────────────────────────────────────────────

def _aggregate(per_chunk: np.ndarray, offsets: np.ndarray, num_frames: int, average: bool):
    """Sum (or mean) of chunk frame values on the frame grid of the file."""
    chunk_frames = per_chunk.shape[1]
    total = np.zeros((num_frames + chunk_frames,) + per_chunk.shape[2:], dtype=np.float64)
    hits = np.zeros(num_frames + chunk_frames)
    for values, off in zip(per_chunk, offsets):
        total[off:off + chunk_frames] += values
        hits[off:off + chunk_frames] += 1
    total, hits = total[:num_frames], hits[:num_frames]
    if average:
        total = total / np.maximum(hits, 1).reshape((-1,) + (1,) * (total.ndim - 1))
    return total


def _cluster_activity(seg: np.ndarray, hard: np.ndarray, num_clusters: int) -> np.ndarray:
    """(chunks, frames, clusters): the activity of the local speakers of each cluster."""
    out = np.zeros(seg.shape[:2] + (num_clusters,), dtype=np.float32)
    for speaker in range(3):
        chunks = np.flatnonzero(hard[:, speaker] >= 0)
        np.maximum.at(out, (chunks, slice(None), hard[chunks, speaker]), seg[chunks, :, speaker])
    return out


def _reconstruct(seg: np.ndarray, hard: np.ndarray, starts: np.ndarray, num_samples: int,
                 grid: FrameGrid):
    """Binary (frames, clusters): in each frame, the most active clusters. The number
    of clusters in a frame is the rounded mean of the local speaker counts."""
    num_frames = grid.count(num_samples)
    offsets = np.rint(starts / grid.step).astype(np.int64)
    num_clusters = max(int(hard.max()) + 1, 1)
    count = np.rint(_aggregate(seg.sum(axis=2), offsets, num_frames, average=True)).astype(int)
    activity = _aggregate(_cluster_activity(seg, hard, num_clusters), offsets, num_frames, False)
    return _top_clusters(count, activity)


def _top_clusters(count: np.ndarray, activity: np.ndarray) -> np.ndarray:
    """Binary (frames, clusters): the ``count`` most active clusters of each frame."""
    order = np.argsort(-activity, axis=1, kind="stable")
    binary = np.zeros_like(activity, dtype=np.uint8)
    for k in range(min(activity.shape[1], 3)):
        frames = np.flatnonzero(count > k)
        binary[frames, order[frames, k]] = 1
    return binary


def _binary_to_turns(binary: np.ndarray, grid: FrameGrid) -> list[Turn]:
    """Runs of 1 to turns, with frame centres as boundaries."""
    turns = []
    for k in range(binary.shape[1]):
        edges = np.diff(np.concatenate([[0], binary[:, k], [0]]).astype(int))
        for on, off in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            turns.append(Turn(int(grid.centre(on)), int(grid.centre(off)), k))
    return sorted(turns, key=lambda t: (t.start, t.speaker))


def _join_gaps(turns: list[Turn], max_gap: int) -> list[Turn]:
    """Join two turns of one speaker when the pause between them is ``max_gap`` or less."""
    last, joined = {}, []
    for turn in turns:
        prev = last.get(turn.speaker)
        if prev is not None and turn.start - prev.end <= max_gap:
            prev.end = max(prev.end, turn.end)
            continue
        last[turn.speaker] = turn
        joined.append(turn)
    return joined


def _renumber(turns: list[Turn]) -> list[Turn]:
    """Number the speakers 0, 1, ... in order of their first turn."""
    order = {}
    for turn in turns:
        turn.speaker = order.setdefault(turn.speaker, len(order))
    return turns


def build_turns(seg: np.ndarray, hard: np.ndarray, starts: np.ndarray, num_samples: int,
                max_gap: int, min_turn: int) -> list[Turn]:
    """Speaker turns in order of start. Turns of one speaker with a pause of
    ``max_gap`` samples or less join; then turns shorter than ``min_turn`` are removed."""
    grid = frame_grid(seg.shape[1])
    binary = _reconstruct(seg, hard, starts, num_samples, grid)
    turns = _join_gaps(_binary_to_turns(binary, grid), max_gap)
    return _renumber([t for t in turns if t.end - t.start >= min_turn])
