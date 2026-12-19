# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""Streaming speaker diarization with a fixed delay.

The audio arrives as a stream. Every step, the segmentation model and RedimNet run on
the last 10 s window. Then ``IncrementalDiarizer`` runs the offline pipeline of
``segments`` again on all windows so far: the clustering, and the frame rule (the
rounded mean number of local speakers, and that number of the most active speakers).

A frame is final when the newest window ends ``latency`` frames after it. The delay
from speech to a final frame is ``latency`` plus at most one step.

Each new clustering can see the speakers better than the one before. The speakers
keep their ids: each new cluster takes the id of the speaker with which it shares the
most final frames. A speaker that loses all its frames (its cluster joins another
one for a time) keeps its last frames for this match, so that it gets its old id when
its cluster comes back. A new cluster that shares no final frames takes the id that
it does not use with the nearest centroid, when the cosine distance is below
``MATCH_DISTANCE``. When the new clustering changes the speakers of older final
frames, the update has them, so the caller can correct what it showed.

The clustering threshold is 0.1 higher in the first 10 minutes (see ``EARLY_EXTRA``):
with few embeddings, a higher threshold is better.

On the first 10 minutes of the AMI dev meetings (headset mix, 2 s step, 3 s delay),
the DER is 23.7 % for the speakers as first shown and 15.7 % after the corrections,
with 4.9 speaker ids per meeting (4 speakers). On 30 minutes: 21.7 % and 16.4 %.
A causal clustering that never changes a speaker (one centroid per speaker, updated
online) has 38.0 % at best (new-speaker cosine distance 0.2 to 1.0).
"""

from dataclasses import dataclass

import numpy as np

from segments import (SAMPLE_RATE, _aggregate, _cluster_activity, _cosine_distance, _normalize,
                      _top_clusters, cluster, frame_grid)

MATCH_DISTANCE = 0.6    # cosine; 0.3 to 0.8 give the same DER on AMI dev (4.3 to 5.0 ids)
# A short stream has few embeddings: the clustering threshold is EARLY_EXTRA higher up to
# EARLY_MINUTES, then it goes down to the given threshold at LATE_MINUTES.
EARLY_EXTRA, EARLY_MINUTES, LATE_MINUTES = 0.1, 10.0, 20.0


def _threshold_at(threshold: float, minutes: float) -> float:
    """The clustering threshold after ``minutes`` of stream (see ``EARLY_EXTRA``)."""
    late = min(1.0, max(0.0, (minutes - EARLY_MINUTES) / (LATE_MINUTES - EARLY_MINUTES)))
    return threshold + EARLY_EXTRA * (1 - late)


def _greedy_match(shared: np.ndarray, num_old: int) -> np.ndarray:
    """The old id of each new item, from ``shared`` (new, old) counts: the pairs with the
    most shared go first, one to one. A new item with no old id gets a new id."""
    shared = shared.astype(np.int64)
    ids = np.full(len(shared), -1)
    while shared.size:
        c, k = np.unravel_index(np.argmax(shared), shared.shape)
        if shared[c, k] <= 0:
            break
        ids[c] = k
        shared[c, :], shared[:, k] = -1, -1
    free = np.flatnonzero(ids < 0)
    ids[free] = num_old + np.arange(len(free))
    return ids


def _cluster_centroids(emb: np.ndarray, hard: np.ndarray) -> dict[int, np.ndarray]:
    """The mean normalized embedding of each cluster of ``hard`` (chunks, 3)."""
    flat, labels = emb.reshape(-1, emb.shape[-1]), hard.reshape(-1)
    ok = (labels >= 0) & ~np.isnan(flat).any(axis=1)
    x = _normalize(flat[ok])
    return {int(k): x[labels[ok] == k].mean(axis=0) for k in np.unique(labels[ok])}


@dataclass
class Update:
    """The frames that became final (``binary`` (frames, speakers), from frame
    ``first``), and the speakers of the older final frames when a new clustering
    changed them (else None)."""
    first: int
    binary: np.ndarray
    history: np.ndarray | None = None


class IncrementalDiarizer:
    """The offline pipeline again at each step, on all windows so far (see the module doc).

    ``threshold`` and ``min_cluster_size`` are those of ``segments.cluster``; the
    threshold is higher at the start of the stream (``_threshold_at``).
    ``max_speakers`` limits the number of clusters. ``latency`` is in frames.
    """

    def __init__(self, threshold: float, min_cluster_size: int, latency: int,
                 max_speakers: int | None = None):
        self.threshold = threshold
        self.min_cluster_size = min_cluster_size
        self.latency = latency
        self.max_speakers = max_speakers
        self.seg: list[np.ndarray] = []
        self.emb: list[np.ndarray] = []
        self.offsets: list[int] = []
        self.shown = np.zeros((0, 0), dtype=np.uint8)   # (final frames, speaker ids)
        self.memory = self.shown    # ``shown``; a speaker with no frames keeps its last ones
        self.centroids: dict[int, np.ndarray] = {}      # id -> centroid of its last cluster
        self._new_centroids: dict[int, np.ndarray] = {}  # cluster -> centroid, last clustering

    def push(self, seg: np.ndarray, emb: np.ndarray, offset: int) -> Update:
        """Add one window (frames, 3) and its embeddings (3, dim) that starts at frame
        ``offset`` (negative at the start of the stream)."""
        self.seg.append(seg)
        self.emb.append(emb)
        self.offsets.append(offset)
        end = offset + len(seg)
        return self._update(end, end - self.latency)

    def flush(self, num_frames: int) -> Update:
        """End of the stream: make all frames up to ``num_frames`` final."""
        return self._update(num_frames, num_frames)

    def _hard(self, seg: np.ndarray, emb: np.ndarray) -> np.ndarray:
        minutes = self.offsets[-1] * frame_grid(seg.shape[1]).step / SAMPLE_RATE / 60
        threshold = _threshold_at(self.threshold, minutes)
        hard = cluster(seg, emb, threshold, self.min_cluster_size)
        if self.max_speakers and hard.max() + 1 > self.max_speakers:
            hard = cluster(seg, emb, threshold, self.min_cluster_size, self.max_speakers)
        self._new_centroids = _cluster_centroids(emb, hard)
        return hard

    def _cluster_all(self, num_frames: int) -> np.ndarray:
        """Binary (frames, clusters) of the offline pipeline on all windows so far."""
        seg, emb = np.stack(self.seg), np.stack(self.emb)
        if np.isnan(emb).all():
            return np.zeros((num_frames, 0), dtype=np.uint8)
        hard = self._hard(seg, emb)
        offsets = np.asarray(self.offsets)
        pad = max(0, -int(offsets.min()))   # the first windows start before the stream
        clusters = max(int(hard.max()) + 1, 1)
        count = _aggregate(seg.sum(axis=2), offsets + pad, num_frames + pad, average=True)[pad:]
        activity = _aggregate(_cluster_activity(seg, hard, clusters), offsets + pad,
                              num_frames + pad, average=False)[pad:]
        return _top_clusters(np.rint(count).astype(int), activity)

    def _update(self, num_frames: int, upto: int) -> Update:
        done, old_ids = self.shown.shape
        if upto <= done:
            return Update(done, np.zeros((0, old_ids), dtype=np.uint8))
        binary = self._cluster_all(num_frames)[:upto]
        ids = _greedy_match(binary[:done].T.astype(np.int64) @ self.memory, old_ids)
        ids = self._match_lost(ids, old_ids)
        shown = np.zeros((len(binary), max([old_ids, *(ids + 1)])), dtype=np.uint8)
        shown[:, ids] = binary
        changed = not np.array_equal(shown[:done, :old_ids], self.shown) or shown[:done, old_ids:].any()
        self._remember(shown)
        self.centroids.update({int(k): self._new_centroids[c] for c, k in enumerate(ids)
                               if c in self._new_centroids})
        self.shown = shown
        return Update(done, shown[done:], shown[:done] if changed else None)

    def _remember(self, shown: np.ndarray):
        """The new ``memory``: ``shown``, and the old memory for the speakers that lost
        all their frames."""
        done = len(self.memory)
        lost = np.flatnonzero(~shown[:done, :self.memory.shape[1]].any(axis=0))
        memory = shown.copy()
        memory[:done, lost] = self.memory[:, lost]
        self.memory = memory

    def _match_lost(self, ids: np.ndarray, num_old: int) -> np.ndarray:
        """Give each new cluster (``ids`` >= ``num_old``) an old id that ``ids`` does not
        use, the nearest centroids first, when the cosine distance is below
        ``MATCH_DISTANCE`` (not ``threshold``: that one is Euclidean, on unit vectors).
        The other new clusters get new ids."""
        new = [c for c in np.flatnonzero(ids >= num_old) if c in self._new_centroids]
        lost = [k for k in self.centroids if k not in ids]
        if new and lost:
            dist = _cosine_distance(np.stack([self._new_centroids[c] for c in new]),
                                    np.stack([self.centroids[k] for k in lost]))
            while dist.min() < MATCH_DISTANCE:
                a, b = np.unravel_index(np.argmin(dist), dist.shape)
                ids[new[a]] = lost[b]
                dist[a, :], dist[:, b] = np.inf, np.inf
        free = np.flatnonzero(ids >= num_old)
        ids[free] = num_old + np.arange(len(free))
        return ids
