# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

"""One-person body-pose gestures and a local (or simulated) radio player."""

from __future__ import annotations

import math
from pathlib import Path


class GestureRecognizer:
    """Debounce fresh observations without identifying or tracking people."""

    _MISS_GRACE_NS = 200_000_000

    def __init__(self, keypoint_confidence_threshold=0.02):
        if not 0.0 <= keypoint_confidence_threshold <= 1.0:
            raise ValueError("keypoint confidence threshold must be between 0 and 1")
        self._keypoint_confidence_threshold = keypoint_confidence_threshold
        self._last_frame = None
        self._pose_valid = False
        self._reset()

    def _reset(self):
        self._armed = False
        self._candidate = None
        self._candidate_elapsed = 0
        self._last_valid_pose_ns = None
        self._missing_since = None

    def _pose(self, detections, frame_width):
        if len(detections) != 1 or len(detections[0]) != 3:
            return None
        points = detections[0][2]
        if len(points) != 17:
            return None
        ls, rs, lw, rw = (points[i] for i in (5, 6, 9, 10))  # COCO anatomical sides
        if any(
            len(p) != 3
            or not all(math.isfinite(v) for v in p)
            or p[2] < self._keypoint_confidence_threshold
            for p in (ls, rs, lw, rw)
        ):
            return None
        span = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
        if span < max(4, frame_width * 0.02):
            return None

        def raised(shoulder, wrist):
            height = (shoulder[1] - wrist[1]) / span
            if height >= 0.25:
                return True
            if height <= 0.05:
                return False
            return None  # dead band between raised and lowered

        left, right = raised(ls, lw), raised(rs, rw)
        if left is None or right is None:
            return "transition"
        if left and right:
            return "next track"
        if left:
            return "volume down"
        if right:
            return "volume up"
        return "neutral"

    @property
    def armed(self):
        return self._armed

    @property
    def pose_valid(self):
        """Whether the current observation has one usable set of body joints."""
        return self._pose_valid

    def update(self, detections, frame_info, frame_width):
        """Return at most one action per raise, after a stable pose hold."""
        if frame_info is None:
            raise ValueError("Gesture recognition requires fresh-frame metadata")
        previous = self._last_frame
        if previous is not None:
            if frame_info.sequence <= previous.sequence:
                return None
            if not 0 < frame_info.time_ns - previous.time_ns <= 250_000_000:
                self._reset()
        self._last_frame = frame_info

        if len(detections) > 1:
            self._pose_valid = False
            self._reset()
            return None

        pose = self._pose(detections, frame_width)
        if pose is None:
            self._pose_valid = False
            if self._missing_since is None:
                self._missing_since = frame_info.time_ns
            elif frame_info.time_ns - self._missing_since > self._MISS_GRACE_NS:
                self._reset()
            return None

        missed_frames = self._missing_since is not None
        if missed_frames and frame_info.time_ns - self._missing_since > self._MISS_GRACE_NS:
            self._reset()
        self._missing_since = None
        self._pose_valid = True

        if pose == "transition":
            self._candidate = None
            self._candidate_elapsed = 0
            self._last_valid_pose_ns = None
            return None
        if pose != self._candidate:
            self._candidate = pose
            self._candidate_elapsed = 0
        elif not missed_frames and self._last_valid_pose_ns is not None:
            self._candidate_elapsed += frame_info.time_ns - self._last_valid_pose_ns
        self._last_valid_pose_ns = frame_info.time_ns

        if pose == "neutral":
            if self._candidate_elapsed >= 200_000_000:
                self._armed = True
        elif self._armed and self._candidate_elapsed >= 400_000_000:
            self._armed = False
            return pose
        return None


class RadioPlayer:
    """Manage a playlist and its own volume; never change system volume."""

    def __init__(self, tracks=(), audio=None):
        self.tracks = tuple(tracks) or ("Track 1", "Track 2", "Track 3")
        self.audio = audio
        self.index = 0
        self.volume = 50

    @property
    def label(self):
        return f"{Path(self.tracks[self.index]).name} | Volume {self.volume}%"

    def start(self):
        if self.audio is not None:
            self.audio.set_volume(self.volume)
            self.audio.play(self.tracks[self.index])

    def apply(self, action):
        if action == "next track":
            self.index = (self.index + 1) % len(self.tracks)
            if self.audio is not None:
                self.audio.play(self.tracks[self.index])
        elif action in ("volume up", "volume down"):
            self.volume = max(0, min(100, self.volume + (10 if action == "volume up" else -10)))
            if self.audio is not None:
                self.audio.set_volume(self.volume)
        else:
            raise ValueError(f"Unknown radio action: {action}")

    def poll(self):
        if self.audio is not None and self.audio.ended():
            self.apply("next track")

    def close(self):
        if self.audio is not None:
            self.audio.close()


class GstAudio:
    """GStreamer playbin for local files. Poll its bus without a GLib loop."""

    def __init__(self):
        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except (ImportError, ValueError) as exc:
            raise RuntimeError("Radio audio requires PyGObject and GStreamer 1.0 bindings") from exc
        Gst.init(None)
        self._gst = Gst
        self._player = Gst.ElementFactory.make("playbin", None)
        if self._player is None:
            raise RuntimeError("GStreamer playbin is unavailable")

    def play(self, track):
        self._player.set_state(self._gst.State.NULL)
        self._player.set_property("uri", Path(track).resolve().as_uri())
        if self._player.set_state(self._gst.State.PLAYING) == self._gst.StateChangeReturn.FAILURE:
            raise RuntimeError(f"Could not play {track}")

    def set_volume(self, percentage):
        self._player.set_property("volume", percentage / 100)

    def ended(self):
        types = self._gst.MessageType
        message = self._player.get_bus().pop_filtered(types.ERROR | types.EOS)
        if message is None:
            return False
        if message.type == types.ERROR:
            error, _ = message.parse_error()
            raise RuntimeError(f"Radio audio: {error}")
        return message.type == types.EOS

    def close(self):
        self._player.set_state(self._gst.State.NULL)