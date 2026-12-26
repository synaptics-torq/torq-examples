# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

import json
from unittest.mock import Mock
from urllib.request import urlopen

import pytest

from pose_estimation.src.gesture_radio import GestureRecognizer, RadioPlayer
from pose_estimation.src.radio_dashboard import RadioDashboard
from utils.video import FrameGrabber, FrameInfo


def pose(*, left=False, right=False, confidence=1.0, x=100):
    points = [(0, 0, 0)] * 17
    points[5], points[6] = (x, 130, 1), (x + 80, 130, 1)
    points[11], points[12] = (x, 210, 1), (x + 80, 210, 1)
    points[9] = (x, 185 if left else 220, confidence)
    points[10] = (x + 80, 185 if right else 220, confidence)
    return (None, 1, points)


def transition_pose():
    points = [(0, 0, 0)] * 17
    points[5], points[6] = (100, 130, 1), (180, 130, 1)
    points[11], points[12] = (100, 210, 1), (180, 210, 1)
    points[9], points[10] = (100, 198, 1), (180, 198, 1)
    return (None, 1, points)


class Observations:
    def __init__(self):
        self.recognizer = GestureRecognizer()
        self.seq = 0
        self.ms = 0

    def frame(self, detections, ms=100):
        self.seq += 1
        self.ms += ms
        return self.recognizer.update(detections, FrameInfo(self.seq, self.ms * 1_000_000), 640)

    def hold(self, *detections, count=6):
        return [action for _ in range(count) if (action := self.frame(detections)) is not None]


@pytest.mark.parametrize("left,right,expected", [
    (True, False, "volume down"), (False, True, "volume up"), (True, True, "next track"),
])
def test_gesture_fires_once_until_neutral(left, right, expected):
    session = Observations()
    raised = pose(left=left, right=right)
    assert session.hold(raised) == []  # never start armed
    assert session.hold(pose()) == []
    assert session.hold(raised, count=20) == [expected]
    assert session.hold(raised) == []
    session.hold(pose())
    assert session.hold(raised) == [expected]


def test_wrist_above_hip_is_enough_even_below_shoulder():
    session = Observations()
    neutral = pose()
    raised = pose(right=True)
    assert raised[2][10][1] > raised[2][6][1]  # wrist remains below shoulder
    assert raised[2][10][1] < raised[2][12][1]  # wrist is above hip
    session.hold(neutral)
    assert session.hold(raised, count=20) == ["volume up"]


def test_brief_one_hand_before_two_does_not_change_volume():
    session = Observations()
    session.hold(pose())
    assert session.hold(pose(right=True), count=3) == []
    assert session.hold(pose(right=True, left=True)) == ["next track"]


@pytest.mark.parametrize("interruption", [(pose(), pose(x=400)),])
def test_loss_or_ambiguity_requires_rearming(interruption):
    session = Observations()
    session.hold(pose())
    assert session.hold(pose(right=True), count=3) == []
    assert session.frame(interruption) is None
    assert session.hold(pose(right=True)) == []
    session.hold(pose())
    assert session.hold(pose(right=True)) == ["volume up"]


def test_brief_detection_dropouts_do_not_cancel_or_advance_gesture_hold():
    session = Observations()
    session.hold(pose())
    assert session.hold(pose(right=True), count=3) == []
    assert session.frame([]) is None
    assert session.hold(pose(right=True), count=2) == []
    assert session.hold(pose(right=True), count=2) == ["volume up"]


def test_prolonged_detection_loss_resets_and_requires_neutral_rearm():
    session = Observations()
    session.hold(pose())
    session.hold(pose(right=True), count=3)
    for _ in range(4):
        session.frame([])
    assert not session.recognizer.armed
    assert session.hold(pose(right=True)) == []
    session.hold(pose())
    assert session.hold(pose(right=True)) == ["volume up"]


def test_low_confidence_keypoint_dropout_is_tolerated_briefly():
    session = Observations()
    session.hold(pose())
    assert session.hold(pose(right=True), count=3) == []
    assert session.frame([pose(right=True, confidence=0.01)]) is None
    assert session.hold(pose(right=True), count=2) == []
    assert session.hold(pose(right=True), count=2) == ["volume up"]


def test_keypoint_confidence_threshold_is_configurable():
    session = Observations()
    session.recognizer = GestureRecognizer(keypoint_confidence_threshold=0.4)
    assert session.frame([pose(confidence=0.1)]) is None
    assert not session.recognizer.pose_valid


def test_hip_confidence_is_required_for_gesture_geometry():
    session = Observations()
    points = list(pose()[2])
    points[11] = (100, 210, 0.01)
    assert session.frame([(None, 1, points)]) is None
    assert not session.recognizer.pose_valid


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_keypoint_confidence_threshold_must_be_probability(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        GestureRecognizer(keypoint_confidence_threshold=threshold)


def test_ambiguous_wrist_height_restarts_gesture_hold():
    session = Observations()
    session.hold(pose())
    assert session.hold(pose(right=True), count=3) == []
    assert session.frame([transition_pose()]) is None
    assert session.hold(pose(right=True), count=3) == []
    assert session.hold(pose(right=True), count=2) == ["volume up"]


def test_duplicate_frames_and_stale_gaps_do_not_advance_hold():
    session = Observations()
    session.hold(pose())
    assert session.frame([pose(right=True)]) is None
    for offset in range(1, 8):
        assert session.recognizer.update(
            [pose(right=True)], FrameInfo(session.seq, (session.ms + offset * 100) * 1_000_000), 640,
        ) is None
    assert session.frame([pose(right=True)], ms=400) is None
    assert session.hold(pose(right=True)) == []


def test_single_operator_can_move_without_tracking():
    session = Observations()
    session.hold(pose())
    events = [session.frame([pose(left=True, x=x)]) for x in range(100, 400, 50)]
    assert [event for event in events if event] == ["volume down"]


def test_grabber_reports_fresh_frame_once_and_capture_end():
    # Drive capture synchronously, checking the saved interleaved snapshots.
    cap = Mock()
    observed = []
    frame = Mock()

    def read():
        if not observed:
            observed.append(grabber.read_new(0))
            return True, frame
        observed.extend((grabber.read_new(0), grabber.read_new(1)))
        return False, None

    cap.read.side_effect = read
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("utils.video.threading.Thread", Mock())
        grabber = FrameGrabber(cap)
    grabber._run()
    assert observed[0] == (None, None, False)
    assert observed[1][0] is frame.copy.return_value
    assert observed[1][1].sequence == 1
    assert observed[1][1].time_ns > 0
    assert observed[2] == (None, None, False)
    assert grabber.read_new(1) == (None, None, True)


def test_simulated_player_clamps_volume_and_wraps_tracks():
    player = RadioPlayer()
    for _ in range(10):
        player.apply("volume up")
    assert player.volume == 100
    for _ in range(12):
        player.apply("volume down")
    assert player.volume == 0
    assert player.label == "Track 1 | Volume 0%"
    player.apply("next track")
    assert player.label == "Track 2 | Volume 0%"
    for _ in range(2):
        player.apply("next track")
    assert player.label == "Track 1 | Volume 0%"


def test_radio_dashboard_serves_latest_player_state(monkeypatch):
    clock = Mock(return_value=100)
    monkeypatch.setattr("pose_estimation.src.radio_dashboard.monotonic", clock)
    player = RadioPlayer()
    with RadioDashboard(0) as dashboard:
        url = f"http://127.0.0.1:{dashboard.port}"

        def state():
            with urlopen(url + "/state", timeout=3) as response:
                assert response.headers["Cache-Control"] == "no-store"
                return json.load(response)

        with urlopen(url, timeout=3) as response:
            assert b'<progress id="volume"' in response.read()
        assert not state()["live"]
        player.apply("volume up")
        dashboard.update(volume=player.volume, track=player.tracks[player.index],
                         action="volume up", hint="Lower both wrists to hips to arm")
        assert state() == dict(volume=60, track="Track 1", action="volume up",
                               hint="Lower both wrists to hips to arm", live=True)
        clock.return_value += 3
        assert not state()["live"]


def test_audio_backend_start_volume_eos_and_cleanup():
    audio = Mock()
    audio.ended.side_effect = [False, True]
    player = RadioPlayer(["a.wav", "b.wav"], audio)
    player.start()
    audio.set_volume.assert_called_once_with(50)
    audio.play.assert_called_once_with("a.wav")
    player.apply("volume down")
    audio.set_volume.assert_called_with(40)
    player.poll()
    player.poll()
    audio.play.assert_called_with("b.wav")
    player.close()
    audio.close.assert_called_once()