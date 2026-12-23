"""The handover controller must never report a physical handoff or actuate hardware."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from team import advisor
from team.__main__ import main
from team.config import Settings
from team.handover import OfferAdvice, Reading, Receiver, Replay, Rules
from team.handvision import Station, capture
from team.layers import Layers
from team.palm import MODEL, PalmDetector, install_model

DOCS = Path(__file__).resolve().parents[1] / "docs"
SORT = "动物放到 A 区，水果放到 B 区，剩下的放到 C 区"
ALL = "把所有方块放到 D 区"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args, **kw):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(advisor, "api_client", fail)
    monkeypatch.setattr("team.palm.urllib.request.urlopen", fail)


def readings(receiver, phase, n, label="husky", *, center=(340, 240), face=None):
    for _ in range(n):
        ms = 0 if receiver.last_ms is None else receiver.last_ms + 100
        receiver.feed(Reading(ms, phase, label, center, 100, face))


def offer(receiver, label="husky", face=None):
    readings(receiver, "empty", 5)
    readings(receiver, "held", 6, label, face=face)


def test_demo_pose_order_and_no_real_motion():
    profile = Layers.read(DOCS / "sim_layers.json").table
    r = Receiver(SORT, table=profile)
    for frame in Replay.read(DOCS / "handover.json").readings():
        r.feed(frame)
    report = r.report()
    assert report["simulated_bins"] == {"A": [2], "B": [1], "C": [3], "D": []}
    assert report["dry_run"] and not report["motion_enabled"]
    assert not report["physical_transfer_verified"] and report["canceled_count"] == 1
    assert [e["reason"] for e in report["trace"] if e["event"] == "canceled"] == ["withdrawn"]
    first = report["actions"][0]
    assert first["path"][0]["xyz_mm"] == list(profile.receive_mm)
    points = {p["event"]: p for p in first["path"]}
    assert "above_source" not in points and "lower_to_pick" not in points
    assert points["lower_to_drop"]["xyz_mm"] == list(profile.bins_mm["B"])
    assert points["lift"]["rxyz_deg"] == list(profile.orientation_deg)


def test_empty_interval_and_withdrawal_are_required():
    r = Receiver(SORT)
    readings(r, "held", 10)
    assert not r.events
    offer(r)
    assert r.report()["status"] == "awaiting_observation"
    readings(r, "retreat", 2)
    readings(r, "alone", 4)
    assert not r.moves
    readings(r, "alone", 30)
    readings(r, "held", 8)
    readings(r, "retreat", 2)
    readings(r, "alone", 7)
    assert len(r.moves) == 1
    offer(r)
    readings(r, "retreat", 2)
    readings(r, "alone", 5)
    assert len(r.moves) == 2 and r.bins["A"] == [1, 2]


@pytest.mark.parametrize(
    ("phase", "label", "reason"),
    [
        ("empty", "husky", "withdrawn"),
        ("blocked", "husky", "lost_or_occluded"),
        ("retreat", "shoe", "cube_changed"),
        ("alone", "husky", "hand_lost_without_retreat"),
    ],
)
def test_cancel_on_ambiguous_transfer(phase, label, reason):
    r = Receiver(SORT)
    offer(r)
    readings(r, phase, 1, label)
    assert r.events[-1]["reason"] == reason and not r.moves


def test_movement_resets_hold_and_hand_return_cancels():
    r = Receiver(SORT)
    readings(r, "empty", 5)
    readings(r, "held", 4, center=(300, 200))
    readings(r, "held", 4)
    assert r.state == "holding"
    readings(r, "held", 2)
    assert r.state == "offered"
    readings(r, "retreat", 2)
    readings(r, "alone", 3)
    readings(r, "held", 1)
    assert r.events[-1]["reason"] == "hand_returned" and not r.moves


def test_static_cube_never_becomes_offer():
    r = Receiver(SORT)
    readings(r, "empty", 5)
    readings(r, "alone", 3)
    readings(r, "held", 6)
    readings(r, "retreat", 2)
    readings(r, "alone", 8)
    assert not r.moves and r.state == "reset"


def test_timeout_stale_frames_and_appearance_change():
    r = Receiver(SORT)
    offer(r)
    readings(r, "held", 60)
    assert r.events[-1]["reason"] == "timeout"
    offer(r)
    r.feed(Reading(r.last_ms + 400, "alone"))
    assert r.events[-1]["reason"] == "frame_gap"
    with pytest.raises(ValueError, match="increase"):
        r.feed(Reading(r.last_ms, "empty"))
    black = np.zeros((180, 180, 3), np.uint8)
    offer(r, face=black)
    readings(r, "retreat", 1, face=255 - black)
    assert r.events[-1]["reason"] == "cube_changed"
    assert not r.moves


def test_routing():
    r = Rules("接下来我递给你的东西，动物放到 A 区，水果放到 B 区，其他东西放到 C 区")
    assert [r.choose(label)[0] for label in ["cat", "apple_greenblock", "shoe", "unknown"]] == [
        "A",
        "B",
        "C",
        None,
    ]
    assert Rules("接下来全部放到 D 区").choose("unknown")[0] == "D"
    assert Rules("水果放到 B 区，所有食物放到 C 区").choose("apple_redblock")[1] == "conflict"
    assert Rules("把苹果放到 B 区").choose("husky")[1] == "not_requested"


def test_model_only_on_unobstructed_view_and_with_budget(monkeypatch):
    calls = []

    def ask(schema, instructions, prompt, crops, settings, validate):
        assert settings.mode == "responses"
        assert json.loads(prompt) == {"1": "动物", "2": "水果"}
        assert len(crops) == 1 and crops[0][1].startswith("data:image/jpeg;base64,")
        calls.append(crops)
        with pytest.raises(ValueError, match="category"):
            validate(schema(match=3))
        return schema(match=2), {"requests": 1}

    monkeypatch.setattr(advisor, "ask", ask)
    advice = OfferAdvice(lambda: Settings("test-only", "https://test.invalid/v1"), 1)
    face = np.full((180, 180, 3), 125, np.uint8)
    r = Receiver(SORT, consult=advice)
    offer(r, "unknown", face)
    readings(r, "empty", 1)
    assert not calls
    for _ in range(2):
        offer(r, "unknown", face)
        readings(r, "retreat", 2, "unknown", face=face)
        readings(r, "alone", 5, "unknown", face=face)
    assert r.bins["B"] == [1] and len(calls) == 1
    assert r.events[-1]["reason"] == "model_budget"


class Palms:
    boxes = []

    def detect(self, frame):
        return self.boxes


def pixels(square=True, arm=True):
    frame = np.full((480, 640, 3), 35, np.uint8)
    if square:
        frame[180:300, 260:380] = (210, 35, 35)
    if arm:
        frame[210:270, 380:] = (178, 140, 100)
    return frame


def test_rgb_station_contact_separation_and_obstruction():
    palms = Palms()
    station = Station(palms, None, (320, 240, 120))
    for n in range(6):
        frame = station.read(pixels(False, False), 100 * n)
    assert frame.phase == "empty"
    palms.boxes = [(406, 196, 513, 310)]
    assert station.read(pixels(), 600).phase == "held"
    assert station.read(pixels(True, False), 700).phase != "held"
    palms.boxes *= 2
    assert station.read(pixels(), 800).reason == "multiple_hands_or_cubes"
    palms.boxes = [(290, 210, 350, 270)]
    assert station.read(pixels(), 900).reason == "palm_over_face"
    palms.boxes = [(520, 220, 600, 300)]
    assert station.read(pixels(True, False), 1000).phase == "retreat"
    palms.boxes = []
    assert station.read(pixels(), 1100).reason == "station_obstructed"
    assert station.read(pixels(True, False), 1200).phase == "alone"
    with pytest.raises(ValueError, match="resolution"):
        station.read(pixels()[:200], 1300)


def test_video_replay_runs_real_opencv_decoder(monkeypatch, tmp_path, capsys):
    # Only the palm boxes are scripted. Decode RGB, segment squares, compare
    # the true background, route a held object and simulate the transfer.
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    assert writer.isOpened()
    hands = []
    for n, frame, boxes in [
        (10, pixels(False, False), []),
        (7, pixels(), [(406, 196, 513, 310)]),
        (2, pixels(True, False), [(520, 220, 600, 300)]),
        (6, pixels(True, False), []),
        (5, pixels(False, False), []),
    ]:
        for _ in range(n):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            hands.append(boxes)
    writer.release()
    palms = Palms()
    monkeypatch.setattr(palms, "detect", lambda rgb: hands.pop(0))
    monkeypatch.setattr("team.palm.PalmDetector", lambda: palms)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "team",
            "--data",
            str(tmp_path),
            "--out",
            str(tmp_path),
            "handover",
            "--video",
            str(path),
            "--zone",
            "320",
            "240",
            "120",
            "--prompt",
            ALL,
        ],
    )
    assert main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["api"]["requests"] == 0 and not summary["local_gallery"]
    assert summary["frames"] == 30 and summary["simulated_bins"]["D"] == [1]
    assert summary["mode"] == "rgb_video" and len(summary["actions"]) == 1
    assert not hands


def test_explicit_input_and_model_verification(tmp_path):
    with pytest.raises(ValueError, match="local file"):
        next(capture(tmp_path / "missing.mp4", None, 5))
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Invalid palm model"):
        install_model(bad)
    with pytest.raises(ValueError, match="hand-model"):
        PalmDetector(tmp_path / "absent.onnx")


@pytest.mark.skipif(not MODEL.is_file(), reason="optional OpenCV Zoo palm model")
def test_actual_dnn_no_palm_on_blank():
    assert PalmDetector().detect(pixels(False, False)) == []


def test_change_rules_only_between_handoffs(tmp_path, monkeypatch, capsys):
    r = Receiver(SORT)
    offer(r)
    with pytest.raises(ValueError, match="current offer"):
        r.change(ALL)
    monkeypatch.setattr(
        sys, "argv", ["team", "--out", str(tmp_path), "handover", "--demo", "--interactive"]
    )
    commands = iter(["无目的区", "\ufeff接下来全部放到 D 区", "", ""])
    monkeypatch.setattr("builtins.input", lambda: next(commands))
    assert main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["simulated_bins"] == {"A": [], "B": [1], "C": [], "D": [2, 3]}
    full = json.loads(Path(summary["report"]).read_bytes())
    assert [e["after"] for e in full["trace"] if e["event"] == "rules_changed"] == [1]


@pytest.mark.parametrize("opened", [False, True])
def test_camera_failure_closes_capture(monkeypatch, opened):
    class Camera:
        closed = False

        def isOpened(self):
            return opened

        def get(self, prop):
            return 30

        def read(self):
            return False, None

        def release(self):
            self.closed = True

    device = Camera()
    monkeypatch.setattr(cv2, "VideoCapture", lambda idx: device)
    with pytest.raises(ValueError, match="camera"):
        next(capture(0, None, 10))
    assert device.closed


def test_demo_cli_no_data_needed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["team", "--data", str(tmp_path), "--out", str(tmp_path), "handover", "--demo"]
    )
    assert main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["simulated_count"] == 3 and summary["cancellations"] == ["withdrawn"]
    assert "trace" not in summary and summary["api"]["requests"] == 0
    assert json.loads(Path(summary["report"]).read_bytes())["trace"]
