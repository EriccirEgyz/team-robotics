"""Exercise the fixed-camera controller without a network, vendor SDK or serial device."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from team import advisor
from team.__main__ import DEFAULT_DATA, main
from team.goals import bind
from team.layers import Layers, Pause
from team.observations import (
    Block,
    Observation,
    Photos,
    Scenario,
    Seed,
    Shot,
    VirtualBoard,
    reconcile,
)
from team.sequence import sequence
from team.vision import Cube, Scene

DOCS = Path(__file__).resolve().parents[1] / "docs"
PROFILE = DOCS / "sim_layers.json"
PROMPT = "先把被汉堡压住的苹果放到 A 区，再把汉堡放到 B 区，剩下的放到 C 区"
PHOTO = "把被鞋子挡住一部分的哈士奇放到 D 区"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("No paid queries during replay or simulation")

    monkeypatch.setattr(advisor, "ask", fail)
    monkeypatch.setattr(advisor, "api_client", fail)


@pytest.fixture
def rig():
    return Layers.read(PROFILE)


def scene(name="stack"):
    return Scenario.read(DOCS / f"{name}.json")


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_separate_planes_and_face_scale(rig):
    assert [p["pickup_z_mm"] for p in rig.report()["levels"]] == [35, 70, 105]
    assert rig.locate((1100, 500), 1)[1] == (140, 40, 35)
    assert rig.locate((1100, 500), 2)[1] == (138, 36, 70)
    face = scene().objects[1].face_px
    assert rig.locate((840, 508), None, face) == (2, (136.56, -10.8, 70))
    with pytest.raises(Pause, match="off_center_face"):
        rig.locate((770, 508), None, face)
    with pytest.raises(Pause, match="layer_face_disagreement"):
        rig.locate((840, 508), 1, face)
    with pytest.raises(Pause, match="invalid_face"):
        rig.locate((840, 508), None, (face[0], face[2], face[1], face[3]))
    with pytest.raises(Pause, match="ambiguous_layer"):
        rig.locate((840, 508), None, ((800, 480), (850, 480), (850, 530), (800, 530)))


@pytest.mark.parametrize("issue", ["height", "heldout", "travel", "overlap", "forbidden", "angle"])
def test_bad_layer_calibration(tmp_path, issue):
    data = json.loads(PROFILE.read_bytes())
    if issue == "height":
        data["upper_planes"][0]["pickup_z_mm"] = 68
    elif issue == "heldout":
        data["upper_planes"][1]["check_points"][0][2] += 10
    elif issue == "travel":
        data["travel_z_mm"] = 140
    elif issue == "overlap":
        data["buffers_px"][1] = [785, 790]
    elif issue == "forbidden":
        data["buffers_px"][0] = [785, 885]
    else:
        data["orientation_deg"][0] = 181
    with pytest.raises(ValueError):
        Layers.read(write(tmp_path / "invalid.json", data))


@pytest.mark.parametrize(
    ("center", "level", "reason"),
    [
        ((900, 550), None, "unverified_layer"),
        ((810, 690), 4, "unverified_layer"),
        ((900, 870), 1, "outside_pick_area"),
        ((550, 500), 1, "outside_pick_area"),
        ((800, 500), 2, "unverified_support"),
    ],
)
def test_layer_evidence_required(rig, center, level, reason):
    src = Scenario(objects=[Seed(label="burger", center_px=center, level=level)])
    report = sequence(src, rig, "把汉堡放到 A 区")
    assert report["status"] == "paused" and report["reason"] == reason
    assert report["actions"] == []


def test_reacquire_after_each_move(rig):
    result = sequence(scene(), rig, PROMPT)
    assert result["api"]["requests"] == 0 and result["dry_run"]
    assert result["status"] == "completed" and result["verified_count"] == 4
    assert result["bins"] == {"A": [1], "B": [2], "C": [3], "D": []}
    moves = result["actions"]
    assert [(a["label"], a["destination"]) for a in moves] == [
        ("burger", "buffer"),
        ("apple_redblock", "A"),
        ("burger", "B"),
        ("husky", "C"),
    ]
    assert moves[0]["level"] == 2 and moves[2]["level"] == 1
    assert moves[0]["track"] == moves[2]["track"] == 2
    assert moves[0]["frame_id"] != moves[2]["frame_id"]
    assert list(moves[2]["pick_mm"]) == moves[0]["drop_mm"]
    assert moves[1]["frame_id"] == 2 and moves[1]["track"] == 1
    assert len(result["observations"]) == 5 and not result["observations"][-1]["blocks"]
    positions = [t for t in result["trace"] if "xyz_mm" in t]
    assert len(positions) == 4 * 6 and all(t["rxyz_deg"] == [180, 0, 0] for t in positions)
    assert sum(t["event"] == "rescan" for t in result["trace"]) == 4


def test_fully_concealed_identity_and_negative_control(rig):
    src = scene("hidden")
    good = sequence(src, rig, PROMPT)
    assert good["status"] == "completed"
    assert [c["label"] for c in good["observations"][0]["blocks"]] == ["burger", "husky"]
    assert good["actions"][0]["look_for"] == "苹果"
    assert good["bins"] == {"A": [3], "B": [1], "C": [2], "D": []}
    assert sequence(src, rig, "把苹果放到 A 区")["actions"] == []
    src.objects[0].beneath.label = "cat"
    bad = sequence(src, rig, PROMPT)
    assert bad["reason"] == "revealed_target_mismatch"
    assert bad["observations"][0] == good["observations"][0]
    assert bad["actions"] == good["actions"][:1]
    assert bad["verified_count"] == 1 and not any(bad["bins"].values())


def test_plural_groups_include_new_objects_before_the_remainder(rig):
    all_cubes = sequence(scene("hidden"), rig, "把所有方块放到 A 区")
    assert all_cubes["bins"]["A"] == [1, 2, 3]
    food = sequence(scene("hidden"), rig, "把所有食物放到 A 区，剩下的放到 C 区")
    assert food["bins"] == {"A": [1, 3], "B": [], "C": [2], "D": []}


def test_revealed_object_must_be_under_its_cover(rig):
    src = scene("hidden")
    src.objects[0].beneath.center_px = (750, 810)
    out = sequence(src, rig, "把汉堡放到 A 区")
    assert out["reason"] == "unexpected_object" and out["verified_count"] == 0
    assert not out["bins"]["A"]


def test_unrelated_apple_cannot_substitute_for_concealed_target(rig):
    src = scene("hidden")
    src.objects[0].beneath.label = "cat"
    src.objects[1].label = "apple_redblock"
    result = sequence(src, rig, "把汉堡下面的苹果放到 A 区")
    assert result["reason"] == "revealed_target_mismatch" and not result["bins"]["A"]


def test_third_level_then_distinct_slots(rig):
    out = sequence(scene("three_levels"), rig, "把第一层的苹果放到 A 区，剩下的放到 D 区")
    assert out["status"] == "completed" and out["bins"]["D"] == [2, 3]
    assert [m["level"] for m in out["actions"]] == [3, 2, 1, 1, 1]
    assert [m["buffer_px"] for m in out["actions"][:2]] == rig.table.buffers_px
    top = sequence(scene("three_levels"), rig, "把最上层的方块放到 B 区")
    assert top["bins"]["B"] == [3] and top["verified_count"] == 1


def test_full_slots_do_not_overwrite_a_cube(rig):
    rig.table.buffers_px = rig.table.buffers_px[:1]
    out = sequence(scene("three_levels"), rig, "把苹果放到 B 区")
    assert out["reason"] == "no_free_buffer" and out["verified_count"] == 1
    assert not out["bins"]["B"] and out["pending"] == [{"track": 1, "destination": "B"}]


@pytest.mark.parametrize(
    ("prompt", "reason"),
    [
        ("把被哈士奇压住的苹果放到 A 区", "not_found"),
        ("把第三层的汉堡放到 A 区", "not_found"),
        ("把苹果放到 A 区，水果放到 B 区", "conflict"),
        ("把好吃的零食放到 A 区", "needs_semantic_plan"),
        ("把方块放到 A 区", "ambiguous"),
    ],
)
def test_no_movement_on_conflict(rig, prompt, reason):
    result = sequence(scene(), rig, prompt)
    assert result["reason"] == reason and result["actions"] == []


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("miss", "source_occupied"),
        ("timeout", "timeout"),
        ("misplace", "bin_unconfirmed"),
        ("shift", "displaced_or_replaced"),
    ],
)
def test_fault_after_clearing_stops_once(rig, fault, reason):
    result = sequence(scene(), rig, PROMPT, fault=fault, fault_at=2)
    assert result["status"] == "paused" and result["reason"] == reason and not result["auto_retry"]
    assert result["verified_count"] == 1 and not any(result["bins"].values())
    assert len(result["actions"]) == 2 and result["actions"][-1]["status"] == "unverified"
    assert result["trace"][-1]["event"] == "pause"


def test_confirmed_moves_survive_command_replacement(rig):
    def new_instruction(n, obs):
        return "把汉堡送到 D 区，剩下的放到 A 区" if n == 2 else ""

    result = sequence(scene(), rig, PROMPT, after_step=new_instruction)
    assert result["bins"] == {"A": [1, 3], "B": [], "C": [], "D": [2]}
    assert result["instructions"][-1]["after"] == 2
    assert result["verified_count"] == 4
    out = sequence(
        scene(), rig, PROMPT, after_step=lambda n, obs: "把苹果放到 A 区" if n == 2 else ""
    )
    assert out["reason"] == "not_found" and out["bins"]["A"] == [1]


def test_operator_stop_and_budget(rig):
    for replacement, reason in [("q", "operator_stop"), ("做点什么", "invalid_replacement")]:
        out = sequence(scene(), rig, PROMPT, after_step=lambda n, obs, r=replacement: r)
        assert out["reason"] == reason and out["verified_count"] == 1
    limit = sequence(scene(), rig, PROMPT, max_steps=1)
    assert limit["reason"] == "step_limit" and limit["verified_count"] == 1


def test_neighbour_and_buffer_must_be_independently_visible(rig):
    board = VirtualBoard(scene().objects, rig)
    initial = board.observe()
    old = Observation([replace(c, track=c.id) for c in initial.blocks])
    moved = old.blocks[1]
    slot = rig.table.buffers_px[0]
    fresh = board.transfer(moved, slot)
    with pytest.raises(Pause, match="neighbour_changed"):
        reconcile(old, Observation(fresh.blocks[:-1]), moved, slot, rig, next_id=4)
    with pytest.raises(Pause, match="buffer_not_verified"):
        reconcile(old, Observation(fresh.blocks[1:]), moved, slot, rig, next_id=4)
    new = replace(fresh, blocks=[*fresh.blocks, Block(4, "shoe", (1100, 800), 1, (80, 40, 35))])
    with pytest.raises(Pause, match="unexpected_object"):
        reconcile(old, new, moved, slot, rig, next_id=4)


def test_plan_matching_and_layer_constraints(tmp_path, rig):
    board = VirtualBoard(scene().objects, rig).observe()
    obs = Observation(
        [replace(b, track=b.id) for b in board.blocks],
        Shot(image="view.jpg", measurements=[]),
        board.spatial_scene(),
    )
    prompt = "把被汉堡压住的苹果放到 A 区"
    payload = {
        "image": "view.jpg",
        "cubes": asdict(obs.scene)["cubes"],
        "groups": [
            {
                "query": "被汉堡压住的苹果",
                "destination": "A",
                "plural": False,
                "status": "matched",
                "ids": [1],
            }
        ],
        "above": [{"upper": 2, "lower": 1}],
        "uncertain_ids": [1],
        "steps": [{"target_id": 3, "destination": "D", "xyz": [0, 0, 0]}],
    }
    path = tmp_path / "plan.json"

    def replay():
        return bind(prompt, obs, rig.table.cube_mm, write(path, payload))

    goal = replay()[0][0]
    assert goal.track == 1 and goal.destination == "A"
    payload["above"] = [{"upper": 1, "lower": 2}]
    with pytest.raises(Pause, match="advice_layer_conflict"):
        replay()
    payload["above"] = []
    payload["groups"][0]["ids"] = [2]
    with pytest.raises(Pause, match="advice_target_conflict"):
        replay()
    payload["groups"][0]["destination"] = "D"
    with pytest.raises(ValueError, match="instruction"):
        replay()
    payload["image"] = "older.jpg"
    with pytest.raises(ValueError, match="observation"):
        replay()


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("positive", "completed"),
        ("no_roi", "source_empty_only"),
        ("blank", "bin_unconfirmed"),
        ("stale", "unchanged_frame"),
    ],
)
def test_photo_bin_requires_new_appearance(monkeypatch, tmp_path, rig, case, expected):
    # Test a small pair of in-memory RGB frames without requiring the course gallery.
    before = np.zeros((64, 128, 3), np.uint8)
    before[12:36, 12:36] = np.random.default_rng(4).integers(0, 255, (24, 24, 3), dtype=np.uint8)
    after = np.zeros_like(before)
    if case == "positive":
        after[12:36, 76:100] = before[12:36, 12:36]
    if case == "stale":
        after = before.copy()
    roi = {} if case == "no_roi" else {"B": (68, 4, 120, 52)}
    first = Shot(image="before.jpg", measurements=[], bin_rois=roi)
    second = Shot(image="after.jpg", measurements=[])
    src = Scenario(frames=[first, second])
    block = Block(1, "shoe", (900, 600), 1, (120, 0, 35))
    views = iter(
        [
            Observation([block], first, Scene(2, (Cube(1, (24, 24), (12, 12, 36, 36)),)), before),
            Observation([], second, Scene(2, ()), after),
        ]
    )
    monkeypatch.setattr(Photos, "__init__", lambda *args: None)
    monkeypatch.setattr(Photos, "read", lambda self, shot: next(views))
    out = sequence(src, rig, "把鞋放到 B 区", data=tmp_path)
    assert out.get("reason", out["status"]) == expected
    assert out["bins"]["B"] == ([1] if case == "positive" else [])


@pytest.mark.skipif(
    not (DEFAULT_DATA / "052_stacked.jpg").is_file()
    or not (DEFAULT_DATA / "051_four.jpg").is_file(),
    reason="local course images",
)
def test_replay_renumbers_without_stale_picks(rig):
    report = sequence(scene("photo_sequence"), rig, PHOTO, data=DEFAULT_DATA)
    assert report["mode"] == "photo_replay" and report["status"] == "awaiting_observation"
    assert report["verified_count"] == 1 and len(report["actions"]) == 1
    assert report["actions"][0]["label"] == "shoe"
    assert report["next_action"]["frame_id"] == 4 and report["next_action"]["track"] == 3
    assert report["next_action"]["label"] == "husky" and not report["bins"]["D"]
    exposed = report["observations"][-1]["blocks"][2]
    assert (exposed["id"], exposed["label"], exposed["track"]) == (3, "burger", 4)


def test_advice_can_name_a_semantic_target_but_cannot_assign_the_remainder(tmp_path, rig):
    view = VirtualBoard(scene().objects, rig).observe()
    obs = Observation(
        [replace(b, track=b.id) for b in view.blocks],
        Shot(image="view.jpg", measurements=[]),
        view.spatial_scene(),
    )
    payload = {
        "image": "view.jpg",
        "cubes": asdict(obs.scene)["cubes"],
        "groups": [
            {
                "query": "可以当宠物的方块",
                "destination": "A",
                "plural": False,
                "status": "matched",
                "ids": [3],
            },
            {
                "query": "剩下的",
                "destination": "C",
                "plural": True,
                "status": "matched",
                "ids": [3],
            },
        ],
    }
    prompt = "把可以当宠物的方块放到 A 区，剩下的放到 C 区"
    goals, rest = bind(prompt, obs, rig.table.cube_mm, write(tmp_path / "advice.json", payload))
    assert rest == "C"
    assert [(g.track, g.destination) for g in goals] == [(3, "A"), (1, "C"), (2, "C")]


def test_cli_layered_calibration_and_replacement(tmp_path, monkeypatch, capsys):
    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["team", "--out", str(tmp_path), *map(str, args)])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    assert len(cli("calibrate", PROFILE, "--layers")["levels"]) == 3
    partial = ["sequence", DOCS / "hidden.json", "--calibration", PROFILE, "--prompt", PROMPT]
    summary = cli(*partial, "--change-after", 1, "--change", "把苹果放到 D 区，剩下的放到 B 区")
    assert summary["bins"] == {"A": [], "B": [1, 2], "C": [], "D": [3]}
    assert "observations" not in summary and "trace" not in summary
    full = json.loads(Path(summary["report"]).read_bytes())
    assert full["observations"] and full["trace"]
    monkeypatch.setattr("builtins.input", lambda: "q")
    assert cli(*partial, "--interactive")["reason"] == "operator_stop"
