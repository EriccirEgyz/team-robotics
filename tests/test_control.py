"""Plan, review and simulate without opening a port or sending actual requests."""

import json
import sys
from functools import partial
from pathlib import Path

import httpx2
import numpy as np
import pytest

from team import advisor
from team.__main__ import DEFAULT_DATA, main
from team.calibration import Calibration
from team.config import Settings
from team.feedback import compare
from team.gateway import api_client
from team.planning import parse_tasks, plan
from team.simulation import simulate
from team.vision import Cube, Scene

EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "sim_calibration.json"
SORT = "把所有动物放到 A 区，水果放到 B 区，剩下的放到 C 区"
SCENE = Scene(
    2,
    (
        Cube(1, (30, 30), (16, 16, 44, 44)),
        Cube(2, (80, 30), (66, 16, 94, 44)),
        Cube(3, (130, 30), (116, 16, 144, 44)),
        Cube(4, (180, 30), (166, 16, 194, 44)),
    ),
)
FRAME = np.zeros((122, 238, 3), dtype=np.uint8)
LABELS = {1: "apple_redblock", 2: "shoe", 3: "burger", 4: "husky"}


def forbid(*a, **kw):
    pytest.fail("unexpected model access")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(advisor, "api_client", forbid)
    monkeypatch.setattr(advisor, "ask", partial(advisor.ask, cache_dir=tmp_path / "cache"))


def mock_model(monkeypatch, payload, mode="responses"):
    calls = []

    def handler(req):
        assert req.method == "POST" and req.url.host == "test.invalid"
        body = json.loads(req.content)
        assert body["store"] is False
        assert b".jpg" not in req.content and b"local-test-key" not in req.content
        calls.append(body)
        reply = json.dumps(payload)
        if mode == "chat":
            data = {
                "object": "chat.completion",
                "model": "test",
                "created": 1,
                "id": "mock",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
            }
        else:
            data = {
                "object": "response",
                "model": "test",
                "created_at": 1,
                "id": "mock",
                "status": "completed",
                "output": [
                    {
                        "id": "m",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": reply, "annotations": []}],
                    }
                ],
            }
        return httpx2.Response(200, json=data)

    monkeypatch.setattr(
        advisor, "api_client", partial(api_client, transport=httpx2.MockTransport(handler))
    )
    return dict(
        backend="openai",
        get_settings=lambda: Settings("local-test-key", "https://test.invalid/v1", mode=mode),
    ), calls


def proposal(*ids, edges=()):
    return {
        "selections": [{"status": "matched", "ids": list(group)} for group in ids],
        "above": [{"upper": i, "lower": j} for i, j in edges],
        "uncertain_ids": [],
    }


@pytest.mark.parametrize(
    "text",
    [
        "把苹果放到 E 区",
        "把苹果放到 A 区或 B 区",
        "其余放到 B 区",
        "苹果放到A区，剩下的放到B区，鞋放到C区",
        "把猫拿来",
        "",
    ],
)
def test_require_explicit_destinations(text):
    with pytest.raises(ValueError):
        parse_tasks(text)


def test_local_groups_remainder_and_ambiguous_targets():
    data = plan(FRAME, SCENE, SORT, LABELS, backend="auto", get_settings=forbid)
    assert [(s["target_id"], s["destination"]) for s in data["steps"]] == [
        (4, "A"),
        (1, "B"),
        (2, "C"),
        (3, "C"),
    ]
    assert data["api"]["requests"] == 0
    for command, expected in [
        ("把苹果放到A区，水果放到B区", "conflict"),
        ("把食物放到A区", "ambiguous"),
        ("把离鞋子最近的食物放到 A 区", "ambiguous"),
        ("把猫放到A区", "not_found"),
        ("把能穿的物品放到A区", "needs_model"),
    ]:
        out = plan(FRAME, SCENE, command, LABELS)
        assert out["status"] == expected and not out["steps"]
        assert simulate(out, SCENE)["status"] == "blocked"
    assert len(plan(FRAME, SCENE, "把所有方块放到 B 区", {})["steps"]) == 4
    assert (
        plan(FRAME, Scene(2, ()), SORT, {}, backend="openai", get_settings=forbid)["status"]
        == "not_found"
    )


@pytest.mark.parametrize("mode", ["responses", "chat"])
def test_batch_assignment_cache_and_local_bins(monkeypatch, mode, tmp_path):
    opts, calls = mock_model(monkeypatch, proposal([4], [1]), mode)
    out = plan(FRAME, SCENE, SORT, {}, **opts)
    assert out["status"] == "ready" and out["groups"][-1]["ids"] == [2, 3]
    assert out["api"]["requests"] == 1
    request = calls[0]
    content = (request["input"][0] if mode == "responses" else request["messages"][-1])["content"]
    assert len([x for x in content if "image_url" in x]) == 4
    assert "destination" not in content[0]["text"]
    assert plan(FRAME, SCENE, SORT, {}, **opts)["route"] == "cache" and len(calls) == 1
    cache = next((tmp_path / "cache").glob("*.json"))
    cache.write_text(json.dumps(proposal([999], [1])), encoding="utf8")
    assert plan(FRAME, SCENE, SORT, {}, **opts)["route"] == "openai" and len(calls) == 2
    plan(FRAME, SCENE, SORT, {}, refresh=True, **opts)
    assert len(calls) == 3


def test_only_ask_for_unresolved_subtasks(monkeypatch):
    opts, calls = mock_model(monkeypatch, proposal([2]))
    opts["backend"] = "auto"
    out = plan(FRAME, SCENE, "把哈士奇放到 A 区，能穿的东西放到 B 区", LABELS, **opts)
    assert [s["target_id"] for s in out["steps"]] == [4, 2]
    assert json.loads(calls[0]["input"][0]["content"][0]["text"])["tasks"] == [
        {"query": "能穿的东西", "plural": False}
    ]


def test_stack_review_does_not_move(monkeypatch):
    opts, _ = mock_model(monkeypatch, proposal([1], edges=[(3, 2), (2, 1)]))
    out = plan(FRAME, SCENE, "把被盖住的苹果放到 A 区", {}, **opts)
    assert out["status"] == "needs_observation" and out["review_order"] == [3, 2]
    assert simulate(out, SCENE)["trace"] == []
    assert plan(FRAME, SCENE, SORT, LABELS, stacked=True)["status"] == "needs_observation"


@pytest.mark.parametrize(
    "payload",
    [
        proposal([9]),
        proposal([1, 1]),
        proposal([1], [2]),
        proposal([1], edges=[(1, 1)]),
        proposal([1], edges=[(2, 1), (1, 2)]),
        proposal([1], edges=[(5, 2)]),
        proposal([1]) | {"uncertain_ids": [7]},
        proposal([1]) | {"move_to": [1, 2, 3]},
    ],
)
def test_reject_fabricated_model_answers(monkeypatch, payload, tmp_path):
    opts, _ = mock_model(monkeypatch, payload)
    with pytest.raises(ValueError):
        plan(FRAME, SCENE, "把苹果放到 A 区", {}, **opts)
    assert not list((tmp_path / "cache").glob("*.json"))


def test_multiple_model_results_pause_singular_task(monkeypatch):
    opts, _ = mock_model(monkeypatch, proposal([1, 3]))
    out = plan(FRAME, SCENE, "把苹果放到 A 区", {}, **opts)
    assert out["status"] == "ambiguous" and out["steps"] == []


def test_unresolved_batch_does_not_spend_when_already_ambiguous():
    data = plan(
        FRAME, SCENE, "把食物放到A区，把能穿的放到B区", LABELS, backend="auto", get_settings=forbid
    )
    assert data["status"] == "ambiguous" and not data["steps"]


def test_merged_bbox_or_occlusion_stops_local_execution():
    region = Scene(2, (Cube(1, (192, 210), (20, 60, 305, 336)),))
    assert plan(FRAME, region, "把1号方块放到 A 区", {})["status"] == "needs_observation"
    assert plan(FRAME, SCENE, "把被鞋挡住的猫放到 A 区", LABELS)["stack_check"]
    assert plan(FRAME, SCENE, "把最上面的方块放到 A 区", LABELS)["status"] == "ambiguous"


def test_distance_matches_closest_food():
    actual = Scene(
        2,
        (
            Cube(1, (734, 530), (643, 440, 809, 630)),
            Cube(2, (951, 687), (847, 566, 1055, 795)),
            Cube(3, (1038, 388), (934, 281, 1148, 489)),
        ),
    )
    result = plan(
        FRAME,
        actual,
        "把离鞋子最近的食物放到 C 区",
        {1: "apple_redblock", 2: "shoe", 3: "burger"},
        backend="auto",
        get_settings=forbid,
    )
    assert result["steps"][0]["target_id"] == 1


def test_review_ignores_model_permission_to_continue(monkeypatch):
    opts, _ = mock_model(monkeypatch, proposal([1, 2]))
    out = plan(FRAME, SCENE, "把所有食物放到 A 区，剩下的放到 B 区", {}, stacked=True, **opts)
    assert out["status"] == "needs_observation" and len(out["groups"]) == 1
    assert not out["steps"]


def test_no_confirmation_without_a_new_match():
    before = FRAME.copy()
    patch = np.random.default_rng(22).integers(0, 256, (28, 28, 3), dtype=np.uint8)
    before[16:44, 16:44] = patch
    before[70:98, 140:168] = patch
    after = before.copy()
    after[16:44, 16:44] = 0
    out = compare(
        before,
        after,
        Scene(2, (SCENE.cubes[0],)),
        Scene(2, ()),
        1,
        bin_roi=[120, 60, 180, 110],
        backend="auto",
        get_settings=forbid,
    )
    assert out["evidence"] == "bin_unconfirmed" and out["status"] == "paused"


def test_verify_cli_sources(tmp_path, monkeypatch, capsys):
    if not (DEFAULT_DATA / "016_single_shoe.jpg").exists():
        pytest.skip("course photos unavailable")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "team",
            "--out",
            str(tmp_path),
            "verify",
            str(DEFAULT_DATA / "016_single_shoe.jpg"),
            str(DEFAULT_DATA / "017_single_shoe.jpg"),
            "--target-id",
            "1",
        ],
    )
    assert main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["evidence"] == "displaced_or_replaced" and out["api"]["requests"] == 0


def test_after_frame_comparison(monkeypatch):
    before = FRAME.copy()
    before[16:44, 16:44] = np.random.default_rng(19).integers(0, 256, (28, 28, 3), dtype=np.uint8)
    after = FRAME.copy()
    after[72:100, 182:210] = before[16:44, 16:44]
    # All later IDs shift when the leftmost object is removed.
    final = Scene(2, tuple(Cube(i, c.center, c.bbox) for i, c in enumerate(SCENE.cubes[1:], 1)))
    assert compare(before, after, SCENE, final, 1)["evidence"] == "source_empty_only"
    roi = (170, 65, 220, 110)
    out = compare(before, after, SCENE, final, 1, bin_roi=roi, backend="auto", get_settings=forbid)
    assert out["status"] == "verified" and out["bin_match"]["new_match"]
    assert compare(before, FRAME, SCENE, final, 1, bin_roi=roi)["status"] == "paused"
    assert (
        compare(before, before, SCENE, SCENE, 1, backend="openai", get_settings=forbid)["evidence"]
        == "unchanged_frame"
    )
    assert compare(before, after, SCENE, Scene(2, ()), 1)["evidence"] == "scene_changed"
    with pytest.raises(ValueError):
        compare(before, after, SCENE, final, 1, bin_roi=(20, 20, 160, 90))


def test_diagnosis_is_advisory(monkeypatch):
    opts, calls = mock_model(monkeypatch, {"hypothesis": "displaced", "suggestion": "relocalize"})
    out = compare(
        FRAME, FRAME + 8, Scene(2, (SCENE.cubes[0],)), Scene(2, (SCENE.cubes[1],)), 1, **opts
    )
    assert len(calls) == 1 and out["advisory"]["hypothesis"] == "displaced"
    assert out["status"] == "paused" and out["auto_retry"] is False
    opts, _ = mock_model(monkeypatch, {"hypothesis": "displaced", "suggestion": "retry"})
    with pytest.raises(ValueError):
        compare(FRAME, FRAME + 18, SCENE, SCENE, 1, **opts)


def test_calibration_and_motion():
    table = Calibration.read(EXAMPLE)
    assert table.check_error_mm < 1e-6
    assert table.pickup((900, 600)) == [120.0, 0.0, 35.0]
    for point in [(580, 600), (900, 880)]:
        with pytest.raises(ValueError):
            table.pickup(point)
    scene = Scene(2, (Cube(1, (900, 600), (850, 550, 950, 650)),))
    out = plan(FRAME, scene, "把1号方块放到 A 区", {})
    sim = simulate(out, scene, calibration=table)
    assert sim["verified_count"] == 1 and sim["bins"]["A"] == [1]
    assert sim["trace"][1]["xyz_mm"] == [120, 0, 130]
    out["steps"][0]["center_px"] = [901, 600]
    with pytest.raises(ValueError):
        simulate(out, scene, calibration=table)


@pytest.mark.parametrize("error", ["check_points", "duplicate", "collinear", "height"])
def test_bad_calibration(tmp_path, error):
    data = json.loads(EXAMPLE.read_bytes())
    if error == "check_points":
        data["check_points"][0][-1] += 8
    if error == "duplicate":
        data["check_points"] = [data["points"][0]]
    if error == "collinear":
        for row in data["points"]:
            row[3] = 1
    if error == "height":
        data["travel_z_mm"] = data["pickup_z_mm"]
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError):
        Calibration.read(path)


@pytest.mark.parametrize("fault", ["miss", "shift", "misplace", "timeout"])
def test_simulation_stops_after_fault(fault):
    out = plan(FRAME, SCENE, SORT, LABELS)
    sim = simulate(out, SCENE, fault=fault, fault_at=2)
    assert sim["verified_count"] == 1 and sim["status"] == "paused"
    assert sim["trace"][-1]["step"] == 2 and not sim["trace"][-1]["auto_retry"]


@pytest.mark.skipif(
    not (DEFAULT_DATA / "049_four.jpg").is_file(), reason="course photos unavailable"
)
def test_course_task_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "team",
            "--out",
            str(tmp_path),
            "plan",
            str(DEFAULT_DATA / "049_four.jpg"),
            "--prompt",
            SORT,
            "--simulate",
            "--calibration",
            str(EXAMPLE),
        ],
    )
    assert main() == 0
    report = json.loads(Path(json.loads(capsys.readouterr().out)["report"]).read_bytes())
    assert report["dry_run"] and report["simulation"]["bins"] == {
        "A": [4],
        "B": [1],
        "C": [2, 3],
        "D": [],
    }
    assert report["api"]["requests"] == 0
